"""Transactional storage and immutable publication for a streaming ensemble."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from basin_bmp_sim.common.json_io import canonical_json, decode_json, publish_bytes, publish_json
from basin_bmp_sim.common.provenance import _file_content_sha256
from basin_bmp_sim.outputs.streaming import (
    completed_stream_manifest,
    load_streaming_summary,
    stream_fingerprint,
)


def _initialize(database, fingerprint, identity, initial_state):
    """Create the SQLite checkpoint and retained-record tables for a new run.

    Parameters
    ----------
    database : sqlite3.Connection
        Open SQLite connection owned by the surrounding store lifetime.
    fingerprint : str
        SHA-256 digest of the canonical streaming-run identity.
    identity : dict
        Complete streaming-run identity, including provenance, experiment and
        retention settings.
    initial_state : dict
        Empty online accumulator used when creating a new checkpoint.
    """
    with database:
        database.execute('CREATE TABLE checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT, metadata TEXT, next_index INTEGER, status TEXT, state TEXT, rng_policy TEXT)')
        database.execute('CREATE TABLE evaluations (inventory_id INTEGER, parameter_set_id INTEGER, replicate_id INTEGER, payload TEXT, PRIMARY KEY(inventory_id, parameter_set_id, replicate_id))')
        database.execute('CREATE TABLE inventories (inventory_id INTEGER PRIMARY KEY, payload TEXT)')
        database.execute('INSERT INTO checkpoint VALUES (1,?,?,0,?,?,NULL)',
                         (fingerprint, canonical_json(identity), 'running', canonical_json(initial_state)))


@dataclass(frozen=True)
class _Checkpoint:
    """Validated committed progress, accumulator state and encoded RNG policy."""

    index: int
    status: str
    state: dict
    rng_policy: str | None


class _Batch:
    """The accumulator, RNG contract and retained rows for one write transaction."""

    def __init__(self, database, checkpoint, identity):
        """Bind an active transaction to its online state and experiment identity.

        Parameters
        ----------
        database : sqlite3.Connection
            Open SQLite connection owned by the surrounding store lifetime.
        checkpoint : _Checkpoint
            Validated persisted accumulator state, progress and evaluator random-
            stream policy.
        identity : dict
            Complete streaming-run identity, including provenance, experiment and
            retention settings.
        """
        self.state = checkpoint.state
        self.rng_policy = checkpoint.rng_policy
        self._database = database
        self._retention = identity['retention']
        self._detail_ids = set(identity['detail_ids'])
        self._retained_metrics = set(identity['retained_metrics'] or ())

    def retain(self, inventory_id, inventory, rows, current_policy):
        """Retain one inventory and its selected evaluations within the current batch.

        Parameters
        ----------
        inventory_id : int
            Positive one-based physical inventory identifier.
        inventory : dict
            Validated physical inventory, including ordered placements, designs and
            costs.
        rows : sequence of dict
            Scientific evaluation records for the selected inventory or experiment.
        current_policy : str or None
            Random-stream policy observed from the worker that produced these rows.
        """
        encoded = canonical_json(current_policy)
        if self.rng_policy is not None and encoded != self.rng_policy:
            raise ValueError('Evaluator RNG policy changed during streaming execution')
        self.rng_policy = encoded

        detail = self._retention == 'detailed' or inventory_id in self._detail_ids
        if detail:
            self._database.execute('INSERT INTO inventories VALUES (?,?)',
                                   (inventory_id, canonical_json(inventory)))
        elif self._retention == 'summary':
            return

        for row in rows:
            if detail:
                payload = row
            else:
                payload = {key: value for key, value in row.items() if key not in ('bmp_impacts', 'diagnostics')}
                payload['values'] = {key: value for key, value in row['values'].items()
                                     if key in self._retained_metrics}
            self._database.execute('INSERT INTO evaluations VALUES (?,?,?,?)', (
                inventory_id, row.get('parameter_set_id', 1), row.get('replicate_id', 1),
                canonical_json(payload),
            ))


@dataclass(frozen=True)
class _PublishedStream:
    """Verified completed manifest returned when resume needs no execution."""

    published_manifest: Path


class StreamStore:
    """Active checkpoint operations on one scoped SQLite connection."""

    published_manifest = None

    def __init__(self, root, database, identity, fingerprint):
        """Bind an owned streaming database to its immutable run identity.

        Parameters
        ----------
        root : pathlib.Path
            Resolved directory containing the run artifacts.
        database : sqlite3.Connection
            Open SQLite connection owned by the surrounding store lifetime.
        identity : dict
            Complete streaming-run identity, including provenance, experiment and
            retention settings.
        fingerprint : str
            SHA-256 digest of the canonical streaming-run identity.
        """
        self._root = root
        self._database = database
        self._identity = identity
        self._fingerprint = fingerprint
        self._count = identity['requested_inventories']
        self.next_index = self._checkpoint().index

    def _checkpoint(self):
        """Load and validate persisted accumulator progress against this run.

        Returns
        -------
        _Checkpoint
            Verified progress, summary accumulator state and observed evaluator RNG
            policy.
        """
        row = self._database.execute(
            'SELECT fingerprint,metadata,next_index,status,state,rng_policy FROM checkpoint WHERE id=1'
        ).fetchone()
        if not row or row[0] != self._fingerprint or stream_fingerprint(decode_json(row[1])) != self._fingerprint:
            raise ValueError('Streaming checkpoint inputs, software or retention settings differ')
        _, _, index, status, raw_state, policy = row
        if status == 'invalid':
            raise ValueError('Streaming checkpoint invalidated by changed inputs; start a fresh run')
        if type(index) is not int or not 0 <= index <= self._count:
            raise ValueError('checkpoint progress: invalid integer')
        state = decode_json(raw_state)
        if state['n'] != index:
            raise ValueError('Streaming checkpoint progress mismatch')
        if status not in ('running', 'complete') or (status == 'complete' and index != self._count):
            raise ValueError('Invalid streaming checkpoint status')
        return _Checkpoint(index, status, state, policy)

    def _invalidate(self):
        """Persist that changed inputs have made this checkpoint unsafe to resume.
        """
        with self._database:
            self._database.execute("UPDATE checkpoint SET status='invalid' WHERE id=1")

    @contextmanager
    def _transaction(self, inputs_unchanged):
        """Manage a transaction whose caller verifies captured input provenance.

        Parameters
        ----------
        inputs_unchanged : callable
            Zero-argument callback returning whether the live inputs still match the
            captured provenance.

        Yields
        ------
        callable
            Input-verification callback accepting a diagnostic message; successful
            exit commits, and errors roll back the current batch.

        Notes
        -----
        The caller invokes the yielded check at the appropriate operation
        boundaries. Failed transactions recheck inputs and persist an invalid
        checkpoint if the source identity has changed or become unreadable.
        """
        database = self._database
        inputs_changed = False

        def verify_inputs(message):
            """Abort this transaction if source provenance no longer matches.

            Parameters
            ----------
            message : str
                Validation error emitted when the captured inputs have changed.
            """
            nonlocal inputs_changed
            try:
                inputs_changed = not inputs_unchanged()
            except Exception:
                # A source can become unreadable, for example if an SQLite WAL appears.
                inputs_changed = True
                raise
            if inputs_changed:
                raise ValueError(message)

        database.execute('BEGIN IMMEDIATE')
        try:
            yield verify_inputs
            database.commit()
        except BaseException:
            database.rollback()
            # A worker failure or interruption can coincide with an input change.
            if not inputs_changed:
                try:
                    inputs_changed = not inputs_unchanged()
                except Exception:
                    inputs_changed = True
                except BaseException:
                    # A second interruption provides no evidence that the inputs changed.
                    pass
            if inputs_changed:
                self._invalidate()
            raise

    @contextmanager
    def batch(self, index, count, inputs_unchanged):
        """Commit rows and summary progress together, or roll back the whole batch.

        Parameters
        ----------
        index : int
            Zero-based offset of this batch in the selected inventory ID sequence.
        count : int
            Positive number of inventories committed by this batch.
        inputs_unchanged : callable
            Zero-argument callback returning whether the live inputs still match the
            captured provenance.

        Yields
        ------
        _Batch
            Transaction-owned state and retention writer; successful exit atomically
            commits records and progress together.

        Raises
        ------
        ValueError
            The checkpoint was advanced by another writer, batch bounds or
            progress are inconsistent, or declared inputs changed. A changed
            source invalidates the checkpoint after rolling back this batch.
        """
        with self._transaction(inputs_unchanged) as verify_inputs:
            checkpoint = self._checkpoint()
            if checkpoint.index != index:
                raise ValueError('Another writer advanced this streaming checkpoint')
            if checkpoint.status != 'running' or count < 1 or index + count > self._count:
                raise ValueError('Invalid streaming batch size or checkpoint status')

            verify_inputs('Streaming inputs changed; checkpoint invalidated')
            batch = _Batch(self._database, checkpoint, self._identity)
            yield batch
            verify_inputs('Streaming inputs changed during execution')
            if batch.state['n'] != index + count:
                raise ValueError('Streaming checkpoint progress mismatch')
            self._database.execute('UPDATE checkpoint SET next_index=?,state=?,rng_policy=? WHERE id=1',
                                   (index + count, canonical_json(batch.state), batch.rng_policy))
        self.next_index = index + count

    def finish(self, inputs_unchanged, make_summary):
        """Publish the summary, close the checkpoint, then hash and publish the manifest.

        Parameters
        ----------
        inputs_unchanged : callable
            Zero-argument callback returning whether the live inputs still match the
            captured provenance.
        make_summary : callable
            Callback converting the final online accumulator state into a
            serializable summary.

        Returns
        -------
        pathlib.Path
            Completed streaming manifest after final state, provenance and artifact
            checks.
        """
        database = self._database
        with self._transaction(inputs_unchanged) as verify_inputs:
            checkpoint = self._checkpoint()
            if checkpoint.index != self._count:
                self._invalidate()
                raise ValueError('Streaming inputs changed or checkpoint incomplete')
            verify_inputs('Streaming inputs changed or checkpoint incomplete')
            if not _snapshots_match(self._root, self._identity):
                raise ValueError('Streaming configuration snapshot changed')
            summary = make_summary(checkpoint.state)
            summary.update(schema_version=1, kind='bmp_streaming_summary', metrics_schema=self._identity['metrics'])
            if (summary['n_inventories'] != self._count
                    or summary['n_evaluations'] != self._identity['requested_evaluations']):
                raise ValueError('Streaming summary and checkpoint counts differ')
            publish_json(self._root / 'summary.json', summary)
            database.execute("UPDATE checkpoint SET status='complete' WHERE id=1")
        database.close()
        manifest = completed_stream_manifest(
            self._identity, decode_json(checkpoint.rng_policy),
            _file_content_sha256(self._root / 'summary.json'), _file_content_sha256(self._root / 'stream.sqlite'),
        )
        destination = self._root / 'run_manifest.json'
        publish_json(destination, manifest)
        return destination


def _snapshots_match(root, identity):
    """Compare retained input snapshots with this run identity.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    identity : dict
        Complete streaming-run identity, including provenance, experiment and
        retention settings.

    Returns
    -------
    bool
        True only when every captured configuration file has the expected
        content hash.
    """
    return all((root / name).is_file() and _file_content_sha256(root / name) == digest
               for name, digest in identity['configuration_sha256'].items())


@contextmanager
def open_stream_store(root, identity, copies, initial_state, *, resume=False):
    """Reserve a fresh run, reopen a checkpoint, or return a verified completed run.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    identity : dict
        Complete streaming-run identity, including provenance, experiment and
        retention settings.
    copies : mapping of str to bytes
        Immutable configuration snapshot bytes keyed by owned output filename.
    initial_state : dict
        Empty online accumulator used when creating a new checkpoint.
    resume : bool, optional
        Whether to reopen and verify an existing checkpoint instead of reserving
        a fresh run.

    Yields
    ------
    StreamStore or _PublishedStream
        Owned resumable store, or a verified completed-manifest handle when no
        further execution is needed; the connection is closed on exit.
    """
    root = Path(root)
    path = root / 'stream.sqlite'
    fingerprint = stream_fingerprint(identity)
    if resume:
        if not path.is_file() or path.is_symlink():
            raise ValueError('No streaming checkpoint to resume')
        if not _snapshots_match(root, identity):
            raise ValueError('Streaming configuration snapshot differs')
        manifest_path = root / 'run_manifest.json'
        if manifest_path.exists():
            try:
                manifest, _, _ = load_streaming_summary(root)
            except ValueError as exc:
                raise ValueError(f'Completed streaming outputs or run inputs differ: {exc}') from exc
            if manifest['fingerprint'] != fingerprint:
                raise ValueError('Completed streaming outputs or run inputs differ')
            yield _PublishedStream(manifest_path)
            return
    else:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError('Streaming output directory must be new or empty')
        root.mkdir(parents=True, exist_ok=True)
        with path.open('xb'):
            pass
        for name, raw in copies.items():
            publish_bytes(root / name, raw)

    with closing(sqlite3.connect(path, timeout=1)) as database:
        database.execute('PRAGMA synchronous=FULL')
        if not resume:
            _initialize(database, fingerprint, identity, initial_state)
        yield StreamStore(root, database, identity, fingerprint)
