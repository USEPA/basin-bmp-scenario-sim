"""One scoped, read-only snapshot of a completed shared-engine result."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3

from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.json_io import canonical_json, decode_json
from basin_bmp_sim.common.provenance import source_file_sha256, read_verified_bytes
from basin_bmp_sim.common.random_streams import EVALUATION_SEED_POLICY, EXPERIMENT_SEED_POLICY, scoped_seed
from basin_bmp_sim.common.validation import fields, finite, integer, list_value
from basin_bmp_sim.config.evaluation import EvaluationPlan, parse_evaluation
from basin_bmp_sim.contracts.evaluation import parse_metrics


STREAM_SCHEMA_VERSION = 2


def stream_fingerprint(identity):
    """Hash the canonical streaming identity independently of key order.

    Parameters
    ----------
    identity : dict
        Complete streaming-run identity, including provenance, experiment and
        retention settings.

    Returns
    -------
    str
        Lowercase SHA-256 digest used to bind checkpoints to their exact run
        definition.
    """
    return sha256(canonical_json(identity).encode('ascii')).hexdigest()


def completed_stream_manifest(identity, rng_policy, summary_sha256, database_sha256):
    """Build the completed manifest from a verified run identity and artifact hashes.

    Parameters
    ----------
    identity : dict
        Complete streaming-run identity, including provenance, experiment and
        retention settings.
    rng_policy : str or None
        Evaluator-declared random-stream policy, or None when no policy is
        declared.
    summary_sha256 : str
        Digest of the final ensemble summary JSON.
    database_sha256 : str
        Digest of the closed and finalized streaming SQLite database.

    Returns
    -------
    dict
        Completed streaming manifest including scientific counts, retention and
        provenance.
    """
    return {**identity, 'status': 'complete', 'completed_inventories': identity['requested_inventories'],
            'completed_evaluations': identity['requested_evaluations'], 'evaluator_rng_policy': rng_policy,
            'fingerprint': stream_fingerprint(identity), 'summary_sha256': summary_sha256,
            'database_sha256': database_sha256}


@dataclass(frozen=True)
class CompletedStream:
    """Verified completed artifacts owned by one active SQLite read session.

    The connection must not outlive its ``open_completed_stream`` context.
    Configuration bytes and the original manifest identity are captured once;
    closing the context verifies that the underlying artifacts remain unchanged.
    Individual record semantics and complete-grid checks belong to the retained
    analysis reader, not to bounded summary inspection.
    """

    root: Path
    manifest: dict
    summary: dict
    manifest_sha256: str
    configuration_bytes: dict[str, bytes]
    plan: EvaluationPlan
    inventory_ids: tuple[int, ...]
    full_inventory_ids: frozenset[int]
    database: sqlite3.Connection
    _manifest_bytes: bytes
    _summary_bytes: bytes
    _database_sha256: str

    def verify_unchanged(self):
        """Recheck captured artifacts while the SQLite read transaction is held.

        Raises
        ------
        ValueError
            A database, manifest, summary or configuration snapshot has changed,
            or a writer has introduced an active SQLite journal.
        """
        # The read transaction prevents other SQLite connections from committing
        # to this database while the final content guard is calculated.
        if source_file_sha256(self.root / 'stream.sqlite') != self._database_sha256:
            raise ValueError('Streaming artifacts changed during analysis')
        if ((self.root / 'run_manifest.json').read_bytes() != self._manifest_bytes
                or (self.root / 'summary.json').read_bytes() != self._summary_bytes):
            raise ValueError('Streaming artifacts changed during analysis')
        if any((self.root / name).read_bytes() != raw
               for name, raw in self.configuration_bytes.items()):
            raise ValueError('Streaming configuration snapshot differs')


def _completed_definition(manifest, configuration):
    """Validate the shared scientific design and retained population declaration.

    Parameters
    ----------
    manifest : dict
        Completed identity already matched to its transactional checkpoint.
    configuration : bytes
        Exact verified scientific YAML snapshot, without its original assets.

    Returns
    -------
    tuple
        Parsed evaluation plan, original selected inventory IDs, and IDs whose
        complete physical/scientific detail was retained.
    """
    plan = parse_evaluation(decode_yaml(configuration))
    experiment = plan.experiment
    design = asdict(experiment) if experiment is not None else None
    if (parse_metrics(manifest['metrics']) != plan.metrics
            or canonical_json(manifest.get('experiment')) != canonical_json(design)
            or manifest['targets'] != plan.targets
            or manifest['evaluation_seed_policy'] != (
                EXPERIMENT_SEED_POLICY if experiment is not None else EVALUATION_SEED_POLICY)):
        raise ValueError('Completed result configuration differs from the run identity')
    ids = tuple(integer(value, 'completed inventory ID', 1)
                for value in list_value(manifest.get('inventory_ids'), 'completed inventory IDs', nonempty=True))
    outer, repeats = ((experiment.parameter_sets, experiment.replicates)
                      if experiment is not None else (1, 1))
    if (len(set(ids)) != len(ids)
            or len(ids) != integer(manifest['requested_inventories'], 'requested inventories', 1)
            or integer(manifest['requested_evaluations'], 'requested evaluations', 1) != len(ids) * outer * repeats
            or (experiment is not None and experiment.inventory_ids is not None
                and set(ids) != set(experiment.inventory_ids))):
        raise ValueError('Completed inventory IDs or counts differ from the configured experiment')
    sampled = fields(manifest.get('sampled_parameters'),
                     {str(o) for o in range(1, outer + 1)} if experiment is not None else set(),
                     set(), 'completed sampled parameter sets')
    # Recorded draws are scientific inputs to the completed run. Replaying a
    # NumPy distribution in the reader would bind artifact readability to its
    # current build and floating-point transforms instead of the saved evidence.
    levels = next((len(row['values']) for row in (experiment.parameter_draws.values() if experiment else ())
                   if row['distribution'] == 'crossed'), 1)
    for identifier, values in sampled.items():
        level, draw = divmod(int(identifier) - 1, outer // levels)
        fields(values, set(experiment.parameter_draws), set(), 'completed sampled parameter names')
        for name, value in values.items():
            distribution = experiment.parameter_draws[name]
            kind = distribution['distribution']
            if kind in ('crossed', 'seed'):
                integer(value, 'completed integer parameter', high=2**64-1)
            if kind == 'crossed':
                if value != distribution['values'][level]:
                    raise ValueError('Completed crossed parameter differs from its declared level')
                continue
            if level and value != sampled[str(draw + 1)].get(name):
                raise ValueError('Completed parameter draws are not paired across crossed levels')
            if kind == 'seed':
                if value != scoped_seed(plan.base_seed, 'parameter_set', draw + 1, name):
                    raise ValueError('Completed seed parameter differs from its declared stream')
                continue
            number = finite(value, 'completed sampled parameter')
            if ((kind == 'uniform' and not distribution['low'] <= number <= distribution['high'])
                    or (kind == 'discrete' and number not in distribution['values'])):
                raise ValueError('Completed sampled parameter lies outside configured support')
    retention = manifest['retention']
    if retention not in ('summary', 'compact', 'detailed'):
        raise ValueError('Unknown retained result policy')
    details = [integer(i, 'detail ID', 1) for i in list_value(manifest['detail_ids'], 'detail IDs')]
    if len(set(details)) != len(details) or not set(details) <= set(ids):
        raise ValueError('Retained detail IDs differ from the evaluated population')
    if retention == 'compact':
        retained = list_value(manifest['retained_metrics'], 'retained metrics')
        if (any(not isinstance(name, str) for name in retained)
                or len(set(retained)) != len(retained)
                or not set(retained) <= {metric.name for metric in plan.metrics}):
            raise ValueError('Invalid retained metric subset')
    elif manifest['retained_metrics'] is not None:
        raise ValueError('Retained metric subsets require compact retention')
    return plan, tuple(sorted(ids)), frozenset(ids if retention == 'detailed' else details)


@contextmanager
def open_completed_stream(output_dir):
    """Own one verified completed-result snapshot and close it after final checks.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Completed shared-engine result directory. Original inputs, scientific
        factories and model implementations are never opened.

    Yields
    ------
    CompletedStream
        Captured completed artifacts and one read-only SQLite connection. An
        explicit read transaction spans use and the final identity checks.

    Notes
    -----
    Database content is hashed once after establishing the read snapshot and
    once before closing it. The exact summary/configuration bytes consumed are
    checked against their recorded hashes. Final checks and connection cleanup
    also run when a consumer raises or explicitly closes a suspended iterator.
    """
    root = Path(output_dir).resolve(strict=True)
    raw = (root / 'run_manifest.json').read_bytes()
    manifest = decode_json(raw)
    if (not isinstance(manifest, dict) or type(manifest.get('schema_version')) is not int
            or manifest['schema_version'] != STREAM_SCHEMA_VERSION
            or manifest.get('kind') != 'bmp_streaming_ensemble' or manifest.get('status') != 'complete'):
        raise ValueError('Expected verified complete streaming ensemble')
    path = root / 'stream.sqlite'
    database = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    completed = None
    try:
        database.execute('BEGIN')
        checkpoint = database.execute(
            'SELECT fingerprint,metadata,next_index,status,rng_policy FROM checkpoint WHERE id=1'
        ).fetchone()
        if checkpoint is None:
            raise ValueError('Missing streaming checkpoint')
        if source_file_sha256(path) != manifest.get('database_sha256'):
            raise ValueError('Expected verified complete streaming ensemble')
        summary_raw = read_verified_bytes(root / 'summary.json', manifest.get('summary_sha256'))
        summary = decode_json(summary_raw)
        fingerprint, metadata, count, status, policy = checkpoint
        identity = decode_json(metadata)
        expected = completed_stream_manifest(
            identity, decode_json(policy), manifest['summary_sha256'], manifest['database_sha256'],
        )
        if (status != 'complete' or fingerprint != expected['fingerprint']
                or canonical_json(manifest) != canonical_json(expected)
                or type(count) is not int or count != identity['requested_inventories']
                or not isinstance(summary, dict) or summary.get('kind') != 'bmp_streaming_summary'
                or type(summary.get('schema_version')) is not int or summary['schema_version'] != 1
                or summary.get('metrics_schema') != identity['metrics']
                or summary.get('n_inventories') != count
                or summary.get('n_evaluations') != identity['requested_evaluations']):
            raise ValueError('Streaming manifest, summary and checkpoint identity differ')
        copies = identity['configuration_sha256']
        if not isinstance(copies, dict) or set(copies) != {'strategy.yaml', 'evaluation.yaml', 'resolved_strategy.yaml'}:
            raise ValueError('Streaming configuration snapshot differs')
        try:
            snapshots = {name: read_verified_bytes(root / name, digest) for name, digest in copies.items()}
        except ValueError as exc:
            raise ValueError('Streaming configuration snapshot differs') from exc
        plan, ids, full_ids = _completed_definition(manifest, snapshots['evaluation.yaml'])
        completed = CompletedStream(root, manifest, summary, sha256(raw).hexdigest(), snapshots,
                                    plan, ids, full_ids, database, raw, summary_raw,
                                    manifest['database_sha256'])
        yield completed
    finally:
        try:
            if completed is not None:
                completed.verify_unchanged()
        finally:
            database.close()


def load_streaming_summary(output_dir):
    """Read a completed summary and its verified run identity without retaining rows.

    Compare the published manifest with the transactional checkpoint metadata,
    not just the hashes supplied by the manifest itself. Original input files
    need not still exist; the immutable configuration snapshots are verified.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.

    Returns
    -------
    tuple of dict, dict and str
        Validated completed manifest, online summary and digest of the exact
        manifest bytes.
    """
    with open_completed_stream(output_dir) as completed:
        return completed.manifest, completed.summary, completed.manifest_sha256


def iter_retained_evaluations(output_dir):
    """Read retained scalar records, possibly a user-selected metric or inventory subset.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.

    Yields
    ------
    dict
        Retained evaluation in inventory, outer parameter-set and replicate
        order. Summary retention yields the selected ``detail_ids`` only, which
        can be empty. These are retained rows, not a complete-grid analysis.

    Notes
    -----
    Exhaust or explicitly close this generator to finish identity checks and
    release its read transaction; ``contextlib.closing`` supports early exits.
    """
    with open_completed_stream(output_dir) as completed:
        for (payload,) in completed.database.execute('SELECT payload FROM evaluations ORDER BY inventory_id,parameter_set_id,replicate_id'):
            yield decode_json(payload)


def iter_retained_inventories(output_dir):
    """Read retained physical inventories without loading the entire ensemble.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.

    Yields
    ------
    dict
        Retained physical inventory in ascending realization order; only detail-
        selected inventories may be present.

    Notes
    -----
    Exhaust or explicitly close this generator to finish identity checks and
    release its read transaction; ``contextlib.closing`` supports early exits.
    """
    with open_completed_stream(output_dir) as completed:
        for (payload,) in completed.database.execute('SELECT payload FROM inventories ORDER BY inventory_id'):
            yield decode_json(payload)
