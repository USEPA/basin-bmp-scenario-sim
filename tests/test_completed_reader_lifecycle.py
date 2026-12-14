"""Completed-result readers own bounded, verified SQLite read sessions."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs import streaming
from test_streaming_ensemble import _write


_ITERATORS = (streaming.iter_retained_evaluations, streaming.iter_retained_inventories)
_READERS = (streaming.load_streaming_summary, *_ITERATORS)


def _completed(tmp_path, *, retention='detailed', detail_ids=()):
    """Create a small completed run with the requested retained population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for configurations and completed artifacts.
    retention : str, optional
        Shared-engine retention policy.
    detail_ids : sequence of int, optional
        Original physical identifiers whose full detail should be retained.

    Returns
    -------
    pathlib.Path
        Completed result directory containing seven evaluated inventories.
    """
    strategy, evaluation, _ = _write(tmp_path)
    root = tmp_path / 'completed'
    stream_ensemble(strategy, evaluation, root, retention=retention, detail_ids=detail_ids)
    return root


def _track_connections(monkeypatch):
    """Keep real connection references so garbage collection cannot hide leaks.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing connection creation after a completed run exists.

    Returns
    -------
    list of sqlite3.Connection
        Connections opened by the reader and retained for explicit-close checks.
    """
    connect = sqlite3.connect
    connections = []

    def tracked_connect(*args, **kwargs):
        """Open and retain a real SQLite connection for lifecycle assertions.

        Parameters
        ----------
        *args : tuple
            Positional SQLite connection arguments.
        **kwargs : dict
            Keyword SQLite connection arguments.

        Returns
        -------
        sqlite3.Connection
            Unmodified connection whose lifetime remains externally observable.
        """
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', tracked_connect)
    return connections


def _assert_closed_and_unlocked(connections, root):
    """Require explicit connection closure and immediate exclusive database access.

    Parameters
    ----------
    connections : list of sqlite3.Connection
        Real connections retained to prevent accidental garbage-collection cleanup.
    root : pathlib.Path
        Completed result whose database must no longer hold a reader lock.
    """
    assert connections, 'The completed reader did not open its SQLite snapshot'
    for connection in tuple(connections):
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            connection.execute('SELECT 1')
    with closing(sqlite3.connect(root / 'stream.sqlite', timeout=0)) as database:
        database.execute('BEGIN EXCLUSIVE')
        database.rollback()


def _damage_completed_identity(root, damage):
    """Alter a completed envelope while retaining a valid SQLite file.

    Parameters
    ----------
    root : pathlib.Path
        Completed result directory to alter deliberately.
    damage : str
        Manifest, checkpoint, or configuration inconsistency to introduce.
    """
    manifest_path = root / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    if damage == 'manifest':
        manifest['budget_usd'] = 999999
    elif damage == 'checkpoint':
        with closing(sqlite3.connect(root / 'stream.sqlite')) as database, database:
            database.execute('UPDATE checkpoint SET next_index=next_index-1 WHERE id=1')
        manifest['database_sha256'] = sha256((root / 'stream.sqlite').read_bytes()).hexdigest()
    elif damage == 'configuration':
        with (root / 'evaluation.yaml').open('ab') as configuration:
            configuration.write(b'\n# Changed completed snapshot.\n')
    else:
        raise AssertionError(damage)
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')


@pytest.mark.parametrize('reader', _READERS, ids=lambda reader: reader.__name__)
@pytest.mark.parametrize('damage', ['manifest', 'checkpoint', 'configuration'])
def test_public_reader_entry_failure_releases_database(tmp_path, monkeypatch, reader, damage):
    """Every public reader rejects inconsistent artifacts and closes its failed session.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Small completed run whose published identity is deliberately altered.
    monkeypatch : pytest.MonkeyPatch
        Fixture retaining connection references independently of the reader.
    reader : callable
        Public summary loader or bounded retained-record iterator.
    damage : str
        Artifact inconsistency introduced before opening the reader.
    """
    root = _completed(tmp_path)
    _damage_completed_identity(root, damage)
    connections = _track_connections(monkeypatch)
    with pytest.raises(ValueError, match='identity differ|snapshot differs'):
        result = reader(root)
        if reader in _ITERATORS:
            list(result)
    _assert_closed_and_unlocked(connections, root)


@pytest.mark.parametrize('reader', _ITERATORS, ids=lambda reader: reader.__name__)
@pytest.mark.parametrize('changed', [False, True], ids=['unchanged', 'changed_manifest'])
def test_explicit_early_close_verifies_source_and_releases_database(tmp_path, monkeypatch, reader, changed):
    """Closing a suspended iterator runs final verification and releases all handles.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed detailed ensemble used for an interrupted read.
    monkeypatch : pytest.MonkeyPatch
        Fixture retaining live SQLite connections until assertions complete.
    reader : callable
        Public retained-inventory or retained-evaluation iterator.
    changed : bool
        Whether exact manifest bytes change after the first yielded record.
    """
    root = _completed(tmp_path)
    connections = _track_connections(monkeypatch)
    iterator = reader(root)
    assert next(iterator)['realization_id'] == 1
    if changed:
        with (root / 'run_manifest.json').open('ab') as manifest:
            manifest.write(b'\n')
        with pytest.raises(ValueError, match='changed during analysis'):
            iterator.close()
    else:
        iterator.close()
    assert list(iterator) == []
    _assert_closed_and_unlocked(connections, root)


@pytest.mark.parametrize('reader', _ITERATORS, ids=lambda reader: reader.__name__)
def test_consumer_exception_closes_iterator_without_hiding_error(tmp_path, monkeypatch, reader):
    """An interrupted consumer can close its iterator and retain its original exception.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed detailed ensemble whose source remains unchanged.
    monkeypatch : pytest.MonkeyPatch
        Fixture retaining real reader connections for explicit closure checks.
    reader : callable
        Bounded public iterator managed with ``contextlib.closing``.
    """
    root = _completed(tmp_path)
    connections = _track_connections(monkeypatch)
    with pytest.raises(RuntimeError, match='consumer stopped'):
        with closing(reader(root)) as iterator:
            assert next(iterator)['realization_id'] == 1
            raise RuntimeError('consumer stopped')
    _assert_closed_and_unlocked(connections, root)


@pytest.mark.parametrize('retention', ['summary', 'compact'])
def test_public_iterators_accept_sparse_partial_details(tmp_path, retention):
    """Bounded readers preserve actual retained IDs without imposing exact-analysis coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed seven-inventory run retaining only two physical records.
    retention : str
        Summary or compact scalar retention alongside sparse full details.
    """
    root = _completed(tmp_path, retention=retention, detail_ids=[2, 6])
    manifest, summary, _ = streaming.load_streaming_summary(root)
    assert manifest['inventory_ids'] == list(range(1, 8))
    assert summary['n_inventories'] == 7
    assert [row['realization_id'] for row in streaming.iter_retained_inventories(root)] == [2, 6]
    expected = [2, 6] if retention == 'summary' else list(range(1, 8))
    assert [row['realization_id'] for row in streaming.iter_retained_evaluations(root)] == expected


@pytest.mark.parametrize('reader', _ITERATORS, ids=lambda reader: reader.__name__)
def test_public_iterators_decode_payloads_only_when_requested(tmp_path, monkeypatch, reader):
    """Requesting one retained record does not materialize every decoded payload.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed detailed ensemble with seven retained records of each kind.
    monkeypatch : pytest.MonkeyPatch
        Fixture observing actual inventory and evaluation JSON decoding.
    reader : callable
        Bounded public retained-record iterator.
    """
    root = _completed(tmp_path)
    decode = streaming.decode_json
    decoded_ids = []

    def observe_payload(raw):
        """Decode JSON and record only retained inventory/evaluation payload consumption.

        Parameters
        ----------
        raw : str or bytes
            Captured metadata or retained payload passed to the JSON decoder.

        Returns
        -------
        object
            Unchanged decoded JSON object.
        """
        result = decode(raw)
        if isinstance(result, dict) and result.get('kind') in ('bmp_inventory', 'bmp_inventory_evaluation'):
            decoded_ids.append(result['realization_id'])
        return result

    monkeypatch.setattr(streaming, 'decode_json', observe_payload)
    with closing(reader(root)) as iterator:
        assert next(iterator)['realization_id'] == 1
        assert decoded_ids == [1]
        assert next(iterator)['realization_id'] == 2
        assert decoded_ids == [1, 2]
    assert decoded_ids == [1, 2]
