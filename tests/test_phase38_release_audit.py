"""Release audit regressions using isolated scientific inputs."""
from contextlib import closing
import json
import logging
import sqlite3

import pytest
import yaml

from basin_bmp_sim.common import io
from basin_bmp_sim.common.logging import make_logger
from basin_bmp_sim.execution import stream_inventory
from basin_bmp_sim.execution.stream_workers import InventoryWorker
from basin_bmp_sim.config.annual.assets import scientific_input_manifest
from test_streaming_ensemble import _write




def test_driver_logger_does_not_create_worker_directory(tmp_path):
    """Verify driver logger does not create worker directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger, path = make_logger(tmp_path / 'out', console=False)
    try:
        assert path.is_file()
        assert not (path.parent / 'logs').exists()
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_sqlite_readers_use_read_only_closed_connections(tmp_path, monkeypatch):
    """Verify SQLite readers use read only closed connections.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    path = tmp_path / 'data #1.gpkg'
    with closing(sqlite3.connect(path)) as writer:
        writer.execute('CREATE TABLE data (pid INTEGER PRIMARY KEY, value REAL)')
        writer.execute('INSERT INTO data VALUES (1, 2.0)')
        writer.commit()
    real_connect = sqlite3.connect
    connections = []
    def track(*args, **kwargs):
        """Capture a read-only SQLite connection and verify write rejection.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Constructed or selected ``connection`` fixture value.
        """
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            connection.execute('DELETE FROM data')
        return connection
    monkeypatch.setattr(io.sqlite3, 'connect', track)
    assert io.list_geopackage_tables(path) == ['data']
    assert io.read_geopackage_table(path, 'data').value.tolist() == [2.0]
    assert io.read_geopackage_integer_ids(path, 'data', 'pid') == [1]
    assert len(io.read_geopackage_table_info(path, 'data')) == 2
    with pytest.raises(io.MissingInputTableError):
        io.read_geopackage_table(path, 'absent')
    for conn in connections:
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            conn.execute('SELECT 1')


def test_committed_wal_rows_are_not_mistaken_for_stable_input(tmp_path):
    """Verify committed wal rows are not mistaken for stable input.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / 'data.gpkg'
    config = tmp_path / 'model.yaml'
    config.write_text('parcels: data.gpkg\n', encoding='utf-8')
    with closing(sqlite3.connect(path)) as writer:
        writer.execute('CREATE TABLE data (value INTEGER)')
        writer.commit()
        writer.execute('PRAGMA journal_mode=WAL')
        original = scientific_input_manifest(config)
        before = path.read_bytes()
        writer.execute('INSERT INTO data VALUES (7)')
        writer.commit()
        assert path.read_bytes() == before
        with pytest.raises(ValueError, match='active WAL or journal'):
            scientific_input_manifest(config)
        writer.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        assert scientific_input_manifest(config) != original


@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_output_preflight_protects_sqlite_companion_names(tmp_path, suffix):
    """Verify output preflight protects SQLite companion names.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    suffix : str
        Suffix selected by the parameterized test.
    """
    source = tmp_path / 'data.gpkg'
    source.touch()
    target = source.with_name(source.name + suffix)
    strategy, evaluation, cfg = _write(tmp_path)
    cfg['input_files'] = {'scientific_source': str(source)}
    evaluation.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='must not overwrite'):
        stream_inventory.stream_ensemble(strategy, evaluation, target)
    assert not target.exists()


def test_wal_created_during_worker_invalidates_stream_checkpoint(tmp_path, monkeypatch):
    """Verify wal created during worker invalidates stream checkpoint.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    strategy, evaluation, cfg = _write(tmp_path)
    source = tmp_path / "data.gpkg"
    cfg["factory"] = "declared_asset_evaluator:create_evaluator"
    cfg["input_files"] = {"database": source.name}
    evaluation.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("CREATE TABLE data (value INTEGER)")
        writer.commit()
        writer.execute("PRAGMA journal_mode=WAL")
        original = InventoryWorker.evaluate

        def worker(self, realization_id):
            """Mutate a source database after the original worker calculation.

            Parameters
            ----------
            self : InventoryWorker
                Worker instance whose evaluation method is temporarily patched.
            realization_id : int
                Identifier of the physical or scientific realization.

            Returns
            -------
            object
                Constructed or selected ``record`` fixture value.
            """
            record = original(self, realization_id)
            writer.execute("INSERT INTO data VALUES (1)")
            writer.commit()
            return record

        monkeypatch.setattr(InventoryWorker, "evaluate", worker)
        output = tmp_path / "stream"
        with pytest.raises(ValueError, match="active WAL or journal"):
            stream_inventory.stream_ensemble(strategy, evaluation, output, batch_size=1)
        assert not (output / "run_manifest.json").exists()
        assert not (output / "summary.json").exists()
        with closing(sqlite3.connect(output / "stream.sqlite")) as checkpoint:
            assert checkpoint.execute("SELECT next_index,status FROM checkpoint").fetchone() == (0, "invalid")
            assert checkpoint.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 0
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    monkeypatch.setattr(InventoryWorker, "evaluate", lambda *args: pytest.fail("invalid checkpoint reused"))
    # The changed database cannot resume this run even after its WAL is checkpointed.
    with pytest.raises(ValueError, match="inputs, software or retention settings differ"):
        stream_inventory.stream_ensemble(strategy, evaluation, output, resume=True)
