"""Unified execution safety and scientific provenance regressions."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from types import ModuleType

import pytest
import yaml

from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
import basin_bmp_sim.common.provenance as provenance
from basin_bmp_sim.execution import stream_inventory as runner, stream_workers
from test_streaming_ensemble import _write






@pytest.mark.parametrize("source", ["random_seed: 1\nrandom_seed: 2\n",
                                     "defaults: &d {n_jobs: 1}\nparallel: {<<: *d, n_jobs: 2}\n"])
def test_duplicate_yaml_keys_rejected(tmp_path, source):
    """Verify duplicate YAML keys rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    source : str
        Input source read, copied or compared by the helper.
    """
    path = tmp_path / "config.yaml"
    path.write_text(source)
    with pytest.raises(ValueError, match="Duplicate YAML configuration key"):
        read_config(path)


def test_programmatic_normalization_rejects_ambiguous_keys(tmp_path):
    """Verify programmatic normalization rejects ambiguous keys.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        normalize_config({"bmp_fail_rate": 0.1, "BMP_FAIL_RATE": 0.2})
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        normalize_config({"load_generation": {"mode": "statistical", "MODE": "plet_rusle"}})
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        resolve_config_paths({"manure_loading": {"method": "mass_based", "METHOD": "other"}},
                             tmp_path / "config.yaml")


@pytest.mark.parametrize("worker_fails", [False, True])
def test_changed_asset_cannot_resume_after_restoration(monkeypatch, tmp_path, worker_fails):
    """Verify changed asset cannot resume after restoration.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    worker_fails : bool
        Worker fails selected by the parameterized test.
    """
    source, evaluation, cfg = _write(tmp_path)
    asset = tmp_path / "input.csv"
    asset.write_text("original", encoding="utf-8")
    cfg["factory"] = "declared_asset_evaluator:create_evaluator"
    cfg["input_files"] = {"asset": asset.name}
    evaluation.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    output = tmp_path / "stream"
    original = stream_workers.InventoryWorker.evaluate

    def mutate(self, realization_id):
        """Change a scientific asset during an annual worker calculation.

        Parameters
        ----------
        self : InventoryWorker
            Worker instance whose evaluation method is temporarily patched.
        realization_id : int
            Identifier of the physical or scientific realization.

        Returns
        -------
        object
            Constructed or selected ``result`` fixture value.
        """
        result = original(self, realization_id)
        if realization_id == 2:
            asset.write_text("changed", encoding="utf-8")
            if worker_fails:
                raise RuntimeError("worker failed")
        return result

    monkeypatch.setattr(stream_workers.InventoryWorker, "evaluate", mutate)
    expected = RuntimeError if worker_fails else ValueError
    with pytest.raises(expected, match="worker failed|inputs changed"):
        runner.stream_ensemble(source, evaluation, output, batch_size=1)
    assert not (output / "run_manifest.json").exists()
    assert not (output / "summary.json").exists()
    with closing(sqlite3.connect(output / "stream.sqlite")) as database:
        progress, status = database.execute("SELECT next_index,status FROM checkpoint").fetchone()
        assert (progress, status) == (1, "invalid")
        assert database.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
    asset.write_text("original", encoding="utf-8")
    monkeypatch.setattr(stream_workers.InventoryWorker, "evaluate", lambda *args: pytest.fail("invalid checkpoint reused"))
    with pytest.raises(ValueError, match="invalidated"):
        runner.stream_ensemble(source, evaluation, output, resume=True)


@pytest.mark.parametrize(("hash_number", "committed"), [
    pytest.param(1, 0, id="before-batch"),
    pytest.param(2, 0, id="after-batch"),
    pytest.param(3, 7, id="before-publication"),
])
def test_interrupt_during_provenance_check_can_resume(tmp_path, monkeypatch, hash_number, committed):
    """Verify interrupt during provenance check can resume.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    hash_number : object
        Hash number selected by the parameterized test.
    committed : object
        Committed selected by the parameterized test.
    """
    source, evaluation, _ = _write(tmp_path)
    output = tmp_path / "stream"
    checkpoint = output / "stream.sqlite"
    file_hash = runner._file_content_sha256
    checks = 0

    def interrupted_hash(path):
        """Change an input during hashing to exercise snapshot verification.

        Parameters
        ----------
        path : pathlib.Path
            Filesystem location read or written by the helper.

        Returns
        -------
        object
            Result of the fixture call to ``file_hash``.
        """
        nonlocal checks
        if path == source and checkpoint.exists():
            checks += 1
            if checks == hash_number:
                raise KeyboardInterrupt("interrupted while hashing unchanged input")
        return file_hash(path)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_file_content_sha256", interrupted_hash)
        with pytest.raises(KeyboardInterrupt, match="while hashing"):
            runner.stream_ensemble(source, evaluation, output, batch_size=7, retention="detailed")
    assert not (output / "summary.json").exists()
    assert not (output / "run_manifest.json").exists()
    with closing(sqlite3.connect(checkpoint)) as db:
        progress, status, state = db.execute("SELECT next_index,status,state FROM checkpoint").fetchone()
        assert (progress, status) == (committed, "running")
        assert json.loads(state)["n"] == committed
        assert db.execute("SELECT COUNT(*) FROM inventories").fetchone() == (committed,)
        assert db.execute("SELECT COUNT(*) FROM evaluations").fetchone() == (committed,)

    manifest = runner.stream_ensemble(source, evaluation, output, resume=True, retention="detailed")
    restored = json.loads(manifest.read_bytes())
    assert restored["completed_inventories"] == restored["completed_evaluations"] == 7


def test_software_change_rejects_stream_resume(monkeypatch, tmp_path):
    """Verify software change rejects stream resume.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    source, evaluation, _ = _write(tmp_path)
    output = tmp_path / "stream"
    manifest = runner.stream_ensemble(source, evaluation, output)
    original = manifest.read_bytes()
    identity = json.loads(original)["provenance"]["software"]
    assert "science/annual/context.py" in identity["framework_files"]
    assert "numpy" in identity["distributions"]
    version = provenance.metadata.version
    monkeypatch.setattr(provenance.metadata, "version",
                        lambda name: "changed" if name == "numpy" else version(name))
    monkeypatch.setattr(stream_workers.InventoryWorker, "evaluate", lambda *args: pytest.fail("worker launched"))
    with pytest.raises(ValueError, match="run inputs differ"):
        runner.stream_ensemble(source, evaluation, output, resume=True)
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("target", ["strategy", "evaluation", "asset", "asset_parent", "existing_run"])
def test_stream_output_cannot_overwrite_inputs_or_existing_run(monkeypatch, tmp_path, target):
    """Verify stream output cannot overwrite inputs or existing run.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    target : str
        Destination or target specification selected for the test.
    """
    source, evaluation, cfg = _write(tmp_path)
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    asset = input_dir / "input.csv"
    asset.write_text("original", encoding="utf-8")
    cfg["input_files"] = {"asset": str(asset)}
    evaluation.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    existing = tmp_path / "existing"
    existing.mkdir()
    checkpoint = existing / "stream.sqlite"
    checkpoint.write_bytes(b"previous run")
    destination = {"strategy": source, "evaluation": evaluation, "asset": asset,
                   "asset_parent": input_dir, "existing_run": existing}[target]
    before = {p: p.read_bytes() for p in (source, evaluation, asset, checkpoint)}
    monkeypatch.setattr(stream_workers.InventoryWorker, "evaluate", lambda *args: pytest.fail("worker launched"))
    with pytest.raises(ValueError, match="must not overwrite|must be new or empty"):
        runner.stream_ensemble(source, evaluation, destination)
    assert {p: p.read_bytes() for p in before} == before


def test_discoverable_evaluator_source_is_hashed_and_protected(monkeypatch, tmp_path):
    """Verify discoverable evaluator source is hashed and protected.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    source, evaluation, cfg = _write(tmp_path)
    module_path = tmp_path / "local_evaluator.py"
    module_path.write_text("# version one\n", encoding="utf-8")
    module = ModuleType("local_evaluator")
    module.__file__ = str(module_path)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    factory = "local_evaluator:create_evaluator"
    first = provenance.scientific_software_manifest(factory)
    module_path.write_text("# version two\n", encoding="utf-8")
    second = provenance.scientific_software_manifest(factory)
    assert first["external_factory_source"]["sha256"] != second["external_factory_source"]["sha256"]
    cfg["factory"] = factory
    evaluation.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(stream_workers, "load_evaluator_factory", lambda *args: pytest.fail("factory loaded"))
    with pytest.raises(ValueError, match="must not overwrite"):
        runner.stream_ensemble(source, evaluation, module_path)
    assert module_path.read_text(encoding="utf-8") == "# version two\n"
