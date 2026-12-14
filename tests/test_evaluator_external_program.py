"""Exercise an external program through the shared ensemble execution engine."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest
import yaml

from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.outputs.streaming import (
    iter_retained_evaluations,
    iter_retained_inventories,
    load_streaming_summary,
)
from executable_evaluator_fixture import METRICS


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "tests/fixtures/evaluator_external_program.py"


def _read(path):
    """Read a JSON inventory or external-program audit record.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.

    Returns
    -------
    object
        Result of the fixture call to ``json.loads``.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare(tmp_path):
    """Generate the physical inventory files used by an external evaluator.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.

    Returns
    -------
    object
        Constructed or selected ``inventories`` fixture value.
    """
    strategy = {
        "schema_version": 1, "base_seed": 12, "n_realizations": 2,
        "max_placements": 1, "practices": [{"cps": 340, "weight": 1}],
        "parcels": [
            {"pid": "field", "area_ha": 2, "perim_m": 400, "weight": 1,
             "eligible_cps": [340]},
        ],
    }
    source = tmp_path / "strategy.yaml"
    source.write_text(yaml.safe_dump(strategy), encoding="utf-8")
    inventories = tmp_path / "inventories"
    generate_inventories(source, inventories)
    return inventories


def _run(tmp_path, inventories, name, *, fail_inventory=None):
    """Execute the configured synthetic model or evaluator test case.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    inventories : object
        Inventory records or completed inventory outputs used by the test.
    name : str
        Name used to identify the fixture, table or output in this test.
    fail_inventory : object, optional
        Fail inventory supplied by the fixture or patched caller. Defaults to
        ``None``.

    Returns
    -------
    tuple
        Fixture values in the order ``completed``, ``output``, ``audit``.
    """
    audit = tmp_path / f"{name}_audit"
    output = tmp_path / name
    config = {
        "schema_version": 1, "evaluation_base_seed": 51,
        "factory": "executable_evaluator_fixture:create_evaluator",
        "parameters": {"audit_dir": str(audit)},
        "input_files": {"program": str(PROGRAM)}, "metrics": METRICS,
    }
    if fail_inventory is not None:
        config["parameters"]["fail_inventory"] = fail_inventory
    source = tmp_path / f"{name}.yaml"
    source.write_text(yaml.safe_dump(config), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [sys.executable, "-m", "basin_bmp_sim.execution.stream_inventory",
         str(inventories), str(source), str(output), "--source-kind", "inventory",
         "--retention", "detailed", "--batch-size", "1"],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    return completed, output, audit


def test_external_program_contract_isolation_and_cleanup(tmp_path):
    """Verify external program contract isolation and cleanup.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inventories = _prepare(tmp_path)
    first, output, audit = _run(tmp_path, inventories, "first")
    assert first.returncode == 0, first.stdout + first.stderr
    manifest, summary, _ = load_streaming_summary(output)
    assert manifest["status"] == "complete"
    assert manifest["evaluator_rng_policy"] == "external-program-fixture-seed-v1"
    assert manifest["provenance"]["assets"]["program"][0]["path"] == str(PROGRAM.resolve())
    assert manifest["provenance"]["software"]["external_factory_source"]["sha256"]
    assert summary["n_inventories"] == summary["n_evaluations"] == 2
    rows = {row["realization_id"]: row for row in iter_retained_evaluations(output)}
    assert set(rows) == {1, 2}
    assert list(iter_retained_inventories(output)) == [
        _read(inventories / f"inventory_{i}.json") for i in (1, 2)
    ]

    workdirs = []
    for i in (1, 2):
        call = _read(audit / f"call_{i}.json")
        workdirs.append(call["working_directory"])
        request = call["request"]
        assert request["inventory"] == _read(inventories / f"inventory_{i}.json")
        amount = sum(t["fraction"] for p in request["inventory"]["placements"]
                     for t in p["design"]["treated"]) + request["seed"] % 7
        result = rows[i]
        assert result["values"]["event_recharge_proxy"]["basin"] == {
            "baseline": 100.0, "scenario": 100.0 + amount,
            "change": pytest.approx(amount),
        }
    assert len(set(workdirs)) == 2
    assert all(not Path(path).exists() for path in workdirs)
    closed = _read(audit / "closed.json")
    assert closed["calls"] == 2
    assert not Path(closed["working_directory"]).exists()

    second, repeated, _ = _run(tmp_path, inventories, "repeat")
    assert second.returncode == 0, second.stdout + second.stderr
    assert list(iter_retained_evaluations(output)) == list(iter_retained_evaluations(repeated))


def test_external_program_failure_closes_and_leaves_incomplete_run(tmp_path):
    """Verify external program failure closes and leaves incomplete run.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inventories = _prepare(tmp_path)
    completed, output, audit = _run(
        tmp_path, inventories, "failure", fail_inventory=2
    )
    assert completed.returncode != 0
    assert "External program failed with exit code 7" in completed.stderr
    assert "deliberate external fixture failure" in completed.stderr
    assert not (output / "run_manifest.json").exists()
    assert not (output / "summary.json").exists()
    with closing(sqlite3.connect(output / "stream.sqlite")) as database:
        assert database.execute("SELECT next_index,status FROM checkpoint").fetchone() == (1, "running")
        assert database.execute("SELECT inventory_id FROM evaluations").fetchall() == [(1,)]
        assert database.execute("SELECT inventory_id FROM inventories").fetchall() == [(1,)]
    closed = _read(audit / "closed.json")
    assert closed["calls"] == 2
    assert not Path(closed["working_directory"]).exists()
