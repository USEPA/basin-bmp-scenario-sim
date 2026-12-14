"""Reporting ownership preserves canonical results and lightweight imports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest




@pytest.mark.parametrize("subtree", ["science", "config", "outputs"])
def test_inventory_plot_output_protects_entire_package_after_renderer_move(tmp_path, monkeypatch, subtree):
    """Verify inventory plot output protects entire package after renderer move.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    subtree : str
        Subtree selected by the parameterized test.
    """
    from basin_bmp_sim.analysis.reporting import inventory_figures

    package = tmp_path / "basin_bmp_sim"
    renderer = package / "analysis/reporting/inventory_figures.py"
    renderer.parent.mkdir(parents=True)
    renderer.write_text("# simulated package location\n", encoding="utf-8")
    monkeypatch.setattr(inventory_figures, "__file__", str(renderer))
    source = tmp_path / "report.json"
    source.write_text(json.dumps({
        "kind": "bmp_inventory_decision_report", "schema_version": 1, "strategies": [],
    }), encoding="utf-8")
    output = package / subtree / "figures"
    with pytest.raises(ValueError, match="must not overwrite or overlap"):
        inventory_figures.plot_report(source, output)
    assert not output.parent.exists()


def test_reporting_packages_and_result_io_do_not_load_renderers_or_execution(tmp_path):
    """Verify reporting packages and result I/O do not load renderers or execution.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    code = """
import sys
import basin_bmp_sim.analysis.reporting
import basin_bmp_sim.analysis.evaluation_summaries
import basin_bmp_sim.outputs.retained_evaluations
unexpected = sorted(name for name in sys.modules if name.startswith((
    'matplotlib', 'basin_bmp_sim.execution', 'basin_bmp_sim.science',
    'basin_bmp_sim.interfaces.bmi',
)))
assert not unexpected, unexpected
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
