"""Verify canonical owners for configuration, placement and annual science."""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path
import subprocess
import sys


_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "basin_bmp_sim"


def test_removed_monoliths_have_no_compatibility_stubs() -> None:
    """Verify removed monoliths have no compatibility stubs."""
    for filename in (
        "settings.py", "reporting.py", "validation.py", "loading.py", "plet_loading.py", "plet_tables.py",
        "bmp_loading.py", "statistical_loading.py", "spatial_loading.py", "table_sources.py", "scopes.py",
    ):
        assert not (_PACKAGE / "config" / filename).exists(), filename
    assert not (_PACKAGE / "science" / "plet_rusle.py").exists()
    # An in-place upgrade can leave ignored bytecode after Git removes the source.
    retired = _PACKAGE / "implementation"
    remaining = sorted(
        path.relative_to(retired)
        for path in retired.rglob("*")
        if (path.is_file() or path.is_symlink())
        and not (path.parent.name == "__pycache__" and path.suffix == ".pyc")
    )
    assert not remaining, f"Unexpected files in the retired implementation package: {remaining}"
    assert not (_PACKAGE / "science" / "model_context.py").exists()
    assert not (_PACKAGE / "science" / "prepared_inputs.py").exists()
    assert not (_PACKAGE / "science" / "formulations" / "annual_realization.py").exists()
    for retired_module in (
        "plet_classification.py", "plet_defaults.py", "plet_initialization.py",
        "plet_rows.py", "plet_sampling.py", "plet_state.py", "formulations/plet_rusle.py",
        "nutrients/surface_load_plet_emc.py", "diagnostics/load_parameter_records.py",
    ):
        assert not (_PACKAGE / "science" / retired_module).exists(), retired_module

    # Validate canonical imports rather than relying on old re-export modules.
    names = (
        "analysis.attributed_response_grids",
        "analysis.attributed_trajectories",
        "analysis.decision_support",
        "analysis.evaluation_summaries",
        "analysis.experiment_analysis",
        "common.parameter_bounds",
        "common.statistics_validation",
        "common.table_normalization",
        "config.input_distributions",
        "bmp_generation.cost_tables",
        "config.annual.settings",
        "config.annual.plet_rusle_validation",
        "config.annual.statistical",
        "config.annual.bmp_response",
        "config.annual.tables", "config.annual.scopes",
        "config.annual.plet_rusle",
        "config.strategy",
        "config.parcel_source",
        "bmp_generation.strategy",
        "bmp_generation.designs",
        "bmp_generation.selection",
        "domain.placement",
        "science.annual.context",
        "science.annual.inputs",
        "science.annual.realization",
        "science.bmp_response.records",
        "science.bmp_response.sampling",
        "science.annual.diagnostics",
        "science.formulations.methods",
        "science.hydrology.plet_runoff",
        "science.hydrology.plet_infiltration",
        "science.sediment.rusle_delivery",
        "science.formulations.plet_rusle.state",
        "science.formulations.plet_rusle.parameters",
        "science.formulations.plet_rusle.sampling",
        "science.formulations.plet_rusle.baseline",
        "science.formulations.plet_rusle.pathway_loads",
        "science.formulations.plet_rusle.diagnostics",
    )
    for name in names:
        import_module("basin_bmp_sim." + name)


def test_plet_classification_and_defaults_work_without_loaders_or_third_party_packages() -> None:
    """Verify PLET classification and defaults work without loaders or third party packages."""
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from basin_bmp_sim.science.formulations.plet_rusle import parameters
assert parameters.normalize_plet_hsg("b") == "B"
assert parameters.apply_plet_parameter_defaults({}, ["TN"])["load_multiplier_tn"] == 1
assert not any(name.startswith("basin_bmp_sim.config") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code, str(_PACKAGE.parent)], check=True)


def test_code_imports_only_canonical_plet_and_validation_modules() -> None:
    """Verify code imports only canonical PLET and validation modules."""
    removed = {
        "basin_bmp_sim.config.validation",
        "basin_bmp_sim.science.plet_rusle",
        "basin_bmp_sim.science.model_context",
        "basin_bmp_sim.science.prepared_inputs",
        "basin_bmp_sim.science.formulations.annual_realization",
    }
    for source_path in _PACKAGE.rglob("*.py"):
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in removed, (source_path, node.lineno)
                assert not (node.module or "").startswith("basin_bmp_sim.implementation"), (source_path, node.lineno)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in removed, (source_path, node.lineno)
                    assert not alias.name.startswith("basin_bmp_sim.implementation"), (source_path, node.lineno)
