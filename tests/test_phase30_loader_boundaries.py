"""Enforce the canonical input-loading ownership after the loader split."""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1] / "src" / "basin_bmp_sim"


def test_loader_is_orchestrator_not_a_legacy_export_surface() -> None:
    """Verify loader is orchestrator not a legacy export surface."""
    loading = import_module("basin_bmp_sim.config.annual.inputs")
    tree = ast.parse(Path(loading.__file__).read_text(encoding="utf-8"))
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert functions == {"_load_pollutants", "_load_cps", "_load_validated_inputs", "load_and_validate_all"}
    assert callable(loading.load_and_validate_all)
    for obsolete in (
        "load_bmp_selection_probabilities",
        "load_trajectory_records",
        "_load_bmp_cost",
        "_load_pollutant_load_rate",
        "_load_optional_outlet_stats",
    ):
        assert not hasattr(loading, obsolete)


def test_new_input_modules_own_their_implementations() -> None:
    """Verify new input modules own their implementations."""
    modules = {
        "config.annual.spatial": ("_load_domain", "_load_parcels", "_build_parcel_down_map", "build_parcel_outlet_map"),
        "config.annual.delivery": ("load_outlet_statistics", "_load_delivery_ratios", "_complete_delivery_ratio_defaults"),
        "config.annual.tables": ("_read_gpkg_input_table", "_load_fixed_numeric_variable_table"),
        "config.annual.scopes": ("assign_parcels_to_hucs", "load_scoped_input_tables"),
        "config.annual.geopackage_schema": ("_validate_input_package_schema",),
        "config.annual.bmp_response": ("_load_bmp_efficiency", "_complete_plet_bmp_efficiency_coverage"),
        "config.annual.plet_rusle": (
            "_load_plet_parameter_table", "_append_parameter_defaults",
            "_assemble_parcel_parameter_source", "_assemble_plet_hydrology_source",
            "_assemble_plet_concentration_source",
        ),
        "config.annual.statistical": ("_load_pollutant_load_rate", "_resolve_aggregate_pathway_fractions"),
    }
    for path, functions in modules.items():
        module = import_module("basin_bmp_sim." + path)
        for name in functions:
            assert getattr(module, name).__module__ == module.__name__, (path, name)




def test_lower_level_modules_do_not_import_input_orchestrator() -> None:
    """Verify lower level modules do not import input orchestrator."""
    paths = (
        PACKAGE / "config" / "annual" / "spatial.py",
        PACKAGE / "config" / "annual" / "delivery.py",
        PACKAGE / "config" / "annual" / "tables.py",
        PACKAGE / "config" / "annual" / "scopes.py",
        PACKAGE / "config" / "annual" / "bmp_response.py",
        PACKAGE / "config" / "annual" / "plet_rusle.py",
        PACKAGE / "config" / "annual" / "statistical.py",
    )
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "basin_bmp_sim.config.annual.inputs", path
                if node.module == "basin_bmp_sim.config.annual":
                    assert all(alias.name != "inputs" for alias in node.names), path
            elif isinstance(node, ast.Import):
                assert all(alias.name != "basin_bmp_sim.config.annual.inputs" for alias in node.names), path
