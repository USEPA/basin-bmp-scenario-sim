"""Architectural boundaries and shared validation/calculation owners."""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from basin_bmp_sim.common.table_normalization import is_nonblank
from basin_bmp_sim.common.numerics import _safe_mass_ratio
from basin_bmp_sim.common.distributions import stats_from_row
from basin_bmp_sim.science.annual.parameters import validate_parameter_value
from basin_bmp_sim.science.formulations.plet_rusle.parameters import _rows_for_pid

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "basin_bmp_sim"


def test_no_obsolete_import_surfaces() -> None:
    """Verify no obsolete import surfaces."""
    removed = (
        "config/distributions.py", "config/units.py", "config/validation/domains.py",
    )
    for name in removed:
        assert not (PACKAGE / name).exists(), name
    for name in (
        "common.distributions", "common.units", "common.parameter_bounds",
        "common.table_normalization", "common.numerics", "science.formulations.plet_rusle.parameters",
    ):
        import_module("basin_bmp_sim." + name)
    for source in PACKAGE.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports = [node.module or ""]
            elif isinstance(node, ast.Import):
                imports = [entry.name for entry in node.names]
            else:
                continue
            assert all(not value.startswith((
                "basin_bmp_sim.config.distributions",
                "basin_bmp_sim.config.units",
                "basin_bmp_sim.config.validation.domains",
            )) for value in imports), (source, node.lineno)


def test_low_level_science_has_no_loader_or_driver_dependency() -> None:
    """Verify low level science has no loader or driver dependency."""
    for package in ("science", "domain", "bmp_generation"):
        assert (PACKAGE / package).is_dir(), package
        for source in (PACKAGE / package).rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                elif isinstance(node, ast.Import):
                    imports = [entry.name for entry in node.names]
                else:
                    continue
                for name in imports:
                    assert not name.startswith("basin_bmp_sim.execution."), (source, node.lineno, name)
                    # The annual evaluator is the high-level integration that
                    # prepares file-backed inputs. Scientific kernels still
                    # cannot reach back into loading or execution machinery.
                    if (source.relative_to(PACKAGE).as_posix() == "science/annual/evaluator.py"
                            and name in ("basin_bmp_sim.config.annual.inputs",
                                         "basin_bmp_sim.config.annual.settings")):
                        continue
                    assert not name.startswith((
                        "basin_bmp_sim.config.annual.afo",
                        "basin_bmp_sim.config.annual.inputs",
                        "basin_bmp_sim.config.annual.tables",
                        "basin_bmp_sim.config.annual.settings",
                    )), (source, node.lineno, name)


def test_scientific_response_does_not_import_generation_or_replay() -> None:
    """Scientific response can execute without placement policy or saved records."""
    sources = list((PACKAGE / "science" / "bmp_response").glob("*.py"))
    assert sources
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports = [node.module or ""]
            elif isinstance(node, ast.Import):
                imports = [entry.name for entry in node.names]
            else:
                continue
            assert all(not name.startswith((
                "basin_bmp_sim.bmp_generation",
                "basin_bmp_sim.outputs",
                "basin_bmp_sim.execution",
            )) for name in imports), (source, node.lineno)


def test_one_owner_for_repeated_helpers() -> None:
    """Verify one owner for repeated helpers."""
    functions = {}
    for source in PACKAGE.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.setdefault(node.name, []).append(source.relative_to(PACKAGE).as_posix())
    assert functions.get("_rows_for_pid") == ["science/formulations/plet_rusle/parameters.py"]
    assert functions.get("_safe_mass_ratio") == ["common/numerics.py"]
    assert "_nonblank" not in functions
    assert "_row_stats_raw" not in functions
    assert "validate_stats_table" not in functions


def test_shared_functions_preserve_values_and_override_precedence() -> None:
    """Verify shared functions preserve values and override precedence."""
    assert is_nonblank("  x  ")
    assert not is_nonblank(" ")
    assert not is_nonblank(np.nan)
    assert not is_nonblank(None)
    assert _safe_mass_ratio(-2, 4) == -0.5
    assert _safe_mass_ratio(2, 0) is None
    assert _safe_mass_ratio(float("nan"), 4) is None
    assert stats_from_row({"value": 3.0}) == {"value": 3.0}
    assert validate_parameter_value("cn", 75) == 75

    table = pd.DataFrame([
        {"pid": pd.NA, "parameter": "cn", "value": 60},
        {"pid": pd.NA, "parameter": "ia_ratio", "value": 0.2},
        {"pid": 1, "parameter": "cn", "value": 70},
    ])
    rows = _rows_for_pid(table, "1")
    assert {row["parameter"]: row["value"] for row in rows} == {"cn": 70, "ia_ratio": 0.2}
    rows_other = _rows_for_pid(table, "2")
    assert {row["parameter"]: row["value"] for row in rows_other} == {"cn": 60, "ia_ratio": 0.2}
