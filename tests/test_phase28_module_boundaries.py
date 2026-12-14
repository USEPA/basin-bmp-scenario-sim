"""Regression checks for the canonical AFO/config module ownership."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from basin_bmp_sim.science.formulations.plet_rusle.parameters import apply_plet_parameter_defaults
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
from basin_bmp_sim.config.annual.afo import reference_excretion_factors
from utils.create_plet_model_inputs import _sheet


def test_afo_submodules_have_single_canonical_owners() -> None:
    """Verify AFO submodules have single canonical owners."""
    pkg = importlib.import_module("basin_bmp_sim.science.afo")
    assert pkg.__file__.endswith("__init__.py")
    # These symbols must not be duplicated at a legacy import location.
    assert not hasattr(pkg, "mass_afo_realization")
    assert not hasattr(pkg, "load_afo_inputs")
    assert reference_excretion_factors.__module__ == "basin_bmp_sim.config.annual.afo"
    assert not hasattr(importlib.import_module("basin_bmp_sim.science.afo.excretion"),
                       "reference_excretion_factors")
    feedlot = importlib.import_module("basin_bmp_sim.science.afo.feedlot")
    assert not hasattr(feedlot, "apply_afo_baseline")
    assert not hasattr(feedlot, "initialize_concentration_increment_baseline")
    for name in ("parameters", "sampling", "manure_allocation", "concentration_increment",
                 "excretion", "mass_balance", "feedlot_recovery"):
        assert importlib.import_module(f"basin_bmp_sim.science.afo.{name}")


def test_scientific_defaults_do_not_require_file_loader() -> None:
    """Verify scientific defaults do not require file loader."""
    assert apply_plet_parameter_defaults({}, ["TN"])["load_multiplier_tn"] == 1.0
    assert apply_plet_parameter_defaults({"runoff_multiplier": 2.0})["runoff_multiplier"] == 2.0


def test_config_path_normalization_preserves_relative_file_semantics(tmp_path: Path) -> None:
    """Verify config path normalization preserves relative file semantics.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    config_file = tmp_path / "config" / "run.yaml"
    config = normalize_config({"parcels": "../parcels.gpkg", "load_generation": {"MODE": "plet_rusle"}})
    resolved = resolve_config_paths(config, config_file)
    assert resolved["parcels"] == str((tmp_path / "parcels.gpkg").resolve())
    assert resolved["load_generation"] == {"mode": "plet_rusle"}
    assert resolved["bmp_fail_rate"] == 0.0


def test_bundled_afo_reference_still_available_after_package_move() -> None:
    """Verify bundled AFO reference still available after package move."""
    factors = reference_excretion_factors()
    assert factors
    assert "representative_mass_kg" in next(iter(factors.values()))


def test_plet_workbook_sheet_read_avoids_deprecated_parser(tmp_path: Path) -> None:
    """Verify PLET workbook sheet read avoids deprecated parser.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "synthetic.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        pd.DataFrame({" col ": [1.0]}).to_excel(writer, sheet_name="Data", index=False)
    with pd.ExcelFile(path, engine="calamine") as workbook:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*ExcelFile.parse.*")
            result = _sheet(workbook, "Data", {"COL"})
    assert result["COL"].tolist() == [1.0]
