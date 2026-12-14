"""Regression tests for config path resolution."""

from __future__ import annotations

from pathlib import Path

import yaml

from basin_bmp_sim.config.keys import (
    CFG_BMP_EFFICIENCY,
    CFG_DOMAIN,
    CFG_PARCELS,
    CFG_OUTLETS,
    CFG_HUC_PARAMETERS,
)
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
from basin_bmp_sim.common.io import read_config


def test_resolve_config_paths_uses_yaml_directory_not_cwd(tmp_path, monkeypatch) -> None:
    """Verify resolve config paths uses YAML directory not cwd.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    config_dir = tmp_path / "project" / "config"
    input_dir = tmp_path / "project" / "inputs"
    config_dir.mkdir(parents=True)
    input_dir.mkdir()

    config_path = config_dir / "model.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "domain": "../inputs/domain.gpkg",
                "parcels": "../inputs/parcels.gpkg",
                "huc_parameters": "../inputs/plet_forcing.gpkg",
                "outlets": "../inputs/outlets.gpkg",
                "bmp_efficiency": "../inputs/bmp.csv",
                "load_generation": {"mode": "plet_rusle"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    unrelated = tmp_path / "somewhere_else"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)

    cfg = normalize_config(read_config(config_path))
    resolve_config_paths(cfg, config_path)

    assert Path(cfg[CFG_DOMAIN]) == (input_dir / "domain.gpkg").resolve()
    assert Path(cfg[CFG_PARCELS]) == (input_dir / "parcels.gpkg").resolve()
    assert Path(cfg[CFG_HUC_PARAMETERS]) == (input_dir / "plet_forcing.gpkg").resolve()
    assert Path(cfg[CFG_OUTLETS]) == (input_dir / "outlets.gpkg").resolve()
    assert Path(cfg[CFG_BMP_EFFICIENCY]) == (input_dir / "bmp.csv").resolve()


def test_moving_input_only_requires_yaml_path_change(tmp_path) -> None:
    """Verify moving input only requires YAML path change.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    config_dir = tmp_path / "config"
    original_dir = tmp_path / "inputs"
    moved_dir = tmp_path / "renamed_inputs"
    config_dir.mkdir()
    original_dir.mkdir()
    moved_dir.mkdir()

    original = original_dir / "old_name.csv"
    moved = moved_dir / "new_name.csv"
    original.write_text("x\n1\n", encoding="utf-8")
    moved.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")

    config_path = config_dir / "model.yaml"
    config_path.write_text(
        yaml.safe_dump({"bmp_efficiency": "../renamed_inputs/new_name.csv"}),
        encoding="utf-8",
    )

    cfg = normalize_config(read_config(config_path))
    resolve_config_paths(cfg, config_path)

    assert Path(cfg[CFG_BMP_EFFICIENCY]) == moved.resolve()
    assert Path(cfg[CFG_BMP_EFFICIENCY]).exists()


def test_resolve_config_paths_preserves_absolute_paths(tmp_path) -> None:
    """Verify resolve config paths preserves absolute paths.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    absolute = (tmp_path / "already_absolute.csv").resolve()
    cfg = normalize_config({"bmp_efficiency": str(absolute)})

    resolve_config_paths(cfg, tmp_path / "config" / "model.yaml")

    assert Path(cfg[CFG_BMP_EFFICIENCY]) == absolute


def test_excretion_factors_path_is_relative_to_yaml_and_case_insensitive(tmp_path, monkeypatch) -> None:
    """Verify excretion factors path is relative to YAML and case insensitive.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    cfg = normalize_config({
        "manure_loading": {"METHOD": "mass_based", "EXCRETION_FACTORS": "../inputs/rates.csv"}
    })
    monkeypatch.chdir(tmp_path)
    resolve_config_paths(cfg, tmp_path / "config" / "model.yaml")
    assert cfg["manure_loading"]["method"] == "mass_based"
    assert Path(cfg["manure_loading"]["excretion_factors"]) == tmp_path / "inputs" / "rates.csv"


def test_excretion_factors_default_does_not_depend_on_config_directory(tmp_path) -> None:
    """Verify excretion factors default does not depend on config directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    cfg = normalize_config({"manure_loading": {"method": "mass_based"}})
    resolve_config_paths(cfg, tmp_path / "config" / "model.yaml")
    assert "excretion_factors" not in cfg["manure_loading"]
