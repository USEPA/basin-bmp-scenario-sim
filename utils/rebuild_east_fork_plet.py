"""Rebuild East Fork HUC forcing offline and verify the effective parcel chemistry."""

from __future__ import annotations

import argparse
from contextlib import closing
import logging
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd

import basin_bmp_sim.common.logging  # Registers the verbose logging level.
from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.annual import spatial
from basin_bmp_sim.config.annual.scopes import load_scoped_input_tables
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
from basin_bmp_sim.config.annual.tables import _read_gpkg_input_table
from utils.create_plet_model_inputs import reconstruct_rain_factors, workbook_tables
from utils.create_plet_vary_inputs import create_vary_inputs
from utils.download_wbd_huc12 import (
    read_existing_parameter_tables, read_initial_plet_export, write_huc12_package,
)

ROOT = Path(__file__).resolve().parents[1] / "examples/east_fork/plet_rusle"
LOGGER = logging.getLogger(__name__)
MODES = ("deterministic", "stochastic")


def _build(folder: Path, output: Path) -> dict[str, pd.DataFrame]:
    """Generate forcing from the reference workbook and retained HUC polygons.

    Parameters
    ----------
    folder : pathlib.Path
        East Fork PLET example containing the workbook and spatial inputs.
    output : pathlib.Path
        Temporary root for both regenerated parameterizations and rainfall audit.

    Returns
    -------
    dict of str to pandas.DataFrame
        Reference workbook values for checking effective parcel inputs.
    """
    fixed = folder / "deterministic"
    hucs = gpd.read_file(fixed / "huc_parameters.gpkg", layer="hucs")
    book = folder / "reference/EastFork_plet_inputs.xlsx"
    export = read_initial_plet_export(book)
    ids = set(hucs.huc_id)
    if len(ids) != 18 or ids != set(export.huc_id):
        raise ValueError("East Fork needs matching polygons and workbook records for all 18 HUCs")
    tables, _ = workbook_tables(book, ids, export=export, manure_source="external")
    tables["rain_correction_fraction"], tables["runoff_day_fraction"], audit = (
        reconstruct_rain_factors(export, hucs)
    )
    audit.to_csv(output / "rainfall_reconstruction.csv", index=False)
    target = output / "deterministic/huc_parameters.gpkg"
    write_huc12_package(target, hucs, tables)
    # The converter also makes a parcel copy. Retain each example's actual
    # landscape, local overrides and eligibility instead of publishing that copy.
    with TemporaryDirectory() as tmp:
        create_vary_inputs(fixed / "parcels.gpkg", target, Path(tmp) / "parcels.gpkg",
                           output / "stochastic/huc_parameters.gpkg")
    return tables


def _check_effective(folder: Path, forcing: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Check the resolved sources against a direct parcel-to-workbook join.

    Parameters
    ----------
    folder : pathlib.Path
        One supplied parameterization with its own parcel and domain packages.
    forcing : pathlib.Path
        Rebuilt or distributed HUC forcing to test.
    tables : dict of str to pandas.DataFrame
        Extracted deterministic reference coefficients.
    """
    path = folder / "formulation.yaml"
    cfg = normalize_config(read_config(path))
    resolve_config_paths(cfg, path)
    cfg["huc_parameters"] = str(forcing)
    parcels = spatial._load_parcels(cfg, spatial._load_domain(cfg, LOGGER), LOGGER)
    scoped = load_scoped_input_tables(
        cfg, parcels, LOGGER, _read_gpkg_input_table,
        read_parcel_outlets=lambda: spatial._load_parcel_outlets(cfg, LOGGER),
    )
    with closing(sqlite3.connect(Path(cfg["parcels"]).as_uri() + "?mode=ro", uri=True)) as db:
        hosts = pd.read_sql_query(
            "SELECT h.pid, h.huc_id, c.value AS land_cover FROM parcel_huc h "
            "JOIN input_land_cover c ON c.pid = h.pid", db,
        )
    if len(hosts) != 2563 or set(hosts.pid) != set(parcels.pid) or hosts.pid.duplicated().any():
        raise ValueError("Expected one HUC and land cover for each of 2,563 source parcels")
    # Compare both pathways after the normal precedence rules have run.
    # Extra urban surface rows would override category-specific concentrations.
    for key in ("surface_concentration", "subsurface_concentration"):
        name = f"input_{key}"
        expected = hosts.merge(tables[key], on=["huc_id", "land_cover"])
        actual = scoped[name]
        if not actual.sample_group.str.startswith(f"huc12:{name}:").fillna(False).all():
            raise ValueError(f"Review parcel or domain overrides of {name} in {folder}")
        nominal = pd.to_numeric(actual.value).fillna(pd.to_numeric(actual.p50))
        index = ["pid", "pollutant"]
        fields = [*index, "value", "units"]
        pd.testing.assert_frame_equal(
            actual.assign(value=nominal)[fields].sort_values(index, ignore_index=True),
            expected[fields].sort_values(index, ignore_index=True),
            check_dtype=False, rtol=1e-12, atol=0,
        )
    urban = hosts.loc[hosts.land_cover.eq("urban"), ["pid", "huc_id"]]
    categories = urban.merge(tables["plet_urban_categories"], on="huc_id")
    if len(urban) != 24 or len(categories) != 216:
        raise ValueError("Expected nine category rows for each of 24 urban parcels")
    pd.testing.assert_frame_equal(
        scoped["plet_urban_categories"].sort_values(["pid", "category"], ignore_index=True),
        categories.sort_values(["pid", "category"], ignore_index=True),
        check_like=True, check_dtype=False, rtol=1e-12, atol=0,
    )


def verify_packaged_inputs(folder: Path = ROOT) -> None:
    """Compare both bundled HUC packages and effective inputs with a fresh rebuild.

    Parameters
    ----------
    folder : pathlib.Path, optional
        PLET example root with deterministic, stochastic and reference inputs.
    """
    folder = folder.resolve()
    with TemporaryDirectory() as tmp:
        tables = _build(folder, Path(tmp))
        for mode in MODES:
            forcing = folder / mode / "huc_parameters.gpkg"
            original = read_existing_parameter_tables(forcing)
            rebuilt = read_existing_parameter_tables(Path(tmp) / mode / forcing.name)
            if original.keys() != rebuilt.keys():
                raise ValueError(f"Unexpected HUC table set in {forcing}")
            for key, rows in rebuilt.items():
                pd.testing.assert_frame_equal(original[key], rows, check_dtype=False,
                                              rtol=1e-12, atol=0, obj=f"{mode} {key}")
            _check_effective(folder / mode, forcing, tables)


def rebuild(output: Path) -> None:
    """Publish checked reference HUC inputs to a new directory.

    Parameters
    ----------
    output : pathlib.Path
        New output directory. Existing files and directories are preserved.
    """
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        tables = _build(ROOT, stage)
        for mode in MODES:
            _check_effective(ROOT / mode, stage / mode / "huc_parameters.gpkg", tables)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for HUC packages and rainfall audit")
    rebuild(parser.parse_args().output)
