"""PLET scientific forcing at HUC12 resolution through the shared scope loader."""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from basin_bmp_sim.config.annual import plet_rusle
from basin_bmp_sim.science.formulations.plet_rusle.sampling import _sample_parameter_table
from test_input_scopes import Ctx, Logger, inputs, resolve, write_tables
from utils import download_wbd_huc12 as wbd


@pytest.fixture
def huc_inputs(inputs):
    """Give the common scope fixture twelve-digit watershed identifiers.

    Parameters
    ----------
    inputs : tuple
        Writable parcel and HUC scientific-input fixtures.

    Returns
    -------
    tuple
        Configuration, package paths, parcels, and HUC polygons.
    """
    cfg, paths, parcels, hucs = inputs
    hucs["huc_id"] = ["050902021001", "050902031001"]
    hucs.to_file(paths["huc_parameters"], layer="hucs", engine="pyogrio")
    return cfg, paths, parcels, hucs


def test_huc12_hsg_and_land_cover_specific_rusle_respect_parcel_overrides(huc_inputs):
    """Preserve classification overrides and land-cover-specific RUSLE inputs.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    write_tables(paths["parcels"],
        input_land_cover=[{"pid": None, "value": "cropland"}, {"pid": 2, "value": "forest"}],
        input_hsg=[{"pid": 2, "value": "D"}],
        input_rusle_r=[{"pid": 2, "value": 17.0}],
    )
    write_tables(paths["huc_parameters"],
        input_hsg=[{"huc_id": huc, "value": "B"} for huc in hucs.huc_id],
        input_rusle_r=[{"huc_id": huc, "land_cover": cover, "value": value}
                      for huc in hucs.huc_id for cover, value in (("cropland", 10.0), ("forest", 20.0))],
        input_rusle_k=[{"huc_id": huc, "land_cover": "forest", "value": 0.3}
                      for huc in hucs.huc_id],
    )
    tables = resolve(cfg, parcels)
    assert tables["input_hsg"].set_index("pid").value.to_dict() == {1: "B", 2: "D", 3: "B", 4: "B", 5: "B"}
    assert tables["input_rusle_r"].set_index("pid").value.to_dict() == {1: 10, 2: 17, 3: 10, 4: 10, 5: 10}
    row = tables["input_rusle_k"].set_index("pid").loc[2]
    assert row.value == 0.3
    assert "050902021001" in row.sample_group and "forest" in row.sample_group


def test_huc12_concentrations_respect_parcel_overrides(huc_inputs):
    """Resolve concentration distributions by watershed, cover, and parcel override.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    write_tables(paths["parcels"],
        input_land_cover=[{"pid": None, "value": "cropland"}, {"pid": 3, "value": "forest"}],
        input_surface_concentration=[{"pid": None, "pollutant": "TN", "value": 5.0},
                                     {"pid": 2, "pollutant": "TN", "value": 8.0}],
    )
    write_tables(paths["huc_parameters"],
        input_surface_concentration=[
            {"huc_id": huc, "land_cover": cover, "pollutant": "TN", **stats}
            for huc in hucs.huc_id for cover, stats in (
                ("cropland", {"mean": 1.4, "sd": 0.1}), ("forest", {"value": 0.1}))],
        input_subsurface_concentration=[{"huc_id": huc, "land_cover": "cropland", "pollutant": "TN", "value": 0.0}
                                        for huc in hucs.huc_id],
    )
    tables = resolve(cfg, parcels)
    surface = tables["input_surface_concentration"].set_index("pid")
    assert surface.loc[1, "mean"] == pytest.approx(1.4)
    assert "050902021001" in surface.loc[1, "sample_group"]
    assert surface.loc[2, "value"] == 8.0
    assert surface.loc[3, "value"] == 0.1
    assert tables["input_subsurface_concentration"].set_index("pid").loc[1, "value"] == 0.0


def test_huc12_distribution_is_sampled_once_per_watershed_and_replicate(huc_inputs):
    """Share a forcing draw within each HUC while varying independent replicates.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    write_tables(paths["huc_parameters"], input_avg_rain_in=[
        {"huc_id": huc, "mean": 0.60, "sd": 0.05} for huc in hucs.huc_id
    ])
    tables = resolve(cfg, parcels)
    source = plet_rusle._assemble_parcel_parameter_source(cfg, Logger(), input_tables=tables)
    first = _sample_parameter_table(Ctx(7), source, list(map(str, parcels.pid)), cache_prefix="plet")
    second = _sample_parameter_table(Ctx(8), source, list(map(str, parcels.pid)), cache_prefix="plet")
    assert first[0]["avg_rain_in"] == first[1]["avg_rain_in"]
    assert first[2]["avg_rain_in"] == first[3]["avg_rain_in"] == first[4]["avg_rain_in"]
    assert first[0]["avg_rain_in"] != first[2]["avg_rain_in"]
    assert first[0]["avg_rain_in"] != second[0]["avg_rain_in"]


def test_huc12_classification_rejects_distributions(huc_inputs):
    """Reject distribution columns for categorical hydrologic soil groups.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    write_tables(paths["huc_parameters"], input_hsg=[
        {"huc_id": hucs.huc_id.iloc[0], "value": "B", "sd": 0.2},
    ])
    with pytest.raises(ValueError, match="fixed|classification"):
        resolve(cfg, parcels)


def test_huc12_input_tables_are_separate_from_spatial_layer(huc_inputs):
    """Keep scientific forcing distributions in registered attribute tables.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    wbd.write_huc12_package(paths["huc_parameters"], hucs, {
        "avg_rain_in": pd.DataFrame([{"huc_id": huc, "mean": 0.598, "sd": 0.03, "units": "in/event"}
                                     for huc in hucs.huc_id]),
        "rain_days": pd.DataFrame([{"huc_id": huc, "value": 155.9, "units": "days/year"}
                                   for huc in hucs.huc_id]),
    })
    assert "avg_rain_in" not in gpd.read_file(paths["huc_parameters"], layer="hucs")
    tables = resolve(cfg, parcels)
    rain = tables["input_avg_rain_in"].set_index("pid").loc[1]
    assert rain["mean"] == pytest.approx(0.598)
    assert rain["sd"] == pytest.approx(0.03)
    assert tables["input_rain_days"].set_index("pid").loc[1, "value"] == pytest.approx(155.9)


def test_huc12_fraction_units_are_validated_in_context(huc_inputs):
    """Retain dimensionless fraction units under the common HUC scope schema.

    Parameters
    ----------
    huc_inputs : tuple
        Canonical scientific input packages at HUC12 resolution.
    """
    cfg, paths, parcels, hucs = huc_inputs
    wbd.write_huc12_package(paths["huc_parameters"], hucs, {
        name: pd.DataFrame([{"huc_id": huc, "value": value, "units": "fraction"} for huc in hucs.huc_id])
        for name, value in (("rain_correction_fraction", 0.861), ("runoff_day_fraction", 0.412))
    })
    tables = resolve(cfg, parcels)
    assert set(tables["input_rain_correction_fraction"].value) == {0.861}
    assert set(tables["input_runoff_day_fraction"].value) == {0.412}
