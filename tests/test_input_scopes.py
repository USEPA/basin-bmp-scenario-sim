"""Regression tests for input scopes."""

from __future__ import annotations

from types import SimpleNamespace
from basin_bmp_sim.config.annual import delivery, tables as annual_tables
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config
from basin_bmp_sim.config.annual import plet_rusle
from basin_bmp_sim.config.annual.tables import _read_gpkg_input_table

import logging
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from basin_bmp_sim.config.annual import inputs as input_config

import basin_bmp_sim.common.sampling as sampling
from basin_bmp_sim.config.annual.scopes import (
    assign_parcels_to_hucs,
    load_scoped_input_tables,
    normalize_huc_id,
    validate_huc_polygons,
)
from annual_input_fixtures import evaluate_loaded
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.formulations.plet_rusle.sampling import _sample_parameter_table, _sample_plet_hydrology
from utils.create_parcel_huc import write_parcel_huc


class Logger:
    """Test double implementing Logger."""
    def verbose(self, *args, **kwargs):
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass

    def warning(self, *args, **kwargs):
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass

    def info(self, *args, **kwargs):
        """Accept a info-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass


class Ctx:
    """Test double implementing Ctx."""
    def __init__(self, seed=7):
        """Initialize the test double and its stored inputs.

        Parameters
        ----------
        seed : int, optional
            Seed selecting the reproducible random sequence. Defaults to ``7``.
        """
        self.inputs = SimpleNamespace()
        self.rng = np.random.default_rng(seed)
        self.scientific_seed = seed

    _sample_from_stats = sampling._sample_from_stats
    _trunc_normal = sampling._trunc_normal
    _piecewise_quantile_sample = sampling._piecewise_quantile_sample


def write_tables(path, **tables):
    """Write tables for this regression.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    **tables : dict
        Keyword options used to configure the synthetic input or patched call.
    """
    with sqlite3.connect(path) as con:
        for name, rows in tables.items():
            frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
            frame.to_sql(name, con, index=False, if_exists="replace")


@pytest.fixture
def inputs(tmp_path):
    """Write a spatial fixture with parcel, HUC and domain input scopes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.

    Returns
    -------
    tuple
        Fixture values in the order ``cfg``, ``paths``, ``parcels``, ``hucs``.
    """
    crs = "EPSG:32617"
    parcels = gpd.GeoDataFrame(
        {"pid": [1, 2, 3, 4, 5]},
        geometry=[box(500000 + i * 100, 4300000, 500090 + i * 100, 4300090) for i in range(5)],
        crs=crs,
    )
    hucs = gpd.GeoDataFrame(
        {"huc_id": ["05090202", "05090203"]},
        geometry=[box(499900, 4299900, 500200, 4300200), box(500200, 4299900, 500600, 4300200)],
        crs=crs,
    )
    paths = {name: tmp_path / f"{name}.gpkg" for name in ("parcels", "domain", "huc_parameters", "outlets")}
    parcels.to_file(paths["parcels"], layer="parcels", engine="pyogrio", FID="pid")
    hucs.to_file(paths["huc_parameters"], layer="hucs", engine="pyogrio")
    gpd.GeoDataFrame(geometry=[box(499800, 4299800, 500800, 4300300)], crs=crs).to_file(
        paths["domain"], layer="domain", engine="pyogrio",
    )
    gpd.GeoDataFrame({"oid": ["A"]}, geometry=[Point(500500, 4300100)], crs=crs).to_file(
        paths["outlets"], layer="outlets", engine="pyogrio",
    )
    write_tables(
        paths["parcels"],
        parcel_down=pd.DataFrame(columns=["pid", "pid_down"]),
        parcel_outlets=[{"pid": pid, "oid": "A"} for pid in parcels.pid],
    )
    efficiency = tmp_path / "efficiency.csv"
    pd.DataFrame([{"cps": 340, "pollutant": "TN", "pathway": "surface", "value": 0.5}]).to_csv(efficiency, index=False)
    cfg = {**{key: str(path) for key, path in paths.items()}, "pollutants": ["TN"], "cps": [340],
           "bmp_efficiency": str(efficiency)}
    return cfg, paths, parcels, hucs


def resolve(cfg, parcels):
    """Resolve parcel, HUC and domain scientific input tables for the fixture.

    Parameters
    ----------
    cfg : object
        Model or workflow configuration supplied to the helper.
    parcels : object
        Parcels supplied by the fixture or patched caller.

    Returns
    -------
    object
        Result of the fixture call to ``load_scoped_input_tables``.
    """
    return load_scoped_input_tables(cfg, parcels, Logger(), _read_gpkg_input_table)


def test_precedence_is_per_parameter_and_preserves_distributions(inputs):
    """Verify precedence is per parameter and preserves distributions.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"], input_pollutant_load_rate=[
        {"pid": None, "pollutant": "TN", "value": 1.0},
        {"pid": 1, "pollutant": "TN", "value": 4.0},
        {"pid": None, "pollutant": "TP", "value": 5.0},
    ])
    write_tables(paths["domain"], input_pollutant_load_rate=[
        {"pollutant": "TN", "mean": 2.0, "sd": 0.1, "units": "kg/ha/year"},
    ])
    write_tables(paths["huc_parameters"], input_pollutant_load_rate=[
        {"huc_id": "05090202", "pollutant": "TN", "mean": 3.0, "sd": 0.2, "units": "kg/ha/year"},
    ])
    table = resolve(cfg, parcels)["input_pollutant_load_rate"].set_index(["pid", "pollutant"])
    assert table.loc[(1, "TN"), "value"] == 4
    assert pd.isna(table.loc[(1, "TN"), "mean"])
    assert table.loc[(2, "TN"), "mean"] == 3
    assert table.loc[(2, "TN"), "sd"] == 0.2
    assert table.loc[(3, "TN"), "mean"] == 2
    assert table.loc[(4, "TN"), "sample_group"] == table.loc[(3, "TN"), "sample_group"]
    assert table.loc[(2, "TN"), "sample_group"] != table.loc[(3, "TN"), "sample_group"]
    assert table.loc[(5, "TP"), "value"] == 5


@pytest.mark.parametrize("pathways", [False, True])
def test_statistical_domain_only_run_shares_draws_and_is_reproducible(inputs, pathways):
    """Verify statistical domain only run shares draws and is reproducible.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    pathways : bool
        Pollutant pathway values used in the synthetic calculation.
    """
    cfg, paths, _, _ = inputs
    cfg.pop("huc_parameters")
    rows = [{"pollutant": "TN", "mean": 15.0, "sd": 2.0}]
    if pathways:
        rows[0]["pathway"] = "surface"
    write_tables(paths["domain"], input_pollutant_load_rate=rows)
    data = input_config.load_and_validate_all(cfg, Logger())
    rates = data["pollutant_load_rate"]
    assert len(rates) == 5
    assert rates.sample_group.nunique() == 1
    first_run = evaluate_loaded(cfg, data, 7)
    second_run = evaluate_loaded(cfg, data, 8)
    first = pd.DataFrame(first_run[2]["tables"]["parcels"])
    second = pd.DataFrame(second_run[2]["tables"]["parcels"])
    col = "baseline_load_rate_TN_kg_ha_yr"
    assert first[col].nunique() == 1
    assert first[col].iloc[0] != second[col].iloc[0]
    assert evaluate_loaded(cfg, data, 7) == first_run


def plet_domain_tables():
    """Construct domain-default PLET inputs for every required lookup.

    Returns
    -------
    dict
        Constructed or selected ``tables`` fixture value.
    """
    tables = {
        "input_land_cover": [{"value": "cropland"}],
        "input_hsg": [{"value": "B"}],
        "input_avg_rain_in": [{"value": 0.6}],
        "input_rain_days": [{"value": 100.0}],
        "input_runoff_day_fraction": [{"value": 0.4}],
        "input_curve_number": [{"land_cover": "cropland", "hsg": "B", "value": 70.0}],
        "input_infiltration_fraction": [{"land_cover": "cropland", "hsg": "B", "value": 0.3}],
        "input_surface_concentration": [{"pollutant": "TN", "value": 2.0}],
        "input_subsurface_concentration": [{"pollutant": "TN", "value": 1.0}],
    }
    for parameter, value in (("r", 100.0), ("k", 0.2), ("ls", 1.5), ("c", 0.1), ("p", 0.5)):
        tables[f"input_rusle_{parameter}"] = [{"value": value}]
    return tables


def test_plet_checks_rainfall_across_the_modeled_domain_before_adding_defaults(inputs, monkeypatch):
    """Verify PLET checks rainfall across the modeled domain before adding defaults.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    cfg, paths, _, _ = inputs
    cfg.pop("huc_parameters")
    cfg["load_generation"] = {"mode": "plet_rusle"}
    domain = plet_domain_tables()
    del domain["input_rain_days"]
    write_tables(paths["domain"], **domain)
    write_tables(paths["parcels"],
                 input_rain_days=[{"pid": 1, "value": 100.0}],
                 input_selection_weight=[{"pid": None, "value": 0.0}, {"pid": 1, "value": 1.0}])

    def unexpected_defaults(*args):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        """
        pytest.fail("optional defaults were added before required rainfall coverage was checked")

    monkeypatch.setattr(plet_rusle, "_append_parameter_defaults", unexpected_defaults)
    with pytest.raises(ValueError, match="PLET inputs for pid=2 are missing required parameters.*rain_days"):
        input_config.load_and_validate_all(cfg, Logger())



def test_plet_requires_explicit_event_rainfall(inputs):
    """Annual rainfall metadata cannot substitute for explicit PLET AVG_RAIN.

    Parameters
    ----------
    inputs : tuple
        Writable scientific input packages with parcel, HUC, and domain scopes.
    """
    cfg, paths, _, _ = inputs
    cfg.pop("huc_parameters")
    cfg["load_generation"] = {"mode": "plet_rusle"}
    domain = plet_domain_tables()
    del domain["input_avg_rain_in"]
    domain["input_annual_precip_in"] = [{"value": 40.0}]
    domain["input_rain_correction_fraction"] = [{"value": 0.8}]
    write_tables(paths["domain"], **domain)
    with pytest.raises(ValueError, match="avg_rain_in"):
        input_config.load_and_validate_all(cfg, Logger())


def test_plet_domain_and_huc_parameters_reach_runtime(inputs):
    """Verify PLET domain and HUC parameters reach runtime.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    cfg["load_generation"] = {"mode": "plet_rusle"}
    write_tables(paths["domain"], **plet_domain_tables())
    write_tables(paths["huc_parameters"],
        input_avg_rain_in=[{"huc_id": "05090202", "mean": 0.7, "sd": 0.01}],
        input_curve_number=[{"huc_id": "05090202", "land_cover": "cropland", "hsg": "B", "mean": 80, "sd": 1}],
        input_rusle_r=[{"huc_id": "05090202", "land_cover": "cropland", "value": 120.0}],
        input_surface_concentration=[{"huc_id": "05090202", "land_cover": "cropland", "pollutant": "TN", "value": 4.0}],
    )
    write_tables(paths["parcels"],
        input_avg_rain_in=[{"pid": 1, "value": 0.9}],
        input_curve_number=[{"pid": 1, "land_cover": "cropland", "hsg": "B", "value": 90.0}],
    )
    data = input_config.load_and_validate_all(cfg, Logger())
    ctx = Ctx()
    ctx.inputs.load_generation = data["load_generation"]
    cache = {}
    assert _sample_plet_hydrology(ctx, "cropland", "B", pid="1", cache=cache)["cn"] == 90
    assert 70 < _sample_plet_hydrology(ctx, "cropland", "B", pid="2", cache=cache)["cn"] < 90
    assert _sample_plet_hydrology(ctx, "cropland", "B", pid="3", cache=cache)["cn"] == 70
    parameters = _sample_parameter_table(ctx, data["plet_inputs"], list(map(str, parcels.pid)), cache_prefix="plet")
    assert parameters[0]["avg_rain_in"] == 0.9
    assert parameters[2]["avg_rain_in"] == 0.6
    surface = data["pollutant_concentrations"].set_index("pid")
    assert surface.loc[1, "value"] == 4.0
    assert surface.loc[3, "value"] == 2.0
    _, _, diagnostics = evaluate_loaded(cfg, data)
    realized = pd.DataFrame(diagnostics["tables"]["load_parameters"])
    assert len(realized) == 5


@pytest.mark.parametrize("level", [2, 4, 6, 8, 10, 12, 14, 16])
def test_huc_levels_and_assignment_round_trip(inputs, level):
    """Verify HUC levels and assignment round trip.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    level : int
        Level selected by the parameterized test.
    """
    cfg, paths, parcels, hucs = inputs
    hucs["huc_id"] = ["0" * (level - 1) + "1", "0" * (level - 1) + "2"]
    assignments = assign_parcels_to_hucs(parcels, hucs)
    assert assignments.huc_id.tolist() == [hucs.huc_id.iloc[0]] * 2 + [hucs.huc_id.iloc[1]] * 3
    assert np.allclose(assignments.area_fraction, 1)
    write_parcel_huc(paths["parcels"], assignments)
    with sqlite3.connect(paths["parcels"]) as con:
        got = pd.read_sql_query("SELECT pid, huc_id, area_fraction FROM parcel_huc ORDER BY pid", con)
    pd.testing.assert_frame_equal(got, assignments)


@pytest.mark.parametrize("value", [5090202, None, "", "*", "050", "a" * 8, "0" * 18])
def test_invalid_huc_ids_are_rejected(value):
    """Verify invalid HUC ids are rejected.

    Parameters
    ----------
    value : object
        Candidate value supplied to the behavior under test.
    """
    with pytest.raises(ValueError):
        normalize_huc_id(value)


def test_mixed_levels_and_overlapping_hucs_rejected(inputs):
    """Verify mixed levels and overlapping HUCs rejected.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    _, _, _, hucs = inputs
    mixed = hucs.copy()
    mixed.loc[0, "huc_id"] = "050902"
    with pytest.raises(ValueError, match="mixed/nested"):
        validate_huc_polygons(mixed)
    overlap = hucs.copy()
    overlap.loc[1, "geometry"] = overlap.geometry.iloc[0]
    with pytest.raises(ValueError, match="overlap"):
        validate_huc_polygons(overlap)


def test_invalid_scope_rows_are_not_hidden_by_parcel_overrides(inputs):
    """Verify invalid scope rows are not hidden by parcel overrides.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"], input_rain_days=[{"pid": pid, "value": 5.0} for pid in parcels.pid])
    write_tables(paths["domain"], input_rain_days=[{"value": -1.0}])
    with pytest.raises(ValueError, match="physical domain"):
        resolve(cfg, parcels)
    write_tables(paths["domain"], input_rain_days=[{"mean": 3.0}])
    with pytest.raises(ValueError, match=r"mean\+sd"):
        resolve(cfg, parcels)


def test_missing_and_unknown_huc_assignments_fail(inputs):
    """Verify missing and unknown HUC assignments fail.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"], parcel_huc=[{"pid": 1, "huc_id": "05090202"}])
    with pytest.raises(ValueError, match="every modeled parcel"):
        resolve(cfg, parcels)
    write_tables(paths["parcels"], parcel_huc=[{"pid": pid, "huc_id": "99999999"} for pid in parcels.pid])
    with pytest.raises(ValueError, match="unknown HUC"):
        resolve(cfg, parcels)


def test_unknown_table_and_unknown_parameter_huc_fail(inputs):
    """Verify unknown table and unknown parameter HUC fail.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["domain"], input_typo=[{"value": 1.0}])
    with pytest.raises(ValueError, match="Unknown input_"):
        resolve(cfg, parcels)
    with sqlite3.connect(paths["domain"]) as con:
        con.execute("DROP TABLE input_typo")
    write_tables(paths["huc_parameters"], input_rain_days=[{"huc_id": "99999999", "value": 3}])
    with pytest.raises(ValueError, match="absent from the spatial layer"):
        resolve(cfg, parcels)


def test_removed_config_alias_and_relative_path(inputs):
    """Verify removed config alias and relative path.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, _, _ = inputs
    cfg["plet_forcing"] = cfg["huc_parameters"]
    normalize_config(cfg)
    with pytest.raises(ValueError, match="Unknown configuration key.*plet_forcing"):
        validate_config(cfg)
    relative = {"huc_parameters": "../hucs/custom.gpkg"}
    resolve_config_paths(relative, paths["domain"].parent / "config" / "run.yaml")
    assert Path(relative["huc_parameters"]) == paths["domain"].parent / "hucs" / "custom.gpkg"


def test_delivery_tables_obey_scope_precedence_and_ignore_selection(inputs):
    """Scientific delivery follows scope precedence without importing physical selection weights.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"],
        input_selection_weight=[{"pid": None, "value": 1}, {"pid": 1, "value": 4}],
        input_sdr_f_to_s=[{"pid": None, "oid": None, "value": 0.1}, {"pid": 1, "oid": "A", "value": 0.4}],
    )
    write_tables(paths["domain"],
        input_selection_weight=[{"value": 2}],
        input_sdr_f_to_s=[{"oid": None, "value": 0.2}],
    )
    write_tables(paths["huc_parameters"],
        input_selection_weight=[{"huc_id": "05090202", "value": 3}],
        input_sdr_f_to_s=[{"huc_id": "05090202", "oid": None, "value": 0.3}],
    )
    tables = resolve(cfg, parcels)
    assert "input_selection_weight" not in tables
    ratios = delivery._load_delivery_ratios(cfg, Logger(), input_tables=tables)
    assert ratios.set_index("pid").sdr_f_to_s.to_dict() == {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.2, 5: 0.2}


def test_outlet_tables_read_once_for_scoped_delivery_and_clipped_topology(inputs, monkeypatch):
    """Verify outlet tables read once for scoped delivery and clipped topology.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    cfg, paths, parcels, _ = inputs
    # Only parcels 1 and 2 intersect the domain. Outlet relationships for
    # parcels 3–5 still occur in the source package and its delivery table.
    gpd.GeoDataFrame(
        geometry=[box(499990, 4299990, 500195, 4300100)], crs=parcels.crs,
    ).to_file(paths["domain"], layer="domain", engine="pyogrio")
    write_tables(paths["domain"],
                 input_pollutant_load_rate=[{"pollutant": "TN", "value": 1.0}],
                 input_sdr_f_to_s=[{"oid": None, "value": 0.4}],
                 input_ndr_f_to_s=[{"oid": None, "value": 0.6}])
    write_tables(paths["outlets"], outlet_stats=[{"oid": "A", "pollutant": "tn", "target": 2.0, "mean": 3.0}])
    reads = []
    read = annual_tables.read_geopackage_table

    def count_read(path, name):
        """Record the table name before delegating to the real reader.

        Parameters
        ----------
        path : pathlib.Path
            Filesystem location read or written by the helper.
        name : str
            Name used to identify the fixture, table or output in this test.

        Returns
        -------
        object
            Result of the fixture call to ``read``.
        """
        reads.append(name)
        return read(path, name)

    monkeypatch.setattr(annual_tables, "read_geopackage_table", count_read)
    data = input_config.load_and_validate_all(cfg, Logger())

    assert reads.count("parcel_outlets") == 1
    assert reads.count("outlet_stats") == 1
    assert data["parcel_out_map"] == {"1": ["A"], "2": ["A"]}
    ratios = data["delivery_ratios"].set_index("pid")
    assert ratios.sdr_f_to_s.to_dict() == {1: 0.4, 2: 0.4, 3: 1.0, 4: 1.0, 5: 1.0}
    assert ratios.ndr_f_to_s.to_dict() == {1: 0.6, 2: 0.6, 3: 1.0, 4: 1.0, 5: 1.0}
    assert data["outlet_target"].to_dict("records") == [{"oid": "A", "pollutant": "TN", "target": 2.0}]
    assert data["outlet_mean"].to_dict("records") == [{"oid": "A", "pollutant": "TN", "mean": 3.0}]


def test_statistical_huc_draws_are_shared_only_within_each_huc(inputs):
    """Verify statistical HUC draws are shared only within each HUC.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, _, _ = inputs
    write_tables(paths["huc_parameters"], input_pollutant_load_rate=[
        {"huc_id": code, "pollutant": "TN", "mean": 20, "sd": 2}
        for code in ("05090202", "05090203")
    ])
    data = input_config.load_and_validate_all(cfg, Logger())
    _, _, diagnostics = evaluate_loaded(cfg, data)
    first = pd.DataFrame(diagnostics["tables"]["parcels"]).set_index("pid")
    values = first["baseline_load_rate_TN_kg_ha_yr"]
    values.index = values.index.astype(int)
    assert values.loc[1] == values.loc[2]
    assert values.loc[3] == values.loc[4] == values.loc[5]
    assert values.loc[1] != values.loc[3]


def test_huc12_mapping_preserves_parameter_values(inputs):
    """Keep twelve-digit geographic IDs within the common HUC schema.

    Parameters
    ----------
    inputs : tuple
        Parcel and HUC geometry plus editable scientific input packages.
    """
    cfg, paths, parcels, hucs = inputs
    hucs["huc_id"] = ["050902021001", "050902031001"]
    hucs.to_file(paths["huc_parameters"], layer="hucs", engine="pyogrio")
    write_tables(paths["huc_parameters"], input_avg_rain_in=[
        {"huc_id": "050902021001", "value": 0.6},
        {"huc_id": "050902031001", "value": 0.7},
    ])
    write_tables(paths["parcels"],
        parcel_huc=[{"pid": pid, "huc_id": hucs.huc_id.iloc[0 if pid <= 2 else 1]} for pid in parcels.pid],
        input_avg_rain_in=[{"pid": None, "value": 0.5}, {"pid": 1, "value": 0.9}],
    )
    current = resolve(cfg, parcels)["input_avg_rain_in"].set_index("pid").value.to_dict()
    assert current == {1: 0.9, 2: 0.6, 3: 0.7, 4: 0.7, 5: 0.7}


@pytest.mark.parametrize("obsolete", ["layer", "assignment"])
def test_obsolete_huc12_schema_is_rejected(inputs, obsolete):
    """Reject obsolete HUC tables rather than silently ignoring their contents.

    Parameters
    ----------
    inputs : tuple
        Parcel and HUC geometry plus editable scientific input packages.
    obsolete : str
        Retired table variant inserted into the source package.
    """
    cfg, paths, parcels, hucs = inputs
    if obsolete == "layer":
        path = paths["huc_parameters"].with_name("obsolete.gpkg")
        hucs.rename(columns={"huc_id": "huc12"}).to_file(path, layer="huc12", engine="pyogrio")
        cfg["huc_parameters"] = str(path)
        message = "requires a hucs layer"
    else:
        write_tables(paths["parcels"], parcel_huc12=[{"pid": 1, "huc12": "050902021001"}])
        message = "obsolete parcel_huc12"
    with pytest.raises(ValueError, match=message):
        resolve(cfg, parcels)


def test_explicit_sample_group_and_unit_conversion_survive_inheritance(inputs):
    """Verify explicit sample group and unit conversion survive inheritance.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["domain"], input_avg_rain_in=[
        {"mean": 25.4, "sd": 0.0, "units": "mm/event", "sample_group": "regional-rain"},
    ])
    tables = resolve(cfg, parcels)
    assert set(tables["input_avg_rain_in"].sample_group) == {"regional-rain"}
    source = plet_rusle._assemble_parcel_parameter_source(cfg, Logger(), input_tables=tables)
    values = _sample_parameter_table(Ctx(), source, list(map(str, parcels.pid)), cache_prefix="plet")
    assert all(value["avg_rain_in"] == pytest.approx(1) for value in values)


@pytest.mark.parametrize("scope", ["domain", "huc_parameters"])
def test_duplicate_rows_fail_before_inheritance(inputs, scope):
    """Verify duplicate rows fail before inheritance.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    scope : str
        Scope selected by the parameterized test.
    """
    cfg, paths, parcels, _ = inputs
    row = {"value": 1}
    if scope == "huc_parameters":
        row["huc_id"] = "05090202"
    write_tables(paths[scope], input_rain_days=[row, row])
    with pytest.raises(ValueError, match="one row|duplicate"):
        resolve(cfg, parcels)


def test_partial_null_parcel_delivery_key_stays_invalid_with_domain_inputs(inputs):
    """Verify partial null parcel delivery key stays invalid with domain inputs.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"], input_sdr_f_to_s=[{"pid": 1, "oid": None, "value": 0.5}])
    write_tables(paths["domain"], input_sdr_f_to_s=[{"oid": None, "value": 0.7}])
    with pytest.raises(ValueError, match="both pid and oid NULL"):
        resolve(cfg, parcels)


def test_statistical_pathway_shapes_cannot_be_mixed_between_scopes(inputs):
    """Verify statistical pathway shapes cannot be mixed between scopes.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["domain"], input_pollutant_load_rate=[{"pollutant": "TN", "value": 2}])
    write_tables(paths["huc_parameters"], input_pollutant_load_rate=[
        {"huc_id": "05090202", "pollutant": "TN", "pathway": "surface", "value": 3},
    ])
    with pytest.raises(ValueError, match="cannot mix aggregate"):
        resolve(cfg, parcels)


def test_no_huc_intersection_is_an_error(inputs):
    """Verify no HUC intersection is an error.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    _, _, parcels, hucs = inputs
    with pytest.raises(ValueError, match="missing pid"):
        assign_parcels_to_hucs(parcels, hucs.iloc[:1])


def test_low_overlap_warning_is_file_only(inputs):
    """Verify low overlap warning is file only.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["parcels"], parcel_huc=[
        {"pid": pid, "huc_id": "05090202" if pid <= 2 else "05090203", "area_fraction": 0.6}
        for pid in parcels.pid
    ])
    warnings = []

    class RecordingLogger(Logger):
        """Test double implementing Recording Logger."""
        def warning(self, message, **kwargs):
            """Accept a warning-level message in the test logger.

            Parameters
            ----------
            message : str
                Diagnostic message or expected error text for the test case.
            **kwargs : dict
                Keyword options used to configure the synthetic input or patched call.
            """
            warnings.append((message, kwargs))

    load_scoped_input_tables(cfg, parcels, RecordingLogger(), _read_gpkg_input_table)
    assert len(warnings) == 1
    assert "less than 75%" in warnings[0][0]
    assert warnings[0][1] == {"extra": {"file_only": True}}


def test_scoped_inputs_ignore_rows_from_source_parcels_outside_domain(inputs):
    """Clipped source parcels must not reappear through inherited tables.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    parcels.attrs["source_pid_universe"] = set(parcels.pid) | {6}
    write_tables(paths["parcels"], input_pollutant_load_rate=[
        {"pid": 1, "pollutant": "TN", "value": 4.0},
        {"pid": 6, "pollutant": "TN", "value": 10.0},
    ])
    write_tables(paths["domain"], input_pollutant_load_rate=[{"pollutant": "TN", "value": 1.0}])
    scoped = resolve(cfg, parcels)["input_pollutant_load_rate"]
    assert set(scoped.pid) == set(parcels.pid)
    assert scoped.set_index("pid").loc[1, "value"] == 4.0
    assert scoped.set_index("pid").loc[2, "value"] == 1.0


def test_huc_assignment_rejects_duplicate_or_invalid_parcel_geometry(inputs):
    """Assignment requires one valid, areal polygon for every parcel ID.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    _, _, parcels, hucs = inputs
    duplicate = parcels.copy()
    duplicate.loc[1, "pid"] = duplicate.loc[0, "pid"]
    with pytest.raises(ValueError, match="duplicate|one row|unique"):
        assign_parcels_to_hucs(duplicate, hucs)
    invalid = parcels.copy()
    invalid.loc[0, "geometry"] = Point(500000, 4300000)
    with pytest.raises(ValueError, match="polygon geometries"):
        assign_parcels_to_hucs(invalid, hucs)


def write_registered_domain_inputs(path):
    """Create representative scope tables in a temporary GeoPackage.

    Registering the tables as GeoPackage attributes verifies their physical
    format without depending on shipped project data.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.

    Returns
    -------
    set
        Result of the fixture call to ``set``.
    """
    from basin_bmp_sim.config.annual.geopackage_schema import INPUT_VARIABLE_SPECS

    rows_by_table = {
        "input_hsg": [{"value": "B", "units": "classification"}],
        "input_selection_weight": [{"value": 1.0, "units": "relative_weight"}],
        "input_avg_rain_in": [{"mean": 0.6, "sd": 0.05, "units": "in/event"}],
        "input_curve_number": [
            {"land_cover": "cropland", "hsg": "B", "value": 78.0, "units": "dimensionless"},
            {"land_cover": "cropland", "hsg": "C", "value": 85.0, "units": "dimensionless"},
        ],
        "input_pollutant_load_rate": [
            {"pollutant": "TN", "mean": 25.0, "sd": 2.0, "units": "kg/ha/year"},
            {"pollutant": "TP", "mean": 1.3, "sd": 0.13, "units": "kg/ha/year"},
            {"pollutant": "TSS", "mean": 250.0, "sd": 25.0, "units": "kg/ha/year"},
        ],
    }
    with sqlite3.connect(path) as con:
        for table_name, rows in rows_by_table.items():
            spec = INPUT_VARIABLE_SPECS[table_name]
            keys = [key for key in spec.key_columns if key not in ("pid", "huc_id")]
            columns = keys + ["value", "mean", "sd", "sample_group", "units"]
            text_columns = {"pollutant", "land_cover", "hsg", "sample_group", "units"}
            definitions = ", ".join(
                f'"{column}" {"TEXT" if column in text_columns else "REAL"}'
                for column in columns
            )
            con.execute(
                f'CREATE TABLE "{table_name}" '
                f'(id INTEGER PRIMARY KEY AUTOINCREMENT, {definitions})'
            )
            names = ", ".join(f'"{column}"' for column in columns)
            placeholders = ", ".join("?" for _ in columns)
            con.executemany(
                f'INSERT INTO "{table_name}" ({names}) VALUES ({placeholders})',
                [[row.get(column) for column in columns] for row in rows],
            )
            con.execute(
                "INSERT INTO gpkg_contents (table_name, data_type, identifier) "
                "VALUES (?, 'attributes', ?)",
                (table_name, table_name),
            )
    return set(rows_by_table)


def test_synthetic_domain_tables_follow_registry_and_geopackage_format(inputs):
    """Generated domain tables use the registered model schema and GPKG format.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    from basin_bmp_sim.config.annual.geopackage_schema import INPUT_VARIABLE_SPECS

    _, paths, _, _ = inputs
    expected_tables = write_registered_domain_inputs(paths["domain"])
    with sqlite3.connect(paths["domain"]) as con:
        tables = {name for (name,) in con.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='attributes'"
        )}
        assert expected_tables.issubset(tables)
        for name in expected_tables:
            spec = INPUT_VARIABLE_SPECS[name]
            columns = {col[1]: col for col in con.execute(f'PRAGMA table_info("{name}")')}
            assert columns["id"][5] == 1
            assert "pid" not in columns and "huc_id" not in columns
            assert {key for key in spec.key_columns if key != "pid"}.issubset(columns)
            assert {"value", "mean", "sd", "sample_group", "units"}.issubset(columns)
            assert con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] > 0
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


def test_synthetic_domain_tables_resolve_at_expected_precedence(inputs):
    """Resolve generated defaults with the production reader and parcel overrides.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    """
    cfg, paths, parcels, _ = inputs
    write_registered_domain_inputs(paths["domain"])
    write_tables(paths["parcels"],
        input_land_cover=[{"pid": None, "value": "cropland"}],
        input_selection_weight=[{"pid": 1, "value": 3.0}],
        input_pollutant_load_rate=[{"pid": 1, "pollutant": "TN", "value": 30.0}],
    )
    tables = resolve(cfg, parcels)
    assert "input_selection_weight" not in tables
    assert set(tables["input_hsg"].value) == {"B"}
    assert set(tables["input_curve_number"].value) == {78.0, 85.0}
    rainfall = tables["input_avg_rain_in"]
    assert rainfall["sample_group"].nunique() == 1
    assert rainfall["mean"].eq(0.6).all()
    rate = tables["input_pollutant_load_rate"].set_index(["pid", "pollutant"])
    assert rate.loc[(1, "TN"), "value"] == 30.0
    assert rate.loc[(2, "TN"), "mean"] == 25.0


def test_scientific_configuration_rejects_physical_selection_settings(inputs):
    """Selection belongs to inventory generation and cannot be silently ignored.

    Parameters
    ----------
    inputs : tuple
        Scientific input files and their configuration.
    """
    cfg, _, _, _ = inputs
    cfg['bmp_sel'] = 'selection.csv'
    with pytest.raises(ValueError, match='bmp_sel'):
        input_config.load_and_validate_all(cfg, Logger())
