"""Dimension checks for fixed delivery ratios and AFO manure increments."""

import sqlite3

import pandas as pd
import pytest

from basin_bmp_sim.config.annual.afo import load_afo_inputs
from basin_bmp_sim.config.annual.delivery import _load_delivery_ratios
from basin_bmp_sim.science.afo.concentration_increment import initialize_concentration_increment_baseline
from basin_bmp_sim.science.annual.state import AnnualResponseState
from test_afo import _ctx, _package, _parcels, _state
from test_input_scopes import Logger, inputs, resolve, write_tables


@pytest.mark.parametrize("ratio", ["ndr_f_to_s", "ndr_s_to_o", "sdr_f_to_s", "sdr_s_to_o"])
def test_percent_delivery_matches_fraction_on_one_hundred_kg(tmp_path, ratio):
    """Read percent defaults and equivalent unitless parcel overrides.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary package directory.
    ratio : str
        Nutrient or sediment delivery factor.
    """
    path = tmp_path / "parcels.gpkg"
    write_tables(path, parcel_outlets=[{"pid": pid, "oid": "A"} for pid in range(1, 5)],
                 **{"input_" + ratio: [
                     {"pid": None, "oid": None, "value": .5, "units": "%"},
                     {"pid": 2, "oid": "A", "value": .005, "units": "fraction"},
                     {"pid": 3, "oid": "A", "value": .005},
                     {"pid": 4, "oid": "A", "value": 100., "units": "percent"},
                 ]})
    table = _load_delivery_ratios({"parcels": str(path)}, Logger())
    assert (100. * table.set_index("pid")[ratio]).to_dict() == pytest.approx(
        {1: .5, 2: .5, 3: .5, 4: 100.}
    )


def test_percent_delivery_converts_once_before_scope_precedence(inputs):
    """Resolve mixed parcel, HUC and domain units without a second conversion.

    Parameters
    ----------
    inputs : tuple
        Synthetic parcel, domain and HUC packages.
    """
    cfg, paths, parcels, _ = inputs
    write_tables(paths["domain"], input_ndr_f_to_s=[{"oid": None, "value": .5, "unit": "%"}])
    write_tables(paths["huc_parameters"], input_ndr_f_to_s=[
        {"huc_id": "05090202", "oid": None, "value": 25., "units": "pct"},
    ])
    write_tables(paths["parcels"], input_ndr_f_to_s=[
        {"pid": 1, "oid": "A", "value": .7, "units": "unitless"},
    ])
    tables = resolve(cfg, parcels)
    ratios = _load_delivery_ratios(cfg, Logger(), input_tables=tables)
    assert ratios.set_index("pid").ndr_f_to_s.to_dict() == pytest.approx(
        {1: .7, 2: .25, 3: .005, 4: .005, 5: .005}
    )
    assert ratios.ndr_s_to_o.eq(1.).all()
    # Even a fully overridden domain input must be dimensionally valid.
    write_tables(paths["domain"], input_ndr_f_to_s=[{"oid": None, "value": .5, "unit": "mg/L"}])
    write_tables(paths["parcels"], input_ndr_f_to_s=[
        {"pid": pid, "oid": "A", "value": .2} for pid in parcels.pid
    ])
    with pytest.raises(ValueError, match="input_ndr_f_to_s.*mg/L"):
        resolve(cfg, parcels)


@pytest.mark.parametrize("row", [
    {"value": .5, "units": "mg/L"}, {"value": .5, "unit": "kg/ha/yr"},
    {"value": .5, "units": "fraction", "unit": "%"},
    {"value": 101., "units": "%"}, {"value": -.5, "units": "pct"}, {"value": 2.},
])
def test_delivery_rejects_invalid_dimensions_and_normalized_bounds(tmp_path, row):
    """Reject incompatible units and converted values outside the unit interval.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary package directory.
    row : dict
        Invalid fixed ratio.
    """
    path = tmp_path / "parcels.gpkg"
    write_tables(path, parcel_outlets=[{"pid": 1, "oid": "A"}],
                 input_sdr_s_to_o=[dict(row, pid=1, oid="A")])
    with pytest.raises(ValueError, match="input_sdr_s_to_o"):
        _load_delivery_ratios({"parcels": str(path)}, Logger())


@pytest.mark.parametrize("units,value,mg_l", [
    ("mg/L", 8., 8.), ("µg/L", 8000., 8.), ("ug/L", 8., .008), ("g/L", .008, 8.),
])
def test_manure_increment_dimensions_control_concentration_and_mass(tmp_path, units, value, mg_l):
    """Reconcile six months of exposure at a non-feedlot receiving field.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary package directory.
    units : str
        Concentration label for the exported row.
    value : float
        Increment in the stated units.
    mg_l : float
        Equivalent annual concentration increment in mg/L.
    """
    path = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE afo_manure_concentration_increments ADD COLUMN units TEXT")
        db.execute("UPDATE afo_manure_concentration_increments SET units=?, value=? WHERE pollutant='TN'",
                   (units, value))
    data = load_afo_inputs(path, _parcels(), ["TN", "TP"])
    state = _state()
    response = AnnualResponseState(state.pathway_load_rates)
    initialize_concentration_increment_baseline(_ctx(data), state, response_state=response)
    # CN 80, 30 one-inch events, zero abstraction. Parcel 3 starts at
    # 2 mg/L and 3 kg/ha/yr, with half a year of manure application.
    runoff = 30. / (1. + 2.5)
    assert state.concentrations[2]["TN"] == pytest.approx(2. + mg_l / 2)
    assert state.pathway_load_rates[2, 0, 0] == pytest.approx(3. + .254 * runoff * mg_l / 2)


@pytest.mark.parametrize("unit", ["kg/ha/yr", "kg/yr", "fraction", "%"])
def test_incompatible_manure_increment_is_rejected_before_sampling(tmp_path, unit):
    """Reject mass rates and fractions including those on aliased distributions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary package directory.
    unit : str
        Dimensionally incompatible label.
    """
    path = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(path) as db:
        rows = pd.read_sql_query("SELECT * FROM afo_manure_concentration_increments", db)
        rows = rows.rename(columns={"value": "average"}).assign(std=0., unit=unit)
        rows.to_sql("afo_manure_concentration_increments", db, index=False, if_exists="replace")
    with pytest.raises(ValueError, match="afo_manure_concentration_increments row 0.*mg/L"):
        load_afo_inputs(path, _parcels(), ["TN", "TP"])


def test_manure_unit_scales_must_agree_even_for_zero(tmp_path):
    """Compare concentration scales when both unit columns have labels.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated package with a zero increment for every cover and pollutant.
    """
    path = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(path) as db:
        table = "afo_manure_concentration_increments"
        db.execute(f"ALTER TABLE {table} ADD COLUMN unit TEXT")
        db.execute(f"ALTER TABLE {table} ADD COLUMN units TEXT")
        db.execute(f"UPDATE {table} SET value=0, unit='ug/L', units='mg/L'")
    with pytest.raises(ValueError, match="row 0.*Conflicting unit"):
        load_afo_inputs(path, _parcels(), ["TN", "TP"])
    with sqlite3.connect(path) as db:
        db.execute(f"UPDATE {table} SET unit='mg/l'")
    load_afo_inputs(path, _parcels(), ["TN", "TP"])
