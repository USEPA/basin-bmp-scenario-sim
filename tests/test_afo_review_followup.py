"""PR #20 review follow-up: climate, sediment caveat, schema, and identifiers."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.afo.feedlot import STAT_FEEDLOT_RAIN_DAYS, STAT_FEEDLOT_RAIN_CORRECTION, STAT_FEEDLOT_RUNOFF_DAY_FRACTION, _feedlot_runoff_kg
from basin_bmp_sim.config.annual.afo import load_afo_inputs
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance
from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in
from test_afo import _ctx, _package, _parcels
from test_afo_mass import _mass_package, _load


def test_statistical_feedlot_uses_plet_cn_with_annual_precip(tmp_path):
    """Verify statistical feedlot uses PLET cn with annual precip.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inputs = _load(_mass_package(tmp_path), mode="statistical")
    ctx = _ctx(inputs)
    ctx.inputs.parcel_ids = ["1", "2", "3", "4"]
    response = AnnualResponseState(np.zeros((4, 2, 2)))
    initialize_mass_balance(ctx, response_state=response)
    op = inputs["operations"][0]
    animals = [dict(a, count=a["count"]) for a in inputs["animals"]]
    expected = _feedlot_runoff_kg(
        op, animals,
        {"annual_precip_in": 1000 / 25.4,
         "rain_days": STAT_FEEDLOT_RAIN_DAYS,
         "rain_correction_fraction": STAT_FEEDLOT_RAIN_CORRECTION,
         "runoff_day_fraction": STAT_FEEDLOT_RUNOFF_DAY_FRACTION},
        ["TN", "TP"],
    )
    direct = response.afo.operations["A1"]["direct"]["TN"]
    assert direct.demand_kg == pytest.approx(expected["TN"])
    assert response.afo.feedlot_pathway_rates[0, 0, 0] == pytest.approx(
        min(expected["TN"], direct.supply_kg) / inputs["area_ha"]["1"])
    # With zero initial abstraction, CN-based runoff cannot exceed annual P.
    for paved, cn in ((0, 91), (30, 92), (50, 93), (100, 94)):
        forcing = {"annual_precip_in": 1000 / 25.4,
                   "rain_days": STAT_FEEDLOT_RAIN_DAYS,
                   "rain_correction_fraction": STAT_FEEDLOT_RAIN_CORRECTION,
                   "runoff_day_fraction": STAT_FEEDLOT_RUNOFF_DAY_FRACTION,
                   "cn": cn}
        assert 0 <= plet_annual_surface_runoff_in(forcing)[3] <= 1000 / 25.4


def test_obsolete_statistical_feedlot_runoff_input_fails_early(tmp_path):
    """Verify obsolete statistical feedlot runoff input fails early.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('ALTER TABLE afo_hydrology ADD COLUMN feedlot_runoff_mm REAL')
    with pytest.raises(ValueError, match="no longer accepts feedlot_runoff_mm"):
        _load(path, mode="statistical")


def test_statistical_rain_days_and_precipitation_distribution(tmp_path):
    """Verify statistical rain days and precipitation distribution.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('ALTER TABLE afo_hydrology ADD COLUMN rain_days_value REAL')
        con.execute('ALTER TABLE afo_hydrology ADD COLUMN annual_precip_mm_value REAL')
        con.execute('UPDATE afo_hydrology SET rain_days_value=80, '
                    'annual_precip_mm=NULL, annual_precip_mm_value=1200')
    inputs = _load(path, mode="statistical")
    ctx = _ctx(inputs)
    ctx.inputs.parcel_ids = ["1", "2", "3", "4"]
    response = AnnualResponseState(np.zeros((4, 2, 2)))
    initialize_mass_balance(ctx, response_state=response)
    animals = [dict(a, count=a["count"]) for a in inputs["animals"]]
    expected = _feedlot_runoff_kg(
        inputs["operations"][0], animals,
        {"annual_precip_in": 1200 / 25.4, "rain_days": 80,
         "rain_correction_fraction": STAT_FEEDLOT_RAIN_CORRECTION,
         "runoff_day_fraction": STAT_FEEDLOT_RUNOFF_DAY_FRACTION}, ["TN", "TP"])
    direct = response.afo.operations["A1"]["direct"]["TP"]
    assert direct.demand_kg == pytest.approx(expected["TP"])
    assert response.afo.feedlot_pathway_rates[0, 1, 0] == pytest.approx(
        min(expected["TP"], direct.supply_kg) / inputs["area_ha"]["1"])


def test_no_feedlot_sediment_source_displaces_background_tss(tmp_path):
    """Explicit regression documenting the known TSS limitation (not a fix).

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inputs = _load(_mass_package(tmp_path), mode="statistical")
    ctx = _ctx(inputs)
    ctx.inputs.pollutants = ["TN", "TP", "TSS"]
    ctx.inputs.parcel_ids = ["1", "2", "3", "4"]
    response = AnnualResponseState(np.ones((4, 3, 2)))
    response.pathway_load_rates[:, 2, :] = [6, 4]
    initialize_mass_balance(ctx, response_state=response)
    assert np.all(response.afo.feedlot_pathway_rates[:, 2, :] == 0)
    assert response.pathway_load_rates[0, 2, 0] == pytest.approx(6 * 0.8)
    assert response.pathway_load_rates[0, 2, 1] == pytest.approx(4 * 0.8)
    assert response.pathway_load_rates[2, 2, 0] == pytest.approx(6)


def test_missing_landcover_pollutant_increment_rejected_on_input(tmp_path):
    """Verify missing landcover pollutant increment rejected on input.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(path) as con:
        con.execute("DELETE FROM afo_manure_concentration_increments "
                    "WHERE land_cover='pastureland' AND pollutant='TP'")
    with pytest.raises(ValueError, match="missing required.*combinations.*pastureland.*TP"):
        load_afo_inputs(path, _parcels(), ["TN", "TP"])


def test_whitespace_ids_consistent_across_all_mass_tables(tmp_path):
    """Verify whitespace ids consistent across all mass tables.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        for table in ("afo_animals", "afo_manure_management", "afo_manure_fields"):
            con.execute(f"UPDATE {table} SET afo_id=' A1 '")
    inputs = _load(path, mode="statistical")
    assert {r["afo_id"] for r in inputs["management"]} == {"A1"}
    assert {r["afo_id"] for r in inputs["fields"]} == {"A1"}
    assert {r["afo_id"] for r in inputs["animals"]} == {"A1"}


def test_canonical_receiving_pid_duplicates_rejected(tmp_path):
    """Verify canonical receiving PID duplicates rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(path) as con:
        con.execute("DROP TABLE afo_manure_fields")
        pd.DataFrame([{"afo_id": "A1", "pid": "1"},
                      {"afo_id": " A1 ", "pid": "1.0"}]).to_sql(
            "afo_manure_fields", con, index=False, dtype={"pid": "TEXT"})
    with pytest.raises(ValueError, match="Duplicate operation-to-receiving-parcel"):
        load_afo_inputs(path, _parcels(), ["TN", "TP"])
