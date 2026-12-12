"""Small deterministic golden regression for the complete PLET scenario path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annual_input_fixtures import evaluate_payload
from basin_bmp_sim.common.columns import (
    COL_NDR_F_TO_S,
    COL_NDR_S_TO_O,
    COL_SDR_F_TO_S,
    COL_SDR_S_TO_O,
)
from basin_bmp_sim.common.units import INCH_OVER_HA_TO_LITERS, TON_PER_ACRE_TO_KG_PER_HA
from basin_bmp_sim.config.keys import (
    CFG_BMP_FAIL_RATE,
    CFG_BMP_FAIL_REDUCTION,
)


def _fixed_plet_tables() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Return fixed PLET/RUSLE and concentration tables for the golden case.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Fixture values in the order ``plet``, ``hydrology``, ``rusle``,
        ``runoff_concentrations``, ``groundwater_concentrations``.
    """
    plet = pd.DataFrame(
        [
            {"pid": None, "parameter": "avg_rain_in", "value": 1.28},
            {"pid": None, "parameter": "annual_precip_in", "value": 40.0},
            {"pid": None, "parameter": "rain_days", "value": 100.0},
            {"pid": None, "parameter": "rain_correction_fraction", "value": 0.80},
            {"pid": None, "parameter": "runoff_day_fraction", "value": 0.25},
            {"pid": None, "parameter": "ia_ratio", "value": 0.20},
            {"pid": None, "parameter": "land_cover", "value": "cropland"},
            {"pid": None, "parameter": "hsg", "value": "B"},
        ]
    )
    hydrology = pd.DataFrame(
        [
            {
                "land_cover": "cropland",
                "hsg": "B",
                "parameter": "cn",
                "value": 80.0,
            },
            {
                "land_cover": "cropland",
                "hsg": "B",
                "parameter": "infiltration_fraction",
                "value": 0.30,
            },
        ]
    )
    rusle = pd.DataFrame(
        [
            {"pid": None, "parameter": "r", "value": 100.0},
            {"pid": None, "parameter": "k", "value": 0.20},
            {"pid": None, "parameter": "ls", "value": 1.5},
            {"pid": None, "parameter": "c", "value": 0.10},
            {"pid": None, "parameter": "p", "value": 0.50},
            {"pid": None, "parameter": "sdr", "value": 0.40},
            {"pid": None, "parameter": "sediment_n_pct", "value": 1.0},
            {"pid": None, "parameter": "sediment_p_pct", "value": 0.50},
            {"pid": None, "parameter": "enrichment_ratio", "value": 2.0},
        ]
    )
    runoff_concentrations = pd.DataFrame(
        [
            {"pid": None, "pollutant": "TN", "value": 2.0},
            {"pid": None, "pollutant": "TP", "value": 0.2},
        ]
    )
    groundwater_concentrations = pd.DataFrame(
        [
            {"pid": None, "pollutant": "TN", "value": 3.0},
            {"pid": None, "pollutant": "TP", "value": 0.3},
        ]
    )
    return plet, hydrology, rusle, runoff_concentrations, groundwater_concentrations


def _shared_payload() -> dict:
    """Build prepared parcel, pathway and BMP inputs for annual regression.

    Returns
    -------
    dict
        Synthetic field values used by the regression.
    """
    plet, hydrology, rusle, runoff_concentrations, groundwater_concentrations = (
        _fixed_plet_tables()
    )
    delivery = {
        ("P1", "O1"): {
            COL_SDR_F_TO_S: 1.0,
            COL_SDR_S_TO_O: 1.0,
            COL_NDR_F_TO_S: 1.0,
            COL_NDR_S_TO_O: 1.0,
        }
    }
    return {
        "parcel_ids": ["P1"],
        "pid_to_index": {"P1": 0},
        "pollutants": ["TN", "TP", "TSS"],
        "parcel_area_ha": np.asarray([1.0]),
        "parcel_perim_m": np.asarray([100.0]),
        "parcel_out_oids": [["O1"]],
        "parcel_up_idxs": [[]],
        "outlet_oids": ["O1"],
        "outlet_target_map": {},
        "outlet_mean_map": {},
        "delivery_coeffs": delivery,
        "bmp_efficiency_stats": {
            340: [
                {
                    "surface": {"value": 0.50},
                    "subsurface": {"value": 0.0},
                },
                {
                    "surface": {"value": 0.25},
                    "subsurface": {"value": 0.10},
                },
                {
                    "surface": {"value": 0.40},
                    "subsurface": {"value": 0.0},
                },
            ]
        },
        "pollutant_load_rate_stats": None,
        "load_generation": {
            "mode": "plet_rusle",
            "_hydrology_lookup_table": hydrology,
        },
        "load_generation_mode": "plet_rusle",
        "plet_inputs": plet,
        "rusle_inputs": rusle,
        "pollutant_concentrations": runoff_concentrations,
        "groundwater_concentrations": groundwater_concentrations,
        "pathway_names": ["surface", "subsurface"],
        "pollutant_load_rate_pathway_fractions": {},
        "pollutant_load_rate_is_aggregate": False,
        "groundwater_loads": True,
        "bmp_cps": [340],
    }


def _config() -> dict:
    """Build scientific response settings for the selected regression case.

    Returns
    -------
    dict
        BMP failure probability and reduced performance when failure occurs.
    """
    return {CFG_BMP_FAIL_RATE: 0.0, CFG_BMP_FAIL_REDUCTION: 0.5}


def test_deterministic_plet_scenario_matches_golden_reference(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Exercise PLET, RUSLE, BMP, cost, routing, summary, and output logic.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    values, impacts, diagnostics = evaluate_payload(_shared_payload(), _config(), 12345)
    tables = {name: pd.DataFrame(rows) for name, rows in diagnostics["tables"].items()}

    runoff_days = 100.0 * 0.25
    event_rainfall = 40.0 * 0.80 / runoff_days
    retention = (1000.0 / 80.0) - 10.0
    initial_abstraction = 0.20 * retention
    event_runoff = (
        (event_rainfall - initial_abstraction) ** 2
        / (event_rainfall - initial_abstraction + retention)
    )
    annual_runoff = event_runoff * runoff_days
    annual_infiltration = 40.0 * 0.80 * 0.30
    runoff_l_ha = annual_runoff * INCH_OVER_HA_TO_LITERS
    infiltration_l_ha = annual_infiltration * INCH_OVER_HA_TO_LITERS

    sediment = (
        100.0
        * 0.20
        * 1.5
        * 0.10
        * 0.50
        * 0.40
        * TON_PER_ACRE_TO_KG_PER_HA
    )
    surface = {
        "TN": 2.0 * runoff_l_ha / 1_000_000.0 + sediment * 0.01 * 2.0,
        "TP": 0.2 * runoff_l_ha / 1_000_000.0 + sediment * 0.005 * 2.0,
        "TSS": sediment,
    }
    subsurface = {
        "TN": 3.0 * infiltration_l_ha / 1_000_000.0,
        "TP": 0.3 * infiltration_l_ha / 1_000_000.0,
        "TSS": 0.0,
    }
    efficiencies = {
        "TN": (0.50, 0.0),
        "TP": (0.25, 0.10),
        "TSS": (0.40, 0.0),
    }
    baseline = {pol: surface[pol] + subsurface[pol] for pol in surface}
    removed = {
        pol: surface[pol] * efficiencies[pol][0]
        + subsurface[pol] * efficiencies[pol][1]
        for pol in surface
    }
    final = {pol: baseline[pol] - removed[pol] for pol in surface}

    bmps = tables["bmps"]
    parcels = tables["parcels"]
    parameters = tables["load_parameters"]
    metrics = tables["bmp_summary"]

    # Deterministic management decisions and cost.
    assert bmps["cps"].astype(int).tolist() == [340]
    assert bmps["pid"].astype(str).tolist() == ["P1"]
    assert float(bmps.loc[0, "cost_usd"]) == pytest.approx(50.0)

    for pol in ("TN", "TP", "TSS"):
        assert float(bmps.loc[0, f"baseline_mass_{pol}_kg"]) == pytest.approx(
            baseline[pol]
        )
        assert float(bmps.loc[0, f"removed_mass_{pol}_kg"]) == pytest.approx(
            removed[pol]
        )
        assert float(parcels.loc[0, f"baseline_load_rate_{pol}_kg_ha_yr"]) == pytest.approx(
            baseline[pol]
        )
        assert float(parcels.loc[0, f"final_load_rate_{pol}_kg_ha_yr"]) == pytest.approx(
            final[pol]
        )

        label = pol.lower()
        assert float(
            parameters.loc[0, f"initial_surface_{label}_load_rate_kg_ha_yr"]
        ) == pytest.approx(surface[pol])
        assert float(
            parameters.loc[0, f"initial_subsurface_{label}_load_rate_kg_ha_yr"]
        ) == pytest.approx(subsurface[pol])
        assert float(
            parameters.loc[0, f"final_surface_{label}_load_rate_kg_ha_yr"]
        ) == pytest.approx(surface[pol] * (1.0 - efficiencies[pol][0]))
        assert float(
            parameters.loc[0, f"final_subsurface_{label}_load_rate_kg_ha_yr"]
        ) == pytest.approx(subsurface[pol] * (1.0 - efficiencies[pol][1]))

    assert float(parameters.loc[0, "initial_annual_runoff_in"]) == pytest.approx(
        annual_runoff
    )
    assert float(parameters.loc[0, "initial_annual_infiltration_in"]) == pytest.approx(
        annual_infiltration
    )
    assert float(parameters.loc[0, "initial_sediment_load_rate_kg_ha_yr"]) == pytest.approx(
        sediment
    )

    rollup = metrics[metrics["cps"].astype(int) == 0].iloc[0]
    assert int(rollup["bmp_count"]) == 1
    assert float(rollup["total_cost_usd"]) == pytest.approx(50.0)
    for pol in ("TN", "TP", "TSS"):
        assert float(rollup[f"removed_mass_{pol}_kg_total"]) == pytest.approx(
            removed[pol]
        )

        result = values[f"{pol}_export"]["O1"]
        assert result["baseline"] == pytest.approx(baseline[pol])
        assert result["scenario"] == pytest.approx(final[pol])
        assert impacts[0]["changes"][f"{pol}_export"]["O1"] == pytest.approx(-removed[pol])
        assert diagnostics["sequence"][0]["scenario"][f"{pol}_export"]["O1"] == result["scenario"]


def test_afo_integrated_scenario_keeps_feedlot_and_field_bmps_separate(
    tmp_path: Path, monkeypatch,
) -> None:
    """End-to-end scenario with PLET, manure assignment, source-specific BMP, outputs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    from shapely.geometry import box

    base = _shared_payload()
    base["afo_inputs"] = {
        "operations": [{"afo_id": "TEST", "pid": "P1", "feedlot_area_ha": 0.2,
                        "paved_pct": 25., "allocation": "explicit", "manure_months": 6.}],
        "animals": [{"afo_id": "TEST", "species": "beef_steer", "count": 20,
                     "factor_tn": 1., "factor_tp": 1.}],
        "fields": [{"afo_id": "TEST", "pid": "P1"}],
        "manure_concentration_increments": [
            {"land_cover": "cropland", "pollutant": "TN", "statistics": {"value": 3.}},
            {"land_cover": "cropland", "pollutant": "TP", "statistics": {"value": 0.3}},
        ],
        "geometry": {"P1": box(0, 0, 100, 100)},
        "area_ha": {"P1": 1.0},
    }
    base["feedlot_bmp_cps"] = {340}
    _, _, diagnostics = evaluate_payload(base, _config(), 123)
    tables = {name: pd.DataFrame(rows) for name, rows in diagnostics["tables"].items()}

    allocations = tables["afo_manure_assignments"]
    components = tables["afo_load_components"]
    assert allocations["receiving_pid"].tolist() == ["P1"]
    tn = components[components.pollutant == "TN"].iloc[0]
    assert tn["baseline_direct_feedlot_surface_kg_yr"] > 0
    assert tn["final_direct_feedlot_surface_kg_yr"] == pytest.approx(
        tn["baseline_direct_feedlot_surface_kg_yr"] * 0.5
    )
    assert tn["baseline_manure_field_surface_kg_yr"] > 0
    assert tn["final_manure_field_surface_kg_yr"] == pytest.approx(
        tn["baseline_manure_field_surface_kg_yr"]
    )
    assert tn["baseline_manure_field_subsurface_kg_yr"] == 0
    assert tn["baseline_direct_feedlot_subsurface_kg_yr"] == 0

    # The very same BMP efficiency can instead be applied to the field source
    # without altering feedlot loads when CPS is not flagged as feedlot-only.
    base["feedlot_bmp_cps"] = set()
    _, _, diagnostics = evaluate_payload(base, _config(), 123)
    tables = {name: pd.DataFrame(rows) for name, rows in diagnostics["tables"].items()}
    tn = tables["afo_load_components"]
    tn = tn[tn.pollutant == "TN"].iloc[0]
    assert tn["final_direct_feedlot_surface_kg_yr"] == pytest.approx(tn["baseline_direct_feedlot_surface_kg_yr"])
    assert tn["final_manure_field_surface_kg_yr"] == pytest.approx(tn["baseline_manure_field_surface_kg_yr"] * .5)


def _single_mass_afo_payload(*, statistical: bool) -> dict:
    """Add one mass-based AFO and its hydrology to the annual fixture.

    Parameters
    ----------
    statistical : bool
        Whether the fixture selects the statistical formulation.

    Returns
    -------
    dict
        Constructed or selected ``payload`` fixture value.
    """
    from shapely.geometry import box
    from basin_bmp_sim.config.annual.afo import reference_excretion_factors
    payload = _shared_payload()
    payload["afo_inputs"] = {
        "method": "mass_based",
        "excretion_factors": reference_excretion_factors(),
        "operations": [{"afo_id": "demo", "pid": "P1", "feedlot_area_ha": .2,
                        "paved_pct": 30., "allocation": "explicit", "manure_months": 12.}],
        "animals": [{"afo_id": "demo", "species": "beef_finishing", "count": 10.,
                     "factor_tn": 1., "factor_tp": 1.}],
        "fields": [{"afo_id": "demo", "pid": "P1"}],
        "management": [{"afo_id": "demo", "tn_surface_export_fraction": .2,
                         "tp_surface_export_fraction": .04}],
        "eligible": {"P1": True},
        "hydrology": {"P1": {"annual_precip_mm": 1000., "annual_runoff_mm": 200.,
                              "rain_days": 120.}},
        "surface_pathway": "surface",
        "geometry": {"P1": box(0,0,100,100)}, "area_ha": {"P1": 1.},
    }
    payload["feedlot_bmp_cps"] = {340}
    if statistical:
        payload["load_generation_mode"] = "statistical"
        payload["load_generation"] = {"mode": "statistical"}
        payload["pollutant_load_rate_is_aggregate"] = False
        payload["pollutant_load_rate_stats"] = [[
            {"surface": {"value": 3.}, "subsurface": {"value": 2.}},
            {"surface": {"value": 1.}, "subsurface": {"value": .5}},
            {"surface": {"value": .8}, "subsurface": {"value": 0.}},
        ]]
    return payload


@pytest.mark.parametrize("statistical", [False, True])
def test_mass_based_integrated_baseline_bmp_and_outputs(tmp_path, monkeypatch, statistical):
    """Both modes conserve nutrient masses and omit wet-manure accounting.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    statistical : bool
        Whether the fixture selects the statistical formulation.
    """
    payload = _single_mass_afo_payload(statistical=statistical)
    _, _, diagnostics = evaluate_payload(payload, _config(), 1234)
    tables = {name: pd.DataFrame(rows) for name, rows in diagnostics["tables"].items()}
    ledger = tables["afo_mass_ledger"]
    budget = tables["afo_operation_budgets"]
    assert not {
        "animal_manure_produced_kg", "operation_available_manure_kg", "manure_applied_kg",
    }.intersection(ledger.columns)
    assert set(budget.columns) >= {
        "tn_unexplained_kg", "tp_unexplained_kg",
        "final_tn_direct_runoff_kg", "final_tp_direct_runoff_kg",
        "realization_id", "afo_id", "receiver_count",
        "tn_produced_kg", "tp_produced_kg", "tn_available_kg", "tp_available_kg",
        "tn_applied_kg", "tp_applied_kg", "tn_exported_kg", "tp_exported_kg",
        "final_tn_available_kg", "final_tp_available_kg",
        "final_tn_applied_kg", "final_tp_applied_kg",
        "final_tn_exported_kg", "final_tp_exported_kg",
    }
    assert len(budget) == 1
    assert budget.iloc[0].tn_available_kg == pytest.approx(budget.iloc[0].tn_applied_kg)
    assert budget.iloc[0].tp_available_kg == pytest.approx(budget.iloc[0].tp_applied_kg)
    assert len(ledger)==1
    assert ledger.iloc[0].tn_applied_kg>ledger.iloc[0].tn_exported_kg>0
    assert ledger.iloc[0].tp_applied_kg>ledger.iloc[0].tp_exported_kg>0
    source = tables["afo_load_components"]
    tn = source[source.pollutant=="TN"].iloc[0]
    assert tn.baseline_manure_field_surface_kg_yr>0
    assert tn.baseline_manure_field_subsurface_kg_yr==0
    assert tn.final_manure_field_surface_kg_yr==pytest.approx(tn.baseline_manure_field_surface_kg_yr)
    assert tn.final_direct_feedlot_surface_kg_yr==pytest.approx(.5*tn.baseline_direct_feedlot_surface_kg_yr)
    assert "parcels" in tables


def test_merge_accounting_includes_induced_manure_receiving_parcels():
    """Feedlot treatment and manure transfer use their own outlet memberships."""
    from collections import defaultdict
    from types import SimpleNamespace
    from basin_bmp_sim.science.routing.outlet_delivery import _accumulate_delivered_bmp_reductions
    from basin_bmp_sim.science.accounting.bmp_mass import _removed_mass_by_parcel_kg

    ratios = {
        ("P1", "O1"): dict(ndr_f_to_s=0.5, ndr_s_to_o=1.0,
                           sdr_f_to_s=0.5, sdr_s_to_o=1.0),
        ("P2", "O2"): dict(ndr_f_to_s=0.2, ndr_s_to_o=1.0,
                           sdr_f_to_s=0.2, sdr_s_to_o=1.0),
    }
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['P1', 'P2'],
            pid_to_index={'P1': 0, 'P2': 1},
            parcel_area_ha=np.asarray([1.0, 1.0]),
            pollutants=['TN'],
            parcel_out_oids=[['O1'], ['O2']],
            delivery_coeffs=ratios,
        ),
    )
    before = np.asarray([[10.0], [10.0]])
    after = np.asarray([[8.0], [11.0]])  # 2 kg removed, 1 kg induced
    changes = _removed_mass_by_parcel_kg(
        ctx, before, after, 0, {"cps": 340}, np.asarray([1.0]),
        extra_parcel_indices=(1,),
    )
    cumulative = defaultdict(lambda: defaultdict(float))
    _accumulate_delivered_bmp_reductions(ctx, changes, cumulative)
    assert cumulative["TN"]["O1"] == pytest.approx(1.0)
    assert cumulative["TN"]["O2"] == pytest.approx(-0.2)


def test_merge_wetland_reductions_use_upstream_parcel_delivery_factors():
    """An upstream wetland change cannot be delivered using host-only factors."""
    from collections import defaultdict
    from types import SimpleNamespace
    from basin_bmp_sim.science.routing.outlet_delivery import _accumulate_delivered_bmp_reductions
    from basin_bmp_sim.science.accounting.bmp_mass import _removed_mass_by_parcel_kg

    coeffs = {
        ("P1", "O1"): .1,
        ("P2", "O1"): .2,
        ("P3", "O1"): 1.,
    }
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['P1', 'P2', 'P3'],
            pid_to_index={'P1': 0, 'P2': 1, 'P3': 2},
            parcel_area_ha=np.ones(3),
            pollutants=['TN'],
            parcel_out_oids=[['O1']] * 3,
            delivery_coeffs={key: dict(ndr_f_to_s=value, ndr_s_to_o=1.0, sdr_f_to_s=value, sdr_s_to_o=1.0) for key, value in coeffs.items()},
        ),
    )
    before = np.asarray([[10.0], [10.0], [10.0]])
    after = np.asarray([[5.0], [5.8], [6.8]])
    changes = _removed_mass_by_parcel_kg(
        ctx, before, after, 2,
        {"cps": 656, "impacted_pids": "P1,P2,P3"},
        np.asarray([12.4]),
    )
    cumul = defaultdict(lambda: defaultdict(float))
    _accumulate_delivered_bmp_reductions(ctx, changes, cumul)
    assert cumul["TN"]["O1"] == pytest.approx(4.54)
