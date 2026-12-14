"""Independent two-acre mass and outlet checks for both annual formulations.

The arithmetic and intermediate masses are in docs/bundled_models/independent_checks.md.
No production conversion, hydrology, sediment, treatment or routing function
provides the expected values.
"""
import pandas as pd
import pytest

from annual_input_fixtures import evaluate_payload, fixed_inventory


_AREA_HA = .80937128448
# Pre-BMP parcel mass in kg/year, in surface and groundwater order.
_SOURCE = {
    "TN": (2.73948085816064, .41116061251584),
    "TP": (.68487021454016, .10279015312896),
    "TSS": (453.59237, 0.),
}
# Independent outlet states in kg/year. Columns are untreated, full-host
# practice only, and that practice followed by treatment of a quarter field.
_EXPORT = {
    1.: {
        "TN": (1.890384882405888, 1.0438709882067456, .9616865624619264),
        "TP": (.472596220601472, .3575308700449728, .29095862338616832),
        "TSS": (158.7573295, 95.2543977, 80.966238045),
    },
    .5: {
        "TN": (1.890384882405888, 1.4671279353063168, 1.4054896159977024),
        "TP": (.472596220601472, .4150635453232224, .37633252492538208),
        "TSS": (158.7573295, 127.0058636, 117.48042383),
    },
}


def _two_acres(mode, *, rainfall=2., delivery=.25):
    """Supply one source and one outlet with distinct transport factors.

    Parameters
    ----------
    mode : str
        Annual formulation. Statistical inputs specify the hand-derived
        pathway masses, converted to rates for the same area.
    rainfall : float, optional
        PLET event rainfall in inches.
    delivery : float, optional
        Fraction of eroded soil retained in the PLET source load.

    Returns
    -------
    dict
        Prepared-input fixture with explicit deterministic rates or forcing.
    """
    names = ("surface", "subsurface")
    efficiencies = {
        340: ((.50, .10), (.25, .20), (.40, 0.)),
        393: ((.40, 0.), (.80, .40), (.60, 0.)),
    }
    payload = dict(
        parcel_ids=["field"], pid_to_index={"field": 0}, pollutants=list(_SOURCE),
        parcel_area_ha=[_AREA_HA], parcel_perim_m=[360.], parcel_up_idxs=[[]],
        parcel_out_oids=[["out"]], outlet_oids=["out"], outlet_target_map={}, outlet_mean_map={},
        delivery_coeffs={("field", "out"): dict(ndr_f_to_s=.8, ndr_s_to_o=.75,
                                               sdr_f_to_s=.5, sdr_s_to_o=.7)},
        bmp_cps=[340, 393], pathway_names=names, load_generation_mode=mode,
        bmp_efficiency_stats={
            code: [{path: {"value": e} for path, e in zip(names, pair)} for pair in pairs]
            for code, pairs in efficiencies.items()
        },
        pollutant_load_rate_is_aggregate=False, pollutant_load_rate_pathway_fractions={},
        pollutant_load_rate_stats=None, load_generation={"mode": mode},
    )
    if mode == "statistical":
        payload["pollutant_load_rate_stats"] = [[
            {path: {"value": mass / _AREA_HA} for path, mass in zip(names, pair)}
            for pair in _SOURCE.values()
        ]]
        return payload

    forcing = dict(avg_rain_in=rainfall, rain_days=4., runoff_day_fraction=.5,
                   ia_ratio=.2, land_cover="cropland", hsg="B")
    erosion = dict(r=100., k=.2, ls=1., c=.1, p=.5, sdr=delivery,
                   sediment_n_pct=.2, sediment_p_pct=.05, enrichment_ratio=2.)
    payload.update(
        groundwater_loads=True,
        plet_inputs=pd.DataFrame([dict(pid=None, parameter=k, value=v) for k, v in forcing.items()]),
        rusle_inputs=pd.DataFrame([dict(pid=None, parameter=k, value=v) for k, v in erosion.items()]),
        pollutant_concentrations=pd.DataFrame([
            dict(pid=None, pollutant=pol, value=value)
            for pol, value in (("TN", 4.), ("TP", 1.), ("TSS", 999.))
        ]),
        groundwater_concentrations=pd.DataFrame([
            dict(pid=None, pollutant=pol, value=value) for pol, value in (("TN", 2.), ("TP", .5))
        ]),
    )
    payload["load_generation"]["_hydrology_lookup_table"] = pd.DataFrame([
        dict(land_cover="cropland", hsg="B", parameter=key, value=value)
        for key, value in (("cn", 80.), ("infiltration_fraction", .25))
    ])
    return payload


@pytest.mark.parametrize("mode", ["plet_rusle", "statistical"])
@pytest.mark.parametrize("performance", [1., .5])
def test_two_acre_sequential_treatment_and_outlet_balance(mode, performance):
    """Verify baseline mass, cumulative exports and individual signed benefits.

    Parameters
    ----------
    mode : str
        Formulation computing or receiving the reference source masses.
    performance : float
        Nominal efficiency or half efficiency for two certain failures.
    """
    payload = _two_acres(mode)
    inventory = fixed_inventory(payload, codes=[340, 393])
    cfg = dict(bmp_fail_rate=0. if performance == 1. else 1., bmp_fail_reduction=.5)
    values, impacts, diagnostics = evaluate_payload(payload, cfg, inventory=inventory)
    parcel = diagnostics["tables"]["parcels"][0]
    bmps = diagnostics["tables"]["bmps"]
    assert [b["failed"] for b in bmps] == [performance == .5] * 2
    for pol, (baseline, first, final) in _EXPORT[performance].items():
        metric = pol + "_export"
        mass = sum(_SOURCE[pol])
        delivered = .35 if pol == "TSS" else .6
        assert parcel[f"baseline_load_rate_{pol}_kg_ha_yr"] * _AREA_HA == pytest.approx(mass, rel=1e-12)
        assert values[metric]["out"] == pytest.approx({"baseline": baseline, "scenario": final}, rel=1e-12)
        for i, (prior, current) in enumerate(((baseline, first), (first, final))):
            step = diagnostics["sequence"][i]["scenario"][metric]["out"]
            assert step == pytest.approx(current, rel=1e-12)
            assert impacts[i]["changes"][metric]["out"] == pytest.approx(current - prior, rel=1e-12)
            removed = bmps[i][f"direct_bmp_removed_{pol}_kg_yr"]
            assert removed * delivered == pytest.approx(prior - current, rel=1e-12)
        if mode == "plet_rusle":
            row = diagnostics["tables"]["load_parameters"][0]
            for path, amount in zip(("surface", "subsurface"), _SOURCE[pol]):
                rate = row[f"initial_{path}_{pol.lower()}_load_rate_kg_ha_yr"]
                assert rate * _AREA_HA == pytest.approx(amount, rel=1e-12)


@pytest.mark.parametrize("rainfall,runoff", [(.25, 0.), (.5, 0.), (1., 1 / 6)])
def test_no_soil_delivery_at_the_abstraction_boundary(rainfall, runoff):
    """Isolate rainfall-driven nutrients with zero delivered sediment.

    Parameters
    ----------
    rainfall : float
        Inches per event, below, at or above the half-inch abstraction.
    runoff : float
        Hand-calculated annual runoff in inches over two effective events.
    """
    payload = _two_acres("plet_rusle", rainfall=rainfall, delivery=0.)
    inventory = fixed_inventory(payload, codes=[])
    cfg = dict(bmp_fail_rate=0., bmp_fail_reduction=0.)
    values, impacts, diagnostics = evaluate_payload(payload, cfg, inventory=inventory)
    assert impacts == diagnostics["sequence"] == []
    infiltration = rainfall / 2
    row = diagnostics["tables"]["load_parameters"][0]
    assert row["initial_annual_runoff_in"] == pytest.approx(runoff)
    assert row["initial_annual_infiltration_in"] == pytest.approx(infiltration)
    # 0.0254 m depth × 8,093.7128448 m² × 1,000 L/m³ × 10⁻⁶ kg/mg.
    for pol, concentration_depth in (("TN", 4 * runoff + 2 * infiltration),
                                     ("TP", runoff + .5 * infiltration), ("TSS", 0.)):
        delivery = .35 if pol == "TSS" else .6
        expected = .20558030625792 * concentration_depth * delivery
        result = values[pol + "_export"]["out"]
        assert result["baseline"] == pytest.approx(expected, rel=1e-12)
        assert result["scenario"] == result["baseline"]
