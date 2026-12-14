"""Independent mass and water checks for urban category loading."""
from types import SimpleNamespace

import numpy as np
import pytest

from basin_bmp_sim.science.formulations.plet_rusle.diagnostics import (
    build_parameter_diagnostics, calculate_load_diagnostics,
)
from basin_bmp_sim.science.formulations.plet_rusle.pathway_loads import (
    calculate_plet_pathway_load_rates,
)
from basin_bmp_sim.science.formulations.plet_rusle.urban import resolve_urban_inputs
from basin_bmp_sim.science.hydrology.plet_infiltration import plet_annual_infiltration_in
from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in

POLLUTANTS = ("TN", "TP", "TSS")
GROUNDWATER = {"TN": 1.44, "TP": .063}
# One two-inch rain day. The two active categories have zero and ten
# inches of retention respectively, giving two and one third inch of runoff.
PARAMETERS = dict(land_cover="urban", hsg="C", cn=74., avg_rain_in=2., rain_days=1.,
                  runoff_day_fraction=1., ia_ratio=0., infiltration_fraction=.5,
                  r=175., k=.32, ls=1.8, c=.22, p=.7, sediment_n_pct=2., sediment_p_pct=1.)
CATEGORIES = (
    dict(area_fraction=.25, impervious_fraction=1., cn_c=100., cn_a=50.,
         tn_mg_l=1., tp_mg_l=.4, tss_mg_l=100.),
    dict(area_fraction=.75, impervious_fraction=.2, cn_c=50., cn_a=50.,
         tn_mg_l=4., tp_mg_l=.1, tss_mg_l=20.),
)


def _parcel(rows=CATEGORIES, overrides=None, methods=None, **changes):
    """Run the formulation on a fresh sample of one urban parcel.

    Parameters
    ----------
    rows : sequence of dict
        Active category inputs for the current HUC.
    overrides : dict or None
        Explicit parcel concentrations in mg/L.
    methods : object or None
        Optional process implementations to exercise dispatch.
    **changes : float or str
        Parameter replacements for the realization.

    Returns
    -------
    tuple
        Parameters, effective concentrations and surface and subsurface loads.
    """
    params = dict(PARAMETERS, **changes)
    surface = dict(overrides or {})
    resolve_urban_inputs(params, surface, rows, POLLUTANTS, process_methods=methods)
    rates = calculate_plet_pathway_load_rates(
        params, surface, GROUNDWATER, POLLUTANTS, process_methods=methods,
    )
    return params, surface, rates


def test_category_mass_uses_separate_runoff_and_pervious_groundwater():
    """Reconcile kg/ha/year for each pathway with hand-computed category fluxes."""
    params, surface, rates = _parcel()
    # Area-weighted contributions to runoff are 1/2 and 1/4 inch. Only
    # 0.75 * 0.8 of the parcel infiltrates, with 2 * 0.5 inches locally.
    assert params["urban_pervious_fraction"] == pytest.approx(.6)
    assert surface == pytest.approx({"TN": 2., "TP": .3, "TSS": 55 / .75})
    expected = .254 * np.array([[1.5, .6 * 1.44], [.225, .6 * .063], [55., 0.]])
    np.testing.assert_allclose(rates, expected)
    assert calculate_load_diagnostics(params) == pytest.approx({
        "event_rainfall_in": 2., "event_runoff_in": .75, "annual_storm_runoff_in": .75,
        "annual_runoff_in": .75, "annual_infiltration_in": .6, "sediment_load_rate_kg_ha_yr": 0.,
    })
    # The outputs show derived water depths, with no spurious single CN.
    ctx = SimpleNamespace(inputs=SimpleNamespace(parcel_ids=["1"], pollutants=POLLUTANTS,
                                                pathway_names=["surface", "subsurface"]))
    state = SimpleNamespace(parameters=[params], baseline_parameters=[params],
                            concentrations=[surface], baseline_concentrations=[surface],
                            groundwater_concentrations=[GROUNDWATER],
                            baseline_groundwater_concentrations=[GROUNDWATER],
                            pathway_load_rates=rates[None], baseline_pathway_load_rates=rates[None])
    record, = build_parameter_diagnostics(ctx, 1, state)
    assert record["initial_urban_pervious_fraction"] == pytest.approx(.6)
    assert record["final_annual_runoff_in"] == pytest.approx(.75)
    assert "initial_cn" not in record and "initial__urban_runoff" not in record


def test_urban_load_sources_and_pollutant_specific_overrides():
    """Only the chosen concentration source should affect each urban surface mass."""
    _, _, original = _parcel()
    _, _, alternate = _parcel(rows=CATEGORIES[::-1], cn=99., r=0., sediment_n_pct=0.)
    np.testing.assert_allclose(alternate, original)
    _, _, changed = _parcel(rows=[dict(CATEGORIES[0], tss_mg_l=120.), CATEGORIES[1]])
    np.testing.assert_allclose(changed[:2], original[:2])
    assert changed[2, 0] - original[2, 0] == pytest.approx(.254 * .5 * 20)
    _, _, overridden = _parcel(overrides={"TN": 5., "TSS": 0.})
    assert overridden[0, 0] == pytest.approx(.254 * .75 * 5)
    assert overridden[2, 0] == 0.
    np.testing.assert_allclose(overridden[1], original[1])
    np.testing.assert_allclose(overridden[:, 1], original[:, 1])


def test_urban_zero_water_and_fully_impervious_limits():
    """Keep dry-year rates finite and retain impervious runoff without infiltration."""
    for change in (dict(avg_rain_in=0.), dict(runoff_day_fraction=0.)):
        _, surface, rates = _parcel(**change)
        assert all(np.isfinite(list(surface.values())))
        np.testing.assert_array_equal(rates, np.zeros((3, 2)))
    _, _, rates = _parcel(rows=[dict(row, impervious_fraction=1.) for row in CATEGORIES])
    np.testing.assert_array_equal(rates[:, 1], np.zeros(3))
    assert rates[2, 0] == pytest.approx(.254 * 55.)


def test_urban_process_dispatch_and_multipliers_apply_once():
    """Exercise selected kernels, HSG selection, and sampling under changed forcing."""
    seen = []

    def runoff(params):
        """Record dispatched curve numbers.

        Parameters
        ----------
        params : dict
            Category-specific hydrologic inputs.

        Returns
        -------
        tuple
            Four PLET event and annual depths in inches.
        """
        seen.append(params["cn"])
        return plet_annual_surface_runoff_in(params)

    methods = SimpleNamespace(runoff=runoff, infiltration=plet_annual_infiltration_in,
                              sediment=lambda _: pytest.fail("Unexpected urban RUSLE call"))
    params, _, rates = _parcel(methods=methods, hsg="A", rain_days=2.,
                               runoff_multiplier=1.5, groundwater_multiplier=.5,
                               load_multiplier_tn=2.)
    # Both CNs are 50. Two events at 1/3 inch with a 1.5 multiplier give one inch.
    assert rates[0, 0] == pytest.approx(.254 * (.25 + .75 * 4) * 2)
    assert rates[0, 1] == pytest.approx(.254 * .6 * 1.44 * 2)
    assert calculate_load_diagnostics(params, process_methods=methods)["annual_runoff_in"] == pytest.approx(1.)
    assert seen == [50., 50.]


def test_accepted_roundoff_does_not_create_excess_water():
    """Shares within the declared closure tolerance conserve area at full infiltration."""
    rows = [dict(row, impervious_fraction=0., area_fraction=row["area_fraction"] * (1 + 1e-10))
            for row in CATEGORIES]
    params, _, rates = _parcel(rows=rows, infiltration_fraction=1.)
    assert params["urban_pervious_fraction"] == 1.
    assert calculate_load_diagnostics(params)["annual_runoff_in"] == pytest.approx(.75, abs=1e-14)
    assert rates[0, 1] == pytest.approx(.254 * 2 * 1.44)
