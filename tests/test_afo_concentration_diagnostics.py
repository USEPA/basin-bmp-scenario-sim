"""Check PLET field runoff equivalents against independent mass calculations."""

from copy import deepcopy

import numpy as np
import pytest

from annual_input_fixtures import science_inputs
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from test_independent_afo_evaluation import LOGGER, _config, _inventory, _payload


def _case(adjusted=False):
    """Fix the audit fixture's nutrient inputs while retaining its PLET hydrology.

    Parameters
    ----------
    adjusted : bool, optional
        Select runoff adjustment relative to 200 mm.

    Returns
    -------
    dict
        A one-hectare host with 0.2 ha of feedlot and 0.8 ha of receiving field.
    """
    payload = _payload("plet_rusle")
    afo = payload["afo_inputs"]
    afo["excretion_factors"]["beef"].update(
        tn_kg_1000kg_day={"value": .34}, tp_kg_1000kg_day={"value": .092},
    )
    if adjusted:
        afo.update(runoff_adjusted_export=True, reference_runoff_mm=200.)
    payload["bmp_cps"] = [340, 328]
    payload["bmp_efficiency_stats"][328] = deepcopy(payload["bmp_efficiency_stats"][340])
    return payload


def _run(payload, order):
    """Run a fixed recovery and field-treatment sequence.

    Parameters
    ----------
    payload : dict
        Scientific and spatial inputs of the one-parcel evaluation.
    order : tuple of int
        Ordered feedlot recovery (340) and field (328) practices.

    Returns
    -------
    tuple
        Outlet metrics and the parcel's parameter diagnostics.
    """
    inventory = _inventory(payload)
    template = inventory["placements"][0]
    inventory["bmp_count"] = len(order)
    inventory["placements"] = [
        dict(deepcopy(template), cps=code, placement_id=i) for i, code in enumerate(order, 1)
    ]
    values, _, diagnostics = evaluate_annual_inventory(
        _config(), science_inputs(payload), inventory, np.random.default_rng(1234), LOGGER,
        feedlot_practice_codes=[340], diagnostics=True,
    )
    return values, diagnostics["tables"]["load_parameters"][0]


@pytest.mark.parametrize("adjusted", [False, True])
def test_identical_final_field_mass_and_runoff_give_identical_concentrations(adjusted):
    """Check both practice orders with sediment, direct feedlot and groundwater loads.

    Parameters
    ----------
    adjusted : bool
        Select fixed or runoff-adjusted export.
    """
    payload = _case(adjusted)
    values, first = _run(payload, (340, 328))
    reverse, second = _run(payload, (328, 340))
    # CN 80, Ia/S 0.2, 1.28 inches per storm, 25 runoff days per year.
    runoff_mm = 25.4 * 25. * (1.28 - .5)**2 / (1.28 - .5 + 2.5)
    adjustment = runoff_mm / 200. if adjusted else 1.
    for pol, concentration, excretion, export, remaining in (
        ("tn", 2., .34, .2, .5), ("tp", .2, .092, .04, .75),
    ):
        metric = f"{pol.upper()}_export"
        assert values[metric]["O1"] == pytest.approx(reverse[metric]["O1"])
        production = 10. * 365. * .36 * excretion
        for row in (first, second):
            assert row[f"sampled_concentration_{pol}_mg_l"] == concentration
            for stage, collection, treatment in (("initial", .5, 1.), ("final", .75, remaining)):
                manure = production * collection * export * adjustment * treatment
                equivalent = 100. * manure / runoff_mm
                assert row[f"{stage}_manure_{pol}_load_rate_kg_ha_yr"] == pytest.approx(manure)
                assert row[f"{stage}_manure_concentration_{pol}_mg_l"] == pytest.approx(equivalent)
                assert row[f"{stage}_concentration_{pol}_mg_l"] == pytest.approx(
                    concentration * .8 * treatment + equivalent
                )


@pytest.mark.parametrize("adjusted", [False, True])
def test_no_runoff_keeps_export_mass_and_marks_equivalent_undefined(adjusted):
    """Preserve positive fixed exports and zero adjusted exports at zero water volume.

    Parameters
    ----------
    adjusted : bool
        Select fixed or runoff-adjusted export.
    """
    payload = _case(adjusted)
    params = payload["plet_inputs"]
    params.loc[params.parameter == "avg_rain_in", "value"] = .1
    _, row = _run(payload, (340, 328))
    for stage, expected in (("initial", 44.676), ("final", 33.507)):
        assert row[f"{stage}_annual_runoff_in"] == 0.
        assert row[f"{stage}_manure_tn_load_rate_kg_ha_yr"] == pytest.approx(0. if adjusted else expected)
        for pol in ("tn", "tp"):
            assert row[f"{stage}_manure_concentration_{pol}_mg_l"] is None
            assert row[f"{stage}_concentration_{pol}_mg_l"] is None


def test_load_multiplier_and_signed_efficiency_affect_the_correct_components():
    """The background load multiplier cannot multiply a separate manure mass twice."""
    payload = _case()
    payload["parcel_area_ha"][0] = payload["afo_inputs"]["area_ha"]["P1"] = 2.
    table = payload["plet_inputs"]
    table.loc[len(table)] = dict(pid=None, parameter="load_multiplier_tn", value=3.)
    payload["bmp_efficiency_stats"][328][0]["surface"]["value"] = -.25
    _, row = _run(payload, (328,))
    # Total parcel hectares normalize the manure mass, only the background
    # is displaced by the 0.2 ha feedlot on this two-hectare parcel.
    expected = 2. * 3. * .9 + 100. * (44.676 / 2.) / (25.4 * row["initial_annual_runoff_in"])
    assert row["initial_concentration_tn_mg_l"] == pytest.approx(expected)
    assert row["final_concentration_tn_mg_l"] == pytest.approx(expected * 1.25)


def test_concentration_increment_mode_keeps_its_own_input_convention():
    """The separate concentration model retains its area-weighted input increment."""
    _, row = _run(_payload("concentration"), (340,))
    assert row["initial_concentration_tn_mg_l"] == pytest.approx(2. + .8 * 3.)
    assert row["final_concentration_tn_mg_l"] == row["initial_concentration_tn_mg_l"]
    assert "final_manure_concentration_tn_mg_l" not in row
