"""Independent source-to-outlet checks for annual manure nutrient budgets."""

from copy import deepcopy

import pytest

from annual_input_fixtures import evaluate_payload, fixed_inventory
from test_independent_afo_evaluation import _separate_receiver
from test_plet_end_to_end_regression import _config, _single_mass_afo_payload


def _farm(statistical, collection, days=365):
    """Produce exactly 1 kg TN and 0.2 kg TP per occupied day on a ten-head farm.

    Parameters
    ----------
    statistical : bool
        Use statistical loads and hydrology or the PLET/RUSLE fixture.
    collection : float
        Fraction initially collected before export and handling.
    days : int, optional
        Occupied days per head.

    Returns
    -------
    dict
        Fixed inputs with explicit manure recovery on the feedlot practice.
    """
    payload = _single_mass_afo_payload(statistical=statistical)
    afo = payload["afo_inputs"]
    afo["animals"][0].update(
        representative_mass_kg={"value": 1000.}, animal_days=days,
        tn_kg_1000kg_day={"value": .1}, tp_kg_1000kg_day={"value": .02},
    )
    afo["management"][0].update(
        collection_fraction=collection, export_fraction=.2,
        n_retention_fraction=.75, p_retention_fraction=.9,
    )
    afo["feedlot_manure_effects"] = [
        dict(afo_id="demo", cps=340, additional_collection_fraction=.5)
    ]
    return payload


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("days,collection,scale", [
    (0, .8, 1.), (30, .8, 1.), (365, 0., 1.), (365, 1., 1.),
    (365, .8, 1.), (365, .8, .5), (365, .8, 0.),
])
def test_collection_first_budget_and_signed_impact(statistical, days, collection, scale):
    """Reconcile every destination and the net outlet change independently.

    Parameters
    ----------
    statistical : bool
        Select the annual formulation.
    days : int
        Annual exposure per animal.
    collection : float
        Initial collection fraction of production.
    scale : float
        Fraction of nominal treatment and recovery achieved by the practice.
    """
    payload = _farm(statistical, collection, days)
    cfg = _config()
    if scale < 1.:
        cfg.update(bmp_fail_rate=1., bmp_fail_reduction=scale)
    values, impacts, diagnostics = evaluate_payload(payload, cfg)
    tables = diagnostics["tables"]
    budget, = tables["afo_operation_budgets"]
    states = tables["afo_operation_states"]
    assert [r["step"] for r in states] == [0, 1]
    components = {r["pollutant"]: r for r in tables["afo_load_components"]}
    # CN 92 on 0.2 ha. Statistical mode has 60 runoff days and no
    # initial abstraction. The PLET fixture uses 25 days and Ia = 0.2 S.
    storage = 1000. / 92. - 10.
    excess = (1000. / 25.4 * .9 / 60.) if statistical else (1.28 - .2 * storage)
    runoff_in = (60 if statistical else 25) * excess ** 2 / (excess + storage)
    head_per_acre = 10. * days / 365. / (.2 / .40468564224)
    for pol, daily, ceiling, retention, export, efficiency in [
        ("TN", 1., 1500., .75, .2, .5), ("TP", .2, 300., .9, .04, .25),
    ]:
        produced = days * daily
        demand = runoff_in * .254 * .2 * ceiling * head_per_acre / 100.
        totals = []
        limited = 0
        for step, state in enumerate(states):
            gain = step * scale * .5
            collected = produced * (collection + (1. - collection) * gain)
            supply = produced - collected
            applied = collected * .8 * retention
            untreated = min(demand, supply)
            direct = untreated * (1. - step * scale * efficiency)
            field = applied * export
            expected = dict(
                produced_kg=produced, collected_kg=collected, offsite_kg=.2 * collected,
                handling_loss_kg=.8 * collected - applied, applied_kg=applied, available_kg=applied,
                exported_kg=field, uncollected_kg=supply, direct_demand_kg=demand,
                direct_before_treatment_kg=untreated, direct_runoff_kg=direct,
                direct_shortfall_kg=demand - untreated,
                direct_treated_kg=untreated - direct, uncollected_residual_kg=supply - untreated,
                unexplained_kg=0.,
            )
            prefix = pol.lower() + "_"
            assert state[prefix + "direct_limited"] == (demand > supply)
            limited += int(demand > supply)
            if applied:
                assert state[prefix + "field_export_fraction"] == pytest.approx(export)
            else:
                assert state[prefix + "field_export_fraction"] is None
            for label, kg in expected.items():
                key = prefix + label
                assert state[key] == pytest.approx(kg, abs=1e-9)
                assert budget[("final_" if step else "") + key] == pytest.approx(kg, abs=1e-9)
            phase = "final" if step else "baseline"
            assert components[pol][f"{phase}_direct_feedlot_surface_kg_yr"] == pytest.approx(direct)
            assert components[pol][f"{phase}_manure_field_surface_kg_yr"] == pytest.approx(field)
            totals.append(direct + field)
        assert budget[prefix + "direct_limited_count"] == limited
        assert budget[prefix + "direct_limited_fraction"] == limited / 2
        metric = f"{pol}_export"
        outlet = values[metric]["O1"]
        assert outlet["scenario"] - outlet["baseline"] == pytest.approx(totals[1] - totals[0])
        assert impacts[0]["changes"][metric]["O1"] == pytest.approx(totals[1] - totals[0])


def test_supply_limit_is_independent_by_nutrient_without_placements():
    """Limit TP alone while preserving the empirical TN result on the same farm."""
    payload = _farm(True, 0.)
    payload["afo_inputs"]["animals"][0]["tp_kg_1000kg_day"] = {"value": .005}
    inventory = fixed_inventory(payload, codes=[])
    values, _, diag = evaluate_payload(payload, _config(), inventory=inventory)
    baseline, = diag["tables"]["afo_operation_states"]
    assert baseline["step"] == 0
    assert not baseline["tn_direct_limited"]
    assert baseline["tn_direct_runoff_kg"] == pytest.approx(220.96405377875735)
    assert baseline["tp_direct_limited"]
    assert baseline["tp_direct_runoff_kg"] == pytest.approx(18.25)
    # The other 80% of this hectare contributes 1.5 kg TP/ha in background loads.
    assert values["TP_export"]["O1"] == pytest.approx({"baseline": 19.45, "scenario": 19.45})


def test_second_feedlot_practice_treats_only_actual_direct_loss():
    """Discard excess mobilization when recovery makes the supply cap binding."""
    payload = _farm(True, 0.)
    payload["bmp_cps"] = [340, 328]
    payload["feedlot_bmp_cps"] = {340, 328}
    efficiencies = payload["bmp_efficiency_stats"]
    efficiencies[328] = deepcopy(efficiencies[340])
    efficiencies[340][0]["surface"]["value"] = -.5
    inventory = fixed_inventory(payload, codes=[340, 328])
    _, impacts, diag = evaluate_payload(payload, _config(), inventory=inventory)
    # The first practice would increase direct losses by 50% but also
    # collects half of the 365 kg produced. Only 182.5 kg remains at risk.
    initial, recovered, treated = diag["tables"]["afo_operation_states"]
    assert initial["tn_direct_runoff_kg"] == pytest.approx(220.96405377875735)
    assert recovered["tn_direct_runoff_kg"] == pytest.approx(182.5)
    assert treated["tn_direct_runoff_kg"] == pytest.approx(91.25)
    assert impacts[1]["changes"]["TN_export"]["O1"] == pytest.approx(-91.25)


@pytest.mark.parametrize("order", [(328, 340), (340, 328)])
def test_two_operations_share_a_treated_receiver(order):
    """Apply field response to both sources and recover only the targeted farm.

    Parameters
    ----------
    order : tuple of int
        Field treatment on P2 and feedlot recovery on P1 in either order.
    """
    payload = _farm(True, .8)
    _separate_receiver(payload)
    afo = payload["afo_inputs"]
    for table, overrides in (
        ("operations", dict(pid="P2")), ("fields", {}), ("animals", dict(count=5.)),
        ("management", dict(collection_fraction=.6)),
    ):
        afo[table].append(dict(afo[table][0], afo_id="neighbor", **overrides))
    # Option B uses 200 mm annual runoff relative to a 400 mm reference.
    afo.update(runoff_adjusted_export=True, reference_runoff_mm=400.)
    for parcel in payload["pollutant_load_rate_stats"]:
        for rates in parcel:
            for stats in rates.values():
                stats["value"] = 0.
    payload["bmp_cps"] = [340, 328]
    payload["bmp_efficiency_stats"][328] = deepcopy(payload["bmp_efficiency_stats"][340])
    inventory = fixed_inventory(payload, codes=order)
    placement = inventory["placements"][order.index(328)]
    placement["pid"] = placement["design"]["treated"][0]["pid"] = "P2"
    values, impacts, diag = evaluate_payload(payload, _config(), inventory=inventory)
    rows = diag["tables"]["afo_operation_states"]
    assert len(rows) == 6
    states = {(r["step"], r["afo_id"]): r for r in rows}
    for step in range(3):
        demo, neighbor = states[step, "demo"], states[step, "neighbor"]
        recovered = 340 in order[:step]
        field_multiplier = .5 if 328 in order[:step] else 1.
        # P1 produces 365 kg TN and P2 produces half that much.
        own = 365 * (.9 if recovered else .8) * .8 * .75 * .2 * .5 * field_multiplier
        other = 182.5 * .6 * .8 * .75 * .2 * .5 * field_multiplier
        assert demo["tn_exported_kg"] == pytest.approx(own)
        assert neighbor["tn_exported_kg"] == pytest.approx(other)
        assert neighbor["tn_direct_runoff_kg"] == pytest.approx(73.)
        expected = {"O1": 18.25 if recovered else 73., "O2": .25 * (73. + own + other)}
        for oid, kg in expected.items():
            start = values["TN_export"][oid]["baseline"]
            attributed = sum(r["changes"]["TN_export"][oid] for r in impacts[:step])
            assert start + attributed == pytest.approx(kg)
            if step:
                assert diag["sequence"][step - 1]["scenario"]["TN_export"][oid] == pytest.approx(kg)


@pytest.mark.parametrize("initial", [0., .8])
def test_signed_efficiency_cannot_export_more_than_applied(initial):
    """Reject impossible field losses on existing or newly recovered manure.

    Parameters
    ----------
    initial : float
        Initial collection before a field practice and subsequent recovery.
    """
    payload = _farm(True, initial)
    payload["afo_inputs"]["management"][0]["tn_surface_export_fraction"] = .9
    payload["bmp_cps"] = [340, 328]
    efficiencies = payload["bmp_efficiency_stats"]
    efficiencies[328] = deepcopy(efficiencies[340])
    efficiencies[328][0]["surface"]["value"] = -.5
    inventory = fixed_inventory(payload, codes=[328, 340])
    with pytest.raises(ValueError, match="demo receiver P1.*TN.*exceeds application"):
        evaluate_payload(payload, _config(), inventory=inventory)
