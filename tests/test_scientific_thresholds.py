"""Scientific target decisions at floating-point and trajectory boundaries."""

from math import ulp

import pytest

from basin_bmp_sim.analysis import attributed_trajectories
from basin_bmp_sim.analysis.decision_support import decision_summary
from basin_bmp_sim.analysis.objectives import target_attained


@pytest.mark.parametrize("operator,adverse", [("<=", 1.), (">=", -1.)])
@pytest.mark.parametrize("threshold", [29., -.1, 1e-18, 1e12])
def test_scientific_tolerance_is_local_to_threshold(operator, adverse, threshold):
    """Check both sides of an inclusive environmental target at several scales.

    Parameters
    ----------
    operator : str
        Inclusive target comparison.
    adverse : float
        Sign moving the response toward a miss.
    threshold : float
        Target in the original metric units.
    """
    target = dict(name="goal", metric="TN", location="A", quantity="scenario",
                  operator=operator, threshold=threshold)
    values = [threshold + adverse * n * ulp(threshold) for n in (-5, 0, 4, 5)]
    rows = [{"values": {"TN": {"A": {"scenario": v}}}} for v in values]
    assert [target_attained(v, target) for v in values] == [True, True, True, False]
    assert decision_summary(rows, [target])["targets"]["goal"]["attained"] == 3


def test_zero_target_preserves_the_sign_of_every_nonzero_response():
    """There is no absolute epsilon for adverse changes around zero."""
    assert not target_attained(ulp(0.), dict(operator="<=", threshold=0.))
    assert not target_attained(-ulp(0.), dict(operator=">=", threshold=0.))


@pytest.mark.parametrize("direction,operator,sign", [("decrease", "<=", -1), ("increase", ">=", 1)])
@pytest.mark.parametrize("benefit,hit", [(29. - 1e-10, 0), (29., 1), (29. + 1e-10, 1)])
def test_percent_and_absolute_attainment_agree(direction, operator, sign, benefit, hit):
    """Compare normalized grid and named target on the same paired evaluation.

    Parameters
    ----------
    direction : str
        Favorable direction in the response grid.
    operator : str
        Corresponding inclusive change comparison.
    sign : int
        Sign mapping favorable magnitude to signed change.
    benefit : float
        Absolute change in the favorable direction on a baseline of 100.
    hit : int
        Independent expectation for a 29-unit or 29-percent target.
    """
    spec = dict(metric="TN", location="A")
    target = dict(spec, name="goal", quantity="change", operator=operator, threshold=sign * 29.)
    grid = dict(spec, direction=direction, bmp_counts=[1], thresholds_percent=[29.],
                target_magnitude=29.)
    config = dict(response_grids=[grid], budgets_usd=[1.], history="all")
    scenario = 100. + sign * benefit
    entry = dict(baseline=100., scenario=scenario, change=scenario - 100.)
    row = dict(realization_id=1, values={"TN": {"A": entry}},
               diagnostics={"sequence": [{"scenario": {"TN": {"A": scenario}}}]})
    state = {}
    attributed_trajectories.update(state, config, {"placements": [{"cost_usd": 1.}]}, row, [target])
    report = attributed_trajectories.report(state, config, [target])
    assert report["budget_attainment"]["goal"][0]["attained"] == hit
    assert report["response_grids"][0]["budget_attainment"][0][0]["attained"] == hit


@pytest.mark.parametrize("baseline", [1.1, 1e20])
@pytest.mark.parametrize("first", [.1 - 1e-12, .1, .1 + 1e-12])
def test_intermediate_prefix_compares_saved_scenario_directly(baseline, first):
    """Avoid subtracting and restoring a baseline that obscures the saved value.

    Parameters
    ----------
    baseline : float
        Initial load, including the audit case and severe cancellation.
    first : float
        Actual intermediate load on either side of the scenario threshold.
    """
    targets = [dict(name=op, metric="TN", location="A", quantity="scenario",
                    operator=op, threshold=.1) for op in ("<=", ">=")]
    entry = dict(baseline=baseline, scenario=0., change=-baseline)
    row = dict(realization_id=1, values={"TN": {"A": entry}},
               diagnostics={"sequence": [{"scenario": {"TN": {"A": v}}} for v in (first, 0.)]})
    state = {}
    config = dict(budgets_usd=[0., 1., 2.], history="all")
    inventory = {"placements": [{"cost_usd": 1.}] * 2}
    attributed_trajectories.update(state, config, inventory, row, targets)
    hits = attributed_trajectories.report(state, config, targets)["budget_attainment"]
    assert [r["attained"] for r in hits["<="]] == [0, int(first <= .1), 1]
    assert [r["attained"] for r in hits[">="]] == [1, int(first >= .1), 0]
