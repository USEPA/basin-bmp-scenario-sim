"""Independent finite-grid checks for online and retained decision analysis."""
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch
import json
import math

import pytest

from basin_bmp_sim.analysis import experiment_analysis, strategy_comparison, streaming_summary
from basin_bmp_sim.analysis.decision_support import decision_summary
from basin_bmp_sim.config.experiments import ExperimentSpec
from basin_bmp_sim.contracts.evaluation import MetricSpec


_METRICS = (MetricSpec('response', 'units', 'domain', ('L',), 'annual', True),)
_EXPERIMENT = ExperimentSpec(2, 2, {}, (2, 5, 9, 11), ())
_RESOLVED = {'parcels': [], 'practices': [{'cps': 1}]}


def _grid(direction='increase'):
    """Build four physical inventories crossed with two sets and two replicates.

    Parameters
    ----------
    direction : str, optional
        Whether positive benefit corresponds to increasing or decreasing response.

    Returns
    -------
    list of tuple
        Physical inventory and its four scientific rows, in engine processing order.

    Notes
    -----
    Each inventory has benefits -2, 0, 2, and 4 exactly once. Their order varies
    across parameter sets so conditional counts cannot be copied from pooled data.
    Costs remain fixed for every repeated evaluation of one physical inventory.
    """
    sign = 1 if direction == 'increase' else -1
    groups = []
    for identifier, cost, benefits in (
        (2, 100., (-2., 0., 2., 4.)),
        (5, None, (0., 2., 4., -2.)),
        (9, 0., (2., 4., -2., 0.)),
        (11, 200., (4., -2., 0., 2.)),
    ):
        inventory = {
            'realization_id': identifier, 'bmp_count': 1,
            'total_cost_usd': cost, 'stop_reason': 'placement_limit',
            'placements': [{'pid': 'parcel', 'cps': 1}],
        }
        rows = []
        for index, benefit in enumerate(benefits):
            change = sign * benefit
            rows.append({
                'realization_id': identifier, 'parameter_set_id': index // 2 + 1,
                'replicate_id': index % 2 + 1, 'bmp_count': 1, 'total_cost_usd': cost,
                'values': {'response': {'L': {
                    'baseline': 100., 'scenario': 100. + change, 'change': change,
                }}},
            })
        groups.append((inventory, rows))
    return groups


def _selectors(direction='increase', *, contradictory=False):
    """Define two inclusive targets and one favorable-change objective.

    Parameters
    ----------
    direction : str, optional
        Favorable direction of the reported metric change.
    contradictory : bool, optional
        Require benefit at least four and at most zero instead of exactly two.

    Returns
    -------
    tuple of list and dict
        Target definitions and the cost-effectiveness selector.
    """
    sign = 1 if direction == 'increase' else -1
    base = dict(metric='response', location='L', quantity='change')
    lower, upper = (4., 0.) if contradictory else (2., 2.)
    targets = [
        dict(base, name='minimum', operator='>=' if sign == 1 else '<=', threshold=sign * lower),
        dict(base, name='maximum', operator='<=' if sign == 1 else '>=', threshold=sign * upper),
    ]
    return targets, dict(base, direction=direction)


def _update(state, groups, targets, budget, effectiveness):
    """Consume fixture inventories through the public online analysis API.

    Parameters
    ----------
    state : dict
        Serializable accumulator returned by ``streaming_summary.new_state``.
    groups : sequence of tuple
        Physical inventories and their complete scientific response grids.
    targets : sequence of dict
        Inclusive environmental criteria for the report.
    budget : float or None
        Affordability threshold; None omits affordability decisions.
    effectiveness : dict or None
        Favorable-change selector; None omits cost-effectiveness decisions.
    """
    for inventory, rows in groups:
        streaming_summary.update(state, inventory, rows, _METRICS, targets, budget,
                                 False, [1], effectiveness=effectiveness)


def _report(state, targets, budget, effectiveness):
    """Finalize the fixture accumulator through the public online report API.

    Parameters
    ----------
    state : dict
        Complete accumulated finite-grid analysis.
    targets : sequence of dict
        Inclusive environmental criteria used during accumulation.
    budget : float or None
        Affordability threshold used during accumulation.
    effectiveness : dict or None
        Favorable-change selector used during accumulation.

    Returns
    -------
    dict
        Published-form online physical, scientific, and decision summary.
    """
    return streaming_summary.report(state, _RESOLVED, _METRICS, targets, budget,
                                    False, _EXPERIMENT, effectiveness)


def _assert_bounds(actual, n, attained, unknown=0):
    """Compare empirical bounds with independently counted fixture outcomes.

    Parameters
    ----------
    actual : dict
        Reported count and fraction fields.
    n : int
        Hand-counted scientific population size.
    attained : int
        Hand-counted confirmed outcomes.
    unknown : int, optional
        Hand-counted outcomes unresolved solely because cost is missing.
    """
    assert actual == {
        'n': n, 'attained': attained, 'unknown': unknown,
        'fraction_lower': attained / n, 'fraction_upper': (attained + unknown) / n,
    }


def _assert_common_decisions(online, exact):
    """Compare shared semantics while preserving each mode's ratio statistics.

    Parameters
    ----------
    online : dict
        Bounded online decision report.
    exact : dict
        Retained-record decision report including exact ratio quantiles.
    """
    left, right = deepcopy(online), deepcopy(exact)
    if 'cost_effectiveness' in left:
        online_ratios = left['cost_effectiveness'].pop('cost_per_beneficial_unit')
        exact_ratios = right['cost_effectiveness'].pop('cost_per_beneficial_unit')
        if online_ratios is None or exact_ratios is None:
            assert online_ratios is exact_ratios is None
        else:
            assert set(online_ratios) == {'n', 'mean', 'sample_sd', 'minimum', 'maximum'}
            assert set(exact_ratios) == {'n', 'mean', 'sample_sd', 'p05', 'p50', 'p95'}
            assert online_ratios['n'] == exact_ratios['n']
            for key in ('mean', 'sample_sd'):
                assert online_ratios[key] == pytest.approx(exact_ratios[key])
    assert left == right


@pytest.mark.parametrize('direction', ['increase', 'decrease'])
@pytest.mark.parametrize('budget', [None, 0., 100.])
def test_pooled_and_conditional_decisions_match_hand_counted_grid(direction, budget):
    """Preserve physical denominators, conditional outcomes, and signed-benefit rules.

    Parameters
    ----------
    direction : str
        Favorable direction used to orient identical beneficial outcomes.
    budget : float or None
        Disabled, zero-dollar, or inclusive hundred-dollar affordability limit.
    """
    groups = _grid(direction)
    targets, effectiveness = _selectors(direction)
    rows = [row for _, group in groups for row in group]
    state = streaming_summary.new_state()
    _update(state, groups, targets, budget, effectiveness)
    report = _report(state, targets, budget, effectiveness)
    online = report['decisions']
    exact = decision_summary(rows, targets, budget, effectiveness)
    _assert_common_decisions(online, exact)

    assert report['n_inventories'] == report['bmp_count']['n'] == 4
    assert report['n_evaluations'] == online['n_evaluations'] == 16
    costs = report['total_cost_usd']
    assert costs['known'] == 3 and costs['unknown'] == 1
    assert costs['known_cost_statistics'] == {
        'n': 3, 'mean': 100., 'sample_sd': 100., 'minimum': 0., 'maximum': 200.,
    }
    assert report['practices'][0]['placement_count']['n'] == 4
    _assert_bounds(online['targets']['minimum'], 16, 8)
    _assert_bounds(online['targets']['maximum'], 16, 12)
    _assert_bounds(online['all_targets'], 16, 4)
    if budget is None:
        assert not {'budget_usd', 'within_budget', 'joint_budget_targets',
                    'joint_budget_all_targets'} & online.keys()
    else:
        counts = {0.: (4, 2, 3, 1), 100.: (8, 4, 6, 2)}[budget]
        _assert_bounds(online['within_budget'], 16, counts[0], 4)
        _assert_bounds(online['joint_budget_targets']['minimum'], 16, counts[1], 2)
        _assert_bounds(online['joint_budget_targets']['maximum'], 16, counts[2], 3)
        _assert_bounds(online['joint_budget_all_targets'], 16, counts[3], 1)

    benefit = online['cost_effectiveness']
    assert (benefit['positive_benefit'], benefit['nonpositive_benefit'],
            benefit['unknown_cost_positive_benefit']) == (8, 8, 2)
    ratios = benefit['cost_per_beneficial_unit']
    assert ratios['n'] == 6 and ratios['mean'] == 37.5
    assert ratios['sample_sd'] == pytest.approx(math.sqrt(1437.5))
    assert ratios['minimum'] == 0 and ratios['maximum'] == 100
    exact_ratios = exact['cost_effectiveness']['cost_per_beneficial_unit']
    assert (exact_ratios['p05'], exact_ratios['p50'], exact_ratios['p95']) == (0., 37.5, 87.5)

    for parameter_set in (1, 2):
        conditional = report['decisions_by_parameter_set'][str(parameter_set)]
        selected = [row for row in rows if row['parameter_set_id'] == parameter_set]
        _assert_common_decisions(conditional, decision_summary(selected, targets, budget, effectiveness))
        assert conditional['n_evaluations'] == 8
        _assert_bounds(conditional['targets']['minimum'], 8, 4)
        _assert_bounds(conditional['targets']['maximum'], 8, 6)
        _assert_bounds(conditional['all_targets'], 8, 2)
        assert conditional['cost_effectiveness']['positive_benefit'] == 4
        assert conditional['cost_effectiveness']['unknown_cost_positive_benefit'] == 1
        assert conditional['cost_effectiveness']['cost_per_beneficial_unit']['n'] == 3
    if budget == 100:
        first, second = (report['decisions_by_parameter_set'][str(i)] for i in (1, 2))
        _assert_bounds(first['joint_budget_targets']['maximum'], 8, 3, 2)
        _assert_bounds(second['joint_budget_targets']['maximum'], 8, 3, 1)
        _assert_bounds(first['joint_budget_all_targets'], 8, 1, 1)
        _assert_bounds(second['joint_budget_all_targets'], 8, 1, 0)


@pytest.mark.parametrize('direction', ['increase', 'decrease'])
def test_contradictory_targets_have_no_unresolved_joint_success(direction):
    """Environmental failure remains false even when affordability is unknown.

    Parameters
    ----------
    direction : str
        Favorable direction used to orient contradictory target thresholds.
    """
    groups = _grid(direction)
    targets, effectiveness = _selectors(direction, contradictory=True)
    state = streaming_summary.new_state()
    _update(state, groups, targets, 100., effectiveness)
    report = _report(state, targets, 100., effectiveness)['decisions']
    exact = decision_summary([row for _, rows in groups for row in rows], targets, 100., effectiveness)
    _assert_common_decisions(report, exact)
    _assert_bounds(report['targets']['minimum'], 16, 4)
    _assert_bounds(report['targets']['maximum'], 16, 8)
    _assert_bounds(report['all_targets'], 16, 0)
    _assert_bounds(report['joint_budget_all_targets'], 16, 0, 0)


@pytest.mark.parametrize('budget', [None, 0.])
@pytest.mark.parametrize('with_effectiveness', [False, True])
def test_empty_targets_and_optional_decisions_are_explicit(budget, with_effectiveness):
    """An empty target list does not create a vacuously successful all-target event.

    Parameters
    ----------
    budget : float or None
        Disabled or zero-dollar affordability limit.
    with_effectiveness : bool
        Whether cost per beneficial change is requested independently of targets.
    """
    groups = _grid()
    _, objective = _selectors()
    effectiveness = objective if with_effectiveness else None
    state = streaming_summary.new_state()
    _update(state, groups, [], budget, effectiveness)
    report = _report(state, [], budget, effectiveness)['decisions']
    exact = decision_summary([row for _, rows in groups for row in rows], [], budget, effectiveness)
    _assert_common_decisions(report, exact)
    assert report['targets'] == {}
    assert 'all_targets' not in report and 'joint_budget_all_targets' not in report
    assert ('cost_effectiveness' in report) is with_effectiveness
    if budget is None:
        assert 'within_budget' not in report and 'joint_budget_targets' not in report
    else:
        _assert_bounds(report['within_budget'], 16, 4, 4)
        assert report['joint_budget_targets'] == {}


@pytest.mark.parametrize('reason', ['no_positive_benefit', 'unknown_cost'])
def test_no_defined_cost_ratios_remain_explicitly_unavailable(reason):
    """A ratio summary requires both known cost and strictly positive benefit.

    Parameters
    ----------
    reason : str
        Whether ratios are absent because benefit is nonpositive or cost is unknown.
    """
    groups = _grid()
    targets, effectiveness = _selectors()
    for inventory, rows in groups:
        if reason == 'unknown_cost':
            inventory['total_cost_usd'] = None
        for row in rows:
            if reason == 'unknown_cost':
                row['total_cost_usd'] = None
            else:
                value = row['values']['response']['L']
                value['change'] = -abs(value['change'])
                value['scenario'] = value['baseline'] + value['change']
    state = streaming_summary.new_state()
    _update(state, groups, targets, 100., effectiveness)
    report = _report(state, targets, 100., effectiveness)['decisions']
    exact = decision_summary([row for _, rows in groups for row in rows], targets, 100., effectiveness)
    _assert_common_decisions(report, exact)
    ratios = report['cost_effectiveness']
    assert ratios['cost_per_beneficial_unit'] is None
    if reason == 'no_positive_benefit':
        assert ratios['positive_benefit'] == ratios['unknown_cost_positive_benefit'] == 0
        assert ratios['nonpositive_benefit'] == 16
    else:
        assert ratios['positive_benefit'] == ratios['unknown_cost_positive_benefit'] == 8
        _assert_bounds(report['joint_budget_targets']['minimum'], 16, 0, 8)


@pytest.mark.parametrize('direction', ['increase', 'decrease'])
def test_json_checkpoint_split_preserves_final_decisions(direction):
    """Resuming serialized bounded state gives the same report as one continuous pass.

    Parameters
    ----------
    direction : str
        Favorable metric direction retained across the checkpoint boundary.
    """
    groups = _grid(direction)
    targets, effectiveness = _selectors(direction)
    fresh = streaming_summary.new_state()
    _update(fresh, groups, targets, 100., effectiveness)
    split = streaming_summary.new_state()
    _update(split, groups[:2], targets, 100., effectiveness)
    resumed = json.loads(json.dumps(split, allow_nan=False))
    _update(resumed, groups[2:], targets, 100., effectiveness)
    assert _report(resumed, targets, 100., effectiveness) == _report(fresh, targets, 100., effectiveness)


def test_retained_experiment_does_not_repeat_target_summaries():
    """Compute crossed metrics without repeating pooled and grouped target work."""
    targets, effectiveness = _selectors()
    rows = [dict(row, inventory_sha256=f"{inventory['realization_id']:064x}")
            for inventory, group in _grid() for row in group]
    ids = _EXPERIMENT.inventory_ids
    direct = experiment_analysis.summarize_experiment(
        rows, _METRICS, ids, _EXPERIMENT.parameter_sets, _EXPERIMENT.replicates, targets,
    )
    with patch.object(experiment_analysis, 'summarize_targets',
                      side_effect=AssertionError("Retained decisions already cover targets")):
        report = strategy_comparison._retained_scientific_fields(
            rows, _METRICS, ids, asdict(_EXPERIMENT), targets, 100., effectiveness, [],
        )
    assert report['uncertainty_metrics'] == direct['metrics']
    expected = direct['targets']['minimum']
    _assert_bounds(report['decisions']['targets']['minimum'], expected['n'], expected['attained'])
    for group, unknown in [('1', 2), ('2', 1)]:
        expected = direct['targets_by_parameter_set'][group]['maximum']
        decisions = report['decisions_by_parameter_set'][group]
        _assert_bounds(decisions['targets']['maximum'], expected['n'], expected['attained'])
        _assert_bounds(decisions['joint_budget_targets']['maximum'], 8, 3, unknown)
