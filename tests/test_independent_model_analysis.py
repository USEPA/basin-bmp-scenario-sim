"""Numerical oracles through independent evaluation and completed analysis."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import statistics

import numpy as np
import pytest
import yaml

from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations, load_streaming_summary
from independent_model_support import MODES, evaluation_config, prepare_inventory_source


_EFFECTIVENESS = dict(metric='recharge_volume', location='basin',
                      quantity='change', direction='increase')


def _analyze(directory, mode, targets, budget, name):
    """Read a completed run under explicit scientific decision criteria.

    Parameters
    ----------
    directory : pathlib.Path
        Directory containing the completed run.
    mode : str
        Published-summary or retained-record analysis mode.
    targets : list of dict
        Inclusive response thresholds for this report.
    budget : float
        Whole-inventory affordability threshold in USD.
    name : str
        Distinct configuration and report stem.

    Returns
    -------
    dict
        The single strategy's completed report row.
    """
    config = dict(schema_version=1, analysis_mode=mode,
                  strategies=[dict(name='known_inventories', results_dir='run')],
                  targets=targets, budget_usd=budget, cost_effectiveness=_EFFECTIVENESS)
    path = directory / f'{name}.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    result = analyze_strategies(path, directory / f'{name}.json')
    return json.loads(result.read_text(encoding='utf-8'))['strategies'][0]


@pytest.fixture(scope='module')
def completed_modes(tmp_path_factory):
    """Evaluate one fixed saved population in three small scientific modes.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory for the shared module's isolated output directory.

    Returns
    -------
    dict
        Verified records, published summaries and exact reports for each mode.
    """
    root = tmp_path_factory.mktemp('independent_analysis')
    source = prepare_inventory_source(root / 'physical')
    original = {path: path.read_bytes() for path in source.iterdir() if path.is_file()}
    hashes = {i: sha256((source / f'inventory_{i}.json').read_bytes()).hexdigest() for i in (1, 2)}
    cases = {}
    for mode in MODES:
        directory = root / mode
        directory.mkdir()
        config = evaluation_config(mode)
        evaluation = directory / 'evaluation.yaml'
        evaluation.write_text(yaml.safe_dump(config), encoding='utf-8')
        stream_ensemble(source, evaluation, directory / 'run', source_kind='inventory',
                        retention='compact', batch_size=1, quantile_sample_size=8,
                        budget_usd=300, cost_effectiveness=_EFFECTIVENESS)
        manifest, summary, _ = load_streaming_summary(directory / 'run')
        cases[mode] = {
            'directory': directory, 'config': config, 'manifest': manifest,
            'summary': summary, 'hashes': hashes,
            'records': list(iter_retained_evaluations(directory / 'run')),
            'published': _analyze(directory, 'summary', config['targets'], 300, 'published'),
            'retained': _analyze(directory, 'records', config['targets'], 300, 'retained'),
        }
    assert {path: path.read_bytes() for path in original} == original
    return cases


def _expected_changes(case):
    """Compute the small response ledger from input coefficients and saved seeds.

    Parameters
    ----------
    case : dict
        One completed mode, including the original fixed and sampled inputs.

    Returns
    -------
    dict
        Expected changes indexed by parameter set, physical inventory and repeat.

    Notes
    -----
    The physical fixture has exactly two and three treated hectares. One
    millimetre over one hectare is ten cubic metres. Expected changes use the
    paired scenario-minus-baseline convention, including floating-point rounding.
    No evaluator or framework analysis helper supplies these expected values.
    """
    parameters = case['config']['parameters']
    sd = parameters['increment_sd_mm']
    expected = {}
    for row in case['records']:
        outer, identifier, repeat = (row[k] for k in ('parameter_set_id', 'realization_id', 'replicate_id'))
        mean = parameters.get('increment_mm')
        if mean is None:
            mean = case['manifest']['sampled_parameters'][str(outer)]['increment_mm']
        increment = max(0., float(np.random.default_rng(row['evaluation_seed']).normal(mean, sd))) if sd else mean
        area = {1: 2, 2: 3}[identifier]
        scenario = 5000. + 10. * increment * area
        expected[outer, identifier, repeat] = scenario - 5000.
    return expected


def _assert_moments(actual, values):
    """Compare report moments with elementary statistics of an expected ledger.

    Parameters
    ----------
    actual : dict
        Published or retained scalar statistics.
    values : sequence of float
        Independently expected responses for the same finite population.
    """
    assert actual['n'] == len(values)
    assert actual['mean'] == pytest.approx(statistics.fmean(values), rel=1e-12, abs=1e-10)
    assert actual['sample_sd'] == pytest.approx(statistics.stdev(values), rel=1e-10, abs=1e-9)


@pytest.mark.parametrize('mode', MODES)
def test_independent_modes_match_physical_and_finite_response_oracles(completed_modes, mode):
    """Carry known physics and scientific draws through both analysis paths.

    Parameters
    ----------
    completed_modes : dict
        Shared saved population evaluated under all three scientific settings.
    mode : str
        Fixed deterministic, perturbed deterministic or stochastic setting.
    """
    case = completed_modes[mode]
    expected = _expected_changes(case)
    count = 4 if mode == 'deterministic' else 8
    assert len(expected) == len(case['records']) == count
    assert len({row['evaluation_seed'] for row in case['records']}) == count
    for row in case['records']:
        outer, identifier, repeat = (row[k] for k in ('parameter_set_id', 'realization_id', 'replicate_id'))
        change = expected[outer, identifier, repeat]
        assert row['values']['recharge_volume']['basin'] == {
            'baseline': 5000., 'scenario': 5000. + change, 'change': change,
        }
        assert row['values']['treated_area_proxy'] == {
            'a': {'scenario': 2. if identifier == 1 else 0.},
            'b': {'scenario': 3. if identifier == 2 else 0.},
        }
        assert row['bmp_count'] == 1
        assert row['total_cost_usd'] == {1: 100., 2: 300.}[identifier]
        assert row['inventory_sha256'] == case['hashes'][identifier]

    changes = list(expected.values())
    achieved = sum(value >= 200 for value in changes)
    ratios = [{1: 100., 2: 300.}[identifier] / value
              for (_, identifier, _), value in expected.items() if value > 0]
    for kind in ('published', 'retained'):
        report = case[kind]
        physical = report['evaluated_implementation']
        assert physical['n_inventories'] == physical['bmp_count']['n'] == 2
        assert physical['total_cost_usd']['known'] == 2
        assert physical['total_cost_usd']['unknown'] == 0
        _assert_moments(physical['total_cost_usd']['known_cost_statistics'], [100., 300.])
        for quantity, values in (
            ('baseline', [5000.] * count),
            ('scenario', [5000. + value for value in changes]),
            ('change', changes),
        ):
            stats = report['metrics']['recharge_volume']['basin'][quantity]
            _assert_moments(stats['pooled'] if kind == 'published' else stats, values)
        for location, area in (('a', 2.), ('b', 3.)):
            stats = report['metrics']['treated_area_proxy'][location]['scenario']
            _assert_moments(stats['pooled'] if kind == 'published' else stats, [0., area] * (count // 2))
        decisions = report['decisions']
        assert decisions['n_evaluations'] == count
        assert decisions['targets']['recharge_goal'] == {
            'n': count, 'attained': achieved, 'unknown': 0,
            'fraction_lower': achieved / count, 'fraction_upper': achieved / count,
        }
        assert decisions['within_budget']['attained'] == count
        assert decisions['joint_budget_all_targets']['attained'] == achieved
        effectiveness = decisions['cost_effectiveness']
        assert effectiveness['positive_benefit'] == len(ratios)
        assert effectiveness['nonpositive_benefit'] == count - len(ratios)
        assert effectiveness['unknown_cost_positive_benefit'] == 0
        _assert_moments(effectiveness['cost_per_beneficial_unit'], ratios)
        for outer in range(1, case['config']['experiment']['parameter_sets'] + 1):
            conditional = [value for (o, _, _), value in expected.items() if o == outer]
            decision = report['decisions_by_parameter_set'][str(outer)]
            assert decision['n_evaluations'] == 4
            assert decision['targets']['recharge_goal']['attained'] == sum(value >= 200 for value in conditional)
            uncertainty = report['metrics'] if kind == 'published' else report['uncertainty_metrics']
            _assert_moments(
                uncertainty['recharge_volume']['basin']['change']['by_parameter_set'][str(outer)],
                conditional,
            )

    variances = (
        case['published']['metrics']['recharge_volume']['basin']['change']['variance'],
        case['retained']['uncertainty_metrics']['recharge_volume']['basin']['change']['variance'],
    )
    if mode != 'stochastic':
        means = ([10.] if mode == 'deterministic' else [
            case['manifest']['sampled_parameters'][str(o)]['increment_mm'] for o in (1, 2)
        ])
        mean, variance = statistics.fmean(means), statistics.pvariance(means)
        components = {
            'between_parameter_sets': 625. * variance,
            'between_inventories': 25. * mean**2,
            'parameter_inventory_interaction': 25. * variance,
            'within_combination': 0.,
        }
        for actual in variances:
            assert actual['components'] == pytest.approx(components, rel=1e-10, abs=1e-8)
            assert actual['population_variance'] == pytest.approx(sum(components.values()), rel=1e-10)
        if mode == 'perturbed':
            assert variance > 0
        for outer in range(1, len(means) + 1):
            for identifier in (1, 2):
                assert expected[outer, identifier, 1] == expected[outer, identifier, 2]
    else:
        # A two-repeat cell has population variance (first - second)^2 / 4.
        squared_differences = [
            (expected[outer, identifier, 1] - expected[outer, identifier, 2])**2
            for outer in (1, 2) for identifier in (1, 2)
        ]
        within = statistics.fmean(squared_differences) / 4.
        assert within > 0
        for actual in variances:
            assert actual['components']['within_combination'] == pytest.approx(within, rel=1e-10)
            assert actual['population_variance'] == pytest.approx(statistics.pvariance(changes), rel=1e-10)


def test_fixed_mode_has_hand_computed_quantiles_and_new_decisions(completed_modes):
    """Verify exact numeric anchors and changed criteria without reevaluation.

    Parameters
    ----------
    completed_modes : dict
        Completed independent runs, including four fixed deterministic responses.
    """
    case = completed_modes['deterministic']
    published = case['published']['metrics']['recharge_volume']['basin']['change']['pooled']
    retained = case['retained']['metrics']['recharge_volume']['basin']['change']
    for stats in (published, retained):
        assert stats['n'] == 4 and stats['mean'] == 250.
        assert stats['sample_sd'] == pytest.approx(100. / math.sqrt(3.))
    assert published['quantiles'] == {
        'method': 'exact', 'sample_size': 4, 'p05': 200., 'p50': 250., 'p95': 300.,
    }
    assert {key: retained[key] for key in ('p05', 'p50', 'p95')} == {
        'p05': 200., 'p50': 250., 'p95': 300.,
    }
    for report in (case['published'], case['retained']):
        ratio = report['decisions']['cost_effectiveness']['cost_per_beneficial_unit']
        # Mean individual ratios is 0.75; ratio of mean cost to mean benefit is 0.8.
        assert ratio['n'] == 4 and ratio['mean'] == .75
        assert ratio['sample_sd'] == pytest.approx(math.sqrt(1. / 12.))
        assert report['decisions']['targets']['recharge_goal']['attained'] == 4
    targets = deepcopy(case['config']['targets'])
    targets[0]['threshold'] = 300
    changed = _analyze(case['directory'], 'records', targets, 100, 'new_decisions')
    decisions = changed['decisions']
    assert decisions['n_evaluations'] == 4
    assert decisions['targets']['recharge_goal']['attained'] == 2
    assert decisions['targets']['recharge_goal']['fraction_lower'] == .5
    assert decisions['within_budget']['attained'] == 2
    assert decisions['within_budget']['fraction_lower'] == .5
    assert decisions['joint_budget_all_targets']['attained'] == 0
    assert decisions['joint_budget_all_targets']['unknown'] == 0
    assert decisions['cost_effectiveness']['cost_per_beneficial_unit']['mean'] == .75
    assert changed['evaluated_implementation']['n_inventories'] == 2
