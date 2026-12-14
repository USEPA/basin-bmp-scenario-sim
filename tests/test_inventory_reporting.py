"""Optional BMP attribution and graphical reporting, including bounded streaming."""
import copy
from hashlib import sha256
import json
import logging

import numpy as np
import pytest
import yaml

from basin_bmp_sim.analysis import attributed_trajectories
from basin_bmp_sim.config.analysis import parse_trajectory
from basin_bmp_sim.execution import stream_inventory as runner
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.analysis.reporting.inventory_figures import plot_report
from basin_bmp_sim.contracts.evaluation import parse_metrics, validate_impacts, MetricSpec
from basin_bmp_sim.execution.evaluation import evaluate_inventory
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from reference_backend.inventory_demo import create_evaluator
from annual_input_fixtures import science_inputs
from test_inventory_evaluation import config, strategy
from test_streaming_ensemble import _write, _summary, _counts
from test_inventory_decisions import objective
from annual_case_fixtures import _case
from test_annual_inventory_evaluator import _inventory
from test_independent_afo_evaluation import _payload, _separate_receiver, _inventory as afo_inventory, _config


def test_optional_attribution_and_reconciliation():
    """Verify optional attribution and reconciliation."""
    cfg = config()
    metrics = parse_metrics(cfg['metrics'])
    inventory = BMPStrategy(strategy()).generate(1, 7)
    model = create_evaluator(cfg['parameters'], {})
    plain = evaluate_inventory(inventory, model, metrics, 42)
    row = evaluate_inventory(inventory, model, metrics, 42, attributed_impacts=True)
    assert {k:v for k,v in row.items() if k != 'bmp_impacts'} == plain
    assert row['bmp_impacts'][0]['changes']['recharge_volume']['basin'] == pytest.approx(row['values']['recharge_volume']['basin']['change'])
    bad = copy.deepcopy(row['bmp_impacts'])
    bad[0]['changes']['recharge_volume']['basin'] += 10
    with pytest.raises(ValueError, match='reconcile'):
        validate_impacts(bad, inventory, metrics, row['values'])
    bad[0]['placement_id'] += 1
    with pytest.raises(ValueError, match='order'):
        validate_impacts(bad, inventory, metrics, row['values'])
    def without_impacts(i, rng):
        """Expose ordinary evaluation while withholding optional BMP attribution.

        Parameters
        ----------
        i : int
            Index selecting the fixture item or realization.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``model``.
        """
        return model(i, rng)
    without_impacts.metric_specs = model.metric_specs
    with pytest.raises(ValueError, match='does not support'):
        evaluate_inventory(inventory, without_impacts, metrics, 42, attributed_impacts=True)


@pytest.mark.parametrize('case', ['mixed_plet', 'statistical_multi'])
def test_native_annual_attribution(case, tmp_path):
    """Verify native annual attribution.

    Parameters
    ----------
    case : str
        Parametrized combination of inputs and expectations.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared, cfg, _ = _case(case)
    cfg.update(bmp_fail_rate=0.)
    inv = _inventory()
    prepared = science_inputs(shared)
    def evaluate(i, rng):
        """Evaluate the synthetic inventory response for this regression.

        Parameters
        ----------
        i : int
            Index selecting the fixture item or realization.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``evaluate_annual_inventory``.
        """
        return evaluate_annual_inventory(cfg, prepared, i, rng, logging.getLogger(__name__))
    def attributed(i, rng):
        """Return the fixture response and per-placement attribution.

        Parameters
        ----------
        i : int
            Index selecting the fixture item or realization.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``evaluate_annual_inventory``.
        """
        return evaluate_annual_inventory(cfg, prepared, i, rng, logging.getLogger(__name__), attributed_impacts=True)
    evaluate.evaluate_with_impacts = attributed
    metrics = tuple(MetricSpec(f'{p}_export', 'kg/yr', 'outlet', ('O1',), 'annual', True) for p in shared['pollutants'])
    evaluate.metric_specs = metrics
    row = evaluate_inventory(inv, evaluate, metrics, 7, attributed_impacts=True)
    assert len(row['bmp_impacts']) == inv['bmp_count']
    assert row['values'] == evaluate_inventory(inv, evaluate, metrics, 7)['values']


@pytest.mark.parametrize('mode', ['statistical', 'plet_rusle', 'concentration'])
def test_native_afo_attribution(mode, tmp_path):
    """Verify native AFO attribution.

    Parameters
    ----------
    mode : str
        Scientific or execution mode selected for this test case.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared = _payload(mode)
    if mode == 'statistical':
        _separate_receiver(shared)
    cfg = _config()
    inv = afo_inventory(shared)
    metrics = tuple(MetricSpec(f'{p}_export', 'kg/yr', 'outlet', tuple(shared['outlet_oids']), 'annual', True) for p in shared['pollutants'])
    prepared = science_inputs(shared)
    def model(i,rng):
        """Evaluate the annual inventory with the configured feedlot practice codes.

        Parameters
        ----------
        i : int
            Index selecting the fixture item or realization.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``evaluate_annual_inventory``.
        """
        return evaluate_annual_inventory(cfg, prepared, i, rng, logging.getLogger(__name__), feedlot_practice_codes=[340])
    def attributed(i,rng):
        """Return the fixture response and per-placement attribution.

        Parameters
        ----------
        i : int
            Index selecting the fixture item or realization.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``evaluate_annual_inventory``.
        """
        return evaluate_annual_inventory(cfg, prepared, i, rng, logging.getLogger(__name__), feedlot_practice_codes=[340], attributed_impacts=True)
    model.evaluate_with_impacts = attributed
    model.metric_specs = metrics
    row = evaluate_inventory(inv, model, metrics, 42, attributed_impacts=True)
    assert row['values'] == evaluate_inventory(inv, model, metrics, 42)['values']
    if mode == 'statistical':
        assert row['bmp_impacts'][0]['changes']['TN_export']['O1'] < 0
        assert row['bmp_impacts'][0]['changes']['TN_export']['O2'] > 0


def test_trajectory_signed_and_unknown_cost():
    """Verify trajectory signed and unknown cost."""
    inv = {'placements':[{'cost_usd': 10.}, {'cost_usd': 20.}]}
    row = {'realization_id':1, 'values':{'m':{'L':{'baseline':100., 'scenario':95., 'change':-5.}}},
           'bmp_impacts':[{'changes':{'m':{'L':-10.}}},{'changes':{'m':{'L':5.}}}]}
    t = [{'name':'target','metric':'m','location':'L','quantity':'scenario','operator':'<=','threshold':92.}]
    cfg = {'budgets_usd':[0.,10.,30.], 'sample_size':1}
    state = {}
    attributed_trajectories.update(state,cfg,inv,row,t)
    assert attributed_trajectories.trajectory(inv,row)['changes']['m']['L'] == [0.,-10.,-5.]
    assert [r['attained'] for r in attributed_trajectories.report(state,cfg,t)['budget_attainment']['target']] == [0,1,0]
    inv['placements'][1]['cost_usd'] = None
    attributed_trajectories.update(state,cfg,inv,{**row,'realization_id':2},t)
    result = attributed_trajectories.report(state,cfg,t)
    assert len(result['sample']) == 1
    assert all(r['unknown'] == 1 for r in result['budget_attainment']['target'])


def test_saved_and_generated_sources_support_common_reporting(tmp_path):
    """Verify one reporting surface for saved and generated inventory sources.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    pytest.importorskip('matplotlib')
    s,e,cfg = _write(tmp_path, nested=True)
    cfg['trajectory'] = {'budgets_usd':[0,100,200], 'sample_size':3, 'envelope_sample_size':5,
                         'response_grids':[{'metric':'recharge_volume','location':'basin','direction':'increase',
                                            'bmp_counts':[0,1,2,4], 'thresholds_percent':[0,1,10]}]}
    e.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    inv,ev,stream = [tmp_path/p for p in ('inv','ev','stream')]
    generate_inventories(s,inv)
    runner.stream_ensemble(inv,e,ev,source_kind='inventory',retention='detailed',
                           budget_usd=100,quantile_sample_size=5,cost_effectiveness=objective())
    runner.stream_ensemble(s,e,stream,retention='summary',workers=2,batch_size=2,
                           budget_usd=100,quantile_sample_size=5,cost_effectiveness=objective())
    assert _counts(stream) == (0,0)
    assert _summary(ev)['trajectories'] == _summary(stream)['trajectories']
    hist = _summary(stream)['distributions']['recharge_volume']['basin']['change']
    assert hist['method'] == 'uniform_reservoir_v1' and sum(hist['counts']) == 5
    analysis = dict(schema_version=1, strategies=[dict(name='saved',results_dir='ev'),
                   dict(name='generated',results_dir='stream')], targets=cfg['targets'], budget_usd=100,
                   objectives=[objective()], cost_effectiveness=objective(),scientific_comparability_confirmed=True)
    a = tmp_path/'analysis.yaml'
    a.write_text(yaml.safe_dump(analysis),encoding='utf-8')
    report = analyze_strategies(a,tmp_path/'report.json')
    index = plot_report(report,tmp_path/'plots',metric='recharge_volume',location='basin')
    plots = json.loads(index.read_text())['plots']
    assert {p['kind'] for p in plots} == {'trajectory','budget','distribution','variance','conditional','tradeoff','effectiveness','envelope','threshold','heatmap'}
    for p in plots:
        assert '<svg' in (index.parent/p['file']).read_text(encoding='utf-8')
    filtered = plot_report(report,tmp_path/'filtered',kinds=['budget'])
    assert all(p['kind']=='budget' for p in json.loads(filtered.read_text())['plots'])
    with pytest.raises(ValueError, match='new'):
        plot_report(report,tmp_path/'plots')


def test_normalized_response_grid_counts_and_missing_values():
    """Verify normalized response grid counts and missing values."""
    metrics = (MetricSpec('m', 'kg/yr', 'outlet', ('L',), 'annual', True),)
    targets = [{'name':'goal','metric':'m','location':'L','quantity':'change','operator':'<=','threshold':-10.}]
    cfg = parse_trajectory({'budgets_usd':[0,10,30], 'sample_size':0, 'envelope_sample_size':10,
        'response_grids':[{'metric':'m','location':'L','direction':'decrease','bmp_counts':[0,1,2,3],
                           'thresholds_percent':[0,5,10], 'target':'goal'}]}, metrics, targets)
    inv = {'placements':[{'cost_usd':10.}, {'cost_usd':20.}]}
    row = {'realization_id':1,'values':{'m':{'L':{'baseline':100.,'scenario':95.,'change':-5.}}},
           'bmp_impacts':[{'changes':{'m':{'L':-10.}}},{'changes':{'m':{'L':5.}}}]}
    state = {}
    attributed_trajectories.update(state,cfg,inv,row,targets)
    # Zero baseline makes relative change undefined; the absolute response is still valid.
    zero = copy.deepcopy(row)
    zero['realization_id'] = 2
    zero['values']['m']['L'].update(baseline=0., scenario=-5.)
    attributed_trajectories.update(state,cfg,inv,zero,targets)
    # Unknown total cost means we cannot infer the affordable prefix.
    unknown = copy.deepcopy(inv)
    unknown['placements'][1]['cost_usd'] = None
    attributed_trajectories.update(state,cfg,unknown,{**row,'realization_id':3},targets)
    result = attributed_trajectories.report(state,cfg,targets)
    assert not result['sample']
    grid = result['response_grids'][0]
    assert grid['envelope_method'] == 'exact'
    assert grid['axes']['count']['responses']['absolute'][1]['quantiles'] == [10.]*5
    assert grid['axes']['count']['responses']['percent_baseline'][1]['n_valid'] == 2
    assert grid['axes']['count']['responses']['percent_target'][3]['quantiles'] == [50.]*5
    assert grid['axes']['cost']['responses']['absolute'][1]['n_valid'] == 2
    assert grid['axes']['cost']['responses']['percent_baseline'][1]['n_valid'] == 1
    assert grid['budget_attainment'][1][2] == {'attained':1,'unknown':2,'fraction_lower':1/3,'fraction_upper':1.}
    assert grid['budget_attainment'][2][2]['attained'] == 0  # adverse second BMP
    assert grid['budget_attainment'][2][1]['attained'] == 1
    # Arbitrary result arrival order must not change the bounded envelopes.
    cfg['envelope_sample_size'] = 1
    states = [{},{}]
    entries = [(inv,row),(inv,zero),(unknown,{**row,'realization_id':3})]
    for st, seq in zip(states,(entries, reversed(entries))):
        for i,r in seq:
            attributed_trajectories.update(st,cfg,i,r,targets)
    assert attributed_trajectories.report(states[0],cfg,targets) == attributed_trajectories.report(states[1],cfg,targets)
    assert len(states[0]['response_grids']['0']['sample']) == 1
    assert attributed_trajectories.report(states[0],cfg,targets)['response_grids'][0]['budget_attainment'] == grid['budget_attainment']


@pytest.mark.parametrize('override', [{'direction':'unknown'}, {'bmp_counts':[1,0]}, {'thresholds_percent':[5,5]}, {'target':'missing'}, {'metric':'wrong'}])
def test_response_grid_rejects_invalid_specification(override):
    """Verify response grid rejects invalid specification.

    Parameters
    ----------
    override : dict
        Override selected by the parameterized test.
    """
    metrics = (MetricSpec('m','kg/yr','outlet',('L',),'annual',True),)
    with pytest.raises(ValueError):
        parse_trajectory({'budgets_usd':[0,10], 'response_grids':[{
            'metric':'m','location':'L','direction':'decrease', **override}]}, metrics, [])


def test_plot_index_explains_degenerate_and_small_sample_outputs(tmp_path):
    """Verify plot index explains degenerate and small sample outputs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    pytest.importorskip('matplotlib')
    from basin_bmp_sim.analysis.evaluation_summaries import distribution
    target = {'name':'goal','metric':'m','location':'L','quantity':'change','operator':'>=','threshold':1.}
    row = {'name':'only_strategy','metrics_schema':[{'name':'m','unit':'kg/yr'}],
           'distributions':{'m':{'L':{'baseline':distribution([10.,10.,10.],method='exact'),
                                      'change':distribution([1.,2.,3.],method='exact')}}},
           'metrics':{'m':{'L':{'baseline':{'variance':{'components':{'between_parameter_sets':0.}}}}}},
           'decisions_by_parameter_set':{'1':{'targets':{'goal':{'fraction_lower':1.}}},
                                         '2':{'targets':{'goal':{'fraction_lower':1.}}}},
           'evaluated_implementation':{'total_cost_usd':{'known':3,'unknown':0,'known_cost_statistics':{'mean':100.}}},
           'decisions':{'targets':{'goal':{'fraction_lower':1.}},'cost_effectiveness':{'cost_per_beneficial_unit':{'mean':50.,'n':3}}}}
    report = {'kind':'bmp_inventory_decision_report','schema_version':1,'strategies':[row], 'targets':[target],
              'cost_effectiveness':{'metric':'m','location':'L','quantity':'change','direction':'increase'}}
    p = tmp_path/'report.json'
    p.write_text(json.dumps(report),encoding='utf-8')
    result = json.loads(plot_report(p,tmp_path/'plots').read_text(encoding='utf-8'))
    assert len(result['plots']) == 1 and result['plots'][0]['quantity'] == 'change'
    for entry in result['plots']:
        assert entry['sha256'] == sha256((tmp_path/'plots'/entry['file']).read_bytes()).hexdigest()
    assert 'observations' in result['plots'][0]['title']
    assert {x['kind'] for x in result['skipped']} == {'distribution','variance','conditional','tradeoff','effectiveness'}
    assert next(x for x in result['skipped'] if x['kind']=='distribution')['value'] == 10.
