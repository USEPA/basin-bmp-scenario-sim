"""Independent strategy analysis with physical and scientific denominators."""
import json
import sqlite3
from contextlib import closing
from hashlib import sha256

import pytest
import yaml

from basin_bmp_sim.analysis.decision_support import implementation_summary, decision_summary
from basin_bmp_sim.analysis.strategy_comparison import pareto_flags
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from test_inventory_evaluation import strategy, config


def dump(path, value):
    """Write a YAML fixture and return its path.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    value : object
        Candidate value supplied to the behavior under test.

    Returns
    -------
    pathlib.Path
        Constructed or selected ``path`` fixture value.
    """
    path.write_text(yaml.safe_dump(value), encoding='utf-8')
    return path


def read(path):
    """Read a JSON result or manifest from the test output directory.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.

    Returns
    -------
    object
        Result of the fixture call to ``json.loads``.
    """
    return json.loads(path.read_text(encoding='utf-8'))


def objective():
    """Build a paired-change objective with an explicit favorable direction.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    return dict(metric='recharge_volume', location='basin', quantity='change', direction='increase')


def target():
    """Build an environmental target with an inclusive comparison operator.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    return dict(name='goal', metric='recharge_volume', location='basin', quantity='change', operator='>=', threshold=10)


def test_spatial_counts_include_zero_parcels_and_distinguish_host_treatment():
    """Verify spatial counts include zero parcels and distinguish host treatment."""
    cfg = strategy()
    cfg['parcels'].append(dict(pid='c', area_ha=1, perim_m=100, weight=0, eligible_cps=[]))
    gen = BMPStrategy(cfg)
    first, second = gen.generate(1, 3), gen.generate(2, 4)
    # A custom external design can affect additional parcels; built-in infield cannot.
    for inv in (first, second):
        inv['placements'][0]['design']['family'] = 'custom_multisite'
    first['placements'][0]['design']['treated'].append(dict(pid='c', fraction=.5))
    second['placements'][0]['design']['treated'].append(dict(pid='c', fraction=0))
    report = implementation_summary([first, second], cfg['parcels'], cfg['practices'])
    c = next(row for row in report['parcels'] if row['pid']=='c')
    assert c['host_count']==0 and c['treated_count']==1 and c['treated_fraction_of_inventories']==.5
    assert len(report['eligible_pairs'])==2
    assert report['practices'][0]['inventory_fraction']==1
    assert report['total_cost_usd']['unknown']==2


@pytest.mark.parametrize(('direction', 'sign', 'operator', 'reverse'), [
    ('increase', 1, '>=', '<='), ('decrease', -1, '<=', '>='),
])
def test_budget_bounds_and_cost_effectiveness(direction, sign, operator, reverse):
    """Verify budget bounds and cost effectiveness.

    Parameters
    ----------
    direction : str
        Direction selected by the parameterized test.
    sign : object
        Sign selected by the parameterized test.
    operator : str
        Operator selected by the parameterized test.
    reverse : str
        Reverse selected by the parameterized test.
    """
    def row(cost, change):
        """Build a cost and paired-response record for decision analysis.

        Parameters
        ----------
        cost : object
            Cost supplied by the fixture or patched caller.
        change : object
            Input change or paired environmental change exercised by the test.

        Returns
        -------
        dict
            Fixture mapping containing ``total_cost_usd``, ``values``.
        """
        return {'total_cost_usd': cost, 'values': {'recharge_volume': {'basin': {'change': sign * change}}}}
    results = [row(100,20),row(None,21),row(200,20),row(None,-1),row(0,0)]
    goal = dict(target(), operator=operator, threshold=sign * 20)
    cap = dict(goal, name='cap', operator=reverse)
    d = decision_summary(results, [goal, cap], 100, dict(objective(), direction=direction))
    assert d['targets']['goal']['attained'] == 3
    assert d['targets']['cap']['attained'] == 4
    assert d['all_targets']['attained'] == 2
    assert d['joint_budget_targets']['goal']==dict(n=5, attained=1, unknown=1, fraction_lower=.2, fraction_upper=.4)
    assert d['joint_budget_all_targets'] == dict(n=5, attained=1, unknown=0, fraction_lower=.2, fraction_upper=.2)
    assert d['within_budget']['fraction_lower']==.4
    assert d['within_budget']['fraction_upper']==.8
    assert d['cost_effectiveness']['cost_per_beneficial_unit']['mean']==7.5
    assert d['cost_effectiveness']['nonpositive_benefit']==2
    assert d['cost_effectiveness']['unknown_cost_positive_benefit']==1


def test_pareto_multidimensional_and_ties():
    """Verify pareto multidimensional and ties."""
    assert pareto_flags([[1,2,3],[1,2,3],[2,3,3],[2,1,2]]) == [True,True,False,True]
    with pytest.raises(ValueError):
        pareto_flags([[1,2],[1]])


@pytest.fixture
def runs(tmp_path):
    """Produce matching retained and streamed runs for decision comparisons.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.

    Returns
    -------
    dict
        Constructed or selected ``analysis`` fixture value.
    """
    s = strategy()
    s['practices'][0]['cost_components']=[{'unit':'usd/project','statistics':{'value':50}}]
    c = config()
    c['parameters'].pop('increment_mm')
    c['experiment']={'parameter_sets':2,'replicates':3,'inventory_ids':[1,3],
                     'parameter_draws':{'increment_mm':{'classification':'epistemic','distribution':'uniform','low':5,'high':15}}}
    generate_inventories(dump(tmp_path/'s.yaml',s),tmp_path/'inv')
    stream_ensemble(tmp_path/'inv',dump(tmp_path/'e.yaml',c),tmp_path/'ev', source_kind='inventory',retention='detailed')
    analysis = {'schema_version':1,'analysis_mode':'records','strategies':[{'name':'one','results_dir':'ev'}],
                'targets':[target()],'budget_usd':50,'cost_effectiveness':objective()}
    return analysis


def test_crossed_report_counts_and_conditional_decisions(tmp_path,runs):
    """Verify crossed report counts and conditional decisions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    """
    out = analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'report.json')
    row = read(out)['strategies'][0]
    assert row['evaluated_implementation']['n_inventories']==2
    assert row['evaluated_inventory_ids']==[1,3]
    assert row['decisions']['n_evaluations']==12
    assert row['decisions']['joint_budget_all_targets']['fraction_lower']==1
    assert row['decisions_by_parameter_set']['1']['n_evaluations']==6
    assert row['evaluated_implementation']['total_cost_usd']['known']==2
    assert row['decisions']['cost_effectiveness']['cost_per_beneficial_unit']['n']==12


@pytest.mark.parametrize('old_source', [dict(inventory_dir='inv'), dict(stream_dir='ev'),
                                       dict(inventory_dir='inv', evaluation_dir='ev')])
def test_analysis_requires_current_results_source(tmp_path, runs, old_source):
    """Reject removed source aliases instead of interpreting old result layouts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed shared-engine results directory.
    runs : dict
        Current records-analysis configuration.
    old_source : dict
        Removed source shape rejected before any output is published.
    """
    runs['strategies'] = [dict(name='old', **old_source)]
    with pytest.raises(ValueError, match='results_dir|unexpected'):
        analyze_strategies(dump(tmp_path/'a.yaml', runs), tmp_path/'report.json')
    assert not (tmp_path/'report.json').exists()


def test_strategy_comparison(tmp_path,runs):
    """Verify strategy comparison.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    """
    s=strategy()
    s['practices'][0]['cost_components']=[{'unit':'usd/project','statistics':{'value':100}}]
    generate_inventories(dump(tmp_path/'s2.yaml',s),tmp_path/'inv2')
    stream_ensemble(tmp_path/'inv2',tmp_path/'e.yaml',tmp_path/'ev2',source_kind='inventory',retention='detailed')
    runs['strategies'].append({'name':'two','results_dir':'ev2'})
    runs['objectives']=[objective()]
    runs['scientific_comparability_confirmed']=True
    report=read(analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'report.json'))
    assert report['pareto_nondominated']=={'one':True,'two':False}
    runs['scientific_comparability_confirmed']=False
    with pytest.raises(ValueError,match='confirmation'):
        analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'other.json')


def test_pareto_near_tie_preserves_unrounded_objective_means(tmp_path):
    """Verify pareto near tie preserves unrounded objective means.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    physical = dict(strategy(), n_realizations=1)
    physical['practices'][0]['cost_components'] = [{'unit': 'usd/project', 'statistics': {'value': 50}}]
    physical['parcels'][1]['weight'] = 0  # Parcel b stays untreated.
    source = dump(tmp_path / 'strategy.yaml', physical)
    inventories = tmp_path / 'inventories'
    generate_inventories(source, inventories)
    selector = dict(objective(), quantity='baseline')
    untreated = dict(metric='treated_area_proxy', location='b', quantity='scenario', direction='increase')
    threshold = dict(target(), quantity='baseline', threshold=50)
    targets = [threshold, dict(threshold, name='cap', operator='<=')]
    for name, baseline_mm in [('low', 1), ('high', 1.0000000000001)]:
        evaluation = config()
        evaluation['targets'] = targets
        evaluation['parameters']['baseline_recharge_mm'] = baseline_mm
        path = dump(tmp_path / f'{name}.yaml', evaluation)
        stream_ensemble(inventories, path, tmp_path / name, source_kind='inventory', retention='detailed')
    stream_ensemble(source, tmp_path / 'low.yaml', tmp_path / 'stream', retention='summary')

    high = dict(name='high', results_dir='high')
    low = dict(name='low', results_dir='low')
    cases = [
        ('default', 'records', low, None, 12, True),
        ('precise', 'records', low, 17, 17, False),
        ('summary', 'summary', dict(name='low', results_dir='stream'), None, 12, True),
    ]
    for label, mode, low_source, requested_digits, digits, low_nondominated in cases:
        options = dict(schema_version=1, analysis_mode=mode, strategies=[low_source, high], targets=targets,
                       scientific_comparability_confirmed=True, objectives=[untreated, selector, untreated])
        if requested_digits is not None:
            options['pareto_significant_digits'] = requested_digits
        plan = dump(tmp_path / 'analysis.yaml', options)
        report = read(analyze_strategies(plan, tmp_path / f'{label}.json'))
        lower, higher = report['strategies']
        # Recharge volume is 10 times the baseline depth across five hectares.
        assert lower['objective_means'] == [0., 50., 0.]
        assert higher['objective_means'] == [0., 10 * 1.0000000000001 * 5, 0.]
        assert lower['decisions']['all_targets']['attained'] == 1
        assert higher['decisions']['all_targets']['attained'] == 0
        assert report['pareto_significant_digits'] == digits
        assert report['pareto_nondominated'] == {'low': low_nondominated, 'high': True}


@pytest.mark.parametrize('filename',['stream.sqlite','evaluation.yaml','summary.json'])
def test_tampered_evaluation_rejected(tmp_path,runs,filename):
    """Verify tampered evaluation rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    filename : str
        Path used for the filename fixture or test output.
    """
    p=tmp_path/'ev'/filename
    p.write_bytes(p.read_bytes()+b' ')
    expected = {
        'stream.sqlite': 'verified complete',
        'evaluation.yaml': 'snapshot differs',
        'summary.json': 'Artifact hash mismatch: .*summary[.]json',
    }
    with pytest.raises(ValueError,match=expected[filename]):
        analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'report.json')
    assert not (tmp_path/'report.json').exists()


@pytest.mark.parametrize('changed', [
    'analysis.yaml', 'ev/resolved_strategy.yaml', 'ev/stream.sqlite',
    'ev/summary.json', 'ev/run_manifest.json',
])
def test_analysis_rechecks_sources_before_publishing(tmp_path, runs, monkeypatch, changed):
    """Verify analysis rechecks sources before publishing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    changed : str
        Changed selected by the parameterized test.
    """
    from basin_bmp_sim.execution import analyze_inventory

    analysis = dump(tmp_path / 'analysis.yaml', runs)
    changed_path = tmp_path / changed
    compare = analyze_inventory.pareto_comparison

    def change_after_reading(*args, **kwargs):
        """Modify an input after analysis to exercise final hash verification.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Constructed or selected ``frontier`` fixture value.
        """
        frontier = compare(*args, **kwargs)
        # Alter a consumed artifact only after the report has been computed.
        with changed_path.open('ab') as file:
            file.write(b'\n')
        return frontier

    monkeypatch.setattr(analyze_inventory, 'pareto_comparison', change_after_reading)
    report = tmp_path / 'report.json'
    with pytest.raises(ValueError, match='hash mismatch|changed during analysis|verified complete|snapshot differs'):
        analyze_strategies(analysis, report)
    assert not report.exists()


def test_wrong_identity_even_with_updated_hash(tmp_path, runs):
    """Reject a physical identity mismatch even after its database is rehashed.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed result database and report destination.
    runs : dict
        Current records-analysis configuration.
    """
    path = tmp_path/'ev'/'stream.sqlite'
    with closing(sqlite3.connect(path)) as database, database:
        payload = database.execute('SELECT payload FROM evaluations WHERE inventory_id=1 AND parameter_set_id=1 AND replicate_id=1').fetchone()[0]
        row = json.loads(payload)
        row['total_cost_usd'] = 0
        database.execute('UPDATE evaluations SET payload=? WHERE inventory_id=1 AND parameter_set_id=1 AND replicate_id=1', (json.dumps(row),))
    manifest = tmp_path/'ev'/'run_manifest.json'
    value = read(manifest)
    value['database_sha256'] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='Evaluation identity or inventory mismatch'):
        analyze_strategies(dump(tmp_path/'a.yaml', runs), tmp_path/'report.json')
    assert not (tmp_path/'report.json').exists()


def test_overlapping_report_rejected(tmp_path,runs):
    """Verify overlapping report rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    """
    with pytest.raises(ValueError,match='overlap'):
        analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'ev'/'report.json')


def test_whole_inventory_budget_in_record_analysis(tmp_path, runs):
    """Count affordability over the evaluated physical population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed results and report destination.
    runs : dict
        Current records-analysis configuration.
    """
    runs['budget_usd'] = 49
    row = read(analyze_strategies(dump(tmp_path/'a.yaml', runs), tmp_path/'report.json'))['strategies'][0]
    assert row['decisions']['within_budget']['fraction_upper'] == 0


def test_incomplete_grid_rejected(tmp_path, runs):
    """Reject a rehashed database with a missing scientific grid coordinate.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed result database and report destination.
    runs : dict
        Current records-analysis configuration.
    """
    path = tmp_path/'ev'/'stream.sqlite'
    with closing(sqlite3.connect(path)) as database, database:
        database.execute('DELETE FROM evaluations WHERE inventory_id=1 AND parameter_set_id=1 AND replicate_id=1')
    manifest = tmp_path/'ev'/'run_manifest.json'
    value = read(manifest)
    value['database_sha256'] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='grid is incomplete'):
        analyze_strategies(dump(tmp_path/'a.yaml', runs), tmp_path/'report.json')


def test_unknown_cost_precludes_frontier(tmp_path,runs):
    """Verify unknown cost precludes frontier.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    """
    generate_inventories(dump(tmp_path/'s2.yaml',strategy()),tmp_path/'inv2')
    stream_ensemble(tmp_path/'inv2',tmp_path/'e.yaml',tmp_path/'ev2',source_kind='inventory',retention='detailed')
    runs['strategies'].append({'name':'two','results_dir':'ev2'})
    runs['objectives']=[objective()]
    runs['scientific_comparability_confirmed']=True
    with pytest.raises(ValueError,match='known costs'):
        analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'report.json')


def test_ordinary_evaluation_and_report_settings(tmp_path,runs):
    """Verify ordinary evaluation and report settings.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runs : object
        Completed runs or run definitions used for the comparison.
    """
    stream_ensemble(tmp_path/'inv',dump(tmp_path/'ordinary.yaml',config()),tmp_path/'ordinary',source_kind='inventory',retention='detailed')
    runs['strategies'][0]['results_dir']='ordinary'
    report=read(analyze_strategies(dump(tmp_path/'a.yaml',runs),tmp_path/'report.json'))
    assert report['targets']==[target()] and report['budget_usd']==50
    assert report['cost_effectiveness']==objective()
    row=report['strategies'][0]
    assert row['decisions']['n_evaluations']==3
    assert row['evaluated_implementation']['n_inventories']==3
    assert 'experiment' not in row
