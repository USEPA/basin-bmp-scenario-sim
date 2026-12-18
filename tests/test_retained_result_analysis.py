"""Exact post hoc analysis of verified retained results without running science."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import sqlite3

import pytest
import yaml

from basin_bmp_sim.execution import analyze_inventory
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.retained_evaluations import load_retained_stream_results
from basin_bmp_sim.outputs.streaming import load_streaming_summary
from test_streaming_ensemble import _write


def _read(path):
    """Decode one completed JSON artifact.

    Parameters
    ----------
    path : pathlib.Path
        Artifact written by a test workflow.

    Returns
    -------
    dict
        Parsed artifact content.
    """
    return json.loads(path.read_text(encoding='utf-8'))


def _analyze(root, source, *, targets=None, mode='records', name='report', budget=100,
             effectiveness=True):
    """Write and run a post hoc analysis using explicit decision criteria.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing completed source runs.
    source : dict
        Named stream or inventory/evaluation source entry.
    targets : list of dict or None, optional
        New target definitions; None uses the standard test target.
    mode : str, optional
        Published-summary or retained-record analysis mode.
    name : str, optional
        Distinct configuration and output stem for repeated analyses.
    budget : float or None, optional
        Whole-inventory affordability threshold in USD.
    effectiveness : bool, optional
        Whether to request recharge cost-effectiveness statistics.

    Returns
    -------
    dict
        Completed decision report.
    """
    if targets is None:
        targets = [dict(name='new_goal', metric='recharge_volume', location='basin',
                        quantity='change', operator='>=', threshold=150)]
    config = dict(schema_version=1, analysis_mode=mode, strategies=[source], targets=targets)
    if budget is not None:
        config['budget_usd'] = budget
    if effectiveness:
        config['cost_effectiveness'] = dict(metric='recharge_volume', location='basin',
                                            quantity='change', direction='increase')
    path = root / f'{name}.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    return _read(analyze_strategies(path, root / f'{name}.json'))


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('retention', ['compact', 'detailed'])
def test_exact_analysis_agrees_for_saved_and_generated_sources(tmp_path, nested, retention):
    """Saved and newly generated physical sources yield identical exact analyses.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated physical, scientific and reporting directories.
    nested : bool
        Whether the experiment has outer parameter sets and repeated responses.
    retention : str
        Compact scalar or full detailed SQLite retention.
    """
    strategy, evaluation, _ = _write(tmp_path, nested)
    inventories, files, stream = (tmp_path / name for name in ('inventories', 'files', 'stream'))
    generate_inventories(strategy, inventories)
    stream_ensemble(inventories, evaluation, files, source_kind='inventory', retention='detailed')
    stream_ensemble(strategy, evaluation, stream, retention=retention, quantile_sample_size=2)
    a = _analyze(tmp_path, dict(name='a', results_dir='files'), name='files_report')
    b = _analyze(tmp_path, dict(name='b', results_dir='stream'), name='stream_report')
    left, right = a['strategies'][0], b['strategies'][0]
    assert b['analysis_mode'] == 'records'
    assert right['analysis_method'] == 'retained_records'
    assert right['omitted_metrics'] == []
    for key in ('decisions', 'metrics', 'distributions', 'evaluated_inventory_ids'):
        assert left[key] == right[key]
    if nested:
        for key in ('uncertainty_metrics', 'decisions_by_parameter_set'):
            assert left[key] == right[key]
        assert right['evaluated_inventory_ids'] == [1, 3, 5, 7]
        assert right['decisions']['n_evaluations'] == 48
        assert set(right['uncertainty_metrics']['recharge_volume']['basin']['change']['by_inventory']) == {'1', '3', '5', '7'}
    assert right['evaluated_implementation']['n_inventories'] == (4 if nested else 7)
    assert right['evaluated_implementation']['total_cost_usd'] == left['evaluated_implementation']['total_cost_usd']
    distribution = right['distributions']['recharge_volume']['basin']['change']
    assert distribution['method'] == 'exact'
    assert distribution['sample_size'] == right['decisions']['n_evaluations']
    assert load_streaming_summary(stream)[1]['distributions']['recharge_volume']['basin']['change']['sample_size'] == 2


def test_compact_metric_subset_is_explicit_and_missing_queries_fail(tmp_path):
    """Retain only supported metrics uniformly despite a few full-detail records.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Inputs and a compact stream retaining one metric and selected full details.
    """
    strategy, evaluation, _ = _write(tmp_path, True)
    stream_ensemble(strategy, evaluation, tmp_path / 'stream', retention='compact',
                    retain_metrics=['recharge_volume'], detail_ids=[1])
    row = _analyze(tmp_path, dict(name='a', results_dir='stream'))['strategies'][0]
    assert [m['name'] for m in row['metrics_schema']] == ['recharge_volume']
    assert set(row['metrics']) == {'recharge_volume'}
    assert row['omitted_metrics'] == ['treated_area_proxy']
    missing = [dict(name='area_goal', metric='treated_area_proxy', location='a',
                    quantity='scenario', operator='>=', threshold=1)]
    with pytest.raises(ValueError, match='not retained for every evaluation'):
        _analyze(tmp_path, dict(name='a', results_dir='stream'), targets=missing, name='unsupported')
    assert not (tmp_path / 'unsupported.json').exists()


@pytest.mark.parametrize('details', [[], [1, 3], [1, 3, 5, 7]])
def test_summary_detail_selection_must_cover_entire_scientific_population(tmp_path, details):
    """A partial retained subset cannot silently replace the evaluated population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed summary-only run and new analysis destination.
    details : list of int
        Physical IDs whose complete scientific details are saved.
    """
    strategy, evaluation, _ = _write(tmp_path, True)
    stream_ensemble(strategy, evaluation, tmp_path / 'stream', retention='summary', detail_ids=details)
    if len(details) == 4:
        row = _analyze(tmp_path, dict(name='a', results_dir='stream'))['strategies'][0]
        assert row['decisions']['n_evaluations'] == 48
        assert row['evaluated_inventory_ids'] == details
    else:
        with pytest.raises(ValueError, match='every evaluated inventory'):
            _analyze(tmp_path, dict(name='a', results_dir='stream'))
        assert not (tmp_path / 'report.json').exists()


def test_default_summary_mode_never_loads_record_ensemble(tmp_path, monkeypatch):
    """Default reporting keeps bounded aggregate behavior even with detailed storage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Complete detailed run and default analysis configuration.
    monkeypatch : pytest.MonkeyPatch
        Fixture making an attempted retained-record scan observable.
    """
    strategy, evaluation, config = _write(tmp_path, True)
    stream_ensemble(strategy, evaluation, tmp_path / 'stream', retention='detailed')

    def forbidden(*args, **kwargs):
        """Fail if a summary report tries to materialize individual evaluations.

        Parameters
        ----------
        *args : tuple
            Unexpected reader arguments.
        **kwargs : dict
            Unexpected reader options.
        """
        raise AssertionError('Summary mode must not read retained rows')

    monkeypatch.setattr(analyze_inventory, 'load_retained_stream_results', forbidden)
    path = tmp_path / 'summary.yaml'
    path.write_text(yaml.safe_dump(dict(schema_version=1, strategies=[dict(name='a', results_dir='stream')],
                                        targets=config['targets'])), encoding='utf-8')
    report = _read(analyze_strategies(path, tmp_path / 'summary_report.json'))
    assert report['analysis_mode'] == 'summary'
    assert report['strategies'][0]['analysis_method'] == 'published_summary'


def _corrupt_record(root, case):
    """Rehash a deliberately corrupted SQLite record to exercise semantic checks.

    Parameters
    ----------
    root : pathlib.Path
        Completed compact run whose immutable test artifacts are altered.
    case : str
        Missing, additional or internally inconsistent evaluation condition.
    """
    path = root / 'stream.sqlite'
    with closing(sqlite3.connect(path)) as database, database:
        i, o, r, payload = database.execute('SELECT * FROM evaluations ORDER BY inventory_id,parameter_set_id,replicate_id LIMIT 1').fetchone()
        if case == 'missing':
            database.execute('DELETE FROM evaluations WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?', (i, o, r))
        elif case == 'extra':
            database.execute('INSERT INTO evaluations VALUES (999,1,1,?)', (payload,))
        elif case == 'duplicate':
            # A rebuilt table can lose its primary key. Replace the next cell
            # with a duplicate of the first, preserving the total row count.
            database.execute('ALTER TABLE evaluations RENAME TO original')
            database.execute('CREATE TABLE evaluations AS SELECT * FROM original')
            database.execute('DROP TABLE original')
            database.execute('DELETE FROM evaluations WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?',
                             (i, o, r + 1))
            database.execute('INSERT INTO evaluations VALUES (?,?,?,?)', (i, o, r, payload))
        elif case == 'consistent_physical':
            for saved_o, saved_r, saved_payload in database.execute(
                'SELECT parameter_set_id,replicate_id,payload FROM evaluations WHERE inventory_id=?', (i,),
            ).fetchall():
                row = json.loads(saved_payload)
                row.update(bmp_count=99, total_cost_usd=1, inventory_seed=999, inventory_sha256='f' * 64)
                database.execute('UPDATE evaluations SET payload=? WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?',
                                 (json.dumps(row), i, saved_o, saved_r))
        elif case == 'key':
            database.execute('UPDATE evaluations SET inventory_id=999 WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?', (i, o, r))
        else:
            row = json.loads(payload)
            if case == 'payload_id':
                row['realization_id'] += 1
            elif case == 'seed':
                row['evaluation_seed'] += 1
            elif case == 'physical_seed':
                row['inventory_seed'] += 1
            elif case == 'hash':
                row['inventory_sha256'] = 'f' * 64
            elif case == 'cost':
                row['total_cost_usd'] += 1
            elif case == 'paired':
                row['values']['recharge_volume']['basin']['change'] += 1
            elif case == 'metric':
                del row['values']['treated_area_proxy']
            elif case == 'schema':
                row['schema_version'] = True
            elif case == 'impact':
                row['bmp_impacts'] = []
            else:
                raise AssertionError(case)
            database.execute('UPDATE evaluations SET payload=? WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?',
                             (json.dumps(row), i, o, r))
    manifest = _read(root / 'run_manifest.json')
    manifest['database_sha256'] = sha256(path.read_bytes()).hexdigest()
    (root / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


@pytest.mark.parametrize('case', ['missing', 'extra', 'key', 'duplicate', 'payload_id', 'seed', 'physical_seed',
                                  'hash', 'cost', 'paired', 'metric', 'schema', 'impact', 'consistent_physical'])
def test_rehashed_database_cannot_bypass_retained_record_validation(tmp_path, case):
    """Verify complete-grid and scientific meaning checks beyond file hashing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated compact run and corrupted source database.
    case : str
        Semantic corruption remaining after the database digest is updated.
    """
    strategy, evaluation, _ = _write(tmp_path, True)
    root = tmp_path / 'stream'
    stream_ensemble(strategy, evaluation, root, retention='compact')
    _corrupt_record(root, case)
    load_streaming_summary(root)  # Hashes and published counts alone still agree.
    message = 'unexpected or duplicate coordinates' if case in ('key', 'duplicate') else None
    with pytest.raises(ValueError, match=message):
        _analyze(tmp_path, dict(name='a', results_dir='stream'))
    assert not (tmp_path / 'report.json').exists()


@pytest.mark.parametrize('layout', ['detailed', 'compact'])
def test_new_targets_rebuild_or_explicitly_omit_attributed_curves(tmp_path, layout):
    """Do not silently copy old target-attainment curves into a new analysis.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Complete attributed scientific run and new target configuration.
    layout : str
        Full-detail or scalar-only SQLite record storage.
    """
    strategy, evaluation, config = _write(tmp_path, True)
    config['trajectory'] = dict(budgets_usd=[0, 100, 200], sample_size=2,
                               response_grids=[dict(metric='recharge_volume', location='basin',
                                                    direction='increase', target='benefit', bmp_counts=[0, 1])])
    evaluation.write_text(yaml.safe_dump(config), encoding='utf-8')
    stream_ensemble(strategy, evaluation, tmp_path / 'stream', retention=layout)
    source = dict(name='a', results_dir='stream')
    targets = deepcopy(config['targets'])
    targets[0]['threshold'] = 100
    row = _analyze(tmp_path, source, targets=targets)['strategies'][0]
    if layout == 'compact':
        assert 'trajectories' not in row
        assert row['trajectory_analysis']['status'] == 'unavailable'
        assert 'full inventories and BMP impacts or actual model sequences' in row['trajectory_analysis']['reason']
        original = _analyze(tmp_path, source, targets=config['targets'], name='original')['strategies'][0]
        assert original['trajectory_analysis']['status'] == 'unavailable'
        assert 'trajectories' not in original
    else:
        assert row['trajectory_analysis']['status'] == 'recomputed_from_records'
        curves = row['trajectories']
        assert curves['targets'] == targets
        assert curves['response_grids'][0]['target_magnitude'] == 100
        assert curves['budget_attainment']['benefit'][1]['attained'] == row['decisions']['all_targets']['attained']
        incompatible = deepcopy(targets)
        incompatible[0]['name'] = 'renamed'
        changed = _analyze(tmp_path, source, targets=incompatible, name='incompatible')['strategies'][0]
        assert 'trajectories' not in changed
        assert changed['trajectory_analysis']['status'] == 'unavailable'
        assert 'requested targets' in changed['trajectory_analysis']['reason']


def test_unknown_cost_bounds_use_physical_and_scientific_counts_correctly(tmp_path):
    """Unknown physical costs remain unknown across all scientific repetitions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Cost-unknown physical source and retained scientific evaluations.
    """
    strategy, evaluation, _ = _write(tmp_path, True)
    physical = yaml.safe_load(strategy.read_text())
    del physical['practices'][0]['cost_components']
    strategy.write_text(yaml.safe_dump(physical), encoding='utf-8')
    stream_ensemble(strategy, evaluation, tmp_path / 'stream')
    targets = [dict(name='nonnegative', metric='recharge_volume', location='basin',
                    quantity='change', operator='>=', threshold=0)]
    row = _analyze(tmp_path, dict(name='a', results_dir='stream'), targets=targets)['strategies'][0]
    assert row['evaluated_implementation']['total_cost_usd']['unknown'] == 4
    assert row['decisions']['within_budget']['unknown'] == 48
    assert row['decisions']['joint_budget_all_targets']['fraction_lower'] == 0
    assert row['decisions']['joint_budget_all_targets']['fraction_upper'] == 1
    assert row['decisions']['cost_effectiveness']['cost_per_beneficial_unit'] is None


def test_record_analysis_never_reopens_original_inputs_or_calls_evaluator(tmp_path, monkeypatch):
    """Complete saved records support analysis after original input removal.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Scientific run with removable original input configurations.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the model factory with an observable failure.
    """
    from reference_backend import inventory_demo

    strategy, evaluation, _ = _write(tmp_path, True)
    stream_ensemble(strategy, evaluation, tmp_path / 'stream', retention='detailed')
    strategy.unlink()
    evaluation.unlink()

    def forbidden(*args, **kwargs):
        """Fail if post hoc reporting attempts to prepare scientific evaluation.

        Parameters
        ----------
        *args : tuple
            Unexpected model preparation arguments.
        **kwargs : dict
            Unexpected model options.
        """
        raise AssertionError('Analysis must not execute science')

    monkeypatch.setattr(inventory_demo, 'create_evaluator', forbidden)
    row = _analyze(tmp_path, dict(name='a', results_dir='stream'))['strategies'][0]
    assert row['decisions']['n_evaluations'] == 48


def test_record_sources_are_rechecked_before_report_publication(tmp_path, monkeypatch):
    """Changes after exact statistics are calculated cannot publish a report.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed scalar source and proposed report destination.
    monkeypatch : pytest.MonkeyPatch
        Fixture changing a manifest during the final comparison step.
    """
    strategy, evaluation, _ = _write(tmp_path, True)
    stream_ensemble(strategy, evaluation, tmp_path / 'stream')
    original = analyze_inventory.pareto_comparison

    def change_after_analysis(*args, **kwargs):
        """Mutate the saved source after reading its scientific records.

        Parameters
        ----------
        *args : tuple
            Original comparison inputs.
        **kwargs : dict
            Original comparison options.

        Returns
        -------
        dict or None
            Unchanged comparison result before publication verification.
        """
        result = original(*args, **kwargs)
        with (tmp_path / 'stream' / 'run_manifest.json').open('ab') as stream:
            stream.write(b'\n')
        return result

    monkeypatch.setattr(analyze_inventory, 'pareto_comparison', change_after_analysis)
    with pytest.raises(ValueError, match='changed during analysis'):
        _analyze(tmp_path, dict(name='a', results_dir='stream'))
    assert not (tmp_path / 'report.json').exists()


def test_loader_preserves_chained_sparse_saved_inventory_ids(tmp_path):
    """A saved-source run can have sparse IDs without an explicit experiment.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Original partial details and a complete reevaluation of those details.
    """
    strategy, evaluation, _ = _write(tmp_path)
    stream_ensemble(strategy, evaluation, tmp_path / 'first', retention='summary', detail_ids=[2, 6])
    stream_ensemble(tmp_path / 'first', evaluation, tmp_path / 'stream', source_kind='inventory', retention='compact')
    retained = load_retained_stream_results(tmp_path / 'stream')
    assert retained.inventory_ids == (2, 6)
    row = _analyze(tmp_path, dict(name='a', results_dir='stream'))['strategies'][0]
    assert row['evaluated_inventory_ids'] == [2, 6]
    assert row['evaluated_implementation']['n_inventories'] == 2
    assert row['decisions']['n_evaluations'] == 2
