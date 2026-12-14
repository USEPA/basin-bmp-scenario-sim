"""Current scientific sequences, reference normalization and diagnostic exports."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import csv
import json
import sqlite3

import pytest
import yaml

from basin_bmp_sim.analysis import attributed_trajectories
from basin_bmp_sim.config.analysis import parse_trajectory
from basin_bmp_sim.analysis.reporting.inventory_figures import _path_response, plot_report
from basin_bmp_sim.contracts.evaluation import MetricSpec
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.stream_inventory import stream_ensemble


def _definitions():
    """Provide a nonmonotonic ordered response with distinct reference denominators.

    Returns
    -------
    tuple
        Inventory, evaluation, target and parsed full-history trajectory options.
    """
    inventory = {'placements': [{'placement_id': 1, 'cost_usd': 10.}, {'placement_id': 2, 'cost_usd': 0.}]}
    record = {'realization_id': 1,
              'values': {'m': {'L': {'baseline': 100., 'scenario': 95., 'change': -5.}}},
              'bmp_impacts': [{'changes': {'m': {'L': -10.}}}, {'changes': {'m': {'L': 5.}}}],
              'diagnostics': {'sequence': [{'placement_id': 1, 'scenario': {'m': {'L': 90.}}},
                                           {'placement_id': 2, 'scenario': {'m': {'L': 95.}}}],
                              'reference_values': {'m': {'L': {'outlet_mean': 200.}}}}}
    targets = [dict(name='goal', metric='m', location='L', quantity='change', operator='<=', threshold=-20.)]
    metrics = (MetricSpec('m', 'kg/yr', 'outlet', ('L',), 'annual', True),)
    options = parse_trajectory({
        'history': 'all', 'sample_size': 1, 'envelope_sample_size': 1,
        'budgets_usd': [0, 10, 20],
        'response_grids': [dict(metric='m', location='L', direction='decrease',
                               bmp_counts=[0, 1, 2], target='goal', reference='outlet_mean')],
    }, metrics, targets)
    return inventory, record, targets, options


def test_actual_sequence_preserves_order_and_distinct_reference_scales():
    """Keep original states, adverse effects and zero-cost steps in their order."""
    inventory, record, targets, options = _definitions()
    path = attributed_trajectories.trajectory(inventory, record)
    assert path['semantics'] == 'sequential_model_states'
    assert path['changes']['m']['L'] == [0., -10., -5.]
    assert path['cost_usd'] == [0., 10., 10.]
    grid = options['response_grids'][0]
    assert _path_response(path, 'm', 'L', 'absolute', grid) == [0., 10., 5.]
    assert _path_response(path, 'm', 'L', 'percent_baseline', grid) == [0., 10., 5.]
    assert _path_response(path, 'm', 'L', 'percent_reference', grid) == [0., 5., 2.5]
    assert _path_response(path, 'm', 'L', 'percent_target', grid) == [0., 50., 25.]
    state = {}
    for identifier in (3, 1, 2):
        attributed_trajectories.update(state, options, inventory, {**record, 'realization_id': identifier}, targets)
    report = attributed_trajectories.report(state, options, targets)
    assert report['history'] == 'all'
    assert [item['realization_id'] for item in report['sample']] == [1, 2, 3]
    assert report['semantics'] == 'sequential_model_states'
    assert 'arbitrary subsets or changed order require reevaluation' in report['interpretation']
    grid = report['response_grids'][0]
    assert grid['envelope_method'] == 'exact'
    assert grid['axes']['count']['responses']['percent_reference'][1]['quantiles'] == [5.] * 5
    assert grid['axes']['count']['responses']['percent_baseline'][1]['quantiles'] == [10.] * 5


def test_missing_reference_remains_undefined_without_baseline_substitution():
    """A supplied reference is independent of a valid paired model baseline."""
    inventory, record, targets, options = _definitions()
    del record['diagnostics']['reference_values']
    state = {}
    attributed_trajectories.update(state, options, inventory, record, targets)
    grid = attributed_trajectories.report(state, options, targets)['response_grids'][0]
    assert grid['axes']['count']['responses']['percent_reference'][1]['n_valid'] == 0
    assert grid['axes']['count']['responses']['percent_reference'][1]['quantiles'] is None
    assert grid['axes']['count']['responses']['percent_baseline'][1]['quantiles'] == [10.] * 5


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_current_path_rendering_rejects_nonfinite_response(bad):
    """Reject invalid coordinates before attempting to draw their trajectories.

    Parameters
    ----------
    bad : float
        Non-finite scientific response corrupting a saved path.
    """
    inventory, record, _, options = _definitions()
    path = attributed_trajectories.trajectory(inventory, record)
    path['changes']['m']['L'][1] = bad
    with pytest.raises(ValueError, match='finite'):
        _path_response(path, 'm', 'L', 'absolute', options['response_grids'][0])


def _completed(tmp_path, retention='detailed'):
    """Run a crossed diagnostic ensemble without requesting online trajectories.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated strategy, evaluator and result locations.
    retention : str, optional
        Scalar-only or complete scientific retention.

    Returns
    -------
    pathlib.Path
        Completed records-analysis YAML with new trajectory requests.
    """
    from test_streaming_ensemble import _write

    strategy, evaluation, configuration = _write(tmp_path, nested=True)
    configuration['factory'] = 'diagnostic_evaluator_fixture:create_evaluator'
    configuration['diagnostics'] = True
    evaluation.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    stream_ensemble(strategy, evaluation, tmp_path/'results', retention=retention,
                    detail_ids=[1] if retention != 'detailed' else ())
    analysis = {'schema_version': 1, 'analysis_mode': 'records',
                'strategies': [dict(name='diagnostic', results_dir='results')],
                'targets': configuration['targets'],
                'trajectory': {'history': 'all', 'budgets_usd': [0, 100, 200],
                               'response_grids': [dict(metric='recharge_volume', location='basin',
                                                      direction='increase', bmp_counts=[0, 1], reference='outlet_mean')]}}
    path = tmp_path/'analysis.yaml'
    path.write_text(yaml.safe_dump(analysis), encoding='utf-8')
    return path


def test_posthoc_sequences_and_diagnostic_tables_use_current_results(tmp_path):
    """Export all ordered paths and model tables without retaining a native archive.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Complete crossed results and new report/table/figure destinations.
    """
    source = _completed(tmp_path)
    result = analyze_strategies(source, tmp_path/'report.json', diagnostics_dir=tmp_path/'diagnostics')
    report = json.loads(result.read_text())
    row = report['strategies'][0]
    assert row['trajectories']['semantics'] == 'sequential_model_states'
    assert row['trajectories']['n_retained_paths'] == 48
    assert row['evaluated_inventory_ids'] == [1, 3, 5, 7]
    index = json.loads((tmp_path/'diagnostics/index.json').read_text())
    table = index['sources'][0]['tables'][0]
    assert table['name'] == 'parcel_diagnostics' and table['n_rows'] == 96
    with (tmp_path/'diagnostics'/table['file']).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert {int(item['evaluation.inventory_id']) for item in rows} == {1, 3, 5, 7}
    assert json.loads(rows[0]['diagnostic.support'])['area_ha'] > 0
    assert sha256((tmp_path/'diagnostics'/table['file']).read_bytes()).hexdigest() == table['sha256']
    pytest.importorskip('matplotlib')
    plotted = json.loads(plot_report(result, tmp_path/'plots', kinds=['trajectory', 'envelope']).read_text())
    reference = [item for item in plotted['plots'] if item['quantity'] == 'percent_reference']
    assert reference and all(item['reference'] == 'outlet_mean' for item in reference)
    assert all('attributed' not in item['title'] for item in reference)
    assert any('% of supplied outlet mean' in (tmp_path/'plots'/item['file']).read_text() for item in reference)
    assert all(item['sample_selection'] == 'All evaluations' for item in plotted['plots'] if item['kind'] == 'trajectory')


def test_compact_records_cannot_export_missing_diagnostics(tmp_path):
    """Scalar retention cannot imply diagnostic-table or original-state coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Complete compact result database and protected new destinations.
    """
    source = _completed(tmp_path, retention='compact')
    report = json.loads(analyze_strategies(source, tmp_path/'report.json').read_text())
    assert report['strategies'][0]['trajectory_analysis']['status'] == 'unavailable'
    with pytest.raises(ValueError, match='diagnostics for every'):
        analyze_strategies(source, tmp_path/'export.json', diagnostics_dir=tmp_path/'diagnostics')
    assert not (tmp_path/'export.json').exists() and not (tmp_path/'diagnostics').exists()


@pytest.mark.parametrize('problem', ['missing', 'sequence', 'reference'])
def test_rehashed_diagnostics_are_validated_before_analysis(tmp_path, problem):
    """Validate retained diagnostic declarations, sequence values and denominators.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed diagnostic database deliberately altered by this regression.
    problem : str
        Missing declaration, inconsistent model state or invalid reference.
    """
    source = _completed(tmp_path)
    path = tmp_path/'results/stream.sqlite'
    with closing(sqlite3.connect(path)) as database, database:
        i, o, r, payload = database.execute('SELECT * FROM evaluations LIMIT 1').fetchone()
        row = json.loads(payload)
        if problem == 'missing':
            del row['diagnostics']
        elif problem == 'sequence':
            row['diagnostics']['sequence'][-1]['scenario']['recharge_volume']['basin'] += 1
        else:
            row['diagnostics']['reference_values']['recharge_volume']['basin']['outlet_mean'] = 0
        database.execute('UPDATE evaluations SET payload=? WHERE inventory_id=? AND parameter_set_id=? AND replicate_id=?',
                         (json.dumps(row), i, o, r))
    manifest = tmp_path/'results/run_manifest.json'
    value = json.loads(manifest.read_text())
    value['database_sha256'] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError):
        analyze_strategies(source, tmp_path/'report.json', diagnostics_dir=tmp_path/'diagnostics')
    assert not (tmp_path/'report.json').exists() and not (tmp_path/'diagnostics').exists()


def test_diagnostic_export_preserves_source_and_requires_records_mode(tmp_path):
    """Reject destination overlaps and accidental loading in default summary mode.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Completed results, configuration and diagnostic destination.
    """
    source = _completed(tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        analyze_strategies(source, tmp_path/'report.json', diagnostics_dir=tmp_path/'results/diagnostics')
    configuration = yaml.safe_load(source.read_text())
    configuration['analysis_mode'] = 'summary'
    del configuration['trajectory']
    source.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    with pytest.raises(ValueError, match='records'):
        analyze_strategies(source, tmp_path/'report.json', diagnostics_dir=tmp_path/'diagnostics')
    assert not (tmp_path/'report.json').exists() and not (tmp_path/'diagnostics').exists()
