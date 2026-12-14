"""Study analysis requests must be supported before any execution output is reserved."""
import json

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.execution import stream_inventory
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.study import run_study
from test_saved_inventory_study import _saved_study
from test_study import _study


def _write(path, value):
    """Publish one modified YAML fixture.

    Parameters
    ----------
    path : pathlib.Path
        Existing fixture configuration to replace.
    value : dict
        Modified study, strategy, or evaluation definition.
    """
    path.write_text(yaml.safe_dump(value), encoding='utf-8')


def _generated_study(tmp_path, source_kind):
    """Create equivalent file-backed or inline strategies selecting IDs 1, 3, 5, 7.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for a small two-strategy study.
    source_kind : str
        File-backed or inline physical definition layout.

    Returns
    -------
    tuple of pathlib.Path and dict
        Study path and editable configuration containing records analysis.
    """
    path, spec, _ = _study(tmp_path)
    spec['analysis']['analysis_mode'] = 'records'
    if source_kind == 'inline':
        physical = yaml.safe_load((tmp_path / spec['strategies'][0]['strategy']).read_text(encoding='utf-8'))
        spec['strategy_defaults'] = physical
        spec['strategies'] = [dict(name='first', max_placements=2), dict(name='second', max_placements=1)]
    return path, spec


def _reject_before_execution(path, root, monkeypatch, message):
    """Require preflight rejection before invoking scientific execution or creating output.

    Parameters
    ----------
    path : pathlib.Path
        Invalid study configuration to submit through the public run entrypoint.
    root : pathlib.Path
        Proposed output directory, which must remain absent.
    monkeypatch : pytest.MonkeyPatch
        Fixture installing a sentinel at the shared execution boundary.
    message : str
        Expected actionable validation error fragment.
    """
    def forbidden_execution(*args, **kwargs):
        """Fail if an impossible analysis request reaches the scientific engine.

        Parameters
        ----------
        *args : tuple
            Unexpected positional execution arguments.
        **kwargs : dict
            Unexpected keyword execution arguments.
        """
        pytest.fail('Analysis data requirements must be checked before execution')

    monkeypatch.setattr(stream_inventory, 'stream_ensemble', forbidden_execution)
    with pytest.raises(ValueError, match=message):
        run_study(path, root)
    assert not root.exists()


@pytest.mark.parametrize('source_kind', ['file', 'inline'])
@pytest.mark.parametrize('execution, message', [
    ({'retention': 'summary', 'detail_ids': [1]}, 'every selected inventory'),
    ({'retention': 'compact', 'retain_metrics': [], 'detail_ids': [1]}, 'must be retained'),
    ({'retention': 'compact', 'retain_metrics': [], 'detail_ids': [1, 2, 3, 4]}, 'not selected for evaluation'),
])
def test_partial_or_unselected_details_fail_before_generated_study_execution(
        tmp_path, monkeypatch, source_kind, execution, message):
    """A nonempty detail list cannot stand in for the full evaluated population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Generated-study fixtures and proposed output directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture forbidding entry into scientific execution.
    source_kind : str
        File-backed or inline physical configuration layout.
    execution : dict
        Incomplete or invalid retention selection.
    message : str
        Expected explanation of the missing analysis data.
    """
    path, spec = _generated_study(tmp_path, source_kind)
    spec['execution'] = execution
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, message)


@pytest.mark.parametrize('selector', ['target', 'objective', 'effectiveness', 'plot'])
def test_each_requested_metric_requires_uniform_retention(tmp_path, monkeypatch, selector):
    """Partial details cannot supply an omitted metric for a population-wide query.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Study and evaluation files with one omitted scalar response.
    monkeypatch : pytest.MonkeyPatch
        Fixture preventing scientific execution after invalid planning.
    selector : str
        Analysis or plot setting that independently requests the omitted response.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    if selector != 'target':
        scientific.pop('targets')
    _write(evaluation, scientific)
    spec['analysis'] = {'analysis_mode': 'records'}
    spec['plots'] = {}
    query = dict(metric='recharge_volume', location='basin', quantity='change', direction='increase')
    if selector == 'objective':
        spec['analysis'].update(objectives=[query], scientific_comparability_confirmed=True)
    elif selector == 'effectiveness':
        spec['analysis']['cost_effectiveness'] = query
    elif selector == 'plot':
        spec['plots'] = dict(metric='recharge_volume', location='basin')
    spec['execution'] = dict(retention='compact', retain_metrics=['treated_area_proxy'], detail_ids=[1])
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, 'must be retained.*recharge_volume')


def test_plot_location_must_match_a_uniformly_retained_metric(tmp_path, monkeypatch):
    """A valid original location is unavailable if every retained metric uses other support.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Study retaining only parcel responses while requesting a basin figure.
    monkeypatch : pytest.MonkeyPatch
        Fixture guarding the execution boundary.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    scientific.pop('targets')
    _write(evaluation, scientific)
    spec['analysis'] = {'analysis_mode': 'records'}
    spec['plots'] = {'location': 'basin'}
    spec['execution'] = dict(retention='compact', retain_metrics=['treated_area_proxy'])
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, 'plot metric/location must be retained')


def test_coverage_is_checked_for_each_strategy_population(tmp_path, monkeypatch):
    """Full details for one strategy are still partial for a larger second population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Two file-backed strategies with different realization counts.
    monkeypatch : pytest.MonkeyPatch
        Fixture proving both strategies remain unexecuted on preflight failure.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    scientific['experiment'].pop('inventory_ids')
    _write(evaluation, scientific)
    second = tmp_path / spec['strategies'][1]['strategy']
    physical = yaml.safe_load(second.read_text(encoding='utf-8'))
    physical['n_realizations'] = 9
    _write(second, physical)
    spec['execution'] = dict(retention='summary', detail_ids=list(range(1, 8)))
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, "Strategy 'second'.*every selected inventory")


def test_differing_uniform_metric_sets_fail_before_comparison_execution(tmp_path, monkeypatch):
    """Full details for only one strategy cannot silently enlarge its comparison schema.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Two- and three-inventory strategies with the same partial-detail selection.
    monkeypatch : pytest.MonkeyPatch
        Fixture proving a schema mismatch is rejected before either strategy runs.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    scientific['experiment'].pop('inventory_ids')
    _write(evaluation, scientific)
    for row, count in zip(spec['strategies'], (2, 3)):
        strategy = tmp_path / row['strategy']
        physical = yaml.safe_load(strategy.read_text(encoding='utf-8'))
        physical['n_realizations'] = count
        _write(strategy, physical)
    spec['execution'] = dict(retention='compact', retain_metrics=['recharge_volume'], detail_ids=[1, 2])
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, "Strategy 'second'.*different analysis metric set")


def test_generated_id_selection_does_not_construct_strategy_or_expand_population(tmp_path, monkeypatch):
    """Planning a large unfiltered population needs only its declared count.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Physical configurations with a large declared realization count.
    monkeypatch : pytest.MonkeyPatch
        Fixture forbidding construction of physical strategy state.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    scientific['experiment'].pop('inventory_ids')
    _write(evaluation, scientific)
    for row in spec['strategies']:
        strategy = tmp_path / row['strategy']
        physical = yaml.safe_load(strategy.read_text(encoding='utf-8'))
        physical['n_realizations'] = 10**9
        _write(strategy, physical)
    spec['execution'] = {'retention': 'compact'}
    _write(path, spec)

    def forbidden_strategy(*args, **kwargs):
        """Fail if metadata-only study preparation constructs a generator.

        Parameters
        ----------
        *args : tuple
            Unexpected strategy-constructor positional arguments.
        **kwargs : dict
            Unexpected strategy-constructor keyword arguments.
        """
        pytest.fail('Selecting generated IDs must not prepare the physical landscape')

    monkeypatch.setattr(BMPStrategy, '__init__', forbidden_strategy)
    root = tmp_path / 'out'
    _, _, plan, _, _ = prepare_study(path, root)
    assert len(plan['strategies']) == 2
    assert not root.exists()


@pytest.mark.parametrize('details, message', [
    ([2], 'every selected inventory'),
    ([1, 2], 'not selected for evaluation'),
])
def test_sparse_saved_population_is_checked_without_renumbering(tmp_path, monkeypatch, details, message):
    """Saved IDs 2 and 5 require those original coordinates for complete detail coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Generated source artifact and a study over its two saved inventories.
    monkeypatch : pytest.MonkeyPatch
        Fixture forbidding reevaluation of an invalid saved-source study.
    details : list of int
        Partial or incorrectly renumbered saved detail selection.
    message : str
        Expected preflight explanation.
    """
    path, _, _ = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    spec['analysis'] = {'analysis_mode': 'records'}
    spec['execution'] = dict(retention='summary', detail_ids=details)
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, message)


def test_full_sparse_saved_details_support_exact_reporting(tmp_path):
    """Every original saved ID can supply complete metrics despite an empty compact subset.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Saved source and its reevaluated study with exact post hoc analysis.
    """
    path, _, _ = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    spec['analysis'] = {'analysis_mode': 'records'}
    spec['execution'] = dict(retention='compact', retain_metrics=[], detail_ids=[2, 5])
    _write(path, spec)
    root = tmp_path / 'out'
    run_study(path, root)
    report = analyze_strategies(root / 'analysis.yaml', tmp_path / 'report.json')
    row = json.loads(report.read_text(encoding='utf-8'))['strategies'][0]
    assert row['evaluated_inventory_ids'] == [2, 5]
    assert row['omitted_metrics'] == []
    assert row['decisions']['n_evaluations'] == 2


def test_null_trajectory_does_not_demand_scientific_detail_capability(tmp_path):
    """Explicit null inherits saved settings and requires no new trajectory capability.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Ordinary evaluation without attribution or model diagnostics enabled.
    """
    path, spec = _generated_study(tmp_path, 'file')
    spec['analysis']['trajectory'] = None
    spec['execution'] = {'retention': 'compact'}
    _write(path, spec)
    root = tmp_path / 'out'
    _, analysis, _, _, _ = prepare_study(path, root)
    assert yaml.safe_load(analysis)['trajectory'] is None
    run_study(path, root)
    report = analyze_strategies(root / 'analysis.yaml', tmp_path / 'report.json')
    for row in json.loads(report.read_text(encoding='utf-8'))['strategies']:
        assert row['analysis_method'] == 'retained_records'
        assert 'trajectories' not in row


@pytest.mark.parametrize('details', [[], [1]])
def test_explicit_new_trajectory_requires_details_for_every_selected_inventory(tmp_path, monkeypatch, details):
    """Collected impacts cannot reconstruct requested curves from incomplete physical details.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Scientific configuration collecting impacts but retaining partial details.
    monkeypatch : pytest.MonkeyPatch
        Fixture preventing a run with an unsatisfiable planned curve request.
    details : list of int
        Empty or partial full-inventory detail selection.
    """
    path, spec = _generated_study(tmp_path, 'file')
    evaluation = tmp_path / spec['evaluation']
    scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    scientific['trajectory'] = {}
    _write(evaluation, scientific)
    spec['analysis']['trajectory'] = {'history': 'all'}
    spec['execution'] = dict(retention='compact', detail_ids=details)
    _write(path, spec)
    _reject_before_execution(path, tmp_path / 'out', monkeypatch, 'trajectory requires full inventories')


def test_summary_analysis_still_allows_partial_detail_inspection(tmp_path):
    """Published aggregate analysis does not require retained rows for every inventory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Summary study retaining one physical inventory for independent inspection.
    """
    path, spec, _ = _study(tmp_path)
    spec['execution'] = dict(retention='summary', detail_ids=[1])
    _write(path, spec)
    root = tmp_path / 'out'
    _, analysis, plan, _, _ = prepare_study(path, root)
    assert 'analysis_mode' not in yaml.safe_load(analysis)
    assert plan['execution']['detail_ids'] == [1]
    assert not root.exists()
