"""Exercise common study execution controls and retained-analysis requirements."""
import json

import pytest
import yaml

from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.execution.study import run_study, report_study
from basin_bmp_sim.outputs.streaming import load_streaming_summary
from test_study import _study


def test_execution_controls_resume_with_a_different_worker_count(tmp_path):
    """Preserve completed work when a study resumes with a worker override.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for configurations and completed studies.
    """
    path, _, _ = _study(tmp_path)
    root = tmp_path / 'common'
    manifest = run_study(path, root, workers=2)
    assert run_study(path, root, resume=True, workers=1) == manifest
    assert report_study(root).is_file()


def test_records_analysis_flows_from_study_to_completed_report(tmp_path):
    """Request exact retained analysis without a workflow-specific study selector.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the study and report.
    """
    path, spec, _ = _study(tmp_path)
    spec['execution'].update(retention='compact', quantile_sample_size=0)
    spec['analysis']['analysis_mode'] = 'records'
    path.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'run'
    run_study(path, root)
    report_study(root)
    report = json.loads((root / 'report' / 'decision_report.json').read_text(encoding='utf-8'))
    assert report['analysis_mode'] == 'records'
    for row in report['strategies']:
        assert row['analysis_method'] == 'retained_records'
        assert row['decisions']['n_evaluations'] == 48
        assert row['evaluated_implementation']['n_inventories'] == 4
        assert row['distributions']['recharge_volume']['basin']['change']['method'] == 'exact'


def test_full_details_can_supply_metrics_omitted_from_compact_scalars(tmp_path):
    """Allow detailed retention to provide the complete scientific response grid.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for a study requesting all physical details.
    """
    path, spec, _ = _study(tmp_path)
    spec['execution'] = dict(retention='compact', retain_metrics=[], detail_ids=[1, 3, 5, 7])
    spec['analysis']['analysis_mode'] = 'records'
    path.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'out'
    _, analysis, plan, _, _ = prepare_study(path, root)
    assert yaml.safe_load(analysis)['analysis_mode'] == 'records'
    assert plan['execution']['detail_ids'] == [1, 3, 5, 7]
    run_study(path, root)
    report_study(root)
    report = json.loads((root / 'report' / 'decision_report.json').read_text(encoding='utf-8'))
    for row in report['strategies']:
        assert row['evaluated_inventory_ids'] == [1, 3, 5, 7]
        assert row['omitted_metrics'] == []
        assert row['decisions']['n_evaluations'] == 48


@pytest.mark.parametrize('extra', [
    {'streaming': {'workers': 2}},
    {'workflow': 'decoupled'},
    {'gis_tables': True},
])
def test_conflicting_legacy_controls_fail_before_outputs(tmp_path, extra):
    """Reject ambiguous settings instead of silently ignoring either block.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for an invalid study.
    extra : dict
        Older controls that conflict with the common execution block.
    """
    path, spec, _ = _study(tmp_path)
    spec.update(extra)
    path.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'out'
    with pytest.raises(ValueError):
        prepare_study(path, root)
    assert not root.exists()


@pytest.mark.parametrize('execution, mode, message', [
    ({'retention': 'summary'}, 'records', 'requires retained evaluations'),
    ({'retention': 'compact', 'retain_metrics': []}, 'records', 'must be retained'),
    ({'retention': 'compact'}, 'unknown', 'analysis_mode'),
    ({'retention': 'compact'}, True, 'analysis_mode'),
])
def test_impossible_records_requests_fail_during_preparation(tmp_path, execution, mode, message):
    """Catch guaranteed missing analysis data before running scientific evaluations.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for an invalid study.
    execution : dict
        Retention controls to validate.
    mode : object
        Requested analysis selection, including invalid values.
    message : str
        Expected explanatory error fragment.
    """
    path, spec, _ = _study(tmp_path)
    spec['execution'] = execution
    spec['analysis']['analysis_mode'] = mode
    path.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'out'
    with pytest.raises(ValueError, match=message):
        prepare_study(path, root)
    assert not root.exists()
