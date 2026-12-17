"""End-to-end independent study replications, recovery and output verification."""
import csv
import json
from pathlib import Path
from unittest.mock import DEFAULT, Mock

import pytest
import yaml

from basin_bmp_sim.execution import stream_inventory, study
from basin_bmp_sim.outputs import studies
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations, load_streaming_summary
from test_saved_inventory_study import _saved_study
from test_streaming_ensemble import _write


def test_replications_preserve_first_study_and_pair_strategies(tmp_path):
    """Compare a standalone experiment with repeated file and inline versions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    physical, evaluation, _ = _write(tmp_path, nested=True)
    config = tmp_path / 'study.yaml'
    spec = {
        'schema_version': 1, 'evaluation': evaluation.name,
        'strategies': [{'name': 'file', 'strategy': physical.name}],
        'execution': {'retention': 'summary'},
    }
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    single = tmp_path / 'single'
    study.run_study(config, single)
    expected = load_streaming_summary(single / 'runs/file')[1]

    spec['strategy_defaults'] = yaml.safe_load(physical.read_bytes())
    spec['strategies'].append({'name': 'inline'})
    spec['independent_replications'] = {'count': 2, 'comparisons': [{'left': 'file', 'right': 'inline'}]}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    out = tmp_path / 'repeated'
    manifest = study.run_study(config, out)
    assert manifest == out / 'study_manifest.json'
    means = []
    for index in (1, 2):
        runs = out / 'replications' / str(index) / 'runs'
        summary = load_streaming_summary(runs / 'file')[1]
        assert summary == load_streaming_summary(runs / 'inline')[1]
        if index == 1:
            assert summary == expected
        means.append(summary['metrics']['recharge_volume']['basin']['change']['pooled']['mean'])
    assert means[0] != means[1]
    assert study.run_study(config, out, resume=True) == manifest

    for path in (config, evaluation, physical):
        path.unlink()
    report = study.report_study(out)
    result = json.loads((report.parent / 'replication_summary.json').read_bytes())
    assert result['n_replications'] == 2
    assert result['fixed_inventory_sources'] == []
    seeds = result['replication_seeds']
    assert all(row['strategy_base_seeds']['file'] == row['strategy_base_seeds']['inline'] for row in seeds)
    assert seeds[0]['strategy_base_seeds']['file'] != seeds[1]['strategy_base_seeds']['file']
    with (report.parent / 'replication_estimates.csv').open(encoding='utf-8', newline='') as stream:
        assert len(list(csv.DictReader(stream))) == len(result['estimates'])
    # Four selected inventories, three parameter sets, four inner replicates.
    assert result['n_evaluations'] == 2 * 2 * 4 * 3 * 4
    assert result['design_per_replication']['file'] == dict(
        inventories=4, parameter_sets=3, replicates=4, evaluations=48,
    )
    rows = {row['right']: row for row in result['estimates']
            if row['left'] == 'file' and row['metric'] == 'recharge_volume' and row['quantity'] == 'change'}
    assert rows[None]['replication_means'] == means
    assert rows[None]['mcse'] == pytest.approx(abs(means[1] - means[0]) / 2)
    assert rows['inline']['replication_means'] == [0, 0]
    assert rows['inline']['mcse'] == 0


def test_resume_interrupted_replications_keeps_saved_inventory_ids(tmp_path, monkeypatch):
    """Resume a second independent evaluation of the same two saved inventories.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    monkeypatch : pytest.MonkeyPatch
        Temporarily interrupt the second child study.
    """
    config, _, _ = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    spec = yaml.safe_load(config.read_bytes())
    spec['independent_replications'] = {'count': 2}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    out = tmp_path / 'out'
    run = Mock(wraps=stream_inventory.stream_ensemble, side_effect=[DEFAULT, RuntimeError('interrupted')])
    with monkeypatch.context() as patch:
        patch.setattr(stream_inventory, 'stream_ensemble', run)
        with pytest.raises(RuntimeError, match='interrupted'):
            study.run_study(config, out)
    first = out / 'replications/1/study_manifest.json'
    completed = first.read_bytes()
    assert not (out / 'study_manifest.json').exists()
    with pytest.raises(ValueError, match='has not completed'):
        study.report_study(out)

    original = config.read_bytes()
    config.write_bytes(original + b'\n# changed\n')
    with pytest.raises(ValueError, match='plan or inputs differ'):
        study.run_study(config, out, resume=True)
    config.write_bytes(original)
    generated = out / 'inputs/2/evaluation.yaml'
    snapshot = generated.read_bytes()
    generated.write_bytes(snapshot + b'\n# changed\n')
    with pytest.raises(ValueError, match='output differs'):
        study.run_study(config, out, resume=True)
    generated.write_bytes(snapshot)
    assert study.run_study(config, out, resume=True).is_file()
    assert first.read_bytes() == completed
    left, right = [list(iter_retained_evaluations(out / f'replications/{i}/runs/saved')) for i in (1, 2)]
    assert [row['realization_id'] for row in left] == [2, 5]
    for a, b in zip(left, right, strict=True):
        assert a['inventory_sha256'] == b['inventory_sha256']
        assert a['evaluation_seed'] != b['evaluation_seed']


def test_replication_report_checks_child_summary(tmp_path):
    """Detect a changed result even when the corresponding manifests are intact.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    config, _, _ = _saved_study(tmp_path / 'inputs')
    spec = yaml.safe_load(config.read_bytes())
    spec['independent_replications'] = {'count': 1}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    out = tmp_path / 'out'
    study.run_study(config, out)
    report = study.report_study(out, tmp_path / 'verified')
    result = json.loads((report.parent / 'replication_summary.json').read_bytes())
    assert result['fixed_inventory_sources'] == ['saved']
    assert all(row['mcse'] is None for row in result['estimates'])
    summary = out / 'replications/1/runs/saved/summary.json'
    summary.write_bytes(summary.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        study.report_study(out)
    assert not (out / 'report/report_manifest.json').exists()


def test_replication_preflight_checks_inventory_ids_and_seed_reuse(tmp_path, monkeypatch):
    """Reject incompatible pairs and overlapping streams before creating output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    monkeypatch : pytest.MonkeyPatch
        Force collisions between the second and third evaluation roots.
    """
    config, saved, _ = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    spec = yaml.safe_load(config.read_bytes())
    physical = yaml.safe_load((saved.parent / 'generation/strategy.yaml').read_bytes())
    # Same size as the saved set, but IDs 1 and 2 instead of 2 and 5.
    spec['strategies'].append(dict(physical, name='new', n_realizations=2))
    spec['independent_replications'] = {'count': 3, 'comparisons': [{'left': 'new', 'right': 'saved'}]}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='matching selected inventory IDs'):
        study.run_study(config, out)
    assert not out.exists()

    spec['independent_replications'].pop('comparisons')
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    monkeypatch.setattr('basin_bmp_sim.config.replications.scoped_seed', lambda *args: 1)
    with pytest.raises(ValueError, match='Repeated random seed stream'):
        study.run_study(config, out)
    assert not out.exists()


@pytest.mark.parametrize('snapshot,staged', [
    ('study.yaml', True), ('analysis.yaml', False), ('analysis.yaml', True),
    ('study_plan.json', False), ('study_plan.json', True),
])
def test_resume_child_snapshot_publication(tmp_path, monkeypatch, snapshot, staged):
    """Recover the second child before its first run and finish the third.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study workspace.
    monkeypatch : pytest.MonkeyPatch
        Interrupt an atomic rename in the second replication.
    snapshot : str
        Snapshot awaiting publication.
    staged : bool
        Whether to simulate a hard exit leaving a partial staging file.
    """
    config, _, _ = _saved_study(tmp_path / 'inputs')
    spec = yaml.safe_load(config.read_bytes())
    spec['independent_replications'] = {'count': 3}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'study'
    child = root / 'replications/2'
    target = child / snapshot
    replace = Path.replace

    def interrupt(source, destination):
        """Interrupt publication at the specified child snapshot.

        Parameters
        ----------
        source : pathlib.Path
            Staging file.
        destination : pathlib.Path
            Requested publication path.

        Returns
        -------
        pathlib.Path
            Published file on success.
        """
        if destination == target:
            raise InterruptedError('child snapshot interrupted')
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupt)
        with pytest.raises(InterruptedError, match='child snapshot interrupted'):
            study.run_study(config, root)
    if staged:
        target.with_suffix('.tmp').write_bytes(b'partial')
    assert not (child / 'study_plan.json').exists()
    assert not (root / 'replications/3').exists()
    first = root / 'replications/1'
    saved = {p: p.read_bytes() for p in first.rglob('*') if p.is_file()}
    assert study.run_study(config, root, resume=True).is_file()
    assert saved == {p: p.read_bytes() for p in first.rglob('*') if p.is_file()}
    assert not list(child.glob('*.tmp'))
    report = study.report_study(root)
    assert json.loads((report.parent / 'replication_summary.json').read_bytes())['n_replications'] == 3


def test_resume_rejects_unrecognized_child_state(tmp_path, monkeypatch):
    """Keep unexpected files, changed snapshots and existing run data intact.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study workspace.
    monkeypatch : pytest.MonkeyPatch
        Stop just before publishing the child plan.
    """
    config, _, _ = _saved_study(tmp_path / 'inputs')
    spec = yaml.safe_load(config.read_bytes())
    spec['independent_replications'] = {'count': 1}
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    root = tmp_path / 'study'
    child = root / 'replications/1'

    with monkeypatch.context() as patch:
        publish = Mock(wraps=studies.publish_json, side_effect=[DEFAULT, InterruptedError])
        patch.setattr(studies, 'publish_json', publish)
        with pytest.raises(InterruptedError):
            study.run_study(config, root)
    plan = child / 'study_plan.json'
    stage = plan.with_suffix('.tmp')
    stage.write_bytes(b'partial')
    for name in ('notes.txt', 'study_manifest.json', 'analysis.tmp', 'runs'):
        extra = child / name
        if name == 'runs':
            extra.mkdir()
        else:
            extra.write_bytes(b'preserve')
        with pytest.raises(ValueError):
            study.run_study(config, root, resume=True)
        assert stage.read_bytes() == b'partial' and not plan.exists()
        if name == 'runs':
            extra.rmdir()
        else:
            assert extra.read_bytes() == b'preserve'
            extra.unlink()
    (child / 'analysis.yaml').write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.run_study(config, root, resume=True)
    assert stage.read_bytes() == b'partial' and not plan.exists()
    assert (child / 'analysis.yaml').read_bytes() == b'changed'


def test_unfinished_replication_rejects_staging_symlink(tmp_path):
    """Keep a staging link and its external target untouched.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated workspace for a simulated unfinished child.
    """
    child = tmp_path / 'child'
    child.mkdir()
    target = tmp_path / 'unrelated'
    target.write_bytes(b'preserve')
    link = child / 'study.tmp'
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('Creating symbolic links is unavailable')
    with pytest.raises(ValueError, match='Unsafe entry'):
        studies.open_study_checkpoint(child, {'strategies': []}, b'study', b'analysis',
                                      resume=True, replication=True)
    assert link.is_symlink() and target.read_bytes() == b'preserve'
    assert not (child / 'study.yaml').exists()
