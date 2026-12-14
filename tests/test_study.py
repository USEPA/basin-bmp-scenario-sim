"""Study orchestration over existing model-independent runners."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest
import yaml

from basin_bmp_sim.execution import study
from basin_bmp_sim.execution.stream_workers import InventoryWorker
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from test_streaming_ensemble import _write, _counts


def _study(tmp):
    """Write the strategy, evaluation and study definitions for this test.

    Parameters
    ----------
    tmp : pathlib.Path
        Path used for the tmp fixture or test output.

    Returns
    -------
    tuple
        Fixture values in the order ``path``, ``spec``, ``cfg``.
    """
    s, e, cfg = _write(tmp, nested=True)
    s2 = tmp / 'strategy2.yaml'
    second = yaml.safe_load(s.read_text())
    second['max_placements'] = 2
    s.write_text(yaml.safe_dump(second), encoding='utf-8')
    second['max_placements'] = 1
    s2.write_text(yaml.safe_dump(second), encoding='utf-8')
    spec = {'schema_version': 1, 'evaluation': e.name,
            'strategies': [{'name': 'first', 'strategy': s.name}, {'name': 'second', 'strategy': s2.name}],
            'analysis': {'budget_usd': 200, 'cost_effectiveness': {'metric': 'recharge_volume',
                         'location': 'basin', 'quantity': 'change', 'direction': 'increase'},
                         'objectives': [{'metric': 'recharge_volume', 'location': 'basin',
                                         'quantity': 'scenario', 'direction': 'increase'}],
                         'scientific_comparability_confirmed': True},
            'plots': {'kinds': ['distribution', 'tradeoff'], 'metric': 'recharge_volume', 'location': 'basin'}}
    spec['execution'] = {'retention': 'summary', 'batch_size': 2, 'quantile_sample_size': 100}
    path = tmp / 'study.yaml'
    path.write_text(yaml.safe_dump(spec), encoding='utf-8')
    return path, spec, cfg


def _read(path):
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


def _run_in_fresh_interpreter(tmp_path, script):
    """Execute the configured regression in a fresh Python interpreter.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    script : object
        Script supplied by the fixture or patched caller.
    """
    src = Path(__file__).resolve().parents[1] / 'src'
    result = subprocess.run(
        [sys.executable, '-c', dedent(script)], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(src)), capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_planning_and_verification_prepare_without_workers_or_rendering(tmp_path):
    """Verify planning and verification prepare without workers or rendering.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    _study(tmp_path)
    _run_in_fresh_interpreter(tmp_path, """
        from pathlib import Path
        import sys

        from basin_bmp_sim.config.study import prepare_study
        from basin_bmp_sim.verification.study_inputs import prepare_verification_study

        source = Path('study.yaml').resolve()
        destination = Path('proposed-output').resolve()
        raw, _, plan, _, _ = prepare_study(source, destination)
        verification = prepare_verification_study(source, require_parallel_batches=True)
        assert raw == source.read_bytes() and verification.plan == plan
        assert [name for name, _, _ in verification.strategies] == ['first', 'second']
        assert not destination.exists()
        unexpected = sorted(name for name in sys.modules if name.startswith((
            'basin_bmp_sim.execution', 'basin_bmp_sim.analysis.reporting.inventory_figures',
            'matplotlib', 'reference_backend.inventory_demo',
        )))
        assert not unexpected, unexpected
    """)


def test_run_and_report_study(tmp_path):
    """Verify run and report study.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    pytest.importorskip('matplotlib')
    config, spec, ev = _study(tmp_path)
    out = tmp_path / 'out'
    manifest = study.run_study(config, out)
    assert _read(manifest)['status'] == 'complete'
    assert not (out / 'report').exists()
    paths = yaml.safe_load((out / 'analysis.yaml').read_text(encoding='utf-8'))
    assert paths['targets'] == ev['targets']
    assert paths['budget_usd'] == spec['analysis']['budget_usd']
    assert [s['name'] for s in paths['strategies']] == ['first', 'second']
    assert _counts(out / 'runs/first') == (0, 0)
    assert _counts(out / 'runs/second') == (0, 0)
    assert study.run_study(config, out, resume=True) == manifest
    # No model inputs or execution needed for reporting.
    for p in ('study.yaml', 'strategy.yaml', 'strategy2.yaml', 'evaluation.yaml'):
        (tmp_path / p).unlink()
    original = analyze_strategies(out / 'analysis.yaml', tmp_path / 'direct.json')
    _run_in_fresh_interpreter(tmp_path, """
        from pathlib import Path
        import sys

        from basin_bmp_sim.outputs.studies import load_completed_study

        root = Path('out').resolve()
        plan, manifest = load_completed_study(root)
        assert plan['kind'] == 'bmp_study_plan' and manifest['status'] == 'complete'
        unexpected = sorted(name for name in sys.modules if name.startswith((
            'basin_bmp_sim.execution', 'basin_bmp_sim.analysis.reporting.inventory_figures',
            'matplotlib',
        )))
        assert not unexpected, unexpected

        from basin_bmp_sim.execution.study import report_study

        assert report_study(root) == root / 'report' / 'report_manifest.json'
        unexpected = sorted(name for name in sys.modules if name.startswith((
            'basin_bmp_sim.execution.stream_inventory', 'basin_bmp_sim.execution.stream_workers',
            'basin_bmp_sim.execution.generate_inventory',
            'basin_bmp_sim.execution.evaluation',
            'basin_bmp_sim.science', 'reference_backend.inventory_demo',
        )))
        assert not unexpected, unexpected
    """)
    report = out / 'report/report_manifest.json'
    assert _read(report)['status'] == 'complete'
    assert _read(report.parent / 'decision_report.json') == _read(original)
    index = _read(report.parent / 'figures/plot_index.json')
    assert index['plots'] and all(p['kind'] in spec['plots']['kinds'] for p in index['plots'])
    assert all((report.parent / 'figures' / p['file']).is_file() for p in index['plots'])
    with pytest.raises(ValueError, match='new'):
        study.report_study(out)
    assert study.report_study(out, tmp_path / 'other_report').is_file()


def test_partial_snapshot_copy_leaves_no_resumable_study(tmp_path, monkeypatch):
    """Verify partial snapshot copy leaves no resumable study.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    config, _, _ = _study(tmp_path)
    out = tmp_path / 'out'
    replace = Path.replace

    def interrupt(source, destination):
        """Fail publication of the analysis snapshot to exercise recovery.

        Parameters
        ----------
        source : object
            Input source read, copied or compared by the helper.
        destination : pathlib.Path
            Path used for the destination fixture or test output.

        Returns
        -------
        object
            Result of the fixture call to ``replace``.
        """
        if destination == out / 'analysis.yaml':
            raise OSError('analysis snapshot interrupted')
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupt)
        with pytest.raises(OSError, match='analysis snapshot interrupted'):
            study.run_study(config, out)
    assert (out / 'study.yaml').read_bytes() == config.read_bytes()
    assert not (out / 'study_plan.json').exists()
    assert not (out / 'runs').exists()
    with pytest.raises(ValueError, match='No study checkpoint to resume'):
        study.run_study(config, out, resume=True)


def test_resume_partial_study(tmp_path, monkeypatch):
    """Verify resume partial study.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    config, _, _ = _study(tmp_path)
    original = InventoryWorker.evaluate
    def fail(self, i):
        # Interrupt only the second strategy, after the first batch commits.
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : InventoryWorker
            Worker instance whose evaluation method is temporarily patched.
        i : int
            Index selecting the fixture item or realization.

        Returns
        -------
        object
            Result of the fixture call to ``original``.
        """
        if self.strategy.max_placements == 1 and i == 5:
            raise RuntimeError('interrupted')
        return original(self, i)
    monkeypatch.setattr(InventoryWorker, 'evaluate', fail)
    out = tmp_path / 'out'
    with pytest.raises(RuntimeError, match='interrupted'):
        study.run_study(config, out)
    assert (out / 'runs/first/run_manifest.json').is_file()
    assert (out / 'runs/second/stream.sqlite').is_file()
    assert not (out / 'study_manifest.json').exists()
    with pytest.raises((ValueError, FileNotFoundError)):
        study.report_study(out)
    # A changed input is refused before a later strategy can be resumed.
    s = tmp_path / 'strategy2.yaml'
    raw = s.read_bytes()
    s.write_bytes(raw + b'\n# changed\n')
    with pytest.raises(ValueError, match='differ'):
        study.run_study(config, out, resume=True)
    s.write_bytes(raw)
    monkeypatch.setattr(InventoryWorker, 'evaluate', original)
    before = (out / 'runs/first/run_manifest.json').read_bytes()
    study.run_study(config, out, resume=True)
    assert (out / 'runs/first/run_manifest.json').read_bytes() == before
    fresh = tmp_path / 'fresh'
    study.run_study(config, fresh)
    for name in ('first', 'second'):
        rel = Path('runs') / name / 'summary.json'
        assert _read(out / rel) == _read(fresh / rel)


@pytest.mark.parametrize('problem', ['duplicate', 'traversal', 'invalid_plot', 'target_duplicate', 'unconfirmed'])
def test_study_configuration_validation(tmp_path, problem):
    """Verify study configuration validation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    problem : str
        Invalid-input variant exercised by the regression.
    """
    config, spec, _ = _study(tmp_path)
    if problem == 'duplicate':
        spec['strategies'][1]['name'] = 'FIRST'
    elif problem == 'traversal':
        spec['strategies'][0]['name'] = '../outside'
    elif problem == 'invalid_plot':
        spec['plots']['metric'] = 'undeclared'
    elif problem == 'target_duplicate':
        spec['analysis']['targets'] = []
    else:
        spec['analysis']['scientific_comparability_confirmed'] = False
    config.write_text(yaml.safe_dump(spec), encoding='utf-8')
    with pytest.raises(ValueError):
        study.run_study(config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_tampered_study_artifacts_rejected(tmp_path):
    """Verify tampered study artifacts rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    config, _, _ = _study(tmp_path)
    out = tmp_path / 'out'
    manifest = study.run_study(config, out)
    child_dirs = ['runs/second']
    children = [f'{directory}/run_manifest.json' for directory in child_dirs]
    assert set(children) <= _read(manifest)['runs'].keys()
    for relative in [*children, 'study_plan.json', 'study.yaml', 'analysis.yaml']:
        path = out / relative
        raw = path.read_bytes()
        path.write_bytes(raw + b' ')
        with pytest.raises(ValueError, match='differ'):
            study.report_study(out)
        assert not (out / 'report').exists()
        path.write_bytes(raw)

    # An accurately recorded hash cannot make an incomplete strategy reportable.
    child = out / children[-1]
    child_record = _read(child)
    child_record['status'] = 'incomplete'
    child.write_bytes(json.dumps(child_record).encode('utf-8'))
    study_record = _read(manifest)
    study_record['runs'][children[-1]] = sha256(child.read_bytes()).hexdigest()
    manifest.write_bytes(json.dumps(study_record).encode('utf-8'))
    with pytest.raises(ValueError, match='did not complete'):
        study.report_study(out)
    assert not (out / 'report').exists()
