"""Benchmark subprocess failures, process sampling and verified retained outputs."""

from importlib import util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
import yaml

from test_inventory_evaluation import config, strategy


SPEC = util.spec_from_file_location(
    'study_benchmark_script', Path(__file__).resolve().parents[1] / 'scripts' / 'benchmark_study.py',
)
benchmark = util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def _study(root, retention='summary', *, broken_factory=False):
    """Create a small independent study with two physical inventories.

    Parameters
    ----------
    root : pathlib.Path
        Existing temporary directory receiving the three YAML inputs.
    retention : str, optional
        Requested study storage mode.
    broken_factory : bool, optional
        Whether to select a missing evaluator, causing failure in the child
        execution command after normal configuration preflight succeeds.

    Returns
    -------
    pathlib.Path
        Study YAML using synthetic parcels and the independent evaluator.
    """
    physical = strategy()
    physical['n_realizations'] = 2
    evaluation = config()
    if broken_factory:
        evaluation['factory'] = 'missing_benchmark_evaluator:create_evaluator'
    (root / 'strategy.yaml').write_text(yaml.safe_dump(physical), encoding='utf-8')
    (root / 'evaluation.yaml').write_text(yaml.safe_dump(evaluation), encoding='utf-8')
    study = {
        'schema_version': 1, 'evaluation': 'evaluation.yaml',
        'strategies': [{'name': 'one', 'strategy': 'strategy.yaml'}],
        'execution': {'retention': retention, 'workers': 1, 'batch_size': 2,
                      'quantile_sample_size': 2},
        'plots': {'kinds': ['distribution'], 'metric': 'recharge_volume', 'location': 'basin'},
    }
    source = root / 'study.yaml'
    source.write_text(yaml.safe_dump(study), encoding='utf-8')
    return source


def test_rss_sums_processes_once_and_distinguishes_unknown_from_zero():
    """Report simultaneous aggregate memory without double-counting one PID."""
    parent = SimpleNamespace(pid=1, memory_info=lambda: SimpleNamespace(rss=100))
    first = SimpleNamespace(pid=2, memory_info=lambda: SimpleNamespace(rss=250))
    second = SimpleNamespace(pid=3, memory_info=lambda: SimpleNamespace(rss=400))
    assert benchmark._sample_memory([parent, first, second, first]) == (750, 3, 0)
    assert benchmark._sample_memory([]) == (None, 0, 0)
    empty = SimpleNamespace(pid=4, memory_info=lambda: SimpleNamespace(rss=0))
    assert benchmark._sample_memory([empty]) == (0, 1, 0)


def test_denied_rss_is_reported_as_partial():
    """Count denied observations while preserving available process memory."""
    def denied():
        """Simulate a process whose RSS cannot be inspected."""
        raise psutil.AccessDenied(2)

    parent = SimpleNamespace(pid=1, memory_info=lambda: SimpleNamespace(rss=100))
    child = SimpleNamespace(pid=2, memory_info=denied)
    assert benchmark._sample_memory([parent, child]) == (100, 1, 1)
    assert benchmark._sample_memory([child]) == (None, 0, 1)


def test_child_failure_preserves_streamed_log_and_exit_code(tmp_path):
    """Preserve a real child failure without capturing its output in memory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory receiving the command log.
    """
    log = tmp_path / 'failure.log'
    result = benchmark._run_phase(
        [sys.executable, '-c', "print('expected child failure', flush=True); raise SystemExit(7)"],
        log, 0.01,
    )
    assert result['status'] == 'failed' and result['returncode'] == 7
    assert 'expected child failure' in log.read_text(encoding='utf-8')
    assert result['wall_seconds'] > 0
    assert result['sampling_attempts'] >= 1


def test_cancellation_stops_the_owned_child(tmp_path, monkeypatch):
    """Turn interruption into retained failure evidence and a stopped process.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory receiving the interrupted command log.
    monkeypatch : pytest.MonkeyPatch
        Fixture injecting an interruption at the first observation.
    """
    def interrupt(processes):
        """Interrupt the sampler while its owned child is alive.

        Parameters
        ----------
        processes : iterable
            Process collection that would otherwise be sampled.
        """
        raise KeyboardInterrupt('test interruption')

    monkeypatch.setattr(benchmark, '_sample_memory', interrupt)
    result = benchmark._run_phase(
        [sys.executable, '-c', 'import time; time.sleep(30)'], tmp_path / 'interrupted.log', 0.01,
    )
    assert result['status'] == 'failed' and result['returncode'] == 130
    assert result['peak_aggregate_rss_bytes'] is None
    assert result['memory_samples'] == 0
    assert not psutil.pid_exists(result['process_id'])


def test_cleanup_never_reacquires_a_reaped_pid(monkeypatch):
    """Keep a reused command PID and its unrelated descendants untouched.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture simulating a reaped child PID now owned by another process.
    """
    unrelated_child = SimpleNamespace(pid=43, is_running=lambda: True,
                                      terminate=Mock(), kill=Mock())
    unrelated = SimpleNamespace(pid=41, is_running=lambda: True,
                                children=Mock(return_value=[unrelated_child]),
                                terminate=Mock(), kill=Mock())
    original = SimpleNamespace(pid=41, is_running=lambda: False,
                               children=Mock(), terminate=Mock(), kill=Mock())
    exited_descendant = SimpleNamespace(pid=42, is_running=lambda: False,
                                        terminate=Mock(), kill=Mock())
    child = SimpleNamespace(pid=41, poll=lambda: 7, wait=Mock(return_value=7),
                            terminate=Mock(), kill=Mock())
    constructor = Mock(return_value=unrelated)
    waits = Mock(return_value=([], []))
    monkeypatch.setattr(benchmark.psutil, 'Process', constructor)
    monkeypatch.setattr(benchmark.psutil, 'wait_procs', waits)
    observed = {41: original, 42: exited_descendant}

    benchmark._stop_processes(child, observed, original)

    constructor.assert_not_called()
    original.children.assert_not_called()
    unrelated.children.assert_not_called()
    for process in (original, exited_descendant, unrelated, unrelated_child, child):
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
    waits.assert_called_once_with([], timeout=3)
    assert observed[41] is original


def test_cleanup_uses_popen_ownership_when_observation_failed(monkeypatch):
    """Cancel an unobserved child through its retained Popen ownership.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture preventing any fresh acquisition of a numeric process ID.
    """
    child = SimpleNamespace(pid=41, poll=lambda: None, terminate=Mock(),
                            wait=Mock(return_value=-15), kill=Mock())
    constructor = Mock(side_effect=AssertionError('Cleanup reacquired a PID'))
    monkeypatch.setattr(benchmark.psutil, 'Process', constructor)
    monkeypatch.setattr(benchmark.psutil, 'wait_procs', Mock(return_value=([], [])))

    benchmark._stop_processes(child, {}, None)

    constructor.assert_not_called()
    child.terminate.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=3)
    child.kill.assert_not_called()


@pytest.mark.parametrize('options', [{'workers': 0}, {'sample_interval': 0},
                                    {'sample_interval': float('nan')}, {'sample_interval': 11}])
def test_invalid_settings_do_not_start_children_or_create_outputs(tmp_path, monkeypatch, options):
    """Reject invalid benchmark arguments before reserving any output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for valid source inputs and the proposed output.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the process launcher with a failure guard.
    options : dict
        Invalid override selected by the parameterized test.
    """
    source = _study(tmp_path)
    destination = tmp_path / 'benchmark'

    def forbidden(*args, **kwargs):
        """Reject accidental execution during argument validation.

        Parameters
        ----------
        *args : tuple
            Positional command arguments that must never be submitted.
        **kwargs : dict
            Keyword command arguments that must never be submitted.
        """
        raise AssertionError('Validation started a child')

    monkeypatch.setattr(benchmark, '_run_phase', forbidden)
    with pytest.raises(ValueError):
        benchmark.benchmark_study(source, destination, report=False, **options)
    assert not destination.exists()


def test_existing_output_and_invalid_study_are_rejected(tmp_path):
    """Preserve existing directories and reject invalid study configuration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for source inputs and protected existing output.
    """
    source = _study(tmp_path)
    existing = tmp_path / 'existing'
    existing.mkdir()
    marker = existing / 'keep.txt'
    marker.write_text('keep', encoding='utf-8')
    with pytest.raises(ValueError, match='must be new'):
        benchmark.benchmark_study(source, existing, report=False)
    assert marker.read_text(encoding='utf-8') == 'keep'
    source.write_text('schema_version: 1\n', encoding='utf-8')
    with pytest.raises(ValueError):
        benchmark.benchmark_study(source, tmp_path / 'invalid', report=False)
    assert not (tmp_path / 'invalid').exists()


@pytest.mark.parametrize('retention,counts', [('summary', (0, 0)), ('compact', (0, 2)),
                                            ('detailed', (2, 2))])
def test_completed_benchmark_reports_real_counts_and_preserves_inputs(tmp_path, retention, counts):
    """Measure real retained rows and a separately completed report.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the synthetic study and benchmark outputs.
    retention : str
        Retention mode selected by the parameterized test.
    counts : tuple of int and int
        Expected retained inventory and evaluation row counts.
    """
    reporting = retention == 'detailed'
    if reporting:
        pytest.importorskip('matplotlib')
    source = _study(tmp_path, retention)
    original = {path.name: path.read_bytes() for path in tmp_path.glob('*.yaml')}
    output = tmp_path / 'benchmark'
    path, code = benchmark.benchmark_study(source, output, report=reporting, sample_interval=0.02)
    result = json.loads(path.read_text(encoding='utf-8'))
    assert code == 0 and result['status'] == 'complete'
    assert result['completed_study']['completed_inventories'] == 2
    assert result['completed_study']['completed_evaluations'] == 2
    evidence = result['completed_study']['strategies'][0]
    assert (evidence['retained_inventories'], evidence['retained_evaluations']) == counts
    database = output / 'run' / evidence['directory'] / 'stream.sqlite'
    assert evidence['sqlite_bytes'] == database.stat().st_size
    assert evidence['database_sha256'] == benchmark._file_content_sha256(database)
    assert evidence['checkpoint_state_bytes'] > 0 and evidence['checkpoint_metadata_bytes'] > 0
    assert result['output_after_run']['bytes'] > evidence['sqlite_bytes']
    assert result['phases']['run']['returncode'] == 0
    assert 'detail_ids' not in result['completed_study']['configured_execution']
    assert result['completed_study']['configured_execution']['detail_id_count'] == 0
    assert 'inventory_ids' not in evidence
    assert {path.name: path.read_bytes() for path in tmp_path.glob('*.yaml')} == original
    if reporting:
        assert result['phases']['report']['status'] == 'complete'
        assert result['report_preserved_run_files'] is True
        assert result['report_output']['bytes'] > 0
        assert result['final_study_output']['bytes'] == result['output_after_run']['bytes'] + result['report_output']['bytes']
    else:
        assert 'report' not in result['phases']
        assert result['report_output'] == {'files': 0, 'bytes': 0}


def test_benchmark_measures_each_independent_replication(tmp_path):
    """Verify aggregate counts, per-repeat storage and parent report identity.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the replicated study and benchmark outputs.
    """
    source = _study(tmp_path, 'compact')
    config = yaml.safe_load(source.read_bytes())
    config['independent_replications'] = {'count': 2}
    source.write_text(yaml.safe_dump(config), encoding='utf-8')
    output = tmp_path / 'benchmark'
    path, code = benchmark.benchmark_study(source, output)
    result = json.loads(path.read_bytes())
    assert code == 0 and result['status'] == 'complete'
    study = result['completed_study']
    assert study['n_replications'] == 2
    assert study['completed_inventories'] == study['completed_evaluations'] == 4
    assert [row['replication'] for row in study['strategies']] == [1, 2]
    for row in study['strategies']:
        assert row['directory'] == f"replications/{row['replication']}/runs/one"
        assert row['retained_evaluations'] == 2
    report = output / 'run/report/replication_summary.json'
    assert result['report_preserved_run_files'] is True
    assert json.loads(report.read_bytes())['n_evaluations'] == study['completed_evaluations']


def test_failed_study_keeps_measurement_and_does_not_report(tmp_path):
    """Retain a failed real execution's logs, measurements and partial results.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory containing a syntactically valid missing-factory study.
    """
    source = _study(tmp_path, broken_factory=True)
    output = tmp_path / 'failed'
    path, code = benchmark.benchmark_study(source, output, report=True, sample_interval=0.02)
    result = json.loads(path.read_text(encoding='utf-8'))
    assert code != 0 and result['exit_code'] == code
    assert result['status'] == result['phases']['run']['status'] == 'failed'
    assert 'report' not in result['phases']
    assert 'missing_benchmark_evaluator' in (output / 'logs/run.log').read_text(encoding='utf-8')
    assert result['log_output']['bytes'] > 0


@pytest.mark.parametrize('mutation', [False, True])
def test_report_failure_or_mutation_cannot_claim_success(tmp_path, monkeypatch, mutation):
    """Keep completed execution evidence when a report fails or changes run files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the successfully executed synthetic study.
    monkeypatch : pytest.MonkeyPatch
        Fixture substituting a real failing or destructive report subprocess.
    mutation : bool
        Whether the substitute reports success after modifying a protected file.
    """
    source = _study(tmp_path)
    output = tmp_path / 'report_failure'
    original = benchmark._run_phase

    def replacement(command, log_path, sample_interval):
        """Run execution normally and inject the selected reporting defect.

        Parameters
        ----------
        command : sequence of str
            Original study command identifying the current phase.
        log_path : pathlib.Path
            File receiving the substitute process's output.
        sample_interval : float
            Sampling interval retained for the real subprocess.

        Returns
        -------
        dict
            Real phase measurement for execution or the substituted reporter.
        """
        if command[3] == 'report':
            code = (f'from pathlib import Path; Path({str(output / "run/study.yaml")!r}).write_text("changed")'
                    if mutation else 'print("expected report failure", flush=True); raise SystemExit(9)')
            command = [sys.executable, '-c', code]
        return original(command, log_path, sample_interval)

    monkeypatch.setattr(benchmark, '_run_phase', replacement)
    path, code = benchmark.benchmark_study(source, output, report=True, sample_interval=0.02)
    result = json.loads(path.read_text(encoding='utf-8'))
    assert code != 0 and result['status'] == 'failed'
    assert result['phases']['run']['status'] == 'complete'
    assert result['completed_study']['completed_evaluations'] == 2
    assert result['report_preserved_run_files'] is not mutation
    if mutation:
        assert 'changed completed study files' in result['error']
    else:
        assert result['phases']['report']['returncode'] == 9
