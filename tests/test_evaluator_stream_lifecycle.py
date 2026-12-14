"""Evaluator resources are closed across serial and spawned streaming work."""
from concurrent.futures import Future
from contextlib import closing
import gc
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

import pytest
import yaml

from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.execution.stream_workers import _finish_sessions, _request_inventory, _SessionDisconnected
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
from stream_lifecycle_evaluator import metric_declarations
from test_inventory_evaluation import strategy


def _inputs(tmp_path, *, experiment=False, **parameters):
    """Write the strategy and evaluation inputs used by the lifecycle tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    experiment : bool, optional
        Experiment supplied by the fixture or patched caller. Defaults to ``False``.
    **parameters : dict
        Keyword options used to configure the synthetic input or patched call.

    Returns
    -------
    tuple
        Fixture values in the order ``strategy_path``, ``evaluation_path``,
        ``markers``.
    """
    strategy_config = strategy()
    strategy_config['n_realizations'] = 5
    strategy_path = tmp_path / 'strategy.yaml'
    strategy_path.write_text(yaml.safe_dump(strategy_config), encoding='utf-8')
    markers = tmp_path / 'resources'
    config = {
        'schema_version': 1, 'evaluation_base_seed': 97,
        'factory': 'stream_lifecycle_evaluator:create_evaluator',
        'parameters': {'marker_dir': str(markers), **parameters},
        'metrics': metric_declarations(parameters.get('location_count', 1)),
    }
    if experiment:
        config['experiment'] = {
            'parameter_sets': 2, 'replicates': 2,
            'parameter_draws': {'offset': {
                'classification': 'epistemic', 'distribution': 'uniform', 'low': 0, 'high': 1,
            }},
        }
    evaluation_path = tmp_path / 'evaluation.yaml'
    evaluation_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    return strategy_path, evaluation_path, markers


def _resource_records(markers):
    """Read resource lifecycle events from the worker marker files.

    Parameters
    ----------
    markers : pathlib.Path
        Path used for the markers fixture or test output.

    Returns
    -------
    list
        Response supplied by the fixture for this regression.
    """
    return [[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            for path in sorted(markers.glob('*.jsonl'))]


def _assert_closed(records):
    """Assert that every opened evaluator resource was closed.

    Parameters
    ----------
    records : object
        Recorded rows or lifecycle events inspected by the helper.
    """
    assert records
    for events in records:
        assert events[0]['event'] == 'open'
        assert events[-1]['event'] == 'close'
        assert sum(event['event'] == 'close' for event in events) == 1
        assert not Path(events[0]['resource']).exists()


@pytest.mark.parametrize('operation', ['request', 'shutdown'])
def test_failed_session_send_releases_serialization_buffer(monkeypatch, operation):
    """A failed pipe write must not leave exported BytesIO buffers in its traceback.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    operation : str
        Operation selected by the parameterized test.
    """
    gc.collect()
    unraisable = []
    monkeypatch.setattr(sys, 'unraisablehook', lambda info: unraisable.append(
        (type(info.exc_value).__name__, str(info.exc_value))
    ))

    def fail_send():
        """Inject the failure required by the surrounding regression case."""
        connection, peer = multiprocessing.Pipe()
        peer.close()
        with closing(connection):
            if operation == 'request':
                with pytest.raises(_SessionDisconnected) as failure:
                    _request_inventory(connection, 0, 1)
                assert isinstance(failure.value.__cause__, OSError)
            else:
                finished = Future()
                finished.set_result(None)
                with pytest.raises(OSError):
                    _finish_sessions([connection], [finished], None)

    fail_send()
    # Exception tracebacks retain send frames until cyclic garbage collection.
    # With Connection.send on Python 3.13 these frames can hold an exported
    # BytesIO buffer, whose finalizer then emits an unrelated cleanup warning.
    gc.collect()
    assert unraisable == []


@pytest.mark.parametrize('workers', [1, 2])
def test_stream_prepares_once_per_parameter_set_and_session_then_closes(tmp_path, workers):
    """Verify stream prepares once per parameter set and session then closes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, experiment=True)
    output = tmp_path / 'output'
    stream_ensemble(source, evaluation, output, workers=workers, batch_size=2, retention='detailed')
    records = _resource_records(markers)
    _assert_closed(records)
    assert len(records) == 2 * workers
    assert sum(event['event'] == 'evaluate' for events in records for event in events) == 20
    assert len(list(iter_retained_evaluations(output))) == 20
    # A completed resume should not open a model or touch its resources.
    stream_ensemble(source, evaluation, output, workers=workers, batch_size=1, retention='detailed', resume=True)
    assert _resource_records(markers) == records


@pytest.mark.parametrize('workers', [1, 2])
def test_failed_batch_closes_every_session_without_publishing_partial_results(tmp_path, workers):
    """Verify failed batch closes every session without publishing partial results.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, fail_at=3)
    output = tmp_path / 'output'
    with pytest.raises(RuntimeError, match='fixture evaluation failed'):
        stream_ensemble(source, evaluation, output, workers=workers, batch_size=2, retention='detailed')
    _assert_closed(_resource_records(markers))
    assert not (output / 'run_manifest.json').exists()
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        assert database.execute('SELECT next_index FROM checkpoint').fetchone() == (2,)
        assert database.execute('SELECT COUNT(*) FROM evaluations').fetchone() == (2,)


@pytest.mark.parametrize('workers', [1, 2])
def test_partial_parameter_preparation_closes_previously_opened_evaluators(tmp_path, workers):
    """Verify partial parameter preparation closes previously opened evaluators.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, experiment=True, fail_second_preparation=True)
    output = tmp_path / 'output'
    with pytest.raises(RuntimeError, match='fixture preparation failed'):
        stream_ensemble(source, evaluation, output, workers=workers)
    records = _resource_records(markers)
    _assert_closed(records)
    assert all(len(events) == 2 for events in records)
    assert not (output / 'run_manifest.json').exists()


@pytest.mark.parametrize('workers', [1, 2])
def test_invalid_prepared_evaluator_still_closes(tmp_path, workers):
    """Verify invalid prepared evaluator still closes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, invalid_metrics=True)
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='metric_specs'):
        stream_ensemble(source, evaluation, output, workers=workers)
    _assert_closed(_resource_records(markers))
    assert not (output / 'run_manifest.json').exists()


@pytest.mark.parametrize('workers', [1, 2])
def test_close_failure_is_observable_and_prevents_complete_publication(tmp_path, workers):
    """Verify close failure is observable and prevents complete publication.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, fail_close=True)
    output = tmp_path / 'output'
    with pytest.raises(RuntimeError, match='fixture cleanup failed'):
        stream_ensemble(source, evaluation, output, workers=workers)
    _assert_closed(_resource_records(markers))
    assert not (output / 'run_manifest.json').exists()
    assert not (output / 'summary.json').exists()


@pytest.mark.parametrize('workers', [1, 2])
def test_cleanup_failure_does_not_replace_evaluation_failure(tmp_path, workers):
    """Verify cleanup failure does not replace evaluation failure.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    workers : int
        Number of worker processes requested by the test.
    """
    source, evaluation, markers = _inputs(tmp_path, fail_at=3, fail_close=True)
    output = tmp_path / 'output'
    with pytest.raises(RuntimeError, match='fixture evaluation failed'):
        stream_ensemble(source, evaluation, output, workers=workers, batch_size=2)
    _assert_closed(_resource_records(markers))
    assert not (output / 'run_manifest.json').exists()


def _kill_controller_tree(process, log):
    """Terminate the test controller and its remaining worker processes.

    Parameters
    ----------
    process : object
        Process supplied by the fixture or patched caller.
    log : object
        Log supplied by the fixture or patched caller.
    """
    try:
        if os.name == 'nt':
            # Child workers may be blocked on the executor if the controller is killed alone.
            stopped = subprocess.run(
                ['taskkill', '/PID', str(process.pid), '/T', '/F'], timeout=15,
                stdout=log, stderr=subprocess.STDOUT,
            )
            if stopped.returncode and process.poll() is None:
                raise RuntimeError(f'Could not terminate the process tree for PID {process.pid}')
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        process.kill()
        process.wait(timeout=15)


def _run_failure_case(code, args, failure_marker, shutdown_timeout):
    """Time shutdown from fault injection, independently of imports and output-pipe EOF.

    Parameters
    ----------
    code : object
        Code supplied by the fixture or patched caller.
    args : object
        Args supplied by the fixture or patched caller.
    failure_marker : object
        Failure marker supplied by the fixture or patched caller.
    shutdown_timeout : object
        Shutdown timeout supplied by the fixture or patched caller.

    Returns
    -------
    str
        Constructed or selected ``output`` fixture value.
    """
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(repo / 'src'), str(repo / 'tests')]))
    failure_marker.parent.mkdir(parents=True, exist_ok=True)
    log_path = failure_marker.parent.parent / 'controller.log'
    command = [sys.executable, '-c', code, *map(str, args)]
    with log_path.open('wb') as log:
        process = subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name != 'nt',
        )
        try:
            startup_deadline = time.monotonic() + 120
            while not failure_marker.exists() and process.poll() is None:
                if time.monotonic() >= startup_deadline:
                    pytest.fail(f'Failure fixture did not reach {failure_marker.name} in 120s. '
                                f'Controller output:\n{log_path.read_text(errors="replace")}')
                time.sleep(0.05)
            try:
                process.wait(timeout=shutdown_timeout)
            except subprocess.TimeoutExpired:
                pytest.fail(f'Controller failed to exit within {shutdown_timeout}s after '
                            f'{failure_marker.name}. Controller output:\n{log_path.read_text(errors="replace")}')
        finally:
            if process.poll() is None:
                _kill_controller_tree(process, log)
    output = log_path.read_text(errors='replace')
    assert failure_marker.exists(), f'Controller exited before {failure_marker.name}:\n{output}'
    assert process.returncode != 0, output
    return output


@pytest.mark.parametrize('stage', ['startup', 'evaluation'])
def test_abrupt_worker_exit_does_not_deadlock_streaming_shutdown(tmp_path, stage):
    """Verify abrupt worker exit does not deadlock streaming shutdown.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    stage : str
        Stage selected by the parameterized test.
    """
    source, evaluation, markers = _inputs(tmp_path, **({'die_at': 2} if stage == 'evaluation' else {}))
    output = tmp_path / 'output'
    code = (
        'import sys\n'
        'from basin_bmp_sim.execution import stream_workers\n'
        'from stream_lifecycle_evaluator import run_stream_failure_case\n'
        'if __name__ == "__main__":\n'
        '    if sys.argv[4] == "startup":\n'
        '        from stream_lifecycle_evaluator import exit_during_session_startup\n'
        '        stream_workers._run_worker_session = exit_during_session_startup\n'
        '    run_stream_failure_case(sys.argv[1:4])\n'
    )
    diagnostics = _run_failure_case(code, (source, evaluation, output, stage), markers / 'worker-exiting', 25)
    assert 'BrokenProcessPool' in diagnostics, diagnostics
    assert not (output / 'run_manifest.json').exists()


def test_parent_failure_drains_large_pending_reply_and_closes_sessions(tmp_path):
    """Verify parent failure drains large pending reply and closes sessions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    source, evaluation, markers = _inputs(tmp_path, location_count=20000, wait_for_release_at=2)
    output = tmp_path / 'output'
    # Worker 2 cannot produce its reply until the parent consumes worker 1's
    # reply and fails. Shutdown must drain the large reply before joining it.
    code = (
        'import pickle, sys\n'
        'from pathlib import Path\n'
        'from basin_bmp_sim.analysis import streaming_summary\n'
        'from stream_lifecycle_evaluator import run_stream_failure_case\n'
        'def fail_update(state, inventory, rows, *args, **kwargs):\n'
        '    assert inventory["realization_id"] == 1\n'
        '    assert len(pickle.dumps(rows)) > 500000\n'
        '    Path(sys.argv[4]).joinpath("release").touch()\n'
        '    raise RuntimeError("parent analysis failed")\n'
        'if __name__ == "__main__":\n'
        '    streaming_summary.update = fail_update\n'
        '    run_stream_failure_case(sys.argv[1:4])\n'
    )
    diagnostics = _run_failure_case(code, (source, evaluation, output, markers), markers / 'release', 30)
    assert 'RuntimeError: parent analysis failed' in diagnostics, diagnostics
    records = _resource_records(markers)
    assert len(records) == 2
    _assert_closed(records)
    assert any(event['event'] == 'released' and event['realization_id'] == 2
               for events in records for event in events)
    assert not (output / 'run_manifest.json').exists()
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        assert database.execute('SELECT next_index FROM checkpoint').fetchone() == (0,)
        assert database.execute('SELECT COUNT(*) FROM evaluations').fetchone() == (0,)
