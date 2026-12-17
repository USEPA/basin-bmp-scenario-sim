"""Measure an unchanged study and its report in fresh child processes.

The benchmark records sampled simultaneous aggregate process RSS, elapsed
time and retained output sizes. Shared pages are counted in each process;
sampling can miss short peaks. The measurement process is excluded.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import psutil

from basin_bmp_sim.common.json_io import canonical_json
from basin_bmp_sim.common.provenance import _file_content_sha256
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.outputs.studies import load_completed_study
from basin_bmp_sim.outputs.streaming import open_completed_stream


def _sample_memory(processes):
    """Sum one observation of resident memory across distinct live processes.

    Parameters
    ----------
    processes : iterable of psutil.Process
        Child command and its currently observed descendants.

    Returns
    -------
    tuple of int or None, int and int
        Aggregate RSS bytes, successfully sampled process count and denied
        observation count. RSS is None when no process could be sampled.
        Processes that exited during observation are omitted.
    """
    rss, count, denied, seen = 0, 0, 0, set()
    for process in processes:
        if process.pid in seen:
            continue
        seen.add(process.pid)
        try:
            rss += process.memory_info().rss
            count += 1
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            denied += 1
    return (rss if count else None), count, denied


def _stop_processes(child, observed, owner):
    """Stop an interrupted command and observed descendants, with bounded waits.

    Parameters
    ----------
    child : subprocess.Popen
        Direct command process owned by the benchmark.
    observed : dict of int to psutil.Process
        Processes discovered by the sampler, including descendants that may
        have outlived the direct command.
    owner : psutil.Process or None
        Original command identity captured immediately after launch, or None
        when observation failed. Cleanup never acquires ownership from a
        numeric PID after the command has been reaped.
    """
    candidates = dict(observed)
    if owner is not None:
        try:
            if owner.is_running():
                candidates[owner.pid] = owner
                candidates.update((process.pid, process) for process in owner.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    targets = []
    for process in candidates.values():
        try:
            if process.is_running():
                targets.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for process in reversed(targets):
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    # Popen retains the owned child handle/wait state even when psutil could
    # not inspect it. poll() also prevents signalling an already reaped PID.
    if child.poll() is None:
        child.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for process in alive:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=3)


def _run_phase(command, log_path, sample_interval):
    """Run one command while recording bounded-memory process-tree samples.

    Parameters
    ----------
    command : sequence of str
        Argument vector passed directly to a fresh subprocess without a shell.
    log_path : pathlib.Path
        New file receiving both output streams directly, without buffering
        command output in benchmark memory.
    sample_interval : float
        Maximum seconds between process-memory observations.

    Returns
    -------
    dict
        Command status, actual exit code, wall seconds, sampled RSS peak and
        sampling counts. Interrupted or failed launches retain diagnostic
        information and a nonzero exit code.
    """
    result = {
        'command': list(command), 'log': str(log_path), 'status': 'failed',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'returncode': None, 'wall_seconds': None,
        'peak_aggregate_rss_bytes': None, 'peak_observed_process_count': 0,
        'peak_sampled_process_count': 0,
        'memory_samples': 0, 'sampling_attempts': 0, 'denied_observations': 0,
        'sample_interval_seconds': sample_interval,
    }
    started, child, owner, observed = perf_counter(), None, None, {}
    try:
        with log_path.open('xb') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            result['process_id'] = child.pid
            try:
                owner = psutil.Process(child.pid)
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                result['denied_observations'] += 1
            while True:
                processes = [] if owner is None else [owner]
                if owner is not None:
                    try:
                        if owner.is_running():
                            processes.extend(owner.children(recursive=True))
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.AccessDenied:
                        result['denied_observations'] += 1
                observed.update((process.pid, process) for process in processes)
                for pid, process in list(observed.items()):
                    try:
                        if not process.is_running():
                            del observed[pid]
                    except psutil.NoSuchProcess:
                        del observed[pid]
                    except psutil.AccessDenied:
                        pass
                rss, count, denied = _sample_memory(observed.values())
                result['sampling_attempts'] += 1
                result['denied_observations'] += denied
                result['peak_observed_process_count'] = max(result['peak_observed_process_count'], len(observed))
                result['peak_sampled_process_count'] = max(result['peak_sampled_process_count'], count)
                if rss is not None:
                    result['memory_samples'] += 1
                    peak = result['peak_aggregate_rss_bytes']
                    result['peak_aggregate_rss_bytes'] = rss if peak is None else max(peak, rss)
                try:
                    result['returncode'] = child.wait(timeout=sample_interval)
                    break
                except subprocess.TimeoutExpired:
                    continue
            result['status'] = 'complete' if result['returncode'] == 0 else 'failed'
            if result['returncode']:
                _stop_processes(child, observed, owner)
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['returncode'] = 130 if isinstance(exc, KeyboardInterrupt) else 1
        if child is not None:
            try:
                _stop_processes(child, observed, owner)
            except (OSError, psutil.Error, subprocess.TimeoutExpired) as cleanup:
                result['cleanup_error'] = f'{type(cleanup).__name__}: {cleanup}'
    finally:
        result['wall_seconds'] = perf_counter() - started
    return result


def _tree_size(root):
    """Count files and their logical bytes beneath one output directory.

    Parameters
    ----------
    root : pathlib.Path
        Directory to inspect; a missing directory has zero files and bytes.

    Returns
    -------
    dict
        File count and total logical bytes, excluding directory metadata.
    """
    sizes = (path.stat().st_size for path in root.rglob('*') if path.is_file())
    count, total = 0, 0
    for size in sizes:
        count += 1
        total += size
    return {'files': count, 'bytes': total}


def _run_hashes(root):
    """Hash completed run files while excluding the independently written report.

    Parameters
    ----------
    root : pathlib.Path
        Completed study directory containing configuration and run artifacts.

    Returns
    -------
    dict of str to str
        Relative paths and streaming SHA-256 hashes outside ``report/``.
    """
    return {path.relative_to(root).as_posix(): _file_content_sha256(path)
            for path in sorted(root.rglob('*'))
            if path.is_file() and path.relative_to(root).parts[0] != 'report'}


def _digest(value):
    """Fingerprint structured evidence without copying large per-record lists.

    Parameters
    ----------
    value : object
        JSON-compatible provenance or identity data.

    Returns
    -------
    str
        SHA-256 digest of the framework's canonical JSON representation.
    """
    return sha256(canonical_json(value).encode('ascii')).hexdigest()


def _completed_evidence(root):
    """Inspect verified completed manifests and read-only SQLite storage counts.

    Parameters
    ----------
    root : pathlib.Path
        Completed study directory produced by the measured command.

    Returns
    -------
    dict
        Actual completed counts, compact source/version identities and
        per-strategy storage evidence. Inventory-ID lists and scientific
        records are not copied into the measurement.
    """
    plan, manifest = load_completed_study(root)
    software = plan['software']
    execution = {key: value for key, value in plan['execution'].items() if key != 'detail_ids'}
    details = plan['execution'].get('detail_ids', [])
    execution.update(detail_id_count=len(details), detail_ids_sha256=_digest(details))
    result = {
        'study_sha256': manifest['study_sha256'],
        'plan_sha256': manifest['plan_sha256'],
        'analysis_sha256': manifest['analysis_sha256'],
        'study_manifest_sha256': _file_content_sha256(root / 'study_manifest.json'),
        'configured_execution': execution,
        'software': {key: value for key, value in software.items() if key != 'framework_files'},
        'framework_files_sha256': _digest(software['framework_files']),
        'framework_file_count': len(software['framework_files']),
        'completed_inventories': 0, 'completed_evaluations': 0, 'strategies': [],
    }
    strategies = plan['strategies']
    if 'independent_replications' in plan:
        result['n_replications'] = plan['independent_replications']['count']
        strategies = (
            dict(row, replication=index, directory=f"replications/{index}/{row['directory']}")
            for index in range(1, result['n_replications'] + 1)
            for row in plan['strategies']
        )
    for strategy in strategies:
        directory = root / strategy['directory']
        with open_completed_stream(directory) as completed:
            child = completed.manifest
            database = completed.database
            sizes = database.execute(
                'SELECT length(CAST(state AS BLOB)), length(CAST(metadata AS BLOB)) '
                'FROM checkpoint WHERE id=1'
            ).fetchone()
            row = {
                'name': strategy['name'], 'directory': strategy['directory'],
                'completed_inventories': child['completed_inventories'],
                'completed_evaluations': child['completed_evaluations'],
                'retention': child['retention'], 'selected_detail_count': len(child['detail_ids']),
                'factory': completed.plan.factory, 'fingerprint': child['fingerprint'],
                'manifest_sha256': completed.manifest_sha256,
                'summary_sha256': child['summary_sha256'],
                'database_sha256': child['database_sha256'],
                'provenance_sha256': _digest(child['provenance']),
                'sqlite_bytes': (directory / 'stream.sqlite').stat().st_size,
                'checkpoint_state_bytes': sizes[0], 'checkpoint_metadata_bytes': sizes[1],
                'retained_inventories': database.execute('SELECT COUNT(*) FROM inventories').fetchone()[0],
                'retained_evaluations': database.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0],
            }
            if 'replication' in strategy:
                row['replication'] = strategy['replication']
            result['completed_inventories'] += child['completed_inventories']
            result['completed_evaluations'] += child['completed_evaluations']
            result['strategies'].append(row)
    return result


def benchmark_study(study_path, output_dir, *, workers=None, report=True, sample_interval=0.05):
    """Measure the user's unchanged study in a newly reserved benchmark directory.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Existing study YAML. The benchmark does not change configurations,
        seeds, inventory selections, parameter sets or retention settings.
    output_dir : str or pathlib.Path
        New directory for ``run/``, logs and ``measurement.json``.
    workers : int or None, optional
        Explicit worker override passed to the normal study CLI.
    report : bool, optional
        Whether to measure the normal reporting CLI in another fresh process.
    sample_interval : float, optional
        Seconds between memory observations, greater than zero and at most ten.

    Returns
    -------
    tuple of pathlib.Path and int
        Measurement path and command exit code. Runtime failures preserve
        logs, partial outputs and a failed measurement with a nonzero code.

    Raises
    ------
    ValueError
        Configuration, sampling interval, worker count or output path is invalid
        before any command is started.
    """
    source = Path(study_path).expanduser().resolve(strict=True)
    requested = Path(output_dir).expanduser()
    if requested.exists() or requested.is_symlink():
        raise ValueError('Benchmark output directory must be new')
    destination = requested.resolve()
    if not source.is_file():
        raise ValueError('Study path must be a file')
    if workers is not None:
        integer(workers, 'workers', 1)
    if type(report) is not bool:
        raise ValueError('report must be boolean')
    if isinstance(sample_interval, bool) or not math.isfinite(sample_interval) or not 0 < sample_interval <= 10:
        raise ValueError('Sample interval must be finite, greater than zero and at most ten seconds')
    run = destination / 'run'
    prepare_study(source, run)
    destination.mkdir(parents=True, exist_ok=False)
    logs = destination / 'logs'
    logs.mkdir()
    measurement = destination / 'measurement.json'
    record = {
        'schema_version': 1, 'kind': 'bmp_study_benchmark', 'status': 'failed',
        'study_path': str(source), 'output_dir': str(destination),
        'worker_override': workers, 'report_requested': report,
        'sample_interval_seconds': sample_interval, 'phases': {},
        'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                    'psutil': psutil.__version__},
        'limitations': [
            'RSS is the sampled simultaneous sum for the command and its observed descendants; shared pages are counted in each process.',
            'Sampling can miss short peaks or processes. A null RSS peak means that no memory sample succeeded, not zero memory use.',
            'RSS can be partial when denied_observations is positive. Observed process counts include discovered live processes; sampled process counts include successful RSS reads.',
            'The benchmark process, configuration preflight and post-run evidence inspection are outside the measured command phases.',
            'Output sizes are logical file bytes; filesystem allocation and directory metadata are not measured.',
            'Workload and retention settings are unchanged except for an explicit worker override.',
        ],
    }
    exit_code = 1
    try:
        command = [sys.executable, '-m', 'basin_bmp_sim.execution.study', 'run', str(source), str(run)]
        if workers is not None:
            command.extend(['--workers', str(workers)])
        phase = record['phases']['run'] = _run_phase(command, logs / 'run.log', sample_interval)
        exit_code = phase['returncode'] if phase['returncode'] > 0 else int(phase['returncode'] != 0)
        record['output_after_run'] = _tree_size(run)
        if not exit_code:
            record['completed_study'] = _completed_evidence(run)
            record['effective_workers'] = workers or record['completed_study']['configured_execution'].get('workers', 1)
            if report:
                before = _run_hashes(run)
                command = [sys.executable, '-m', 'basin_bmp_sim.execution.study', 'report', str(run)]
                phase = record['phases']['report'] = _run_phase(command, logs / 'report.log', sample_interval)
                exit_code = phase['returncode'] if phase['returncode'] > 0 else int(phase['returncode'] != 0)
                record['report_preserved_run_files'] = _run_hashes(run) == before
                if not record['report_preserved_run_files']:
                    raise ValueError('Reporting changed completed study files')
                if not exit_code:
                    report_path = run / 'report' / 'report_manifest.json'
                    report_manifest = json.loads(report_path.read_text(encoding='utf-8'))
                    expected_kind = ('bmp_replication_report' if 'n_replications' in record['completed_study']
                                     else 'bmp_study_report')
                    if (report_manifest.get('status') != 'complete'
                            or report_manifest.get('kind') != expected_kind
                            or report_manifest.get('study_manifest_sha256') != record['completed_study']['study_manifest_sha256']):
                        raise ValueError('Reporting did not publish a matching completed report')
                    record['report_manifest_sha256'] = _file_content_sha256(report_path)
            record['status'] = 'complete' if not exit_code else 'failed'
    except BaseException as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        record['exit_code'] = exit_code
        record['final_study_output'] = _tree_size(run)
        record['report_output'] = _tree_size(run / 'report')
        record['log_output'] = _tree_size(logs)
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        measurement.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return measurement, exit_code


def main(argv=None):
    """Parse benchmark settings and return a failure-aware command exit code.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command arguments; None reads the process command line.

    Returns
    -------
    int
        Zero after successful requested phases, otherwise the failure code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('study')
    parser.add_argument('output_dir')
    parser.add_argument('--workers', type=int, help='Override the configured evaluator worker count')
    parser.add_argument('--no-report', action='store_true', help='Measure scientific execution only')
    parser.add_argument('--sample-interval', type=float, default=0.05, metavar='SECONDS',
                        help='Memory sampling interval in seconds (default 0.05; maximum 10)')
    args = parser.parse_args(argv)
    try:
        path, code = benchmark_study(args.study, args.output_dir, workers=args.workers,
                                     report=not args.no_report, sample_interval=args.sample_interval)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(path)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
