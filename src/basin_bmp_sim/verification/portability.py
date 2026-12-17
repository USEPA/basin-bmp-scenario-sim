"""Execute serial/spawned studies, completed resume, and completed reporting.

The configured streaming workload is run unchanged twice. Use a small study
for verification. Comparisons cover complete scientific summaries and every
retained record; summary-only retention does not preserve each individual
prediction. No claim of cross-operating-system byte identity is made.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import traceback

from basin_bmp_sim.common.json_io import decode_json
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.execution.study import run_study, report_study
from basin_bmp_sim.outputs.streaming import (
    load_streaming_summary, iter_retained_evaluations, iter_retained_inventories,
)
from basin_bmp_sim.outputs.studies import load_completed_study
from basin_bmp_sim.verification.evidence_io import write_report
from basin_bmp_sim.verification.release_evidence import (
    canonical_bytes, content_digest, runtime_identity, sha256_file, source_identity,
)
from basin_bmp_sim.verification.report_contract import PORTABILITY_REPORT_SCHEMA_VERSION, PORTABILITY_SCOPE
from basin_bmp_sim.verification.study_inputs import prepare_verification_study


def _tree_hashes(root):
    """Fingerprint every file beneath a verification output directory.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.

    Returns
    -------
    dict of str to str
        Sorted relative POSIX filenames mapped to exact content SHA-256 digests.
    """
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob('*')) if p.is_file()}


def _record_digest(records):
    """Hash an ordered stream of canonical scientific records.

    Parameters
    ----------
    records : iterable of dict
        Verified retained inventories or evaluations in deterministic identity
        order.

    Returns
    -------
    dict
        Record count and SHA-256 digest of newline-separated canonical record
        encodings.
    """
    digest, count = sha256(), 0
    for record in records:
        digest.update(canonical_bytes(record))
        digest.update(b'\n')
        count += 1
    return {'count': count, 'sha256': digest.hexdigest()}


def _scientific_results(root):
    """Read verified immutable outputs, excluding location-dependent run metadata.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.

    Returns
    -------
    list of dict
        Per-strategy scientific summary and retained-record identities without
        absolute output locations. Replicated studies sum the counts and
        hash each ordered series of child identities for the same strategy.
    """
    plan, _ = load_completed_study(root)
    results = []
    if 'independent_replications' in plan:
        count = plan['independent_replications']['count']
        children = [_scientific_results(root / 'replications' / str(i)) for i in range(1, count + 1)]
        for row, *series in zip(plan['strategies'], *children, strict=True):
            if any(child['strategy'] != row['name'] for child in series):
                raise ValueError('Replication strategy order differs from the study plan')
            combined = {
                'strategy': row['name'],
                'inventories': sum(child['inventories'] for child in series),
                'evaluations': sum(child['evaluations'] for child in series),
                'summary_sha256': content_digest([child['summary_sha256'] for child in series]),
            }
            for key in ('retained_inventories', 'retained_evaluations'):
                combined[key] = {'count': sum(child[key]['count'] for child in series),
                                 'sha256': content_digest([child[key] for child in series])}
            results.append(combined)
        return results
    for row in plan['strategies']:
        directory = root / row['directory']
        manifest, summary, _ = load_streaming_summary(directory)
        results.append({
            'strategy': row['name'],
            'inventories': manifest['completed_inventories'],
            'evaluations': manifest['completed_evaluations'],
            'summary_sha256': content_digest(summary),
            'retained_inventories': _record_digest(iter_retained_inventories(directory)),
            'retained_evaluations': _record_digest(iter_retained_evaluations(directory)),
        })
    return results


def _spawned_study(source, output, workers, connection):
    """Importable real spawn target; the study itself creates its worker pool.

    Parameters
    ----------
    source : str or pathlib.Path
        Configured verification study to run unchanged.
    output : str or pathlib.Path
        New study output directory owned by the spawned verification run.
    workers : int
        Positive number of evaluator processes; one runs serially in the parent.
    connection : multiprocessing.connection.Connection
        Pipe endpoint used to exchange messages with one evaluator worker
        session.
    """
    try:
        manifest = run_study(source, output, workers=workers)
        connection.send({
            'status': 'complete', 'manifest': str(manifest),
            'process_start_method': multiprocessing.get_start_method(),
            'operating_system': platform.system(), 'process_id': os.getpid(),
        })
    except BaseException as exc:
        connection.send({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                         'traceback': traceback.format_exc()})
        raise
    finally:
        connection.close()


def _run_spawned_study(source, output, workers):
    """Run a study in a real spawned process and validate its completion message.

    Parameters
    ----------
    source : str or pathlib.Path
        Configured verification study to execute unchanged.
    output : str or pathlib.Path
        New study output directory owned by the spawned verification run.
    workers : int
        Positive number of evaluator processes; one runs serially in the parent.

    Returns
    -------
    dict
        Observed successful completion, manifest path, spawn start method and
        child process/platform identity.
    """
    context = multiprocessing.get_context('spawn')
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=_spawned_study, args=(str(source), str(output), workers, sending))
    try:
        process.start()
        sending.close()
        while not receiving.poll(0.1):
            if not process.is_alive():
                raise RuntimeError(f'Spawned verification study exited before reporting completion: {process.exitcode}')
        try:
            result = receiving.recv()
        except EOFError as exc:
            raise RuntimeError('Spawned verification study disconnected before reporting completion') from exc
        process.join()
        if result.get('status') != 'complete' or process.exitcode != 0:
            raise RuntimeError('Spawned verification study failed: ' + result.get('error', str(process.exitcode))
                               + '\n' + result.get('traceback', ''))
        if (result.get('process_start_method') != 'spawn' or result.get('operating_system') != platform.system()
                or result.get('process_id') == os.getpid()):
            raise RuntimeError('Spawned verification process identity is inconsistent')
        return result
    finally:
        sending.close()
        receiving.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
            process.close()


def verify_portability(study_path, *, workers=2) -> dict:
    """Check the actual current host using normal primary study operations.

    Resume is tested on a completed checkpoint. Interrupted-run recovery and
    abrupt worker failure have separate regression tests; this report does not
    claim to exercise those faults for arbitrary user models.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Path to the study YAML declaring strategies, evaluation and analysis
        settings.
    workers : int, optional
        Spawned evaluator worker count between two and 64.

    Returns
    -------
    dict
        Current-host evidence for serial/parallel scientific agreement,
        unchanged completed resume, reporting and source provenance.
    """
    workers = integer(workers, 'verification workers', 2, 64)
    system = platform.system()
    if system not in {'Windows', 'Linux'}:
        raise ValueError('Release portability evidence is collected on Windows or Linux')
    prepared = prepare_verification_study(study_path, require_parallel_batches=True)
    before = source_identity(prepared.source)
    replicated = 'independent_replications' in prepared.plan
    if not replicated:
        # Check the plotting dependency before running a study with figures.
        import matplotlib  # noqa: F401
    with TemporaryDirectory(prefix='study-portability-') as temporary:
        root = Path(temporary)
        serial_root, parallel_root = root / 'serial', root / 'parallel'
        run_study(prepared.source, serial_root, workers=1)
        spawned = _run_spawned_study(prepared.source, parallel_root, workers)
        serial = _scientific_results(serial_root)
        parallel = _scientific_results(parallel_root)
        original = _tree_hashes(parallel_root)
        run_study(prepared.source, parallel_root, workers=workers, resume=True)
        resumed = _tree_hashes(parallel_root)
        report_path = report_study(parallel_root)
        report = decode_json(report_path.read_bytes())
        report_root = report_path.parent
        if replicated:
            figures = []
            verified = (
                report.get('kind') == 'bmp_replication_report'
                and report.get('replication_summary_sha256') == sha256_file(report_root / 'replication_summary.json')
                and report.get('replication_estimates_sha256') == sha256_file(report_root / 'replication_estimates.csv')
            )
        else:
            plot_index = decode_json((report_root / 'figures/plot_index.json').read_bytes())
            figures = plot_index.get('plots', [])
            verified = (
                report.get('kind') == 'bmp_study_report'
                and report.get('decision_report_sha256') == sha256_file(report_root / 'decision_report.json')
                and report.get('plot_index_sha256') == sha256_file(report_root / 'figures/plot_index.json')
                and all((report_root / 'figures' / row['file']).is_file() for row in figures)
            )
        report_files = _tree_hashes(report_root)
        after_reporting = _tree_hashes(parallel_root)
        checks = {
            'serial_parallel_results_identical': serial == parallel,
            'completed_resume_unchanged': original == resumed,
            'report_completed': (
                verified and report.get('status') == 'complete'
                and report.get('study_manifest_sha256') == sha256_file(parallel_root / 'study_manifest.json')
            ),
            'report_preserved_run_files': all(after_reporting.get(name) == digest for name, digest in resumed.items()),
            'inputs_unchanged': source_identity(prepared.source) == before,
        }
        if not all(checks.values()):
            raise ValueError('Study portability verification failed: ' + ', '.join(k for k,v in checks.items() if not v))
        report_digest = content_digest(report_files)
        plot_count = len(figures)
    return {
        'portability_schema_version': PORTABILITY_REPORT_SCHEMA_VERSION,
        'scope': PORTABILITY_SCOPE, 'factory': prepared.config['factory'],
        'operating_system': system, 'runtime': runtime_identity(),
        'process_start_method': spawned['process_start_method'], 'workers': workers,
        'strategy_count': len(parallel),
        'inventory_count': sum(row['inventories'] for row in parallel),
        'evaluation_count': sum(row['evaluations'] for row in parallel),
        'checks': checks, 'strategies': parallel,
        'result_sha256': content_digest(parallel),
        'report_sha256': report_digest, 'plot_count': plot_count, **before,
        'limitations': [
            'The configured workload is run unchanged; this report covers only these configurations and declared assets.',
            'Exact comparisons cover scientific summaries and every retained record, not individual predictions omitted by retention.',
            'Resume evidence covers an already completed checkpoint; interrupted batches and worker failures are separate regression tests.',
            'Reporting verifies completion, declared figure files and preservation of completed run files; image appearance is not scientifically validated.',
            'Each operating system is verified independently; cross-platform floating-point byte identity is not required.',
        ],
    }


def main(argv=None):
    """Execute current-host study portability probes and publish their evidence.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.
    """
    parser = argparse.ArgumentParser(description='Run a configured streaming study serially and with spawned workers, then verify resume and reporting.')
    parser.add_argument('study_yaml')
    parser.add_argument('report_json')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(argv)
    prepared = prepare_verification_study(args.study_yaml, require_parallel_batches=True)
    from basin_bmp_sim.common.paths import validate_output_paths
    validate_output_paths([args.report_json], prepared.protected)
    report = verify_portability(prepared.source, workers=args.workers)
    write_report(args.report_json, report, protected=prepared.protected)
    print(args.report_json)


if __name__ == '__main__':
    main()
