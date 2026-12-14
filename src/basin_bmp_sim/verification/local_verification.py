"""Collect current-host evaluator/study evidence for architecture review.

The configured streaming study is executed serially and with spawned workers;
use a deliberately small verification study. No workload is silently resized.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from basin_bmp_sim.common.paths import validate_output_paths
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.verification.acceptance import accept_study
from basin_bmp_sim.verification.evidence_io import write_report
from basin_bmp_sim.verification.portability import verify_portability
from basin_bmp_sim.verification.release_evidence import source_identity
from basin_bmp_sim.verification.release_gate import evaluate_release_gate
from basin_bmp_sim.verification.report_contract import IDENTITY_FIELDS, validate_report_contract
from basin_bmp_sim.verification.study_inputs import prepare_verification_study


def _identity(report):
    """Extract comparable source and configuration hashes from an evidence record.

    Parameters
    ----------
    report : dict
        Completed study analysis report to publish or validate.

    Returns
    -------
    tuple
        Identity field values in the shared contract order, including None for
        absent fields.
    """
    return tuple(report.get(field) for field in IDENTITY_FIELDS)


def run_local_verification(study_path, evidence_dir, *, workers=2):
    """Publish verified reports for the actual host, retaining other-OS evidence.

    All checks and cross-platform identity comparisons finish before replacing
    existing reports. Each report is published atomically. Missing Windows or
    Linux evidence remains missing; this function cannot select a different OS.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Path to the study YAML declaring strategies, evaluation and analysis
        settings.
    evidence_dir : str or pathlib.Path
        Directory receiving current-host acceptance and portability reports.
    workers : int, optional
        Spawned evaluator worker count between two and 64.

    Returns
    -------
    dict
        Published current-host report paths and release-review readiness after
        matching any retained other-platform evidence.
    """
    workers = integer(workers, 'verification workers', 2, 64)
    system = platform.system()
    if system not in {'Windows', 'Linux'}:
        raise ValueError('Local release verification requires Windows or Linux')
    prepared = prepare_verification_study(study_path, require_parallel_batches=True)
    destination = Path(evidence_dir).expanduser().resolve()
    acceptance_path, portability_path = destination / 'acceptance.json', destination / f'{system.lower()}.json'
    validate_output_paths([acceptance_path, portability_path], prepared.protected)
    expected = source_identity(prepared.source)
    other_system = 'Windows' if system == 'Linux' else 'Linux'
    other_path = destination / f'{other_system.lower()}.json'
    if other_path.exists():
        review = evaluate_release_gate(**{other_system.lower(): other_path})
        if review['identity'] != expected or review['factory'] != prepared.config['factory']:
            raise ValueError('Existing cross-platform evidence refers to different inputs or evaluator')
    acceptance = accept_study(prepared.source)
    portability = verify_portability(prepared.source, workers=workers)
    validate_report_contract(acceptance, 'acceptance')
    validate_report_contract(portability, 'portability')
    if (acceptance.get('operating_system') != system or portability.get('operating_system') != system
            or acceptance.get('factory') != prepared.config['factory']
            or portability.get('factory') != prepared.config['factory']
            or _identity(acceptance) != _identity(portability) or _identity(acceptance) != _identity(expected)
            or source_identity(prepared.source) != expected):
        raise ValueError('Acceptance and portability evidence refer to different inputs or evaluator')
    with TemporaryDirectory(prefix='verification-evidence-stage-') as temporary:
        staging = Path(temporary)
        a, p = staging / 'acceptance.json', staging / f'{system.lower()}.json'
        write_report(a, acceptance)
        write_report(p, portability)
        platforms = {system.lower(): p, other_system.lower(): other_path if other_path.exists() else None}
        review = evaluate_release_gate(acceptance=a, **platforms)
        write_report(acceptance_path, acceptance, protected=prepared.protected)
        write_report(portability_path, portability, protected=prepared.protected)
    return {
        'operating_system': system, 'acceptance_report': str(acceptance_path),
        'portability_report': str(portability_path), 'release_gate_status': review['status'],
        'ready_for_architecture_release_review': review['ready'],
    }


def main(argv=None):
    """Collect acceptance and portability evidence for the actual host platform.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.
    """
    parser = argparse.ArgumentParser(description='Collect evaluator and serial/spawn/resume/report evidence for a configured streaming study.')
    parser.add_argument('study_yaml')
    parser.add_argument('evidence_dir')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(argv)
    result = run_local_verification(args.study_yaml, args.evidence_dir, workers=args.workers)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
