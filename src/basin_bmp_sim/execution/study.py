"""Evaluate generated or saved inventory ensembles and report completed studies.

One batch engine performs scientific evaluation and saves transactional results.
A study has one shared scientific evaluation definition.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

import yaml

from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.paths import confined_child, validate_output_paths
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.config.study import check_study_inputs, prepare_study
from basin_bmp_sim.outputs.studies import (
    check_inline_strategies, load_completed_study, open_study_checkpoint,
    publish_completed_study, publish_study_report, strategy_manifest_digests,
)


def run_study(study_path, output_dir, *, resume=False, workers=None):
    """Run configured inventory sources sequentially, with within-run parallelism.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Path to the study YAML declaring strategies, evaluation and analysis
        settings.
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.
    resume : bool, optional
        Whether to reopen and verify an existing checkpoint instead of reserving
        a fresh run.
    workers : int or None, optional
        Override for evaluator process count; None uses the study's
        ``execution`` settings.

    Returns
    -------
    pathlib.Path
        Completed study manifest referencing verified completed strategy runs.
    """
    source = Path(study_path).resolve(strict=True)
    root = Path(output_dir).resolve()
    raw, analysis_raw, plan, inputs, factory = prepare_study(source, root)
    if workers is not None:
        integer(workers, 'workers', 1)
    open_study_checkpoint(root, plan, raw, analysis_raw, resume=resume)
    analysis = decode_yaml(analysis_raw)
    runs = {}
    for row in plan['strategies']:
        check_study_inputs(plan, inputs, factory)
        check_inline_strategies(root, plan)
        path = confined_child(root, row['directory'])
        print(f"Study strategy: {row['name']}", flush=True)
        from basin_bmp_sim.execution.stream_inventory import stream_ensemble

        options = dict(plan['execution'])
        if workers is not None:
            options['workers'] = workers
        source_kind = 'inventory' if 'inventory_source' in row else 'strategy'
        physical_source = row['inventory_source'] if source_kind == 'inventory' else row['strategy']
        stream_ensemble(physical_source, plan['evaluation'], path, source_kind=source_kind,
                        resume=resume and path.exists() and any(path.iterdir()),
                        budget_usd=analysis.get('budget_usd'), cost_effectiveness=analysis.get('cost_effectiveness'),
                        **options)
        runs.update(strategy_manifest_digests(root, row))
    check_study_inputs(plan, inputs, factory)
    return publish_completed_study(root, plan, raw, analysis_raw, runs)


def report_study(study_dir, output_dir=None, *, diagnostics=False):
    """Analyze and plot an already completed study, without scientific execution.

    Parameters
    ----------
    study_dir : str or pathlib.Path
        Directory containing the completed study checkpoint and child runs.
    output_dir : str or pathlib.Path or None, optional
        New report directory; None uses the study's default report subdirectory.
    diagnostics : bool, optional
        Whether to export complete retained scientific diagnostic tables into
        the report directory. Requires records analysis and detailed results.

    Returns
    -------
    pathlib.Path
        Completed report manifest binding decision JSON and figures to the
        verified source study.
    """
    root = Path(study_dir).resolve(strict=True)
    plan, manifest = load_completed_study(root)
    out = confined_child(root, 'report') if output_dir is None else Path(output_dir).resolve()
    protected = ('runs', 'strategy_configs', 'study.yaml', 'study_plan.json', 'study_manifest.json', 'analysis.yaml')
    validate_output_paths([out], [*(confined_child(root, p) for p in protected), Path(__file__).resolve().parents[1]])
    if out.exists():
        raise ValueError('Study report directory must be new')
    # Avoid a partial analysis directory merely because reporting is not installed.
    import matplotlib  # noqa: F401
    from basin_bmp_sim.analysis.reporting.inventory_figures import plot_report
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies

    report = analyze_strategies(confined_child(root, 'analysis.yaml'), out / 'decision_report.json',
                               diagnostics_dir=out / 'diagnostics' if diagnostics else None)
    index = plot_report(report, out / 'figures', **plan['plots'])
    return publish_study_report(root, out, plan, manifest, report, index)


def run_main(argv=None):
    """Execute or resume a configured study from command-line arguments.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; invalid inputs or execution failures terminate through
        argparse.
    """
    parser = argparse.ArgumentParser(description='Execute all strategies in a study.')
    parser.add_argument('study')
    parser.add_argument('output_dir')
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted primary study run')
    parser.add_argument('--workers', type=int, help='Override the execution worker count')
    args = parser.parse_args(argv)
    try:
        print(run_study(args.study, args.output_dir, resume=args.resume, workers=args.workers))
    except (OSError, ValueError, KeyError, TypeError, ImportError, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    return 0


def report_main(argv=None):
    """Analyze and plot a completed study from command-line arguments.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; invalid inputs or execution failures terminate through
        argparse.
    """
    parser = argparse.ArgumentParser(description='Analyze a completed study and generate its plots.')
    parser.add_argument('study_dir')
    parser.add_argument('--output-dir', help='New report directory (default: STUDY_DIR/report)')
    parser.add_argument('--diagnostics', action='store_true', help='Export complete retained scientific diagnostic tables')
    args = parser.parse_args(argv)
    try:
        print(report_study(args.study_dir, args.output_dir, diagnostics=args.diagnostics))
    except (OSError, ValueError, KeyError, TypeError, ImportError, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    return 0


def main(argv=None):
    """Dispatch the study run or report command-line operation.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; invalid inputs or execution failures terminate through
        argparse.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'report'))
    args = list(sys.argv[1:] if argv is None else argv)
    command = parser.parse_args(args[:1]).command
    return (run_main if command == 'run' else report_main)(args[1:])


if __name__ == '__main__':
    sys.exit(main())
