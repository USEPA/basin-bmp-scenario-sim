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
from basin_bmp_sim.common.json_io import publish_bytes
from basin_bmp_sim.common.paths import confined_child, validate_output_paths
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.config.replications import replication_configs
from basin_bmp_sim.config.study import check_study_inputs, prepare_study
from basin_bmp_sim.outputs.studies import (
    check_inline_strategies, load_completed_study, open_study_checkpoint,
    publish_completed_study, publish_study_report, replication_manifest_digests, strategy_manifest_digests,
)


def run_study(study_path, output_dir, *, resume=False, workers=None):
    """Run one study or its configured independent repeats through the same engine.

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
    if workers is not None:
        integer(workers, 'workers', 1)
    return _execute_study(source, root, resume=resume, workers=workers, replication=False)


def _execute_study(source, root, *, resume, workers, replication):
    """Run a top-level study or a child of an already verified parent.

    Parameters
    ----------
    source : pathlib.Path
        Resolved input study.
    root : pathlib.Path
        Resolved output directory.
    resume : bool
        Whether the caller requested checkpoint recovery.
    workers : int or None
        Optional override for evaluator worker count.
    replication : bool
        True only for a child generated from the parent's verified inputs.

    Returns
    -------
    pathlib.Path
        Completed study manifest.
    """
    raw, analysis_raw, plan, inputs, factory = prepare_study(source, root)
    open_study_checkpoint(root, plan, raw, analysis_raw, resume=resume, replication=replication)
    if 'independent_replications' in plan:
        runs = {}
        for seeds in plan['replication_seeds']:
            index = seeds['index']
            print(f"Independent replication {index} of {len(plan['replication_seeds'])}", flush=True)
            check_study_inputs(plan, inputs, factory)
            check_inline_strategies(root, plan)
            child_source = _write_replication_inputs(root, raw, plan, seeds)
            child = confined_child(root, f'replications/{index}')
            _execute_study(child_source, child, resume=resume, workers=workers, replication=True)
            runs.update(replication_manifest_digests(root, index))
        check_study_inputs(plan, inputs, factory)
        return publish_completed_study(root, plan, raw, analysis_raw, runs)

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


def _write_replication_inputs(root, raw, plan, seeds):
    """Publish ordinary study inputs in a separate directory for each repeat.

    Parameters
    ----------
    root : pathlib.Path
        Parent study directory.
    raw : bytes
        Original study YAML bytes.
    plan : dict
        Prepared parent plan.
    seeds : dict
        Expected seed record for this repeat.

    Returns
    -------
    pathlib.Path
        Standalone study YAML for the standard execution engine.
    """
    index = seeds['index']
    study, evaluation, strategies, record = replication_configs(raw, plan, index)
    if record != seeds:
        raise ValueError('Replication seeds differ from the original plan')
    configs = {'study.yaml': study, 'evaluation.yaml': evaluation}
    configs.update({f'strategies/{name}.yaml': cfg for name, cfg in strategies.items()})
    for relative, config in configs.items():
        path = confined_child(root, f'inputs/{index}/{relative}')
        path.parent.mkdir(parents=True, exist_ok=True)
        publish_bytes(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode('utf-8'))
    return confined_child(root, f'inputs/{index}/study.yaml')


def report_study(study_dir, output_dir=None, *, diagnostics=False):
    """Report completed strategy results or precision across independent studies.

    Parameters
    ----------
    study_dir : str or pathlib.Path
        Directory containing the completed study checkpoint and child runs.
    output_dir : str or pathlib.Path or None, optional
        New report directory; None uses the study's default report subdirectory.
    diagnostics : bool, optional
        Whether to export complete retained scientific diagnostic tables into
        the report directory. Requires an individual study with records
        analysis and detailed results.

    Returns
    -------
    pathlib.Path
        Manifest binding decision results and figures or replication estimates
        to the verified source study.
    """
    root = Path(study_dir).resolve(strict=True)
    plan, manifest = load_completed_study(root)
    out = confined_child(root, 'report') if output_dir is None else Path(output_dir).resolve()
    protected = ('runs', 'strategy_configs', 'study.yaml', 'study_plan.json', 'study_manifest.json', 'analysis.yaml')
    if 'independent_replications' in plan:
        protected += ('inputs', 'replications', 'analysis_template.yaml')
    validate_output_paths([out], [*(confined_child(root, p) for p in protected), Path(__file__).resolve().parents[1]])
    if out.exists():
        raise ValueError('Study report directory must be new')
    if 'independent_replications' in plan:
        if diagnostics:
            raise ValueError('For diagnostics, report an individual study under replications/<index>')
        from basin_bmp_sim.outputs.replications import publish_replication_report

        return publish_replication_report(root, out, plan, manifest)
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
    parser = argparse.ArgumentParser(description='Report study results and plots or precision across independent replications.')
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
