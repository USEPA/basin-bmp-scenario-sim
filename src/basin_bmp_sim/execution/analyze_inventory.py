"""Analyze completed physical inventories and independent evaluations without rerunning models."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sqlite3
import sys

import yaml

from basin_bmp_sim.analysis.strategy_comparison import (
    pareto_comparison, retained_streaming_strategy_row, streaming_strategy_row,
)
from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.json_io import write_json
from basin_bmp_sim.common.paths import validate_output_paths
from basin_bmp_sim.common.provenance import read_bytes_with_sha256, read_verified_bytes
from basin_bmp_sim.common.validation import fields, integer, list_value, text
from basin_bmp_sim.config.analysis import (
    ANALYSIS_OPTION_FIELDS, parse_analysis_options, parse_targets, validate_analysis_criteria,
)
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.outputs.diagnostics import diagnostic_tables, write_diagnostic_tables
from basin_bmp_sim.outputs.retained_evaluations import load_retained_stream_results
from basin_bmp_sim.outputs.streaming import open_completed_stream


def _strategy_sources(strategies, directory):
    """Resolve distinct strategy result directories from an analysis configuration.

    Parameters
    ----------
    strategies : list of dict
        Named completed shared-engine results to compare.
    directory : pathlib.Path
        Analysis configuration directory used to resolve relative result paths.

    Returns
    -------
    list of tuple
        Ordered strategy name and completed result directory pairs.
    """
    sources, names = [], set()
    for spec in list_value(strategies, 'strategies', nonempty=True):
        fields(spec, {'name', 'results_dir'}, set(), 'strategy')
        name = text(spec['name'], 'strategy name')
        if name in names:
            raise ValueError('Duplicate strategy name')
        names.add(name)
        path = (directory / text(spec['results_dir'], 'results_dir')).resolve(strict=True)
        sources.append((name, path))
    return sources


def analyze_strategies(config_path, output_path, *, diagnostics_dir=None):
    """Analyze verified completed runs; comparisons are descriptive, never ID-paired.

    Parameters
    ----------
    config_path : str or pathlib.Path
        Analysis YAML. ``analysis_mode: summary`` uses completed streaming
        aggregates without loading rows; ``records`` explicitly loads a complete
        retained grid for new criteria and exact scalar statistics.
    output_path : str or pathlib.Path
        New JSON report destination, disjoint from configurations and completed
        run inputs.
    diagnostics_dir : str or pathlib.Path or None, optional
        New directory for model diagnostic CSV tables and a provenance index.
        Requires records mode and diagnostics for every evaluation.

    Returns
    -------
    pathlib.Path
        Published descriptive comparison report after rechecking input artifact
        identities.
    """
    source = Path(config_path).resolve(strict=True)
    out = Path(output_path).resolve()
    raw, config_digest = read_bytes_with_sha256(source)
    cfg = decode_yaml(raw)
    fields(cfg, {'schema_version', 'strategies'}, {'targets'} | ANALYSIS_OPTION_FIELDS,
           'analysis configuration')
    if integer(cfg['schema_version'], 'analysis schema') != 1:
        raise ValueError('Unsupported analysis schema')
    options = parse_analysis_options({key: cfg[key] for key in ANALYSIS_OPTION_FIELDS if key in cfg})
    analysis_mode = options['analysis_mode']
    confirm = options['scientific_comparability_confirmed']
    budget = options.get('budget_usd')
    sources = _strategy_sources(cfg['strategies'], source.parent)
    diagnostics_out = Path(diagnostics_dir).resolve() if diagnostics_dir is not None else None
    if diagnostics_out is not None and analysis_mode != 'records':
        raise ValueError('Diagnostic export requires analysis_mode: records')
    input_paths = [path for _, path in sources]
    validate_output_paths([out, diagnostics_out], [source, Path(__file__).resolve().parents[1], *input_paths])
    if diagnostics_out is not None and diagnostics_out.exists():
        raise ValueError('Diagnostic output must be a new directory')
    if out.exists():
        raise ValueError('Analysis output must be a new file')
    objectives = options['objectives']
    if objectives and (not confirm or len(sources) < 2):
        raise ValueError('Pareto comparison requires at least two scientifically comparable strategies and explicit confirmation')

    with ExitStack() as completed_reads:
        rows = []
        common_metrics = None
        exports = []
        for name, ev_dir in sources:
            completed = completed_reads.enter_context(open_completed_stream(ev_dir))
            retained = None
            if analysis_mode == 'records':
                retained = load_retained_stream_results(completed)
                manifest, summary, digest = retained.manifest, retained.summary, retained.manifest_sha256
                metrics = retained.metrics
                if diagnostics_out is not None:
                    exports.append(dict(name=name, results_dir=str(ev_dir), results_manifest_sha256=digest,
                                        tables=diagnostic_tables(retained.records)))
            else:
                manifest, summary, digest = completed.manifest, completed.summary, completed.manifest_sha256
                metrics = parse_metrics(manifest['metrics'])

            if common_metrics is None:
                common_metrics = set(metrics)
            elif set(metrics) != common_metrics:
                raise ValueError('Strategy evaluation metric declarations must match')
            if retained is not None:
                omitted = {item['name'] for item in manifest['metrics']} - {metric.name for metric in metrics}
                candidates = [*objectives, cfg.get('cost_effectiveness')]
                if isinstance(cfg.get('targets', []), list):
                    candidates.extend(cfg.get('targets', []))
                for selector in candidates:
                    if isinstance(selector, dict) and selector.get('metric') in omitted:
                        raise ValueError(f"Records analysis cannot use metric {selector['metric']!r}: "
                                         'it was not retained for every evaluation')
            targets = parse_targets(cfg.get('targets', []), metrics)
            requested_trajectory = validate_analysis_criteria(options, metrics, targets)
            effectiveness = options.get('cost_effectiveness')
            if retained is not None:
                if (requested_trajectory is not None
                        and any(grid.get('reference') is not None for grid in requested_trajectory['response_grids'])
                        and not retained.configuration.get('diagnostics', False)):
                    raise ValueError('Named trajectory references require retained model diagnostics')
                row = retained_streaming_strategy_row(name, ev_dir, retained, targets, budget, effectiveness, objectives,
                                                      trajectory_override=cfg.get('trajectory'))
            else:
                row = streaming_strategy_row(name, ev_dir, digest, manifest, summary, metrics,
                                             targets, budget, effectiveness, objectives)
            rows.append(row)

        digits = options['pareto_significant_digits']
        frontier = pareto_comparison(rows, objectives, digits)

    read_verified_bytes(source, config_digest)
    report = {
        'schema_version': 1,
        'kind': 'bmp_inventory_decision_report',
        'configuration_sha256': config_digest,
        'analysis_mode': analysis_mode,
        'trajectory_override': cfg.get('trajectory'),
        'strategies': rows,
        'targets': cfg.get('targets', []),
        'budget_usd': budget,
        'cost_effectiveness': cfg.get('cost_effectiveness'),
        'objectives': objectives,
        'pareto_nondominated': frontier,
        'pareto_significant_digits': digits,
        'scientific_comparability_confirmed': confirm,
        'interpretation': 'Descriptive empirical results; strategy means are not paired or optimized. Repeated evaluations are dependent.',
    }
    if diagnostics_out is not None:
        index = write_diagnostic_tables(diagnostics_out, exports)
        report['diagnostic_tables'] = {'index': str(index)}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    return out


def main(argv=None):
    """Parse analysis CLI arguments and publish a completed comparison report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; argument or validation failures terminate through
        argparse.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('configuration')
    parser.add_argument('output', help='New JSON report file')
    parser.add_argument('--diagnostics-dir', help='New diagnostic CSV export directory; records mode only')
    args = parser.parse_args(argv)
    try:
        print(analyze_strategies(args.configuration, args.output, diagnostics_dir=args.diagnostics_dir))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
