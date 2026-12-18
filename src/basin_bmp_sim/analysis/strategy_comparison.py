"""Construct strategy comparisons from completed shared-engine results."""
from collections import defaultdict
from dataclasses import asdict

from basin_bmp_sim.analysis import attributed_trajectories
from basin_bmp_sim.analysis.decision_support import decision_summary
from basin_bmp_sim.analysis.evaluation_summaries import (
    distribution, summarize_inventory_attributes, summarize_metric_values,
)
from basin_bmp_sim.analysis.experiment_analysis import summarize_experiment
from basin_bmp_sim.analysis.objectives import signed_benefit
from basin_bmp_sim.config.analysis import parse_targets, parse_trajectory
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.common.validation import finite


_IMPLEMENTATION_KEYS = (
    'n_inventories', 'bmp_count', 'total_cost_usd', 'stop_reasons', 'practices',
    'parcels', 'eligible_pairs', 'features', 'feature_pairs',
)


def _exact_distributions(results, metrics):
    """Build exact empirical distributions from retained scientific responses.

    Parameters
    ----------
    results : sequence of dict
        Verified scientific evaluation records with inventory identities and
        declared metric values.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.

    Returns
    -------
    dict
        Exact distributions indexed by metric, location and response
        quantity.
    """
    distributions = {}
    for metric in metrics:
        quantities = ('scenario', 'baseline', 'change') if metric.paired_baseline else ('scenario',)
        distributions[metric.name] = {
            location: {
                quantity: distribution([row['values'][metric.name][location][quantity] for row in results],
                                       method='exact')
                for quantity in quantities
            }
            for location in metric.location_ids
        }
    return distributions


def streaming_strategy_row(name, stream_dir, manifest_sha256, manifest, summary, metrics, targets,
                           budget, effectiveness, objectives):
    """Describe the evaluated population using the completed run's aggregate statistics.

    Parameters
    ----------
    name : str
        Unique strategy label used in the comparison report.
    stream_dir : str or pathlib.Path
        Completed streaming directory whose verified aggregate statistics
        are being compared.
    manifest_sha256 : str
        SHA-256 digest of the consumed run manifest.
    manifest : dict
        Verified run manifest containing the evaluation design and
        scientific provenance.
    summary : dict
        Completed streaming summary read to assemble the comparison row.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budget : float or None
        Whole-inventory affordability threshold in USD; None disables the
        budget comparison.
    effectiveness : dict or None
        Paired-change selector and favorable direction for cost per
        beneficial unit; None disables this calculation.
    objectives : sequence of dict
        Environmental response selectors and directions used with minimized
        implementation cost.

    Returns
    -------
    dict
        Strategy row assembled from verified streaming aggregates.
    """
    # A completed summary can answer only the decision queries recorded by its run.
    if (targets != manifest['targets'] or budget != manifest['budget_usd']
            or effectiveness != manifest['cost_effectiveness']):
        raise ValueError('Summary analysis targets, budget and cost effectiveness must match the completed run')
    means = []
    for spec in objectives:
        statistic = summary['metrics'][spec['metric']][spec['location']][spec['quantity']]
        means.append(finite(statistic.get('pooled', statistic)['mean'], 'objective mean'))
    row = {
        'name': name,
        'analysis_method': 'published_summary',
        'results_dir': str(stream_dir),
        'results_manifest_sha256': manifest_sha256,
        'evaluated_implementation': {key: summary[key] for key in _IMPLEMENTATION_KEYS if key in summary},
        'metrics_schema': [asdict(metric) for metric in metrics],
        'metrics': summary['metrics'],
        'decisions': summary['decisions'],
        'objective_means': means,
        'retention': manifest['retention'],
    }
    if 'distributions' in summary:
        row['distributions'] = summary['distributions']
    if 'trajectories' in summary:
        row['trajectories'] = summary['trajectories']
    if manifest['experiment'] is not None:
        row.update(experiment=manifest['experiment'], sampled_parameters=manifest['sampled_parameters'],
                   decisions_by_parameter_set=summary['decisions_by_parameter_set'])
    return row


def _retained_scientific_fields(results, metrics, inventory_ids, experiment,
                                targets, budget, effectiveness, objectives):
    """Compute exact scalar analyses for the complete retained scientific population.

    Parameters
    ----------
    results : sequence of dict
        Complete verified scientific evaluations with physical identity metadata.
    metrics : sequence of MetricSpec
        Metrics available in every retained evaluation.
    inventory_ids : sequence of int
        Original selected physical IDs, counted once for physical summaries.
    experiment : dict or None
        Recorded parameter-set and replicate counts, or None for ordinary runs.
    targets : sequence of dict
        Requested environmental thresholds validated against available metrics.
    budget : float or None
        Requested whole-inventory affordability threshold in USD.
    effectiveness : dict or None
        Requested cost-per-benefit selector.
    objectives : sequence of dict
        Requested response means used for strategy comparison.

    Returns
    -------
    dict
        Exact pooled distributions, decisions and optional crossed statistics.
    """
    results = sorted(results, key=lambda row: (row.get('parameter_set_id', 1),
                                               row['realization_id'], row.get('replicate_id', 1)))
    row = {
        'analysis_method': 'retained_records',
        'decisions': decision_summary(results, targets, budget, effectiveness),
        'metrics_schema': [asdict(metric) for metric in metrics],
        'metrics': summarize_metric_values(results, metrics),
        'distributions': _exact_distributions(results, metrics),
    }
    if experiment is not None:
        # The decisions above and below include target counts and budget outcomes.
        # Request only crossed statistics here to avoid a second set of target passes.
        summary = summarize_experiment(
            results, metrics, inventory_ids, experiment['parameter_sets'], experiment['replicates'],
            targets=(), parameter_draws=experiment.get('parameter_draws'),
        )
        row['uncertainty_metrics'] = summary['metrics']
        by_parameter_set = defaultdict(list)
        for result in results:
            by_parameter_set[result['parameter_set_id']].append(result)
        row['decisions_by_parameter_set'] = {
            str(parameter_set): decision_summary(records, targets, budget, effectiveness)
            for parameter_set, records in sorted(by_parameter_set.items())
        }
    row['objective_means'] = [
        row['metrics'][spec['metric']][spec['location']][spec['quantity']]['mean']
        for spec in objectives
    ]
    return row


def _retained_trajectories(results, inventories, metrics, config, targets, trajectory_override=None):
    """Rebuild attributed curves or explain why the saved detail cannot support them.

    Parameters
    ----------
    results : sequence of dict
        Complete verified scientific evaluation records.
    inventories : mapping of int to dict
        Full retained physical inventories, possibly a partial or empty mapping.
    metrics : sequence of MetricSpec
        Metric declarations available in every retained evaluation.
    config : dict or None
        Saved evaluation YAML, including the original trajectory settings.
    targets : sequence of dict
        Environmental criteria requested for this new analysis.
    trajectory_override : dict or None, optional
        New response-grid and history choices; None uses the saved evaluation
        settings. Exact original-order sequences may be used without impacts.

    Returns
    -------
    dict
        Recomputed trajectories and provenance, or an explicit availability
        explanation. Old target curves are never relabeled as new criteria.
    """
    options_raw = trajectory_override if trajectory_override is not None else config.get('trajectory')
    if options_raw is None:
        return {}
    original_metrics = parse_metrics(config['metrics'])
    original_targets = parse_targets(config.get('targets', []), original_metrics)
    # Corrupt original settings are errors; only incompatibility introduced by
    # the new analysis criteria can produce an unavailable derived figure.
    parse_trajectory(config.get('trajectory'), original_metrics, original_targets)
    if all(row['realization_id'] in inventories and ('bmp_impacts' in row or 'sequence' in row.get('diagnostics', {})) for row in results):
        try:
            options = parse_trajectory(options_raw, metrics, targets)
        except ValueError as exc:
            return {'trajectory_analysis': {
                'status': 'unavailable',
                'reason': 'Saved trajectory settings do not support the requested targets: ' + str(exc),
            }}
        state = {}
        for row in results:
            attributed_trajectories.update(state, options, inventories[row['realization_id']], row, targets)
        return {'trajectories': attributed_trajectories.report(state, options, targets),
                'trajectory_analysis': {'status': 'recomputed_from_records'}}
    return {'trajectory_analysis': {
        'status': 'unavailable',
        'reason': 'Records analysis of curves requires full inventories and BMP impacts or actual model sequences for every evaluation.',
    }}


def retained_streaming_strategy_row(name, stream_dir, retained, targets, budget, effectiveness, objectives,
                                    *, trajectory_override=None):
    """Analyze complete saved scalar results under newly selected decision criteria.

    Parameters
    ----------
    name : str
        Strategy label for the descriptive comparison.
    stream_dir : str or pathlib.Path
        Completed streaming source recorded in report provenance.
    retained : RetainedStreamResults
        Verified complete rows, available metrics, physical IDs and snapshots.
    targets : sequence of dict
        New environmental thresholds using uniformly retained metrics.
    budget : float or None
        New whole-inventory affordability threshold in USD.
    effectiveness : dict or None
        New cost-per-benefit selector using retained paired changes.
    objectives : sequence of dict
        Response mean selectors for strategy comparisons.
    trajectory_override : dict or None, optional
        New path-history and response-grid definitions; None uses the original
        evaluation settings.

    Returns
    -------
    dict
        Exact retained-record scientific analysis over the original evaluated
        population. Physical spatial summaries retain their original support.
    """
    manifest, summary = retained.manifest, retained.summary
    implementation = {key: summary[key] for key in _IMPLEMENTATION_KEYS if key in summary}
    physical = {row['realization_id']: row for row in retained.records}
    implementation.update(summarize_inventory_attributes([physical[i] for i in retained.inventory_ids]))
    row = {
        'name': name, 'results_dir': str(stream_dir),
        'results_manifest_sha256': retained.manifest_sha256,
        'factory': retained.configuration['factory'],
        'retention': manifest['retention'],
        'evaluated_inventory_ids': list(retained.inventory_ids),
        'evaluated_implementation': implementation,
        'omitted_metrics': sorted({item['name'] for item in manifest['metrics']}
                                  - {metric.name for metric in retained.metrics}),
        **_retained_scientific_fields(retained.records, retained.metrics, retained.inventory_ids,
                                      manifest['experiment'], targets, budget, effectiveness, objectives),
    }
    row.update(_retained_trajectories(retained.records, retained.inventories, retained.metrics,
                                      retained.configuration, targets, trajectory_override))
    if manifest['experiment'] is not None:
        row.update(experiment=manifest['experiment'], sampled_parameters=manifest['sampled_parameters'])
    return row


def pareto_flags(rows):
    """All columns are minimized; equal objective vectors do not dominate.

    Parameters
    ----------
    rows : sequence of sequence of float
        Nonempty rectangular objective matrix; every column is minimized.

    Returns
    -------
    list of bool
        Whether each objective vector is nondominated by the other vectors.
    """
    rows = [tuple(finite(v, 'Pareto objective') for v in row) for row in rows]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Pareto objectives require a nonempty rectangular matrix')
    return [not any(all(b <= a for a, b in zip(row, other)) and
                    any(b < a for a, b in zip(row, other)) for other in rows)
            for row in rows]


def pareto_comparison(rows, objectives, digits):
    """Compare mean evaluated costs and environmental objectives, retaining exact ties.

    Parameters
    ----------
    rows : sequence of dict
        Named strategy summaries containing evaluated implementation costs
        and objective means.
    objectives : sequence of dict
        Environmental response selectors and directions used with minimized
        implementation cost.
    digits : int or None
        Significant digits used only for Pareto comparisons; None preserves
        full precision.

    Returns
    -------
    dict of str to bool or None
        Strategy-name to nondominance flags, or None when no environmental
        objectives were requested.
    """
    if not objectives:
        return None
    matrix = []
    for row in rows:
        costs = row['evaluated_implementation']['total_cost_usd']
        if costs['unknown']:
            raise ValueError('Pareto comparison requires known costs for every evaluated inventory')
        vector = [costs['known_cost_statistics']['mean']]
        vector.extend(-signed_benefit(value, spec) for value, spec in zip(row['objective_means'], objectives))
        if digits is not None:
            # Compare transitive, consistently rounded vectors while reporting the unrounded means.
            vector = [float(format(value, f'.{digits}g')) for value in vector]
        matrix.append(vector)
    return dict(zip((row['name'] for row in rows), pareto_flags(matrix)))
