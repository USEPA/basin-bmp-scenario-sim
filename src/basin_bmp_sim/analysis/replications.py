"""Monte Carlo precision for means and paired differences of whole-study repeats."""
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

from basin_bmp_sim.common.validation import fields, finite, integer
from basin_bmp_sim.contracts.evaluation import parse_metrics


def _means(summary, metrics):
    """Read one complete set of scalar means and its sampling dimensions.

    Parameters
    ----------
    summary : dict
        Verified streaming summary for one strategy and replication.
    metrics : tuple of MetricSpec
        Common declarations, including units and paired baseline support.

    Returns
    -------
    tuple
        Design dimensions and the mean at each declared response coordinate.
    """
    if parse_metrics(summary.get('metrics_schema')) != metrics:
        raise ValueError('Replication metric declarations differ')
    n = integer(summary.get('n_evaluations'), 'replication evaluations', 1)
    inventories = integer(summary.get('n_inventories'), 'replication inventories', 1)
    # An ordinary run contains one evaluation per inventory. In an experiment,
    # each parameter set contains the same number of conditional observations.
    groups = summary.get('decisions_by_parameter_set')
    sets = len(groups) if groups is not None else 1
    if not sets or n % (inventories * sets) or (groups is None and n != inventories):
        raise ValueError('Unbalanced replication counts')
    names = {m.name for m in metrics}
    data = fields(summary.get('metrics'), names, (), 'replication metrics')
    values = {}
    for m in metrics:
        locations = fields(data[m.name], m.location_ids, (), 'replication locations')
        quantities = ('scenario', 'baseline', 'change') if m.paired_baseline else ('scenario',)
        for loc in m.location_ids:
            row = fields(locations[loc], quantities, (), 'replication quantities')
            for quantity in quantities:
                cell = row[quantity]
                if groups is not None:
                    by_set = fields(cell.get('by_parameter_set'), groups, (), 'replication parameter sets')
                    if any(integer(v.get('n'), 'parameter set count', 1) != n // sets for v in by_set.values()):
                        raise ValueError('Incomplete replication parameter set')
                    cell = cell.get('pooled', {})
                if integer(cell.get('n'), 'replication count', 1) != n:
                    raise ValueError('Incomplete replication metric')
                values[m.name, loc, quantity, m.unit] = finite(cell.get('mean'), 'replication mean')
    return (n, inventories, sets), values


def summarize_replications(replications, comparisons):
    """Estimate precision with one observation per independent study replication.

    Parameters
    ----------
    replications : iterable of dict
        Ordered repeats mapping strategy names to verified streaming summaries.
        The caller verifies seed identities and the expected replication count.
    comparisons : list of dict
        Each pair specifies a left and a right strategy. Subtract their means
        within each replication before estimating variation across replications.

    Returns
    -------
    dict
        Evaluation and replication counts, per-replication values, estimates,
        sample standard deviations and Monte Carlo standard errors. Both
        uncertainty statistics are undefined for a single replication.
    """
    designs = {}
    series = {}
    count = total = 0
    for count, group in enumerate(replications, 1):
        if count == 1:
            if not group:
                raise ValueError('At least one strategy is required')
            metrics = parse_metrics(next(iter(group.values())).get('metrics_schema'))
        else:
            fields(group, designs, (), 'replication strategies')
        for name, summary in group.items():
            design, values = _means(summary, metrics)
            if design != designs.setdefault(name, design):
                raise ValueError(f'Replication dimensions differ for {name}')
            total += design[0]
            if count == 1:
                series[name] = defaultdict(list)
            for key, value in values.items():
                series[name][key].append(value)
    if not count:
        raise ValueError('At least one replication is required')

    pairs = [(name, None) for name in designs]
    for pair in comparisons:
        left, right = pair['left'], pair['right']
        if left == right or left not in designs or right not in designs or designs[left] != designs[right]:
            raise ValueError('Replication comparisons require distinct strategies with matching dimensions')
        pairs.append((left, right))

    estimates = []
    for left, right in pairs:
        for key, samples in series[left].items():
            metric, location, quantity, unit = key
            if right is not None:
                samples = [finite(a - b, 'replication difference')
                           for a, b in zip(samples, series[right][key], strict=True)]
            try:
                sd = finite(stdev(samples), 'replication SD') if count > 1 else None
            except OverflowError as exc:
                raise ValueError('Nonfinite replication SD') from exc
            estimates.append(dict(left=left, right=right, metric=metric, location=location,
                                  quantity=quantity, unit=unit, replication_means=samples,
                                  mean=mean(samples), sample_sd=sd, mcse=sd / sqrt(count) if count > 1 else None))
    dimensions = {
        name: dict(inventories=inventories, parameter_sets=sets, replicates=n // (inventories * sets),
                   evaluations=n)
        for name, (n, inventories, sets) in designs.items()
    }
    return dict(n_replications=count, n_evaluations=total, design_per_replication=dimensions,
                contrast='left_minus_right', estimates=estimates)
