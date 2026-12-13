"""Original-order response grids with explicit normalization and sampling support.

All evaluations contribute to threshold counts. Quantile envelopes use a
bottom-k hash-priority sample of complete grid vectors, shared across points,
or all vectors when full history is explicitly requested.
"""
from bisect import bisect_right, insort
from hashlib import sha256
import numpy as np

from basin_bmp_sim.common.money import rounded_usd, usd_cents
from basin_bmp_sim.analysis.objectives import inclusive_threshold, signed_benefit
from basin_bmp_sim.common.validation import finite


def affordable_prefixes(costs, budgets):
    """Find the last affordable placement count for each budget in cents.

    Parameters
    ----------
    costs : sequence of float or None
        Cumulative dollar costs, beginning with zero. An unknown cost
        propagates through the end of the path.
    budgets : sequence of float
        Nonnegative dollar thresholds for the response axes.

    Returns
    -------
    list of int or None
        Last affordable indices, or unknown for paths with missing costs.
        Equal cumulative costs include every subsequent free placement.
    """
    if costs[-1] is None:
        return [None] * len(budgets)
    return [bisect_right(costs, usd_cents(budget), key=usd_cents) - 1 for budget in budgets]


def update(state, config, path, row, *, prefixes=None):
    """Accumulate one evaluation into normalized response grids.

    Parameters
    ----------
    state : dict
        Mutable accumulated analysis state; callers retain it across
        successive evaluations.
    config : dict
        Validated trajectory, response-grid or analysis settings for this
        operation.
    path : dict
        Cumulative attributed costs and changes for the current evaluation.
    row : dict
        One verified scientific evaluation or strategy-summary record.
    prefixes : list of int or None, optional
        Previously computed last affordable indices for the same path and budgets.
    """
    if prefixes is None:
        prefixes = affordable_prefixes(path['cost_usd'], config['budgets_usd'])
    keep_all = config.get('history', 'sample') == 'all'
    capacity = config.get('envelope_sample_size', 0)
    for i, spec in enumerate(config.get('response_grids', [])):
        name, loc = spec['metric'], spec['location']
        entry = row['values'][name][loc]
        curve = path['changes'][name][loc]
        axes = {'count': spec['bmp_counts'], 'cost': config['budgets_usd']}
        s = state.setdefault(str(i), {'n': 0, 'sample': [], 'valid': {a: [0]*len(x) for a,x in axes.items()},
                                      'percent_valid': {a: [0]*len(x) for a,x in axes.items()},
                                      'reference_valid': {a: [0]*len(x) for a,x in axes.items()},
                                      'hits': [[0]*len(spec['thresholds_percent']) for _ in axes['cost']]})
        s['n'] += 1
        reference = row.get('diagnostics', {}).get('reference_values', {}).get(name, {}).get(loc, {}).get(spec.get('reference'))
        if reference is not None and finite(reference, 'response reference') <= 0:
            raise ValueError('Response reference must be positive')
        vectors = {}
        for axis, xs in axes.items():
            indices = [min(x, len(curve) - 1) for x in xs] if axis == 'count' else prefixes
            absolute = [
                None if k is None else
                finite(signed_benefit(entry['change'] if k == len(curve)-1 else curve[k], spec), 'attributed benefit')
                for k in indices
            ]
            percent = [None if v is None or entry['baseline'] <= 0 else finite(100*(v/entry['baseline']), 'percent baseline benefit') for v in absolute]
            for j, (v,p) in enumerate(zip(absolute,percent)):
                s['valid'][axis][j] += int(v is not None)
                s['percent_valid'][axis][j] += int(p is not None)
                if axis == 'cost' and p is not None:
                    for k,t in enumerate(spec['thresholds_percent']):
                        s['hits'][j][k] += int(inclusive_threshold(p, '>=', t))
            vectors[axis] = {'absolute': absolute, 'percent_baseline': percent}
            if spec.get('reference') is not None:
                normalized = [None if value is None or reference is None else
                              finite(100 * value / reference, 'percent reference benefit') for value in absolute]
                vectors[axis]['percent_reference'] = normalized
                for j, value in enumerate(normalized):
                    s['reference_valid'][axis][j] += int(value is not None)
        if capacity or keep_all:
            # Stable evaluation identity makes sampling independent of worker completion order.
            identity = f"{row['realization_id']}:{row.get('parameter_set_id',1)}:{row.get('replicate_id',1)}"
            priority = sha256(f'response-grid-v1:{identity}'.encode()).hexdigest()
            sample = s['sample']
            if keep_all:
                sample.append([priority, vectors])
            elif len(sample) < capacity or priority < sample[-1][0]:
                insort(sample, [priority, vectors], key=lambda p: p[0])
                if len(sample) > capacity:
                    sample.pop()


def report(state, config):
    """Summarize response envelopes and all-evaluation threshold counts.

    Parameters
    ----------
    state : dict
        Mutable accumulated analysis state; callers retain it across
        successive evaluations.
    config : dict
        Validated trajectory, response-grid or analysis settings for this
        operation.

    Returns
    -------
    list of dict
        Grid definitions, response quantiles and empirical budget-attainment
        bounds.
    """
    result = []
    for i, spec in enumerate(config.get('response_grids', [])):
        s = state[str(i)]
        n = s['n']
        axes = {}
        for axis, xs in [('count', spec['bmp_counts']), ('cost', [rounded_usd(b) for b in config['budgets_usd']])]:
            if not xs:
                continue
            summaries = {}
            quantities = [('absolute', 'valid'), ('percent_baseline', 'percent_valid')]
            if spec.get('reference') is not None:
                quantities.append(('percent_reference', 'reference_valid'))
            for quantity, valid_key in quantities:
                points = []
                for j, x in enumerate(xs):
                    values = [v[axis][quantity][j] for _,v in s['sample'] if v[axis][quantity][j] is not None]
                    points.append({'n_valid': s[valid_key][axis][j], 'n_sample': len(values),
                                   'quantiles': [float(q) for q in np.quantile(values,[.05,.25,.5,.75,.95])] if values else None})
                summaries[quantity] = points
            if spec['target_magnitude'] is not None:
                summaries['percent_target'] = [{**p, 'quantiles': [finite(100*(q/spec['target_magnitude']), 'percent target benefit') for q in p['quantiles']] if p['quantiles'] is not None else None} for p in summaries['absolute']]
            axes[axis] = {'x': xs, 'responses': summaries}
        result.append({**spec, 'n_evaluations': n, 'envelope_method': 'exact' if len(s['sample']) == n else 'hash_priority_sample_v1',
                       'axes': axes, 'budget_attainment': [[{'attained': h, 'unknown': n-s['percent_valid']['cost'][j],
                       'fraction_lower': h/n, 'fraction_upper': (h+n-s['percent_valid']['cost'][j])/n} for h in hits] for j,hits in enumerate(s['hits'])]})
    return result
