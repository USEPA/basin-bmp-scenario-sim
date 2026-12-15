"""Serializable online statistics for independent, balanced experiments.

Storage depends on the metric/support, parameter-set and spatial domain sizes,
not the number of inventories or conditional repetitions. Optional pooled
quantiles use a bounded, deterministic reservoir; no independence-based
confidence intervals are inferred from running moments.
"""
from collections import Counter
import json
import math
from hashlib import sha256

import numpy as np

from basin_bmp_sim.common.money import inventory_cost_usd, usd_cents
from basin_bmp_sim.common.validation import finite
from basin_bmp_sim.analysis.crossed_factor import factor_design, factor_report, update_factor
from basin_bmp_sim.analysis.decision_support import decision_report, update_decisions
from basin_bmp_sim.analysis.evaluation_summaries import distribution


def _add(moment, value):
    """Update count, mean and squared-deviation sum with one finite observation.

    Parameters
    ----------
    moment : list
        Mutable online moment state: count, mean, squared-deviation sum,
        minimum and maximum; empty before initialization.
    value : float
        Selected finite scientific response or online observation.
    """
    value = finite(value, 'streaming observation')
    if not moment:
        moment[:] = [1, value, 0., value, value]
        return
    n, mean, m2, lo, hi = moment
    delta = value - mean
    mean += delta / (n + 1)
    moment[:] = [n + 1, finite(mean, 'mean'), finite(m2 + delta * (value - mean), 'M2'),
                 min(lo, value), max(hi, value)]


def _stats(moment):
    """Convert online moments into an inspectable descriptive summary.

    Parameters
    ----------
    moment : list
        Mutable online moment state: count, mean, squared-deviation sum,
        minimum and maximum; empty before initialization.

    Returns
    -------
    dict or None
        Count, mean, sample SD and extrema, or None when no observations
        exist.
    """
    if not moment:
        return None
    n, mean, m2, lo, hi = moment
    return {'n': n, 'mean': mean, 'sample_sd': math.sqrt(max(0., m2)/(n-1)) if n > 1 else None,
            'minimum': lo, 'maximum': hi}


def _count(mapping, key, amount=1):
    """Increment a named counter in place.

    Parameters
    ----------
    mapping : dict
        Mutable mapping in which a counter is incremented.
    key : str
        Stable mapping key used to retrieve or update the stored value.
    amount : int
        Increment added to the selected counter.
    """
    mapping[key] = mapping.get(key, 0) + amount


def _key(*items):
    """Encode stable composite keys without ambiguity from delimiters.

    Parameters
    ----------
    *items : tuple
        Additional key components retained in their given order.

    Returns
    -------
    str
        Compact JSON representation of the composite key.
    """
    return json.dumps(items, separators=(',', ':'), ensure_ascii=False)


def new_state():
    """Create an empty serializable streaming-analysis state.

    Returns
    -------
    dict
        Empty state suitable for repeated streaming updates and checkpoint
        serialization.
    """
    return {'n': 0, 'bmp_count': [], 'cost': [], 'cost_cents': 0, 'stops': {}, 'spatial': {},
            'practices': {}, 'metrics': {}, 'decisions': {}, 'conditional': {}}


def _reservoir(sample, value, n, capacity):
    """Uniform reservoir, keyed by observation index, independent of model RNG.

    Parameters
    ----------
    sample : list
        Mutable bounded reservoir of previously observed scalar values.
    value : float
        Selected finite scientific response or online observation.
    n : int
        One-based count of observations seen, including the current
        observation.
    capacity : int
        Maximum number of observations retained in the sample.
    """
    if len(sample) < capacity:
        sample.append(value)
    else:
        # Rejection avoids modulo bias. A separate hash namespace ensures the
        # statistical diagnostic never consumes scientific random numbers.
        limit = (1 << 256) - ((1 << 256) % n)
        attempt = 0
        while True:
            draw = int.from_bytes(sha256(f'stream-reservoir-v1:{n}:{attempt}'.encode()).digest(), 'big')
            if draw < limit:
                break
            attempt += 1
        j = draw % n
        if j < capacity:
            sample[j] = value


def update(state, inventory, rows, metrics, targets, budget, spatial, practice_codes,
           quantile_sample_size=0, effectiveness=None, *, experiment=None):
    """Consume exactly one inventory and its complete balanced scientific grid.

    Parameters
    ----------
    state : dict
        Mutable accumulated analysis state; callers retain it across
        successive evaluations.
    inventory : dict
        Validated physical inventory containing ordered placements, their
        costs and treatment designs.
    rows : sequence of dict
        All parameter-set/replicate responses for exactly one inventory,
        ordered by set then replicate.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budget : float or None
        Whole-inventory affordability threshold in USD; None disables the
        budget comparison.
    spatial : bool
        Whether to maintain parcel and feature occurrence counters.
    practice_codes : sequence of int
        Configured practice codes, including practices with no observed
        installations.
    quantile_sample_size : int
        Maximum retained scalar observations per metric/location/quantity;
        zero disables pooled quantiles.
    effectiveness : dict or None
        Paired-change selector and favorable direction for cost per
        beneficial unit; None disables this calculation.
    experiment : ExperimentSpec or None
        Validated experiment when separate crossed-factor statistics are needed.
    """
    design = factor_design(experiment.parameter_draws) if experiment else None
    state['n'] += 1
    _add(state['bmp_count'], inventory['bmp_count'])
    cost = inventory_cost_usd(inventory)
    if cost is not None:
        _add(state['cost'], cost)
        state['cost_cents'] += usd_cents(cost)
    _count(state['stops'], inventory['stop_reason'])
    placements = inventory['placements']
    counts = Counter(p['cps'] for p in placements)
    for cps in practice_codes:
        entry = state['practices'].setdefault(str(cps), {'count': [], 'occurrences': 0})
        _add(entry['count'], counts[cps])
        entry['occurrences'] += int(counts[cps] > 0)
    if spatial:
        events = set()
        for p in placements:
            pid, cps, fid = p['pid'], p['cps'], p.get('feature_id')
            events.update((_key('host', pid), _key('pair', pid, cps)))
            if fid is not None:
                events.update((_key('feature', fid), _key('feature_pair', fid, cps)))
            events.update(_key('treated', t['pid']) for t in p['design']['treated'] if t['fraction'] > 0)
        for event in events:
            _count(state['spatial'], event)
    # Rows are ordered by parameter set then replicate for this inventory.
    for row in rows:
        # A saved inventory can carry a legacy unrounded total. Use the
        # same placement sum for all conditional replicates and decisions.
        if row['total_cost_usd'] != cost:
            row = dict(row, total_cost_usd=cost)
        update_decisions(state['decisions'], row, targets, budget, effectiveness, _add)
        update_decisions(state['conditional'].setdefault(str(row.get('parameter_set_id', 1)), {}),
                         row, targets, budget, effectiveness, _add)
    for m in metrics:
        for loc in m.location_ids:
            for quantity in ('scenario', 'baseline', 'change') if m.paired_baseline else ('scenario',):
                entry = state['metrics'].setdefault(_key(m.name, loc, quantity),
                    {'pooled': [], 'outer': {}, 'cell_means': [], 'inventory_means': [], 'within_m2': 0.})
                cells = {}
                for row in rows:
                    o = str(row.get('parameter_set_id', 1))
                    value = row['values'][m.name][loc][quantity]
                    _add(entry['pooled'], value)
                    if quantile_sample_size:
                        _reservoir(entry.setdefault('sample', []), value, entry['pooled'][0], quantile_sample_size)
                    _add(entry['outer'].setdefault(o, []), value)
                    _add(cells.setdefault(o, []), value)
                inventory_mean = []
                for cell in cells.values():
                    _add(entry['cell_means'], cell[1])
                    _add(inventory_mean, cell[1])
                    entry['within_m2'] = finite(entry['within_m2'] + cell[2], 'within M2')
                _add(entry['inventory_means'], inventory_mean[1])
                if design:
                    means = [cells[str(o)][1] for o in range(1, experiment.parameter_sets + 1)]
                    update_factor(entry.setdefault('factor_profiles', {}), means, design[1])


def report(state, resolved, metrics, targets, budget, spatial, experiment, effectiveness=None):
    """Build scientific, physical and decision summaries from online state.

    Parameters
    ----------
    state : dict
        Mutable accumulated analysis state; callers retain it across
        successive evaluations.
    resolved : dict
        Resolved physical strategy, including parcel and practice
        definitions and optional features.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budget : float or None
        Whole-inventory affordability threshold in USD; None disables the
        budget comparison.
    spatial : bool
        Whether to maintain parcel and feature occurrence counters.
    experiment : ExperimentSpec or None
        Validated crossed-experiment specification, or None for ordinary
        evaluation.
    effectiveness : dict or None
        Paired-change selector and favorable direction for cost per
        beneficial unit; None disables this calculation.

    Returns
    -------
    dict
        Completed streaming summary with optional spatial, quantile and
        experiment statistics.
    """
    design = factor_design(experiment.parameter_draws) if experiment else None
    n = state['n']
    cost_stats = _stats(state['cost'])
    if cost_stats:
        cost_stats['mean'] = state['cost_cents'] / (100 * cost_stats['n'])
    result = {'n_inventories': n, 'n_evaluations': state['decisions']['n'],
              'bmp_count': _stats(state['bmp_count']),
              'total_cost_usd': {'known': state['cost'][0] if state['cost'] else 0,
                                 'unknown': n-(state['cost'][0] if state['cost'] else 0),
                                 'known_cost_statistics': cost_stats},
              'stop_reasons': state['stops'], 'metrics': {},
              'decisions': decision_report(
                  state['decisions'], targets, budget, effectiveness,
                  _stats(state['decisions']['effectiveness']['ratios']) if effectiveness is not None else None),
              'practices': [{'cps': int(cps), 'placement_count': _stats(e['count']),
                             'inventory_fraction': e['occurrences']/n} for cps, e in state['practices'].items()]}
    for key, e in state['metrics'].items():
        name, loc, quantity = json.loads(key)
        summary = _stats(e['pooled'])
        if 'sample' in e:
            sample = e['sample']
            result.setdefault('distributions', {}).setdefault(name, {}).setdefault(loc, {})[quantity] = distribution(
                sample, method='exact' if len(sample) == summary['n'] else 'uniform_reservoir_v1')
            summary['quantiles'] = {'method': 'exact' if len(sample) == summary['n'] else 'uniform_reservoir_v1',
                                    'sample_size': len(sample),
                                    **{f'p{p:02}': finite(np.quantile(sample, p/100), 'quantile') for p in (5, 50, 95)}}
        if experiment:
            outer = []
            for m in e['outer'].values():
                _add(outer, m[1])
            between_o = outer[2]/outer[0]
            between_i = e['inventory_means'][2]/n
            cells = e['cell_means'][2]/e['cell_means'][0]
            interaction = max(0., cells-between_o-between_i)
            within = e['within_m2']/e['pooled'][0]
            components = {'between_parameter_sets': between_o, 'between_inventories': between_i,
                          'parameter_inventory_interaction': interaction, 'within_combination': within}
            total = e['pooled'][2]/e['pooled'][0]
            summary = {'pooled': summary, 'by_parameter_set': {o: _stats(m) for o,m in e['outer'].items()},
                       'variance': {'population_variance': total, 'components': components,
                                    'fractions': {k: v/total if total > 0 else None for k,v in components.items()}}}
            if design:
                summary['crossed_factor_variance'] = factor_report(e['factor_profiles'], design, summary['variance'])
        result['metrics'].setdefault(name, {}).setdefault(loc, {})[quantity] = summary
    if experiment:
        result['decisions_by_parameter_set'] = {
            o: decision_report(s, targets, budget, effectiveness,
                               _stats(s['effectiveness']['ratios']) if effectiveness is not None else None)
            for o, s in state['conditional'].items()}
    if spatial:
        counts = state['spatial']
        def occurrence(*key):
            """Look up an implementation occurrence count and empirical frequency.

            Parameters
            ----------
            *key : tuple
                Additional key components retained in their given order.

            Returns
            -------
            dict
                Counts and empirical fractions for the recorded population.
            """
            c = counts.get(_key(*key), 0)
            return {'count': c, 'fraction': c/n}
        parcels = resolved['parcels']
        features = resolved.get('features', [])
        pairs = {(str(p['pid']), cps) for p in parcels+features for cps in p['eligible_cps']}
        result['parcels'] = [{'pid': str(p['pid']), 'host': occurrence('host', str(p['pid'])),
                              'treated': occurrence('treated', str(p['pid']))} for p in parcels]
        result['eligible_pairs'] = [{'pid': pid, 'cps': cps, **occurrence('pair', pid, cps)} for pid,cps in sorted(pairs)]
        if features:
            result['features'] = [{'feature_id': str(f['feature_id']), 'pid': str(f['pid']),
                                   **occurrence('feature', str(f['feature_id']))} for f in features]
            result['feature_pairs'] = [{'feature_id': str(f['feature_id']), 'cps': cps,
                                        **occurrence('feature_pair', str(f['feature_id']), cps)}
                                       for f in features for cps in f['eligible_cps']]
    return result
