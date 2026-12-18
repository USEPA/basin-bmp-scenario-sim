"""Physical implementation frequencies and shared scientific decision statistics.

Online and retained-record analyses share outcome counters and report fields.
Their ratio accumulators preserve bounded moments or exact observations as
appropriate for the requested analysis mode.
"""
from collections import Counter, defaultdict

from basin_bmp_sim.common.money import inventory_cost_usd, rounded_usd, usd_cents
from basin_bmp_sim.analysis.evaluation_summaries import statistics, summarize_inventory_attributes
from basin_bmp_sim.analysis.objectives import metric_value, signed_benefit, target_attained
from basin_bmp_sim.common.validation import finite
from basin_bmp_sim.domain.inventory import validate_inventory


def implementation_summary(inventories, parcels, practices, features=()):
    """Count each physical inventory once, including zero-implementation parcels.

    Treatment frequency means any positive treatment fraction, not a physical
    union of footprints or a scientific estimate of environmental benefit.

    Parameters
    ----------
    inventories : sequence of dict
        Distinct physical inventory records; scientific replicates must not
        duplicate the physical population.
    parcels : sequence of dict
        Complete physical parcel domain with pid and eligible_cps fields.
    practices : sequence of dict
        Configured practice codes, eligibility metadata and physical design
        definitions.
    features : sequence of dict
        Optional implementation features with stable IDs, host parcel IDs
        and eligible practices.

    Returns
    -------
    dict
        Physical counts, cost summaries and parcel/practice/feature
        occurrence frequencies.
    """
    n = len(inventories)
    if not n or len({i['realization_id'] for i in inventories}) != n:
        raise ValueError('Expected nonempty unique inventories')
    eligible = {str(p['pid']): set(p['eligible_cps']) for p in parcels}
    codes = sorted(p['cps'] for p in practices)
    feature_map = {str(f['feature_id']): (str(f['pid']), set(f['eligible_cps'])) for f in features}
    feature_counts, feature_pairs = Counter(), Counter()
    all_pairs = {(pid, cps) for pid, eligible_codes in eligible.items() for cps in eligible_codes}
    all_pairs.update((pid, cps) for pid, eligible_codes in feature_map.values() for cps in eligible_codes)
    hosts, treated, pairs, practice_counts, stops = Counter(), Counter(), Counter(), defaultdict(list), Counter()
    for inv in inventories:
        validate_inventory(inv)
        inv_hosts, inv_treated, counts = set(), set(), Counter()
        inv_pairs, inv_features, inv_feature_pairs = set(), set(), set()
        for p in inv['placements']:
            pid, cps = p['pid'], p['cps']
            fid = p.get('feature_id')
            allowed = (pid in eligible and cps in eligible[pid]) if fid is None else (
                fid in feature_map and feature_map[fid][0] == pid and cps in feature_map[fid][1])
            if not allowed or cps not in codes:
                raise ValueError('Placement outside declared parcel/practice eligibility')
            inv_pairs.add((pid, cps))
            if fid is not None:
                inv_features.add(fid)
                inv_feature_pairs.add((fid, cps))
            inv_hosts.add(pid)
            counts[cps] += 1
            for t in p['design']['treated']:
                if t['pid'] not in eligible:
                    raise ValueError('Treatment outside declared parcel domain')
                if t['fraction'] > 0:
                    inv_treated.add(t['pid'])
        pairs.update(inv_pairs)
        feature_counts.update(inv_features)
        feature_pairs.update(inv_feature_pairs)
        hosts.update(inv_hosts)
        treated.update(inv_treated)
        stops[inv['stop_reason']] += 1
        for cps in codes:
            practice_counts[cps].append(counts[cps])
    return {'n_inventories': n, **summarize_inventory_attributes(inventories),
            'stop_reasons': dict(stops),
            'parcels': [{'pid': pid, 'host_count': hosts[pid], 'host_fraction': hosts[pid]/n,
                         'treated_count': treated[pid], 'treated_fraction_of_inventories': treated[pid]/n}
                        for pid in sorted(eligible)],
            'eligible_pairs': [{'pid': pid, 'cps': cps, 'count': pairs[pid, cps], 'fraction': pairs[pid, cps]/n}
                               for pid, cps in sorted(all_pairs)],
            **({'features': [{'feature_id': fid, 'pid': feature_map[fid][0], 'count': feature_counts[fid],
                             'fraction': feature_counts[fid]/n} for fid in sorted(feature_map)],
                'feature_pairs': [{'feature_id': fid, 'cps': cps, 'count': feature_pairs[fid, cps],
                                   'fraction': feature_pairs[fid, cps]/n}
                                  for fid in sorted(feature_map) for cps in sorted(feature_map[fid][1])]}
               if feature_map else {}),
            'practices': [{'cps': cps, 'placement_count': statistics(practice_counts[cps]),
                           'inventory_fraction': sum(v > 0 for v in practice_counts[cps])/n} for cps in codes]}


def _count(mapping, key, amount=1):
    """Increment a decision or implementation counter in place.

    Parameters
    ----------
    mapping : dict
        Mutable mapping containing counts.
    key : str
        Counter name.
    amount : int
        Increment added to the selected counter.
    """
    mapping[key] = mapping.get(key, 0) + amount


def update_decisions(state, row, targets, budget, effectiveness, add_ratio):
    """Accumulate one scientific evaluation's decision outcomes in place.

    Unknown cost is never zero. An unsuccessful environmental outcome fails
    joint attainment even when its budget status is unknown. Counters describe
    scientific evaluations, including every conditional replicate.

    Parameters
    ----------
    state : dict
        Mutable decision state, initially empty. Existing counter keys and
        ratio accumulators are retained across evaluations and checkpoints.
    row : dict
        One verified scientific evaluation with cost and declared metric values.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budget : float or None
        Whole-inventory affordability threshold in USD; None disables the
        budget comparison.
    effectiveness : dict or None
        Paired-change selector and favorable direction for cost per
        beneficial unit; None disables this calculation.
    add_ratio : callable
        Function accepting an accumulator list and one finite cost-per-benefit
        value. Exact analysis appends observations; online analysis updates
        bounded moments. The callable must preserve observation order.
    """
    _count(state, 'n')
    hits = {t['name']: target_attained(metric_value(row, t), t) for t in targets}
    for name, hit in hits.items():
        _count(state.setdefault('targets', {}), name, int(hit))
    if hits:
        all_attained = all(hits.values())
        _count(state, 'all_targets', int(all_attained))
    if budget is not None or effectiveness is not None:
        cost = inventory_cost_usd(row)
    if budget is not None:
        within = None if cost is None else usd_cents(cost) <= usd_cents(budget)
        _count(state, 'budget_yes', int(within is True))
        _count(state, 'budget_unknown', int(within is None))
        for name, hit in hits.items():
            pair = state.setdefault('joint', {}).setdefault(name, [0, 0])
            pair[0] += int(hit and within is True)
            pair[1] += int(hit and within is None)
        if hits:
            _count(state, 'joint_all_yes', int(all_attained and within is True))
            _count(state, 'joint_all_unknown', int(all_attained and within is None))
    if effectiveness is not None:
        benefit = signed_benefit(metric_value(row, effectiveness), effectiveness)
        e = state.setdefault('effectiveness', {'positive': 0, 'nonpositive': 0, 'unknown': 0, 'ratios': []})
        e['positive'] += int(benefit > 0)
        e['nonpositive'] += int(benefit <= 0)
        e['unknown'] += int(benefit > 0 and cost is None)
        if benefit > 0 and cost is not None:
            add_ratio(e['ratios'], finite(cost/benefit, 'cost per beneficial unit'))


def decision_report(state, targets, budget, effectiveness, ratio_statistics=None):
    """Convert shared decision counters into empirical fractions and bounds.

    Parameters
    ----------
    state : dict
        Nonempty accumulated decision state for the scientific population.
    targets : sequence of dict
        Validated environmental thresholds used while accumulating the state.
    budget : float or None
        Whole-inventory affordability threshold used during accumulation.
    effectiveness : dict or None
        Cost-per-benefit selector used during accumulation, or None.
    ratio_statistics : dict or None
        Prepared ratio summary from the caller's exact observations or online
        moments; None when no ratio is available or the analysis is disabled.

    Returns
    -------
    dict
        Environmental attainment, affordability bounds and optional cost-
        effectiveness statistics using the full scientific denominator.
    """
    n = state['n']
    def bounds(yes, unknown=0):
        """Summarize confirmed and unknown outcomes using the full denominator.

        Parameters
        ----------
        yes : int
            Number of evaluations with confirmed attainment.
        unknown : int
            Number of evaluations whose attainment cannot be decided from
            recorded information.

        Returns
        -------
        dict
            Counts and empirical fractions for the recorded population.
        """
        return {'n': n, 'attained': yes, 'unknown': unknown,
                'fraction_lower': yes/n, 'fraction_upper': (yes+unknown)/n}
    result = {'n_evaluations': n, 'targets': {t['name']: bounds(state['targets'][t['name']]) for t in targets}}
    if targets:
        result['all_targets'] = bounds(state['all_targets'])
    if budget is not None:
        result.update(budget_usd=rounded_usd(budget), within_budget=bounds(state['budget_yes'], state['budget_unknown']),
                      joint_budget_targets={name: bounds(*pair) for name, pair in state.get('joint', {}).items()})
        if targets:
            result['joint_budget_all_targets'] = bounds(state['joint_all_yes'], state['joint_all_unknown'])
    if effectiveness is not None:
        e = state['effectiveness']
        result['cost_effectiveness'] = {'definition': effectiveness, 'positive_benefit': e['positive'],
                                        'nonpositive_benefit': e['nonpositive'], 'unknown_cost_positive_benefit': e['unknown'],
                                        'cost_per_beneficial_unit': ratio_statistics}
    return result


def decision_summary(results, targets, budget=None, effectiveness=None):
    """Compute exact decision statistics for a complete balanced evaluation grid.

    Unknown cost is never zero. Joint attainment has lower/upper bounds when
    a successful environmental outcome has unknown budget status. Ratio
    statistics retain exact empirical percentiles from the supplied records.

    Parameters
    ----------
    results : sequence of dict
        Verified scientific evaluation records with inventory identities and
        declared metric values.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budget : float or None
        Whole-inventory affordability threshold in USD; None disables the
        budget comparison.
    effectiveness : dict or None
        Paired-change selector and favorable direction for cost per
        beneficial unit; None disables this calculation.

    Returns
    -------
    dict
        Environmental attainment, affordability bounds and optional exact
        cost-effectiveness statistics.
    """
    if not results:
        raise ValueError('Expected nonempty evaluation results')
    state = {}
    for row in results:
        update_decisions(state, row, targets, budget, effectiveness, list.append)
    ratios = state.get('effectiveness', {}).get('ratios', [])
    return decision_report(state, targets, budget, effectiveness,
                           statistics(ratios) if ratios else None)
