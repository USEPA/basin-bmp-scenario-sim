"""Partition a balanced crossed factor without storing a history of inventories."""

from __future__ import annotations

import math

import numpy as np

from basin_bmp_sim.common.validation import finite


def factor_design(draws):
    """Identify the additional factor in a validated parameter-draw declaration.

    Parameters
    ----------
    draws : dict
        Experiment parameter definitions in flattened outer-set order.

    Returns
    -------
    tuple or None
        Parameter name and number of levels, or None for a conventional grid.
    """
    for name, spec in draws.items():
        if spec['distribution'] == 'crossed':
            return name, len(spec['values'])
    return None


def update_factor(state, means, levels):
    """Accumulate a single inventory's factor and response profiles.

    Parameters
    ----------
    state : dict
        Mutable JSON-safe moments, initially empty. Its size depends on the
        number of outer sets and is independent of the inventory count.
    means : sequence of float
        Replicate-averaged cell values in ascending outer-set order. Each
        factor level has the same sequence of parameter draws.
    levels : int
        Number of levels of the additional crossed factor.
    """
    values = np.asarray(means, dtype=float).reshape(levels, -1)
    # Remove each inventory's grand mean before forming the two main effects
    # and their interaction. Subtract an anchor first for large offsets.
    centered = values - values.flat[0]
    centered -= centered.mean()
    factor = centered.mean(axis=1)
    response = centered.mean(axis=0)
    joint = centered - factor[:, None] - response[None, :]
    n = state['n'] = state.get('n', 0) + 1
    for key, profile in (('factor', factor), ('response', response), ('factor_response', joint)):
        # Welford update across inventories. A scalar sum of squared
        # deviations averaged over the profile suffices for each interaction.
        entry = state.setdefault(key, {'mean': 0., 'm2': 0.})
        old = np.asarray(entry['mean'])
        delta = profile - old
        entry['mean'] = (old + delta / n).tolist()
        if n > 1:
            entry['m2'] = finite(entry['m2'] + ((n - 1) / n) * np.mean(delta**2), key)


def factor_report(state, design, variance):
    """Split the existing outer and outer-by-inventory variance components.

    Parameters
    ----------
    state : dict
        Complete profile moments, updated once per inventory.
    design : tuple
        Name and number of levels supplied by the crossed parameter.
    variance : dict
        Existing outer-set, inventory and replicate population partition.

    Returns
    -------
    dict
        Eight finite-grid components, their shares and the spread among
        inventories conditional on the factor, averaged across its levels.
    """
    name, levels = design
    total = variance['population_variance']
    base = variance['components']
    components = {'between_inventories': base['between_inventories']}
    for key in ('factor', 'response', 'factor_response'):
        entry = state[key]
        main = 'factor_response_interaction' if key == 'factor_response' else 'between_' + key
        components[main] = finite(np.mean(np.square(entry['mean'])), main)
        components[key + '_inventory_interaction'] = finite(entry['m2'] / state['n'], key)
    components['within_combination'] = base['within_combination']
    conditional = components['between_inventories'] + components['factor_inventory_interaction']
    return {
        'factor': name, 'levels': levels, 'response_sets': len(state['response']['mean']),
        'population_variance': total, 'components': components,
        'fractions': {k: finite(v / total, k) if total > 0 else None for k, v in components.items()},
        'mean_within_factor_inventory_variance': conditional,
        'rms_within_factor_inventory_sd': math.sqrt(conditional),
    }
