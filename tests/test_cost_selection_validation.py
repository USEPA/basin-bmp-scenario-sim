"""Current physical budgets require defined costs and never accept overspending."""

import pytest

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy


def _strategy(components=None, budget=None):
    """Define two eligible field placements and an optional generation budget.

    Parameters
    ----------
    components : list of dict or None, optional
        Additive cost definitions; None leaves implementation cost unknown.
    budget : float or None, optional
        USD limit imposed before accepting a placement.

    Returns
    -------
    dict
        Physical strategy configuration with two equally weighted fields.
    """
    practice = {'cps': 340, 'weight': 1}
    if components is not None:
        practice['cost_components'] = components
    config = {'schema_version': 1, 'base_seed': 42, 'n_realizations': 1,
              'max_placements': 2, 'practices': [practice],
              'parcels': [{'pid': pid, 'area_ha': 1, 'perim_m': 400,
                           'weight': 1, 'eligible_cps': [340]} for pid in ('a', 'b')]}
    if budget is not None:
        config['budget_usd'] = budget
    return config


def test_budget_requires_known_cost_for_every_selectable_practice():
    """Unknown physical costs cannot be used to enforce a generation budget."""
    with pytest.raises(ValueError, match='Budget requires'):
        BMPStrategy(_strategy(budget=100))
    inventory = BMPStrategy(_strategy()).generate(1, 42)
    assert inventory['bmp_count'] == 2
    assert inventory['total_cost_usd'] is None


@pytest.mark.parametrize('budget,placements,total', [(100, 1, 70), (140, 2, 140)])
def test_budget_acceptance_uses_complete_placement_cost(budget, placements, total):
    """The inventory includes exact-budget placements and excludes overshoots.

    Parameters
    ----------
    budget : float
        Maximum permitted inventory cost in USD.
    placements : int
        Expected number of accepted physical placements.
    total : float
        Expected cost of those accepted placements in USD.
    """
    config = _strategy([{'unit': 'usd/project', 'statistics': {'value': 70}}], budget)
    inventory = BMPStrategy(config).generate(1, 42)
    assert inventory['bmp_count'] == placements
    assert inventory['total_cost_usd'] == total
    assert inventory['total_cost_usd'] <= budget


def test_explicit_zero_cost_is_distinct_from_unknown_cost():
    """Defined zero cost permits physical placements under a zero budget."""
    inventory = BMPStrategy(_strategy([], 0)).generate(1, 42)
    assert inventory['bmp_count'] == 2
    assert inventory['total_cost_usd'] == 0
    assert all(row['cost_usd'] == 0 for row in inventory['placements'])


@pytest.mark.parametrize('statistics', [{'value': -1}, {'mean': 10}, {'min': 20, 'max': 10}])
def test_invalid_cost_distributions_fail_before_sampling(statistics):
    """Missing or nonphysical economic distributions fail during preparation.

    Parameters
    ----------
    statistics : dict
        Invalid cost statistics exercising bounds and distribution coverage.
    """
    with pytest.raises(ValueError):
        BMPStrategy(_strategy([{'unit': 'usd/project', 'statistics': statistics}]))
