"""Blank CSV cells preserve declared cost distributions and explicit zero costs."""

from pathlib import Path

import pytest

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.strategy import resolve_strategy


def _physical(cost_file):
    """Create a single-field physical strategy using an external cost table.

    Parameters
    ----------
    cost_file : pathlib.Path
        CSV file with named additive cost components.

    Returns
    -------
    dict
        Strategy suitable for economic input resolution and generation.
    """
    return {'schema_version': 1, 'base_seed': 42, 'n_realizations': 2,
            'max_placements': 1, 'cost_table': cost_file.name,
            'practices': [{'cps': 340, 'weight': 1}],
            'parcels': [{'pid': 'a', 'area_ha': 1, 'perim_m': 400,
                         'weight': 1, 'eligible_cps': [340]}]}


def test_blank_fixed_value_uses_declared_uniform_cost_bounds(tmp_path):
    """Empty fixed and normal cells do not replace a positive uniform cost.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated location for a CSV with blank numeric fields.
    """
    path = tmp_path / 'cost.csv'
    path.write_text('cps,cost_component,unit,value,mean,sd,min,max\n'
                    '340,seed,USD/ha,,,,91,185\n', encoding='utf-8')
    resolved = resolve_strategy(_physical(path), tmp_path)
    assert resolved['practices'][0]['cost_components'][0]['statistics'] == {'min': 91., 'max': 185.}
    strategy = BMPStrategy(resolved)
    first, second = (strategy.generate(i, strategy.worker_seed(i)) for i in (1, 2))
    assert 91 <= first['total_cost_usd'] <= 185
    assert 91 <= second['total_cost_usd'] <= 185
    assert first['total_cost_usd'] != second['total_cost_usd']


def test_blank_distribution_cells_preserve_explicit_zero_cost(tmp_path):
    """A numerical zero remains known cost when unused distribution cells are blank.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated location for the fixed zero-cost CSV.
    """
    path = tmp_path / 'cost.csv'
    path.write_text('cps,cost_component,unit,value,mean,sd,min,max\n'
                    '340,seed,USD/ha,0,,,,\n', encoding='utf-8')
    config = dict(_physical(path), budget_usd=0)
    inventory = BMPStrategy(resolve_strategy(config, tmp_path)).generate(1, 42)
    assert inventory['bmp_count'] == 1
    assert inventory['total_cost_usd'] == 0
