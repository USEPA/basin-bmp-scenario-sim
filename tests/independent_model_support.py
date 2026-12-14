"""Small physical and scientific inputs shared by independent-model checks."""
from pathlib import Path
import json


MODES = ('deterministic', 'perturbed', 'stochastic')


def prepare_inventory_source(root):
    """Generate two fixed inventories without changing their published artifacts.

    Parameters
    ----------
    root : pathlib.Path
        Isolated directory receiving the strategy and its saved inventories.

    Returns
    -------
    pathlib.Path
        Completed source with inventory 1 treating two hectares for 100 USD
        and inventory 2 treating three hectares for 300 USD.

    Notes
    -----
    Framework imports are local so a subprocess can install dependency guards
    before this helper loads generation code. Seed 8 selects parcels a then b.
    """
    import yaml
    from basin_bmp_sim.execution.generate_inventory import generate_inventories

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    strategy = {
        'schema_version': 1, 'base_seed': 8, 'n_realizations': 2, 'max_placements': 1,
        'practices': [
            {'cps': code, 'weight': 1, 'design_family': 'infield',
             'cost_components': [{'unit': 'usd/project', 'statistics': {'value': cost}}]}
            for code, cost in ((8001, 100), (8002, 300))
        ],
        'parcels': [
            {'pid': pid, 'area_ha': area, 'perim_m': 400, 'weight': 1,
             'eligible_cps': [code]}
            for pid, area, code in (('a', 2, 8001), ('b', 3, 8002))
        ],
    }
    path = root / 'strategy.yaml'
    path.write_text(yaml.safe_dump(strategy), encoding='utf-8')
    source = generate_inventories(path, root / 'inventories').parent
    for identifier, pid, area, cost in ((1, 'a', 2, 100), (2, 'b', 3, 300)):
        inventory = json.loads((source / f'inventory_{identifier}.json').read_text(encoding='utf-8'))
        assert inventory['realization_id'] == identifier
        assert inventory['bmp_count'] == 1 and inventory['total_cost_usd'] == cost
        placement, = inventory['placements']
        assert placement['pid'] == pid and placement['cost_usd'] == cost
        assert placement['design']['cost_quantity_ha'] == area
        assert placement['design']['treated'] == [{'pid': pid, 'fraction': 1.0}]
    return source


def evaluation_config(mode, *, factory='reference_backend.inventory_demo:create_evaluator'):
    """Declare a tiny repeated experiment using one independent recharge model.

    Parameters
    ----------
    mode : str
        Deterministic fixed parameters, deterministic parameter perturbation,
        or stochastic conditional responses from the MODES tuple.
    factory : str, optional
        Importable evaluator factory, optionally an unchanged external copy.

    Returns
    -------
    dict
        Fresh evaluation configuration. Every cell has two replicates; the
        perturbed and stochastic modes each have two outer parameter sets.

    Raises
    ------
    ValueError
        If mode does not name one of the three declared verification cases.
    """
    if mode not in MODES:
        raise ValueError(f'Unknown independent-model mode: {mode}')
    parameters = {
        'parcel_area_ha': {'a': 2, 'b': 3}, 'baseline_recharge_mm': 100,
        'increment_sd_mm': 2 if mode == 'stochastic' else 0,
    }
    experiment = {'parameter_sets': 1, 'replicates': 2}
    if mode == 'deterministic':
        parameters['increment_mm'] = 10
    else:
        experiment.update(parameter_sets=2, parameter_draws={
            'increment_mm': {'classification': 'epistemic', 'distribution': 'uniform',
                             'low': 5, 'high': 15},
        })
    return {
        'schema_version': 1, 'evaluation_base_seed': 901, 'factory': factory,
        'parameters': parameters, 'experiment': experiment,
        'metrics': [
            {'name': 'recharge_volume', 'unit': 'm3', 'spatial_support': 'study_area',
             'location_ids': ['basin'], 'temporal_support': 'illustrative year',
             'paired_baseline': True},
            {'name': 'treated_area_proxy', 'unit': 'ha', 'spatial_support': 'parcel',
             'location_ids': ['a', 'b'], 'temporal_support': 'implementation snapshot'},
        ],
        'targets': [{'name': 'recharge_goal', 'metric': 'recharge_volume', 'location': 'basin',
                     'quantity': 'change', 'operator': '>=', 'threshold': 200}],
    }
