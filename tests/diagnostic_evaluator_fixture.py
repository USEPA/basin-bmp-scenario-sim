"""Illustrative evaluator with actual ordered states and exportable diagnostics."""
from reference_backend.inventory_demo import create_evaluator as create_base_evaluator


def create_evaluator(parameters, input_files):
    """Extend the illustrative recharge model with explicit scientific diagnostics.

    Parameters
    ----------
    parameters : dict
        Parcel areas and illustrative recharge coefficients.
    input_files : dict
        Empty asset mapping accepted by the inline demonstration model.

    Returns
    -------
    callable
        Prepared model with ordinary, attributed and diagnostic methods.
    """
    evaluator = create_base_evaluator(parameters, input_files)
    areas = parameters['parcel_area_ha']

    def evaluate_with_diagnostics(inventory, rng):
        """Return actual prefix states, paired contributions and model tables.

        Parameters
        ----------
        inventory : dict
            Fixed physical inventory in its declared placement order.
        rng : numpy.random.Generator
            Evaluation-local scientific random stream.

        Returns
        -------
        tuple
            Metric responses, reconciled BMP impacts and diagnostic details.
        """
        values, impacts = evaluator.evaluate_with_impacts(inventory, rng)
        baseline = values['recharge_volume']['basin']['baseline']
        current = baseline
        fractions = dict.fromkeys(areas, 0.)
        sequence = []
        for placement, impact in zip(inventory['placements'], impacts):
            current += impact['changes']['recharge_volume']['basin']
            for treated in placement['design']['treated']:
                pid = treated['pid']
                fractions[pid] = max(fractions[pid], treated['fraction'])
            sequence.append({'placement_id': placement['placement_id'], 'scenario': {
                'recharge_volume': {'basin': current},
                'treated_area_proxy': {pid: areas[pid] * fraction for pid, fraction in fractions.items()},
            }})
        return values, impacts, {
            'schema_version': 1, 'model': 'illustrative_recharge',
            'tables': {'parcel_diagnostics': [
                {'pid': pid, 'treated_area_ha': areas[pid] * fraction, 'support': {'area_ha': areas[pid]}}
                for pid, fraction in fractions.items()
            ]},
            'sequence': sequence,
            'reference_values': {'recharge_volume': {'basin': {'outlet_mean': 2 * baseline or 1.}}},
        }

    evaluator.evaluate_with_diagnostics = evaluate_with_diagnostics
    return evaluator
