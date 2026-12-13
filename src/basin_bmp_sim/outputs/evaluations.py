"""Validate current scientific evaluation records stored in the shared run database."""
import re

from basin_bmp_sim.common.money import inventory_cost_usd
from basin_bmp_sim.common.random_streams import evaluation_seed, experiment_evaluation_seed
from basin_bmp_sim.common.validation import fields, finite, integer
from basin_bmp_sim.contracts.evaluation import (
    EVALUATION_SCHEMA_VERSION, validate_diagnostics, validate_impacts,
)


def validate_evaluation_record(row, *, inventory_id, parameter_set_id, replicate_id,
                               base_seed, metrics, experiment, inventory=None,
                               inventory_digest=None, attribution=False, diagnostics=False):
    """Validate one retained evaluation independently of its storage layout.

    Parameters
    ----------
    row : dict
        Scientific record decoded from a verified retained SQLite row.
    inventory_id : int
        Expected original physical identifier from the database key.
    parameter_set_id : int
        Expected outer scientific parameter-set coordinate, one for an implicit
        single evaluation.
    replicate_id : int
        Expected stochastic replicate coordinate, one for an implicit evaluation.
    base_seed : int
        Scientific base seed recorded in the verified evaluation configuration.
    metrics : sequence of MetricSpec
        Exact metric declarations expected in this retained payload. Compact
        records may contain only an explicitly recorded metric subset.
    experiment : bool
        Whether explicit parameter-set and replicate fields and their seed policy
        are required, including a one-set, one-replicate experiment.
    inventory : dict or None, optional
        Verified full physical inventory when retained, used to check physical
        metadata and optional BMP contributions.
    inventory_digest : str or None, optional
        Original physical content digest when independently available.
    attribution : bool, optional
        Whether the payload must retain complete BMP contributions. Their
        validation requires a full physical inventory.

    diagnostics : bool, optional
        Whether the complete record must retain validated model diagnostics,
        including any declared actual sequence and reference values.

    Raises
    ------
    ValueError
        Record fields, coordinates, seeds, physical identity, metric support,
        finite responses, paired changes or attributed impacts are inconsistent.
    """
    required = {'schema_version', 'kind', 'realization_id', 'inventory_seed',
                'evaluation_seed', 'bmp_count', 'total_cost_usd', 'values', 'inventory_sha256'}
    fields(row, required | ({'parameter_set_id', 'replicate_id'} if experiment else set()),
           {'bmp_impacts', 'diagnostics'}, 'evaluation record')
    expected_seed = (experiment_evaluation_seed(base_seed, parameter_set_id, inventory_id, replicate_id)
                     if experiment else evaluation_seed(base_seed, inventory_id))
    if (integer(row['schema_version'], 'evaluation schema') != EVALUATION_SCHEMA_VERSION
            or row['kind'] != 'bmp_inventory_evaluation'
            or integer(row['realization_id'], 'realization ID', 1) != inventory_id
            or integer(row['evaluation_seed'], 'evaluation seed') != expected_seed
            or (experiment and (integer(row['parameter_set_id'], 'parameter set ID', 1) != parameter_set_id
                                or integer(row['replicate_id'], 'replicate ID', 1) != replicate_id))):
        raise ValueError('Evaluation identity or inventory mismatch')
    integer(row['inventory_seed'], 'inventory seed')
    integer(row['bmp_count'], 'BMP count')
    digest = row['inventory_sha256']
    if (not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
            or (inventory_digest is not None and digest != inventory_digest)):
        raise ValueError('Evaluation identity or inventory mismatch')
    if inventory is not None:
        # Older evaluations copied the original unrounded inventory total.
        # Reevaluation books its individual placements in cents. Accept only
        # those exact values, without a tolerance for altered records.
        if (row['inventory_seed'] != inventory['seed'] or row['bmp_count'] != inventory['bmp_count']
                or row['total_cost_usd'] not in (inventory['total_cost_usd'], inventory_cost_usd(inventory))):
            raise ValueError('Evaluation identity or inventory mismatch')
    if row['total_cost_usd'] is not None:
        finite(row['total_cost_usd'], 'total cost', nonnegative=True)
    values = fields(row['values'], {metric.name for metric in metrics}, set(), 'metric values')
    for metric in metrics:
        locations = fields(values[metric.name], set(metric.location_ids), set(), 'metric locations')
        for entry in locations.values():
            fields(entry, {'scenario', 'baseline', 'change'} if metric.paired_baseline else {'scenario'},
                   set(), 'metric quantities')
            for value in entry.values():
                finite(value, 'metric value')
            if metric.paired_baseline and entry['change'] != entry['scenario'] - entry['baseline']:
                raise ValueError('Inconsistent paired change')
    if (attribution and 'bmp_impacts' not in row) or ('bmp_impacts' in row and not (attribution or diagnostics)):
        raise ValueError('Evaluation attribution declaration mismatch')
    if 'bmp_impacts' in row:
        if inventory is None:
            raise ValueError('Attributed records require their retained physical inventory')
        validate_impacts(row['bmp_impacts'], inventory, metrics, values)

    if ('diagnostics' in row) != diagnostics:
        raise ValueError('Evaluation diagnostics declaration mismatch')
    if diagnostics:
        if inventory is None:
            raise ValueError('Diagnostics require their retained physical inventory')
        validate_diagnostics(row['diagnostics'], inventory, metrics, values, row.get('bmp_impacts'))
