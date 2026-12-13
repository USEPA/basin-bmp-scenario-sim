"""Read complete retained scientific results without executing their model.

Exact post hoc analysis deliberately materializes the retained scalar ensemble.
It is separate from reading the bounded, published summary and never substitutes
a few detailed inventories for the full population evaluated by a run.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from basin_bmp_sim.common.money import inventory_cost_usd
from basin_bmp_sim.analysis.streaming_summary import _add, _stats
from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.json_io import decode_json
from basin_bmp_sim.common.validation import finite, integer
from basin_bmp_sim.contracts.evaluation import MetricSpec
from basin_bmp_sim.outputs.evaluations import validate_evaluation_record
from basin_bmp_sim.outputs.inventory_sources import _strategy_snapshot, _validate_physical_identity
from basin_bmp_sim.outputs.streaming import CompletedStream, open_completed_stream


@dataclass(frozen=True)
class RetainedStreamResults:
    """Verified records and snapshots needed for scientific analysis.

    Attributes
    ----------
    manifest : dict
        Completed run identity and retained artifact hashes.
    summary : dict
        Verified original aggregate summary, including physical frequencies.
    manifest_sha256 : str
        Identity used to recheck the run before publishing derived results.
    configuration : dict
        Saved scientific evaluation definition; its original assets are not read.
    strategy : dict
        Saved resolved physical definition, including the whole parcel domain.
    records : list of dict
        Complete scientific grid ordered by inventory, parameter set and replicate.
    metrics : tuple of MetricSpec
        Metrics retained for every evaluation. A compact run can omit metrics.
    inventory_ids : tuple of int
        Selected original physical identifiers, including gaps.
    inventories : dict of int to dict
        Retained full physical records; compact runs can leave this mapping empty.
    """

    manifest: dict
    summary: dict
    manifest_sha256: str
    configuration: dict
    strategy: dict
    records: list[dict]
    metrics: tuple[MetricSpec, ...]
    inventory_ids: tuple[int, ...]
    inventories: dict[int, dict]


def _check_physical_summary(records, inventory_ids, summary):
    """Reconcile retained physical totals with the published population summary.

    Parameters
    ----------
    records : sequence of dict
        Complete, internally consistent scientific rows with physical metadata.
    inventory_ids : sequence of int
        Original physical IDs, each counted once despite scientific repetitions.
    summary : dict
        Published physical count and cost statistics from the same evaluated run.

    Raises
    ------
    ValueError
        Unique physical counts or moments contradict the completed summary.
        Small cross-platform floating-point roundoff differences are allowed.
    """
    physical = {row['realization_id']: row for row in records}
    ordered = [physical[i] for i in inventory_ids]
    costs = [row['total_cost_usd'] for row in ordered if row['total_cost_usd'] is not None]
    recorded_cost = summary['total_cost_usd']
    if (summary['n_inventories'] != len(ordered) or recorded_cost['known'] != len(costs)
            or recorded_cost['unknown'] != len(ordered) - len(costs)):
        raise ValueError('Retained physical counts differ from the published summary')
    for values, recorded in (([row['bmp_count'] for row in ordered], summary['bmp_count']),
                              (costs, recorded_cost['known_cost_statistics'])):
        if not values:
            if recorded is not None:
                raise ValueError('Retained physical costs differ from the published summary')
            continue
        moment = []
        for value in values:
            _add(moment, value)
        expected = _stats(moment)
        if (not isinstance(recorded, dict) or recorded.get('n') != len(values)
                or recorded.get('minimum') != min(values) or recorded.get('maximum') != max(values)):
            raise ValueError('Retained physical totals differ from the published summary')
        for field in ('mean', 'sample_sd'):
            first, second = expected[field], recorded.get(field)
            if first is None or second is None:
                valid = first is None and second is None
            else:
                valid = math.isclose(first, finite(second, 'published physical statistic'),
                                     rel_tol=1e-12, abs_tol=1e-12)
            if not valid:
                raise ValueError('Retained physical totals differ from the published summary')


def load_retained_stream_results(output_dir):
    """Verify and load a complete retained grid for exact post hoc analysis.

    Parameters
    ----------
    output_dir : str, pathlib.Path or CompletedStream
        Completed streaming run. Compact retention supplies scalar records;
        detailed retention additionally supplies full physical records and any
        declared BMP impacts. Summary retention works only if every evaluated
        inventory was explicitly retained with its full detail records.
        An active completed-result session can be supplied to reuse its verified
        snapshots and connection; its caller owns the final integrity checks.

    Returns
    -------
    RetainedStreamResults
        Verified scientific records, uniformly available metric declarations,
        original physical IDs and saved definitions. Memory scales with retained
        records; no scientific factory or original input asset is opened.

    Raises
    ------
    ValueError
        The retained population is partial, configuration and run identity differ,
        database keys or records are inconsistent, or artifacts change while read.
    """
    if isinstance(output_dir, CompletedStream):
        return _read_retained_results(output_dir)
    with open_completed_stream(output_dir) as completed:
        return _read_retained_results(completed)


def _read_retained_results(completed):
    """Validate retained physical and scientific rows in one completed snapshot.

    Parameters
    ----------
    completed : CompletedStream
        Active verified read session; its owner performs final artifact checks
        after the returned data have been consumed.

    Returns
    -------
    RetainedStreamResults
        Complete scientific grid and any full physical inventories. Each stored
        payload is decoded once, while all identity and scientific checks remain
        independent of the producing model.
    """
    root = completed.root
    manifest, summary, digest = completed.manifest, completed.summary, completed.manifest_sha256
    config = decode_yaml(completed.configuration_bytes['evaluation.yaml'])
    strategy = decode_yaml(completed.configuration_bytes['resolved_strategy.yaml'])
    plan = completed.plan
    experiment = plan.experiment
    ids = completed.inventory_ids
    outer, repeats = ((experiment.parameter_sets, experiment.replicates)
                      if experiment is not None else (1, 1))
    expected = {(i, o, r) for i in ids for o in range(1, outer + 1) for r in range(1, repeats + 1)}
    retention = manifest['retention']
    full_ids = completed.full_inventory_ids
    if retention == 'summary' and full_ids != set(ids):
        raise ValueError('Records analysis requires every evaluated inventory; only summary or partial details were retained')
    names = {metric.name for metric in plan.metrics}
    retained = (manifest['retained_metrics'] if retention == 'compact' else None)
    available = names if full_ids == set(ids) else set(retained or ())
    metrics = tuple(metric for metric in plan.metrics if metric.name in available)

    database = completed.database
    saved_ids = {integer(i, 'stored inventory ID', 1)
                 for (i,) in database.execute('SELECT inventory_id FROM inventories')}
    if saved_ids != full_ids:
        raise ValueError('Retained physical records differ from the retention declaration')
    if database.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0] != len(expected):
        raise ValueError('Retained evaluation grid is incomplete or contains unexpected records')

    inventories = {}
    if full_ids:
        strategy, _, domain = _strategy_snapshot(
            root, manifest['configuration_sha256'], manifest['landscape_sha256'],
            snapshots=completed.configuration_bytes,
        )
        for identifier, payload in database.execute('SELECT inventory_id,payload FROM inventories ORDER BY inventory_id'):
            inventory = decode_json(payload)
            _validate_physical_identity(inventory, identifier, manifest['landscape_sha256'], domain)
            inventories[identifier] = inventory
    records, observed, physical = [], set(), {}
    for i, o, r, payload in database.execute(
        'SELECT inventory_id,parameter_set_id,replicate_id,payload FROM evaluations '
        'ORDER BY inventory_id,parameter_set_id,replicate_id',
    ):
        key = (integer(i, 'stored inventory ID', 1), integer(o, 'stored parameter set ID', 1),
               integer(r, 'stored replicate ID', 1))
        if key not in expected or key in observed:
            raise ValueError('Retained evaluation grid contains unexpected or duplicate coordinates')
        observed.add(key)
        row = decode_json(payload)
        detailed = i in full_ids
        payload_metrics = plan.metrics if detailed else metrics
        validate_evaluation_record(
            row, inventory_id=i, parameter_set_id=o, replicate_id=r,
            base_seed=plan.base_seed, metrics=payload_metrics, experiment=experiment is not None,
            inventory=inventories.get(i),
            attribution=detailed and plan.trajectory is not None,
            diagnostics=detailed and plan.diagnostics,
        )
        signature = tuple(row[field] for field in ('inventory_sha256', 'inventory_seed',
                                                   'bmp_count', 'total_cost_usd'))
        if i in physical and physical[i] != signature:
            raise ValueError('Physical inventory changed across retained evaluations')
        physical[i] = signature
        records.append(row)
    if observed != expected:
        raise ValueError('Retained evaluation grid is incomplete')
    _check_physical_summary(records, ids, summary)
    # Verify historical evidence before normalizing costs for new decisions.
    # With compact retention only the recorded inventory total is available.
    booked = {i: inventory_cost_usd(inventory) for i, inventory in inventories.items()}
    for row in records:
        i = row['realization_id']
        row['total_cost_usd'] = booked[i] if i in booked else inventory_cost_usd(row)
    return RetainedStreamResults(manifest, summary, digest, config, strategy, records,
                                 metrics, ids, inventories)
