"""Evaluate generated or saved BMP inventories in resumable bounded batches."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from sqlite3 import Error as SQLiteError
import sys

import yaml

from basin_bmp_sim.common.money import rounded_usd
from basin_bmp_sim.analysis import attributed_trajectories, streaming_summary
from basin_bmp_sim.config.analysis import validate_objective
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy, SEED_POLICY
from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.paths import validate_output_paths
from basin_bmp_sim.common.provenance import (
    _file_content_sha256,
    external_factory_source,
    scientific_software_manifest,
    snapshot_assets,
    source_file_sha256,
    sqlite_companions,
)
from basin_bmp_sim.common.random_streams import EVALUATION_SEED_POLICY, EXPERIMENT_SEED_POLICY
from basin_bmp_sim.common.validation import finite, integer, text
from basin_bmp_sim.config.evaluation import evaluation_input_paths, parse_evaluation
from basin_bmp_sim.config.strategy import absolute_strategy_paths, resolve_strategy, strategy_sources
from basin_bmp_sim.config.experiments import draw_parameter_set
from basin_bmp_sim.execution.stream_workers import evaluation_workers
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source
from basin_bmp_sim.outputs.stream_store import open_stream_store
from basin_bmp_sim.outputs.streaming import STREAM_SCHEMA_VERSION


def _read_yaml(path):
    """Decode one YAML snapshot and retain the identity of the exact source bytes.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    tuple of object and str
        Decoded YAML value and SHA-256 digest of its original bytes.
    """
    raw = path.read_bytes()
    return decode_yaml(raw), sha256(raw).hexdigest()


def stream_ensemble(strategy_path, evaluation_path, output_dir, *, retention='compact',
                    workers=1, batch_size=16, resume=False, budget_usd=None,
                    detail_ids=(), spatial=True, quantile_sample_size=0, retain_metrics=None,
                    cost_effectiveness=None, source_kind='strategy'):
    """Evaluate generated or previously saved inventories with the same batch engine.

    A SQLite transaction commits one verified batch's accumulator and optional
    records together. On resume the uncommitted batch is recomputed. All models
    must reset state per call and depend only on declared inputs and supplied RNG.

    Parameters
    ----------
    strategy_path : str or pathlib.Path
        Strategy YAML when ``source_kind='strategy'``; completed standalone or
        streaming inventory directory when ``source_kind='inventory'``. The
        parameter name is retained for existing Python callers.
    evaluation_path : str or pathlib.Path
        Path to the scientific evaluation YAML.
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.
    retention : {'summary', 'compact', 'detailed'}, optional
        Record retention policy; all modes retain online summaries, compact
        keeps selected metric values, and detailed keeps complete inventories
        and evaluations.
    workers : int
        Positive number of evaluator processes; one runs serially in the parent.
    batch_size : int, optional
        Positive number of inventories per atomic checkpoint transaction.
    resume : bool, optional
        Whether to reopen and verify an existing checkpoint instead of reserving
        a fresh run.
    budget_usd : float or None, optional
        Nonnegative USD threshold for descriptive budget attainment, or None to
        omit that summary.
    detail_ids : iterable of int, optional
        Selected inventory IDs whose complete physical and evaluation records
        are retained even in lighter modes.
    spatial : bool, optional
        Whether to accumulate parcel and practice spatial summaries.
    quantile_sample_size : int, optional
        Nonnegative bounded reservoir size for pooled metric quantiles; zero
        disables reservoir summaries.
    retain_metrics : iterable of str or None, optional
        Metric names retained in compact records; None retains all declared
        metrics.
    cost_effectiveness : dict or None, optional
        Paired-change objective specifying metric, location and beneficial
        direction for descriptive cost-per-benefit summaries.
    source_kind : {'strategy', 'inventory'}, optional
        Generate inventories from a strategy or read retained physical inventories
        from a verified completed run. Saved IDs, seeds, costs and designs remain
        unchanged, including nonconsecutive retained subsets.

    Returns
    -------
    pathlib.Path
        Completed streaming manifest; verified completed resumes return the
        existing manifest without reevaluation.
    """
    workers = integer(workers, 'workers', 1)
    batch_size = integer(batch_size, 'batch_size', 1)
    quantile_sample_size = integer(quantile_sample_size, 'quantile_sample_size')
    if retention not in ('summary', 'compact', 'detailed'):
        raise ValueError('retention must be summary, compact or detailed')
    if type(spatial) is not bool:
        raise ValueError('spatial must be boolean')
    if source_kind not in ('strategy', 'inventory'):
        raise ValueError('source_kind must be strategy or inventory')
    budget = rounded_usd(finite(budget_usd, 'budget_usd', nonnegative=True)) if budget_usd is not None else None
    source, evaluation = (Path(p).resolve(strict=True) for p in (strategy_path, evaluation_path))
    saved_source = load_inventory_source(source) if source_kind == 'inventory' else None
    if saved_source is None:
        raw_strategy, strategy_hash = _read_yaml(source)
        landscape_sources = strategy_sources(raw_strategy, source.parent)
    else:
        strategy_hash = sha256(saved_source.strategy_bytes).hexdigest()
        landscape_sources = ()
    config, evaluation_hash = _read_yaml(evaluation)
    plan = parse_evaluation(config)
    if plan.diagnostics and retention != 'detailed' and not detail_ids:
        raise ValueError('Scientific diagnostics require detailed retention or selected detail_ids')
    seed, metrics = plan.base_seed, plan.metrics
    targets, trajectory_config = plan.targets, plan.trajectory
    effectiveness = validate_objective(cost_effectiveness, metrics, effectiveness=True) if cost_effectiveness is not None else None
    metric_names = {m.name for m in metrics}
    retained = sorted(metric_names if retain_metrics is None else {text(m, 'retained metric') for m in retain_metrics})
    if not set(retained) <= metric_names or (retention != 'compact' and retain_metrics is not None):
        raise ValueError('retain_metrics must select declared metrics in compact mode')
    factory, experiment = plan.factory, plan.experiment
    assets = evaluation_input_paths(config, evaluation.parent)
    out = Path(output_dir).resolve()
    validate_output_paths([out], [source, evaluation, Path(__file__).resolve().parents[1],
                                 external_factory_source(factory), *assets.values(), *landscape_sources,
                                 *(p for x in [*assets.values(), *landscape_sources] for p in sqlite_companions(x))])

    def snapshot():
        """Fingerprint current declared configurations, landscape, scientific assets and software.

        Returns
        -------
        dict
            Exact source identity after verifying that resolved input references
            have not changed.
        """
        if evaluation_input_paths(config, evaluation.parent) != assets:
            raise ValueError('Input references changed during execution')
        if saved_source is None:
            if strategy_sources(raw_strategy, source.parent) != landscape_sources:
                raise ValueError('Input references changed during execution')
            physical = _file_content_sha256(source)
        else:
            if not saved_source.check_unchanged():
                raise ValueError('Saved inventory source changed during execution')
            physical = strategy_hash
        current = {'strategy': physical, 'evaluation': _file_content_sha256(evaluation),
                   'landscape_sources': {str(p): source_file_sha256(p) for p in landscape_sources},
                   'assets': snapshot_assets(assets), 'software': scientific_software_manifest(factory)}
        if saved_source is not None:
            current['inventory_source'] = saved_source.identity
        return current

    provenance = snapshot()
    if provenance['strategy'] != strategy_hash or provenance['evaluation'] != evaluation_hash:
        raise ValueError('Configuration changed during preparation')
    validate_output_paths([out], [Path(f['path']) for rows in provenance['assets'].values() for f in rows])
    requested_ids = experiment.inventory_ids if experiment else None
    if saved_source is None:
        absolute = absolute_strategy_paths(raw_strategy, source.parent)
        if strategy_sources(absolute, source.parent) != landscape_sources:
            raise ValueError("Strategy input paths changed during preparation")
        resolved = resolve_strategy(absolute, source.parent)
        strategy = BMPStrategy(resolved)
        ids = requested_ids if requested_ids is not None else range(1, strategy.n_realizations + 1)
        if max(ids) > strategy.n_realizations:
            raise ValueError('Requested inventory_id does not exist in strategy')
        landscape_sha256 = strategy.landscape_sha256
        seed_policy = SEED_POLICY
        worker_source = resolved
        strategy_bytes = source.read_bytes()
    else:
        resolved = saved_source.resolved_strategy
        ids = saved_source.select_ids(requested_ids)
        landscape_sha256 = saved_source.landscape_sha256
        seed_policy = saved_source.seed_policy
        worker_source = saved_source
        strategy_bytes = saved_source.strategy_bytes
    detailed = sorted(set(integer(i, 'detail_id', 1) for i in detail_ids))
    if any(i not in ids for i in detailed):
        raise ValueError('Detailed inventory ID is not selected for evaluation')
    if snapshot() != provenance:
        raise ValueError('Inputs changed during strategy preparation')
    copies = {'strategy.yaml': strategy_bytes, 'evaluation.yaml': evaluation.read_bytes(),
              'resolved_strategy.yaml': yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True).encode('utf-8')}
    copy_hashes = {name: sha256(raw).hexdigest() for name,raw in copies.items()}
    if copy_hashes['strategy.yaml'] != strategy_hash or copy_hashes['evaluation.yaml'] != evaluation_hash:
        raise ValueError('Configuration changed during preparation')
    identity = {'schema_version': STREAM_SCHEMA_VERSION, 'kind': 'bmp_streaming_ensemble', 'provenance': provenance,
                'strategy_path': str(source), 'evaluation_path': str(evaluation),
                'configuration_sha256': copy_hashes, 'landscape_sha256': landscape_sha256,
                'retention': retention, 'detail_ids': detailed, 'spatial': spatial, 'budget_usd': budget,
                'cost_effectiveness': effectiveness,
                'quantile_sample_size': quantile_sample_size, 'retained_metrics': retained if retention == 'compact' else None,
                'metrics': [asdict(m) for m in metrics], 'targets': targets,
                'inventory_seed_policy': seed_policy,
                'evaluation_seed_policy': EXPERIMENT_SEED_POLICY if experiment else EVALUATION_SEED_POLICY,
                'inventory_ids': list(ids),
                'requested_inventories': len(ids),
                'requested_evaluations': len(ids)*(experiment.parameter_sets*experiment.replicates if experiment else 1),
                'experiment': asdict(experiment) if experiment else None,
                'sampled_parameters': {str(o): draw_parameter_set(experiment, seed, o)
                                       for o in range(1, experiment.parameter_sets+1)} if experiment else {}}
    if saved_source is not None:
        identity['inventory_source'] = {'path': str(source), **saved_source.identity}

    def inputs_unchanged():
        """Compare live input provenance with the captured run identity.

        Returns
        -------
        bool
            True when all current inputs and software match the initial snapshot.
        """
        return snapshot() == provenance

    def make_summary(state):
        """Build final ensemble and optional attribution summaries from committed state.

        Parameters
        ----------
        state : dict
            Mutable online accumulator containing completed inventory and scientific
            evaluation statistics.

        Returns
        -------
        dict
            Serializable descriptive results derived entirely from the completed
            online accumulator.
        """
        summary = streaming_summary.report(
            state, resolved, metrics, targets, budget, spatial, experiment, effectiveness,
        )
        if trajectory_config is not None:
            summary['trajectories'] = attributed_trajectories.report(state['trajectories'], trajectory_config, targets)
        return summary

    with open_stream_store(out, identity, copies, streaming_summary.new_state(), resume=resume) as store:
        if store.published_manifest is not None:
            return store.published_manifest

        if store.next_index < len(ids):
            practice_codes = [practice['cps'] for practice in resolved['practices']]
            with evaluation_workers((worker_source, plan, assets), workers) as evaluate_batch:
                while store.next_index < len(ids):
                    index = store.next_index
                    batch_ids = ids[index:index + batch_size]
                    with store.batch(index, len(batch_ids), inputs_unchanged) as batch:
                        results = evaluate_batch(batch_ids)
                        for inventory_id, (inventory, rows, policy) in zip(batch_ids, results, strict=True):
                            batch.retain(inventory_id, inventory, rows, policy)
                            streaming_summary.update(
                                batch.state, inventory, rows, metrics, targets, budget, spatial,
                                practice_codes, quantile_sample_size, effectiveness, experiment=experiment,
                            )
                            if trajectory_config is not None:
                                for row in rows:
                                    attributed_trajectories.update(
                                        batch.state.setdefault('trajectories', {}),
                                        trajectory_config, inventory, row, targets,
                                    )

        # Worker cleanup must succeed before the store publishes a completed run.
        return store.finish(inputs_unchanged, make_summary)


def main(argv=None):
    """Run or resume a streaming inventory experiment from command-line arguments.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; configuration, input and checkpoint errors terminate
        through argparse.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Strategy YAML or completed saved inventory directory')
    parser.add_argument('evaluation')
    parser.add_argument('output_dir')
    parser.add_argument('--source-kind', choices=['strategy', 'inventory'], default='strategy',
                        help='Generate from a strategy (default) or read saved inventories')
    parser.add_argument('--retention', choices=['summary','compact','detailed'], default='compact')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--budget-usd', type=float)
    parser.add_argument('--detail-id', action='append', type=int, default=[])
    parser.add_argument('--no-spatial', action='store_true')
    parser.add_argument('--quantile-sample-size', type=int, default=0, help='Bounded pooled quantile reservoir per metric/location/quantity')
    parser.add_argument('--cost-effectiveness', nargs=3, metavar=('METRIC','LOCATION','DIRECTION'),
                        help='Cost per beneficial paired change; direction increase or decrease')
    parser.add_argument('--retain-metric', action='append', help='Compact mode: retain only these metric names (repeatable)')
    args = parser.parse_args(argv)
    effectiveness = (dict(zip(('metric','location','direction'), args.cost_effectiveness), quantity='change')
                     if args.cost_effectiveness else None)
    try:
        result = stream_ensemble(args.source, args.evaluation, args.output_dir, retention=args.retention,
                                 workers=args.workers, batch_size=args.batch_size, resume=args.resume,
                                 budget_usd=args.budget_usd, detail_ids=args.detail_id, spatial=not args.no_spatial,
                                 quantile_sample_size=args.quantile_sample_size, retain_metrics=args.retain_metric,
                                 cost_effectiveness=effectiveness, source_kind=args.source_kind)
    except (OSError, ValueError, ImportError, SQLiteError, yaml.YAMLError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
