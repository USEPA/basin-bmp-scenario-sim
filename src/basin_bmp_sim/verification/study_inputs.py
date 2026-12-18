"""Read-only preparation of configured inputs used by verification probes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.provenance import external_factory_source, read_verified_bytes
from basin_bmp_sim.config.evaluation import evaluation_input_paths, parse_evaluation
from basin_bmp_sim.config.strategy import resolve_strategy
from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source


@dataclass(frozen=True)
class VerificationStudy:
    """Read-only configuration, asset and strategy inputs for verification probes."""

    source: Path
    plan: dict
    config: dict
    assets: dict
    inputs: dict
    metrics: tuple
    experiment: object
    strategies: tuple
    protected: tuple


def prepare_verification_study(study_path, *, require_parallel_batches=False):
    """Use the actual study preparation without writing plans or executing models.

    The configured workload is never resized. Acceptance samples the first two
    selected inventories per strategy/parameter set; portability runs them all.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Path to the study YAML declaring strategies, evaluation and analysis
        settings.
    require_parallel_batches : bool, optional
        Whether to require batches of at least two
        inventories for spawned-session probes.

    Returns
    -------
    VerificationStudy
        Prepared read-only study inputs, selected inventory IDs, scientific
        experiment and paths protected from report output.
    """
    source = Path(study_path).expanduser().resolve(strict=True)
    with TemporaryDirectory(prefix="study-verification-plan-") as directory:
        _, _, plan, inputs, factory = prepare_study(source, Path(directory) / "study")
    if require_parallel_batches and plan['execution'].get('batch_size', 16) < 2:
        raise ValueError('Portability verification requires batch_size at least two to exercise multiple worker sessions')
    evaluation = Path(plan['evaluation'])
    hashes = plan['configuration_sha256']
    config = decode_yaml(read_verified_bytes(evaluation, hashes[str(evaluation)]))
    parsed = parse_evaluation(config)
    metrics, experiment = parsed.metrics, parsed.experiment
    assets = evaluation_input_paths(config, evaluation.parent)
    strategies = []
    config_sources = [source, evaluation]
    for row in plan['strategies']:
        if 'inventory_source' in row:
            saved = load_inventory_source(row['inventory_source'])
            if saved.identity != row['inventory_source_identity']:
                raise ValueError('Saved inventory source changed during verification preparation')
            ids = saved.select_ids(experiment.inventory_ids if experiment is not None else None)
            if len(ids) < 2:
                raise ValueError('Verification requires at least two valid selected inventories per strategy')
            strategies.append((row['name'], saved, ids))
            continue
        if 'inline_strategy' in row:
            physical = yaml.safe_load(row['inline_strategy'])
            base = source.parent  # Expanded inline paths are absolute.
        else:
            strategy_path = Path(row['strategy'])
            physical = decode_yaml(read_verified_bytes(strategy_path, hashes[str(strategy_path)]))
            base = strategy_path.parent
            config_sources.append(strategy_path)
        strategy = BMPStrategy(resolve_strategy(physical, base))
        ids = (experiment.inventory_ids if experiment and experiment.inventory_ids is not None
               else tuple(range(1, strategy.n_realizations + 1)))
        if len(ids) < 2 or max(ids) > strategy.n_realizations:
            raise ValueError('Verification requires at least two valid selected inventories per strategy')
        strategies.append((row['name'], strategy, tuple(ids)))
    return VerificationStudy(
        source, plan, config, assets, inputs, metrics, experiment, tuple(strategies),
        tuple([
            Path(__file__).resolve().parents[1], *config_sources, *inputs.values(),
            *(Path(member['path']) for files in plan['assets'].values() for member in files),
            external_factory_source(factory),
        ]),
    )
