"""Pure evaluation configuration and declared input preparation.

Parsing does not import evaluator factories, execute science or reserve outputs.
The bundled annual integration discovers its known nested inputs here; other
evaluators declare their complete assets explicitly in input_files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from basin_bmp_sim.config.analysis import parse_targets, parse_trajectory
from basin_bmp_sim.common.validation import fields, integer, text
from basin_bmp_sim.config.experiments import ExperimentSpec, parse_experiment
from basin_bmp_sim.contracts.evaluation import MetricSpec, parse_metrics

EVALUATION_CONFIG_SCHEMA_VERSION = 1
ANNUAL_EVALUATOR = "basin_bmp_sim.science.annual.evaluator:create_evaluator"


@dataclass(frozen=True)
class EvaluationPlan:
    """Validated evaluator, metric, seed, asset, and experiment declarations."""

    base_seed: int
    factory: str
    metrics: tuple[MetricSpec, ...]
    parameters: dict
    input_files: dict
    experiment: ExperimentSpec | None
    targets: list
    trajectory: dict | None
    diagnostics: bool = False

    def validate_retention(self, retention, detail_ids):
        """Require a place to store requested diagnostics before execution.

        Parameters
        ----------
        retention : str
            Validated retention mode for this run.
        detail_ids : collection of int
            Selected IDs after consuming any one-shot iterable.
        """
        if self.diagnostics and retention != 'detailed' and not detail_ids:
            raise ValueError('Scientific diagnostics require detailed retention or selected detail_ids')


def factory_name(value) -> str:
    """Validate a configured evaluator name without importing its module.

    Parameters
    ----------
    value : str
        Configured factory identifier.

    Returns
    -------
    str
        Validated module and callable separated by a colon.
    """
    factory = text(value, "factory")
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", factory):
        raise ValueError("factory must be an importable module:callable")
    return factory


def parse_evaluation(config) -> EvaluationPlan:
    """Validate one authoritative evaluation definition for every runner.

    Parameters
    ----------
    config : dict
        Version-1 evaluation definition with base seed, evaluator factory,
        metric contracts, and optional parameters, assets, experiment, targets,
        and trajectory settings.

    Returns
    -------
    EvaluationPlan
        Validated evaluator factory declaration, seeds, metric contracts, fixed
        parameters, asset declarations, experiment layout, targets, and
        trajectory options; no factory is imported.

    Raises
    ------
    ValueError
        If schema, factory syntax, metric contracts, parameter declarations,
        experiment options, or targets are invalid.
    """
    fields(config, {"schema_version", "evaluation_base_seed", "factory", "metrics"},
           {"parameters", "input_files", "experiment", "targets", "trajectory", "diagnostics"},
           "evaluation configuration")
    if integer(config["schema_version"], "schema_version") != EVALUATION_CONFIG_SCHEMA_VERSION:
        raise ValueError("Unsupported evaluation configuration schema")
    seed = integer(config["evaluation_base_seed"], "evaluation_base_seed", high=2**64-1)
    metrics = parse_metrics(config["metrics"])
    factory = factory_name(config["factory"])
    parameters, inputs = config.get("parameters", {}), config.get("input_files", {})
    if not isinstance(parameters, dict) or not isinstance(inputs, dict):
        raise ValueError("parameters and input_files must be mappings")
    experiment = parse_experiment(config["experiment"], parameters) if "experiment" in config else None
    targets = parse_targets(config.get("targets", []), metrics)
    trajectory = parse_trajectory(config.get("trajectory"), metrics, targets)
    diagnostics = config.get('diagnostics', False)
    if type(diagnostics) is not bool:
        raise ValueError('diagnostics must be boolean')
    if trajectory is not None and not diagnostics and any(
            row.get('reference') for row in trajectory.get('response_grids', [])):
        raise ValueError('A trajectory reference requires scientific diagnostics')
    return EvaluationPlan(seed, factory, metrics, parameters, inputs, experiment, targets, trajectory, diagnostics)


def evaluation_input_paths(config, base: Path) -> dict[str, Path]:
    """Resolve explicit assets and known bundled dependencies without a factory call.

    Parameters
    ----------
    config : dict
        Evaluation definition containing ``factory`` and optional
        ``input_files``; paths are resolved relative to ``base``.
    base : Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    dict of str to pathlib.Path
        Resolved declared asset paths, plus discovered nested annual-model
        dependencies when the annual evaluator is selected.
    """
    inputs = config.get("input_files", {})
    if not isinstance(inputs, dict):
        raise ValueError("input_files must be a mapping")
    assets = {text(k, "asset label"): (base / text(v, "asset path")).resolve(strict=True)
              for k, v in inputs.items()}
    if config["factory"] == ANNUAL_EVALUATOR:
        from basin_bmp_sim.config.annual.assets import discover_evaluation_assets
        return discover_evaluation_assets(assets)
    return assets
