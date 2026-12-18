"""Prepare, execute and close a model-neutral inventory evaluator.

Factories receive (parameters, input_files); prepared evaluators receive
(inventory, rng). Model-specific execution stays inside the selected evaluator.
This module applies the shared evaluation seed policy from common.random_streams
and owns the evaluator lifecycle and result envelope.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
import logging
from typing import Callable, Iterator

import numpy as np

from basin_bmp_sim.common.money import inventory_cost_usd
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.config.evaluation import EvaluationPlan, factory_name
from basin_bmp_sim.contracts.evaluation import (
    EVALUATION_SCHEMA_VERSION, MetricSpec, metric_specs, validate_evaluator,
    validate_diagnostics, validate_impacts, validate_metric_values,
)
from basin_bmp_sim.domain.inventory import validate_inventory

from basin_bmp_sim.common.random_streams import evaluation_seed, experiment_evaluation_seed

_LOGGER = logging.getLogger(__name__)


def load_evaluator_factory(name: str) -> Callable:
    """Load a trusted configured factory after the caller protects its outputs.

    Parameters
    ----------
    name : str
        Trusted importable module:callable factory name.

    Returns
    -------
    callable
        Configured factory accepting parameter values and resolved scientific
        asset paths.

    Raises
    ------
    ValueError
        The factory name is malformed or its resolved attribute is not callable.
    ImportError
        The configured module or one of its imports cannot be loaded.
    """
    name = factory_name(name)
    module, attribute = name.split(":")
    factory = getattr(import_module(module), attribute, None)
    if not callable(factory):
        raise ValueError(f"Evaluator factory is not callable: {name}")
    return factory


@contextmanager
def open_evaluator(factory, parameters, input_files, metrics, *, attributed_impacts=False, diagnostics=False):
    """Own one prepared evaluator, including cleanup after validation failure.

    Resource-owning evaluators expose close(); plain functions need no artificial
    method. A factory that raises before returning must clean its own partial
    allocation. If execution and cleanup both fail, retain the original failure
    and report cleanup separately. A cleanup failure on success is propagated.

    Parameters
    ----------
    factory : callable
        Factory accepting a parameter mapping and resolved input paths and
        returning a prepared evaluator.
    parameters : dict
        Scientific parameter values passed to the selected evaluator factory.
    input_files : mapping of str to pathlib.Path
        Resolved scientific assets passed to the evaluator factory.
    metrics : sequence of MetricSpec
        Declared response names, units, locations, supports and pairing
        requirements.
    attributed_impacts : bool, optional
        Whether evaluation must return signed per-placement impacts for every
        paired metric.
    diagnostics : bool, optional
        Whether scientific tables or ordered intermediate results are requested.

    Yields
    ------
    callable
        Validated prepared evaluator; its optional close hook runs exactly once
        after successful factory preparation, including boundary-validation or
        evaluation failures.

    Raises
    ------
    ValueError
        The prepared object violates the callable, metric or requested
        attribution contract, or exposes a noncallable close attribute.

    Notes
    -----
    Parameters are deep-copied and the input-path mapping is copied before
    calling the factory. Factory, scientific execution and cleanup exceptions
    propagate according to the lifetime rules above.
    """
    if not callable(factory):
        raise ValueError("Evaluator factory must be callable")
    evaluator = factory(deepcopy(parameters), input_files.copy())
    close = None
    try:
        close = getattr(evaluator, "close", None)
        if close is not None and not callable(close):
            raise ValueError("Evaluator close must be callable when provided")
        validate_evaluator(evaluator, metrics, attributed_impacts=attributed_impacts, diagnostics=diagnostics)
        yield evaluator
    except BaseException:
        if callable(close):
            try:
                close()
            except BaseException:
                _LOGGER.exception("Evaluator cleanup also failed; preserving the original error")
        raise
    else:
        if close is not None:
            close()




def evaluate_inventory(inventory: dict, evaluator: Callable, metrics: tuple[MetricSpec, ...],
                       evaluation_base_seed: int, *, seed_override: int | None = None,
                       attributed_impacts: bool = False, diagnostics: bool = False) -> dict:
    """Evaluate an isolated inventory copy and validate declared scientific results.

    The evaluator owns matched environmental conditions for paired baseline and
    scenario calculations, and resets mutable scientific state for every call.
    This function does not close a caller-owned prepared evaluator; use
    open_evaluator around its lifetime when it owns resources.

    Parameters
    ----------
    inventory : dict
        Validated physical inventory, including ordered placements, designs and
        costs.
    evaluator : callable
        Prepared scientific model exposing metric_specs and any requested
        optional capabilities.
    metrics : sequence of MetricSpec
        Declared response names, units, locations, supports and pairing
        requirements.
    evaluation_base_seed : int
        Unsigned 64-bit base seed for keyed scientific evaluation streams.
    seed_override : int or None, optional
        Exact unsigned 64-bit scientific seed, used for an experiment cell; None
        derives the seed from the base seed and inventory ID.
    attributed_impacts : bool, optional
        Whether evaluation must return signed per-placement impacts for every
        paired metric.
    diagnostics : bool, optional
        Whether to call the detailed scientific capability and retain its
        validated tables and optional sequence of actual intermediate results.

    Returns
    -------
    dict
        Validated result envelope with physical identity, cost in USD,
        scientific seed and declared metric/location values; paired metrics
        include signed scenario-minus-baseline change.

    Raises
    ------
    ValueError
        The inventory, seed, metric declaration or returned values violate the
        evaluation contract, including nonfinite results or inconsistent
        per-placement impacts.
    """
    validate_inventory(inventory)
    metrics = metric_specs(metrics)
    validate_evaluator(evaluator, metrics, attributed_impacts=attributed_impacts, diagnostics=diagnostics)
    integer(evaluation_base_seed, "evaluation_base_seed", high=2**64-1)
    seed = (evaluation_seed(evaluation_base_seed, inventory["realization_id"])
            if seed_override is None else integer(seed_override, "evaluation seed", high=2**64-1))
    impacts = None
    if diagnostics:
        raw, impacts, details = evaluator.evaluate_with_diagnostics(deepcopy(inventory), np.random.default_rng(seed))
        if attributed_impacts and impacts is None:
            raise ValueError('Requested trajectory requires BMP impact attribution')
    elif attributed_impacts:
        raw, impacts = evaluator.evaluate_with_impacts(deepcopy(inventory), np.random.default_rng(seed))
    else:
        raw = evaluator(deepcopy(inventory), np.random.default_rng(seed))
    values = validate_metric_values(raw, metrics)
    result = {"schema_version": EVALUATION_SCHEMA_VERSION, "kind": "bmp_inventory_evaluation",
            "realization_id": inventory["realization_id"], "inventory_seed": inventory["seed"],
            "evaluation_seed": seed, "bmp_count": inventory["bmp_count"],
            "total_cost_usd": inventory_cost_usd(inventory), "values": values}
    if impacts is not None:
        result['bmp_impacts'] = validate_impacts(impacts, inventory, metrics, values)
    if diagnostics:
        result['diagnostics'] = validate_diagnostics(details, inventory, metrics, values, result.get('bmp_impacts'))
    return result


def iter_evaluation_replicates(
    plan: EvaluationPlan, inventory: dict, evaluator: Callable, *,
    parameter_set_id: int, inventory_sha256: str,
) -> Iterator[dict]:
    """Yield one inventory's scientific replicates under a prepared parameter set.

    Parameters
    ----------
    plan : EvaluationPlan
        Validated metric, seed, trajectory and optional experiment declarations.
        An absent experiment uses the ordinary inventory evaluation seed;
        an explicit one-set, one-replicate experiment retains its distinct
        experiment seed and result identifiers.
    inventory : dict
        Fixed physical inventory whose placements and recorded costs are reused
        for every replicate. Each evaluator call receives an isolated copy.
    evaluator : callable
        Caller-owned evaluator already prepared for ``parameter_set_id``. This
        iterator neither prepares it nor calls its optional cleanup hook,
        including when evaluation fails or iteration stops early.
    parameter_set_id : int
        One-based outer parameter-set identity within the plan; must be one
        when no experiment is declared.
    inventory_sha256 : str
        Digest of the original inventory artifact bytes, or of the exact bytes
        the inventory writer would emit for a generated streaming inventory.
        It is retained unchanged rather than recomputed from the parsed record.

    Yields
    ------
    dict
        Validated evaluation result in ascending replicate order, carrying the
        original inventory digest and, for an explicit experiment, its outer
        parameter-set and replicate identifiers. No result is persisted here.

    Raises
    ------
    ValueError
        The parameter-set identity is outside the plan or the evaluation gateway
        rejects the inventory, evaluator, declared metrics or returned values.
    """
    experiment = plan.experiment
    parameter_sets = experiment.parameter_sets if experiment else 1
    integer(parameter_set_id, "parameter_set_id", 1, parameter_sets)
    replicates = experiment.replicates if experiment else 1
    for replicate_id in range(1, replicates + 1):
        seed = (experiment_evaluation_seed(
            plan.base_seed, parameter_set_id, inventory["realization_id"], replicate_id,
        ) if experiment else None)
        result = evaluate_inventory(
            inventory, evaluator, plan.metrics, plan.base_seed,
            seed_override=seed, attributed_impacts=plan.trajectory is not None,
            diagnostics=plan.diagnostics,
        )
        if experiment:
            result.update(parameter_set_id=parameter_set_id, replicate_id=replicate_id)
        result["inventory_sha256"] = inventory_sha256
        yield result
