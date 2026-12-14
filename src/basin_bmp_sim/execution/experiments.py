"""Evaluate cells of a fixed-inventory experiment.

Callers own evaluator preparation, resource cleanup, scheduling and persistence.
The shared replicate iterator assigns seed and result identities to every
scientific cell evaluated by ensemble workers.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.common.random_streams import experiment_evaluation_seed
from basin_bmp_sim.config.evaluation import EvaluationPlan
from basin_bmp_sim.execution.evaluation import evaluate_inventory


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
