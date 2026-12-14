"""Resolve a supported model formulation to executable scientific methods.

The registry declares supported combinations. This builder verifies that each
method is implemented and constructs bound methods for an annual realization.
It does not permit arbitrary YAML combinations or establish empirical validity.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from basin_bmp_sim.science.formulations.registry import Formulation, select_formulation
from basin_bmp_sim.science.bmp_response.registry import (
    BMPResponseMethod, resolve_response_method,
)
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.science.formulations.methods import (
    PletProcessMethods, resolve_process_kernels, validate_plet_process_set,
)


@dataclass(frozen=True)
class ScientificMethodPlan:
    """Fully resolved executable methods for one approved formulation."""
    formulation: Formulation
    initialize_baseline: Callable
    process_methods: PletProcessMethods | None
    responses: Mapping[str, BMPResponseMethod]

    def bmp_response(self, cps: int) -> BMPResponseMethod:
        """Select the registered response method for a conservation practice.

        Parameters
        ----------
        cps : int
            Conservation practice code identifying the physical or response method.

        Returns
        -------
        BMPResponseMethod
            Response implementation registered for the design family of the
            supplied practice code.
        """
        family = design_family(cps)
        if family not in self.responses:
            raise ValueError(f"Formulation does not support BMP response family {family!r} (CPS {cps})")
        return self.responses[family]


def _resolve_registered_methods(
    form: Formulation,
) -> tuple[dict[str, Callable], dict[str, BMPResponseMethod]]:
    """Bind the registered implementations and verify the baseline's process set.

    Parameters
    ----------
    form : Formulation
        Registered scientific formulation whose process and BMP methods are
        resolved.

    Returns
    -------
    tuple of dict
        Process-name-to-callable mapping and physical-family-to-BMP-response
        mapping, after validating their compatibility with the formulation
        baseline.
    """
    kernels = resolve_process_kernels(form.process_methods)
    responses = {
        family: resolve_response_method(family, identifier)
        for family, identifier in form.bmp_response_methods.items()
    }
    if form.baseline_mode == "plet_rusle":
        validate_plet_process_set(kernels)
    elif form.baseline_mode == "statistical":
        if dict(form.process_methods) != {"baseline_loads": "statistical_pathway_loads"}:
            raise ValueError("Statistical formulation requires statistical pathway baseline method")
    else:
        raise ValueError(f"Unsupported formulation baseline mode {form.baseline_mode!r}")
    return kernels, responses


def validate_registered_formulation(formulation: Formulation) -> None:
    """Ensure approved methods have concrete, compatible implementations.

    Parameters
    ----------
    formulation : Formulation
        Registered scientific formulation whose process and BMP methods are
        resolved.
    """
    _resolve_registered_methods(formulation)


def validate_formulation_selection(cfg: Mapping[str, Any]) -> Formulation:
    """Check configuration and verify every selected implementation before a run.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration whose formulation and registered
        process/response implementations must agree.

    Returns
    -------
    Formulation
        Selected formulation after all declared process and BMP response
        methods have been resolved successfully.
    """
    form = select_formulation(cfg)
    validate_registered_formulation(form)
    return form


def build_method_plan(cfg: Mapping[str, Any], mode: str) -> ScientificMethodPlan:
    """Resolve the worker's actual mode and optional user formulation choice.

    Direct Python callers often pass minimal configs without a
    ``load_generation`` block; the worker's validated mode is authoritative.
    An *explicitly supplied*, conflicting load-generation mode is rejected.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration containing optional ``formulation`` and
        ``load_generation`` selections.
    mode : str
        Load-generation mode, normally ``statistical`` or ``plet_rusle``.

    Returns
    -------
    ScientificMethodPlan
        Resolved formulation, baseline initializer, optional PLET process
        bundle, and response implementations available to the worker.

    Raises
    ------
    ValueError
        If the selected formulation conflicts with the worker mode or declares
        an unregistered/incompatible process set.
    """
    if mode not in ("plet_rusle", "statistical"):
        raise ValueError(f"Unsupported load-generation mode: {mode!r}")
    selection_cfg = dict(cfg)
    loading = dict(selection_cfg.get("load_generation") or {})
    loading.setdefault("mode", mode)
    selection_cfg["load_generation"] = loading
    form = select_formulation(selection_cfg)
    kernels, responses = _resolve_registered_methods(form)
    if form.baseline_mode != mode:
        raise ValueError(
            f"Formulation {form.identifier!r} does not match worker baseline mode {mode!r}"
        )
    if mode == "plet_rusle":
        from basin_bmp_sim.science.formulations.plet_rusle.baseline import initialize_plet_rusle_baseline
        methods = PletProcessMethods(**kernels)

        def initialize(ctx, logger, *, response_state):
            """Initialize the annual baseline and its mutable scientific response state.

            Parameters
            ----------
            ctx : AnnualScientificContext or object
                Annual scientific context providing the full parcel/pollutant order,
                prepared model inputs, named random streams, and scientific
                configuration; realization loads are owned separately by the response
                state.
            logger : logging.Logger
                Logger receiving validation, preparation, or realization diagnostics;
                framework loggers also support the verbose level.
            response_state : AnnualResponseState
                Mutable response state for the current realization, including pathway
                loads and AFO accounting.

            Returns
            -------
            baseline_load_rates : numpy.ndarray
                Areal loads in kg/ha/yr, shaped ``(n_parcels, n_pollutants)``.
            load_state : PletRusleState or None
                Sampled PLET parameter/concentration/pathway state, or ``None`` for
                the statistical formulation.
            afo_assignments : list of dict
                Realized operation-to-manure-receiver assignments.
            manure_mass_ledger : list of dict
                Baseline manure production/allocation/export records in kg/yr; empty
                when mass-based manure loading is not enabled.
            """
            return initialize_plet_rusle_baseline(
                ctx, logger, response_state=response_state, process_methods=methods,
            )
    else:
        methods = None
        initialize = kernels["baseline_loads"]
    return ScientificMethodPlan(form, initialize, methods, responses)
