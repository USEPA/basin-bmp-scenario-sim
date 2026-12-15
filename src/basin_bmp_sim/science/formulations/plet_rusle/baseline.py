"""Initialize parcel and AFO baseline loads for the annual PLET/RUSLE formulation."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from basin_bmp_sim.science.formulations.plet_rusle.parameters import PLET_PATHWAY_VALUES
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.afo.concentration_increment import initialize_concentration_increment_baseline
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance

from .parameters import apply_plet_parameter_defaults
from .pathway_loads import calculate_plet_pathway_load_rates
from .sampling import (
    _HydrologyRowIndex, _sample_concentrations, _sample_parameter_table,
    _sample_plet_hydrology,
)
from .state import PletRusleState
from .urban import resolve_urban_inputs


def initialize_plet_rusle_state(ctx: Any, *, process_methods=None) -> Tuple[np.ndarray, PletRusleState]:
    """Create the initial parcel load state for a scenario.

    This function samples parcel-level parameters and concentrations, verifies
    that required inputs are present, computes baseline pathway load_rates, and
    returns both the total load array and the mutable scenario state.

    Parameters
    ----------
    ctx : Any
        Scenario context containing the input tables, pollutant list, and
        configuration flags.
    process_methods : PletProcessMethods or None, optional
        Resolved runoff, infiltration, sediment, and nutrient kernels; ``None``
        selects the registered PLET/RUSLE implementations.

    Returns
    -------
    tuple[numpy.ndarray, PletRusleState]
        Baseline parcel loads and the corresponding mutable load state.

    Raises
    ------
    ValueError
        If required inputs are missing or incomplete for any parcel.
    """

    # The complete hydrologic domain includes parcels ineligible for BMP placement.
    parcel_ids = [str(pid) for pid in ctx.inputs.parcel_ids]
    plet = _sample_parameter_table(ctx, ctx.inputs.plet_inputs, parcel_ids, cache_prefix="plet")
    rusle = _sample_parameter_table(ctx, ctx.inputs.rusle_inputs, parcel_ids, cache_prefix="rusle")
    concentrations = _sample_concentrations(ctx, ctx.inputs.pollutant_concentrations, parcel_ids)
    groundwater_concentrations = _sample_concentrations(ctx, getattr(ctx.inputs, "groundwater_concentrations", None), parcel_ids, process="groundwater_concentrations")

    parameters: List[Dict[str, Any]] = []
    load_rates = np.zeros((len(parcel_ids), len(ctx.inputs.pollutants)), dtype=float)
    pathway_load_rates = np.zeros((len(parcel_ids), len(ctx.inputs.pollutants), len(PLET_PATHWAY_VALUES)), dtype=float)
    hydrology_cache: Dict[Tuple[str, str], float] = {}
    hydrology_rows = _HydrologyRowIndex(ctx) if parcel_ids else None
    for i, pid in enumerate(parcel_ids):
        # Input completeness and concentration coverage are validated once in
        # input_config before scenario workers start.
        derived_hydrology = _sample_plet_hydrology(
            ctx,
            plet[i]["land_cover"],
            plet[i]["hsg"],
            pid=pid,
            cache=hydrology_cache,
            row_index=hydrology_rows,
        )
        combined = dict(plet[i])
        combined.update(derived_hydrology)
        combined.update(rusle[i])
        combined = apply_plet_parameter_defaults(combined, ctx.inputs.pollutants)
        categories = getattr(ctx.inputs, "plet_urban_categories", {}).get(pid)
        if categories:
            resolve_urban_inputs(
                combined, concentrations[i], categories, ctx.inputs.pollutants,
                process_methods=process_methods,
            )
        parameters.append(combined)
        nutrient_method = (
            process_methods.nutrients if process_methods is not None
            else calculate_plet_pathway_load_rates
        )
        parcel_pathway_load_rates = nutrient_method(
            combined,
            concentrations[i],
            groundwater_concentrations[i],
            ctx.inputs.pollutants,
            **({"process_methods": process_methods} if process_methods is not None else {}),
        )
        pathway_load_rates[i, :, :] = parcel_pathway_load_rates
        load_rates[i, :] = np.sum(pathway_load_rates[i, :, :], axis=1)

    state = PletRusleState(
        parcel_ids=parcel_ids,
        parameters=parameters,
        concentrations=concentrations,
        groundwater_concentrations=groundwater_concentrations,
        pollutants=list(ctx.inputs.pollutants),
        pathway_load_rates=pathway_load_rates,
        baseline_parameters=[dict(values) for values in parameters],
        baseline_concentrations=[dict(values) for values in concentrations],
        baseline_groundwater_concentrations=[dict(values) for values in groundwater_concentrations],
        baseline_pathway_load_rates=pathway_load_rates.copy(),
    )
    return load_rates, state


def initialize_plet_rusle_baseline(ctx, logger, *, response_state: AnnualResponseState, process_methods=None):
    """Sample baseline parcel loads, PLET state, and AFO assignments.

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
    process_methods : PletProcessMethods or None, optional
        Resolved runoff, infiltration, sediment, and nutrient kernels; ``None``
        selects the registered PLET/RUSLE implementations.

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
    afo_assignments = []
    manure_mass_ledger = []
    baseline_load_rates, load_state = initialize_plet_rusle_state(
        ctx, process_methods=process_methods
    )
    if getattr(ctx, "capture_background", False):
        ctx.background_pathways = load_state.pathway_load_rates.copy()
    response_state.pathway_load_rates = load_state.pathway_load_rates
    if (ctx.inputs.afo_inputs or {}).get("method") == "mass_based":
        afo_assignments, manure_mass_ledger = initialize_mass_balance(
            ctx, state=load_state, response_state=response_state,
        )
    else:
        afo_assignments = initialize_concentration_increment_baseline(
            ctx, load_state, response_state=response_state,
        )
    if afo_assignments:
        baseline_load_rates = load_state.pathway_load_rates.sum(axis=2)
    logger.info("Generated baseline_load_rates PLET/RUSLE load_rates for surface and subsurface pathways")

    return baseline_load_rates, load_state, afo_assignments, manure_mass_ledger
