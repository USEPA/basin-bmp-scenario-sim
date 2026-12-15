"""Statistical formulation: annual baseline loads by parcel and pathway."""
from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.annual.parameters import aggregate_pathway_fractions
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.shared_inputs import validate_load_groups
from basin_bmp_sim.science.formulations.pathway_uncertainty import (
    parcel_fractions, validate_pathway_uncertainty,
)
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance
from basin_bmp_sim.common.distributions import sample_group_key
from basin_bmp_sim.common.random_streams import scoped_rng
from basin_bmp_sim.science.random_streams import scientific_stream


def initialize_statistical_baseline(ctx, n_pol, logger, *, response_state: AnnualResponseState):
    """Sample baseline parcel and pathway pollutant loads.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    n_pol : int
        Number of pollutants in the configured array order.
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
    # Standalone equation callers can bypass annual input preparation.
    if not isinstance(ctx.inputs, PreparedAnnualInputs):
        validate_load_groups(ctx.inputs)
    load_state = None
    afo_assignments = []
    manure_mass_ledger = []
    baseline_load_rates = np.zeros((len(ctx.inputs.parcel_ids), n_pol), dtype=float)
    pathway_load_rates = np.zeros(
        (len(ctx.inputs.parcel_ids), n_pol, len(ctx.inputs.pathway_names)), dtype=float
    )
    load_rate_cache: Dict[Tuple[str, str], float] = {}

    def sample_load(row: Dict[str, Any], pid: str, pollutant: str, pathway: str) -> float:
        """Sample a parcel pollutant load using its named scientific stream.

        Parameters
        ----------
        row : mapping
            Canonical distribution statistics and sampling-scope metadata for one
            statistical areal load rate in kg/ha/yr.
        pid : str
            Parcel ID used to resolve independent or shared scientific sampling
            identity.
        pollutant : str
            Canonical pollutant name, usually TN, TP, or TSS.
        pathway : str
            Transport-pathway identifier used for this load or random stream.

        Returns
        -------
        float
            Parcel pollutant load rate in kg/ha/yr, reused within the realization
            when rows share the declared sample-group identity.
        """
        key = sample_group_key(
            row, pid=pid, variable=f"load_rate:{pollutant}:{pathway}"
        )
        probability = getattr(ctx, "load_group_probability", 1.)
        if probability < 1. and key[1].startswith("group:"):
            seed = getattr(ctx, "landscape_seed", None)
            # Keep the selector separate from both potential load draws.
            use_group = probability > 0 and scoped_rng(
                ctx.scientific_seed if seed is None else seed, "parcel",
                "load-group-membership-v1", pid, *key,
            ).random() < probability
            if not use_group:
                key = sample_group_key({}, pid=pid, variable=key[0])
        if key not in load_rate_cache:
            with scientific_stream(ctx, "pollutant_generation", *key):
                load_rate_cache[key] = float(ctx._sample_from_stats(row, kind="load_rate"))
        return load_rate_cache[key]

    uncertainty = getattr(ctx, "pathway_uncertainty", None)
    if uncertainty is None:
        uncertainty = validate_pathway_uncertainty(getattr(ctx, "cfg", {}) or {}, ctx.inputs)
    # Keep the same aggregate random stream when only the transport split changes.
    splits = ([aggregate_pathway_fractions(ctx.inputs, j) for j in range(n_pol)]
              if ctx.inputs.pollutant_load_rate_is_aggregate else None)
    for i, _pid in enumerate(ctx.inputs.parcel_ids):
        for pol_idx in range(n_pol):
            entry = ctx.inputs.pollutant_load_rate_stats[i][pol_idx]
            if splits is not None:
                aggregate_load_rate = sample_load(entry, str(_pid), ctx.inputs.pollutants[pol_idx], "aggregate")
                fractions = parcel_fractions(ctx, uncertainty, str(_pid), ctx.inputs.pollutants[pol_idx],
                                             splits[pol_idx])
                for path_idx, path in enumerate(ctx.inputs.pathway_names):
                    pathway_load_rates[i, pol_idx, path_idx] = aggregate_load_rate * float(fractions[path])
            else:
                for path_idx, path in enumerate(ctx.inputs.pathway_names):
                    pathway_load_rates[i, pol_idx, path_idx] = sample_load(
                        entry[path], str(_pid), ctx.inputs.pollutants[pol_idx], path
                    )
            baseline_load_rates[i, pol_idx] = float(np.sum(pathway_load_rates[i, pol_idx, :]))
    if getattr(ctx, "capture_background", False):
        ctx.background_pathways = pathway_load_rates.copy()
    response_state.pathway_load_rates = pathway_load_rates
    if (ctx.inputs.afo_inputs or {}).get("method") == "mass_based":
        afo_assignments, manure_mass_ledger = initialize_mass_balance(ctx, response_state=response_state)
        baseline_load_rates[:, :] = pathway_load_rates.sum(axis=2)
    logger.info(
        "Generated statistical baseline_load_rates parcel load_rates across pathways: "
        + ", ".join(ctx.inputs.pathway_names)
    )

    return baseline_load_rates, load_state, afo_assignments, manure_mass_ledger
