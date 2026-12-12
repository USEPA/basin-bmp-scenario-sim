"""Mass-based manure loading and annual nutrient export."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.hydrology.plet_runoff import parcel_surface_runoff_in
from basin_bmp_sim.science.random_streams import scientific_stream

from .direct import DirectSource
from .excretion import ExcretionCache, animal_production
from .feedlot import (
    STAT_FEEDLOT_RAIN_CORRECTION,
    STAT_FEEDLOT_RAIN_DAYS,
    STAT_FEEDLOT_RUNOFF_DAY_FRACTION,
    _feedlot_runoff_kg,
    annual_feedlot_exposure,
)
from .manure_allocation import _select_manure_fields
from .parameters import _finite
from .sampling import _draw, sample_animal_counts


def manure_surface_export_kg(
    *,
    applied_n_kg: float,
    applied_p_kg: float,
    tn_surface_export_fraction: float,
    tp_surface_export_fraction: float,
    runoff_adjusted_export: bool = False,
    runoff_mm: float | None = None,
    reference_runoff_mm: float | None = None,
) -> dict[str, float]:
    """Same-year manure-attributable surface TN/TP exports (kg/year).

    Default: applied nutrient mass times its annual export fraction.
    Opt-in: multiply each fraction by annual runoff/reference runoff and cap
    at unity. This is an empirical screening approximation, not APLE.

    Parameters
    ----------
    applied_n_kg : float
        Annual applied manure nutrient mass in kg/yr, for nitrogen or
        phosphorus respectively.
    applied_p_kg : float
        Annual applied manure nutrient mass in kg/yr, for nitrogen or
        phosphorus respectively.
    tn_surface_export_fraction : float
        Fraction of applied nitrogen or phosphorus exported by the surface
        pathway in the modeled year.
    tp_surface_export_fraction : float
        Fraction of applied nitrogen or phosphorus exported by the surface
        pathway in the modeled year.
    runoff_adjusted_export : bool
        Whether field export fractions are adjusted by annual runoff relative
        to the reference runoff.
    runoff_mm : float | None
        Annual surface runoff depth in mm/yr used when runoff adjustment is
        enabled.
    reference_runoff_mm : float | None
        Positive annual reference runoff depth in mm/yr used by the runoff
        adjustment.

    Returns
    -------
    dict[str, float]
        Same-year manure-attributable surface TN/TP exports (kg/year).
    """
    n = _finite(applied_n_kg, "applied_n_kg")
    p = _finite(applied_p_kg, "applied_p_kg")
    n_fraction = _finite(tn_surface_export_fraction, "tn_surface_export_fraction", 0, 1)
    p_fraction = _finite(tp_surface_export_fraction, "tp_surface_export_fraction", 0, 1)
    if not isinstance(runoff_adjusted_export, bool):
        raise ValueError("runoff_adjusted_export must be boolean")
    if runoff_adjusted_export:
        if runoff_mm is None or reference_runoff_mm is None:
            raise ValueError("Runoff adjustment requires runoff_mm and reference_runoff_mm")
        runoff = _finite(runoff_mm, "runoff_mm")
        reference = _finite(reference_runoff_mm, "reference_runoff_mm", low=1e-12)
        factor = runoff / reference
        n_fraction = min(1., n_fraction * factor)
        p_fraction = min(1., p_fraction * factor)
    return {"TN": n * n_fraction, "TP": p * p_fraction}


def initialize_mass_balance(
    ctx: Any, *, response_state: AnnualResponseState, state: Any = None
) -> tuple[list[dict], list[dict]]:
    """Add AFO loads to PLET or statistical pathway arrays, once per scenario.

    Pathway load rates are measured in kg/ha/year. The manure allocation
    ledger records kg, and is unaffected by subsequent BMP applications.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    state : PletRusleState or None, optional
        Realized PLET hydrology and load state, or ``None`` for a statistical
        realization using explicitly supplied AFO hydrology.

    Returns
    -------
    tuple of list of dict
        Realized receiver assignments and the baseline manure mass ledger,
        respectively. Ledger masses are kg/yr; response-state pathway arrays
        are modified in place.

    Notes
    -----
    The response state receives baseline direct-feedlot and manure-field source arrays and mutable operation recovery state. The returned baseline ledger is not recomputed by later BMP applications.
    """
    inputs = ctx.inputs.afo_inputs
    if not inputs or inputs.get("method") != "mass_based":
        return [], []
    pids = list(map(str, ctx.inputs.parcel_ids))
    idx_map = {pid: i for i, pid in enumerate(pids)}
    areas = inputs["area_ha"]
    ops = inputs["operations"]
    realized_animals = sample_animal_counts(ctx, inputs["animals"], include_days=True)
    feedlot_animals = annual_feedlot_exposure(realized_animals)
    footprint = {pid: 0. for pid in pids}
    for op in ops:
        footprint[str(op["pid"])] += float(op["feedlot_area_ha"])
    if state is not None:
        eligible = {
            pid: areas[pid] - footprint[pid]
            for pid in pids
            if state.parameters[idx_map[pid]]["land_cover"] in {"cropland", "pastureland"}
            and areas[pid] - footprint[pid] > 1e-12
        }
        surface_idx = 0
    else:
        eligible = {
            pid: areas[pid] - footprint[pid]
            for pid in pids
            if inputs["eligible"].get(pid, False)
            and areas[pid] - footprint[pid] > 1e-12
        }
        surface = inputs["surface_pathway"]
        if surface not in ctx.inputs.pathway_names:
            raise ValueError(f"AFO surface pathway {surface!r} not present in statistical pathways")
        surface_idx = ctx.inputs.pathway_names.index(surface)
    assignments = _select_manure_fields(ctx, inputs, eligible)
    by_op: dict[str, list[dict]] = {}
    for rec in assignments:
        by_op.setdefault(rec["afo_id"], []).append(rec)
    n_parcels, n_pol, n_paths = response_state.pathway_load_rates.shape
    feedlot = np.zeros((n_parcels, n_pol, n_paths), float)
    manure = np.zeros_like(feedlot)
    ledger: list[dict] = []
    # Sparse per-operation field sources allow later feedlot BMPs to change
    # manure availability without erasing earlier receiving-field BMP effects.
    operation_state: dict[str, dict[str, Any]] = {}
    direct_by_cell: dict[tuple[int, int, int], list[DirectSource]] = {}
    sources_by_parcel: dict[int, list[dict[str, Any]]] = {}
    management = {str(rec["afo_id"]): rec for rec in inputs["management"]}
    excretion_cache: ExcretionCache = {}
    for op in sorted(ops, key=lambda row: str(row["afo_id"])):
        op_id = str(op["afo_id"])
        mgt = management[op_id]
        produced = animal_production(ctx, realized_animals, op_id, excretion_cache=excretion_cache)
        with scientific_stream(ctx, "manure_management", op_id):
            collection = _draw(ctx, mgt, "collection_fraction", default=1, fraction=True)
            export_fraction = _draw(ctx, mgt, "export_fraction", default=0, fraction=True)
            retention = {
                "TN": _draw(ctx, mgt, "n_retention_fraction", default=1, fraction=True),
                "TP": _draw(ctx, mgt, "p_retention_fraction", default=1, fraction=True),
            }
        available_full = {pol: mass * (1. - export_fraction) * retention[pol]
                          for pol, mass in produced.items()}
        available = {pol: mass * collection for pol, mass in available_full.items()}
        operation_state[op_id] = dict(host_pid=str(op["pid"]),
                                      initial_collection=collection,
                                      current_collection=collection,
                                      available_full=available_full,
                                      export_fraction=export_fraction,
                                      retention=retention, direct={}, sources=[])
        with scientific_stream(ctx, "manure_export", op_id):
            tn_export_fraction = _draw(ctx, mgt, "tn_surface_export_fraction", fraction=True)
            tp_export_fraction = _draw(ctx, mgt, "tp_surface_export_fraction", fraction=True)
        adjust_for_runoff = inputs.get("runoff_adjusted_export", False)
        reference_runoff = inputs.get("reference_runoff_mm")
        chosen = by_op[op_id]
        custom_weights = [rec.get("weight") for rec in chosen]
        if any(weight is not None for weight in custom_weights):
            if not all(weight is not None for weight in custom_weights):
                raise ValueError(f"{op_id}: all receiving parcels must have a weight if one does")
            weights = [float(weight) for weight in custom_weights]
        else:
            weights = [float(eligible[rec["receiving_pid"]]) for rec in chosen]
        if sum(weights) <= 0:
            raise ValueError(f"{op_id}: allocated field weights must sum positive")
        for rec, weight in zip(chosen, weights):
            pid = rec["receiving_pid"]
            idx = idx_map[pid]
            frac = weight / sum(weights)
            applied = {key: total * frac for key, total in available.items()}
            # For the default method, manure export needs no runoff input.
            # No artificial zero-runoff constraint is imposed in that mode.
            runoff_mm = None
            if adjust_for_runoff:
                runoff_mm, _, _ = _hydrology(inputs, pid, state, idx, ctx, response_state=response_state)
            elif state is not None:
                # Observed PLET runoff is used only for reporting and an
                # equivalent concentration, never as a factor in Option A.
                runoff_mm = parcel_surface_runoff_in(state.parameters[idx])[3] * 25.4
            exported_full = manure_surface_export_kg(
                applied_n_kg=available_full["TN"] * frac,
                applied_p_kg=available_full["TP"] * frac,
                tn_surface_export_fraction=tn_export_fraction,
                tp_surface_export_fraction=tp_export_fraction,
                runoff_adjusted_export=adjust_for_runoff,
                runoff_mm=runoff_mm,
                reference_runoff_mm=reference_runoff,
            )
            exported = {pol: val * collection for pol, val in exported_full.items()}
            for pol_idx, pol in enumerate(ctx.inputs.pollutants):
                pol_upper = str(pol).upper()
                full_rate = exported_full.get(pol_upper, 0.) / areas[pid]
                add = full_rate * collection
                manure[idx, pol_idx, surface_idx] += add
                if pol_upper in ("TN", "TP"):
                    source = dict(op_id=op_id, pid=pid, parcel_idx=idx, pol_idx=pol_idx,
                                  path_idx=surface_idx, full_rate=full_rate,
                                  current_rate=add, field_multiplier=1.,
                                  applied_full_kg=available_full[pol_upper] * frac,
                                  applied_kg=applied[pol_upper],
                                  nutrient=pol_upper, area_ha=areas[pid],
                                  field_fraction=eligible[pid] / areas[pid])
                    operation_state[op_id]["sources"].append(source)
                    sources_by_parcel.setdefault(idx, []).append(source)
            ledger.append(dict(
                **rec,
                animal_n_produced_kg=produced["TN"],
                animal_p_produced_kg=produced["TP"],
                operation_available_tn_kg=available["TN"],
                operation_available_tp_kg=available["TP"],
                tn_applied_kg=applied["TN"],
                tp_applied_kg=applied["TP"],
                tn_exported_kg=exported["TN"],
                tp_exported_kg=exported["TP"],
                runoff_adjusted_export=adjust_for_runoff,
                reference_runoff_mm=reference_runoff,
                runoff_mm=runoff_mm,
                tn_application_kg_ha=applied["TN"] / eligible[pid],
                tp_application_kg_ha=applied["TP"] / eligible[pid],
                tn_surface_export_fraction=tn_export_fraction,
                tp_surface_export_fraction=tp_export_fraction,
                tn_effective_export_fraction=(exported["TN"] / applied["TN"] if applied["TN"] else 0.),
                tp_effective_export_fraction=(exported["TP"] / applied["TP"] if applied["TP"] else 0.),
            ))
        # Feedlot source is separate from manure-field loading.
        host = str(op["pid"])
        host_idx = idx_map[host]
        if state is not None:
            direct_kg = _feedlot_runoff_kg(
                op, feedlot_animals, state.parameters[host_idx], ctx.inputs.pollutants
            )
        else:
            _, host_precip_mm, rain_days = _hydrology(
                inputs, host, state, host_idx, ctx, response_state=response_state,
            )
            # Reuse exactly the PLET feedlot CN and concentration calculations
            # already used in PLET/RUSLE mode; no independent runoff input.
            direct_kg = _feedlot_runoff_kg(
                op, feedlot_animals,
                {"annual_precip_in": host_precip_mm / 25.4,
                 "rain_days": STAT_FEEDLOT_RAIN_DAYS if rain_days is None else rain_days,
                 "rain_correction_fraction": STAT_FEEDLOT_RAIN_CORRECTION,
                 "runoff_day_fraction": STAT_FEEDLOT_RUNOFF_DAY_FRACTION},
                ctx.inputs.pollutants,
            )
        for pol_idx, pol in enumerate(ctx.inputs.pollutants):
            nutrient = str(pol).upper()
            index = (host_idx, pol_idx, surface_idx)
            demand = direct_kg.get(nutrient, 0.)
            if nutrient in produced:
                direct = DirectSource(index, areas[host], produced[nutrient], demand, collection)
                operation_state[op_id]["direct"][nutrient] = direct
                direct_by_cell.setdefault(index, []).append(direct)
                feedlot[index] += direct.rate
            else:
                # BOD has no excretion inventory in the TN/TP balance.
                feedlot[index] += demand / areas[host]
    # Baseline over the AFO footprint is displaced, not counted twice. Manure
    # loads are already absolute parcel area-normalized and must not be scaled.
    baseline = response_state.pathway_load_rates
    for pid, footprint_ha in footprint.items():
        if footprint_ha > 0:
            baseline[idx_map[pid], :, :] *= 1 - footprint_ha / areas[pid]
    baseline += manure + feedlot
    if state is not None:
        state.baseline_pathway_load_rates = baseline.copy()
        state.baseline_concentrations = [dict(row) for row in state.concentrations]
    response_state.afo.operations = operation_state
    response_state.afo.direct_by_cell = direct_by_cell
    response_state.afo.sources_by_parcel = sources_by_parcel
    effect_index: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for effect in sorted(inputs.get("feedlot_manure_effects", []),
                         key=lambda rec: str(rec["afo_id"])):
        host = operation_state[str(effect["afo_id"])]["host_pid"]
        effect_index.setdefault((host, int(effect["cps"])), []).append(effect)
    response_state.afo.effects_by_host_cps = effect_index
    response_state.afo.effect_records = []
    response_state.afo.feedlot_pathway_rates = feedlot
    response_state.afo.manure_pathway_rates = manure
    response_state.afo.baseline_feedlot_pathway_rates = feedlot.copy()
    response_state.afo.baseline_manure_pathway_rates = manure.copy()
    return assignments, ledger


def _hydrology(
    inputs: Mapping, pid: str, state: Any, idx: int, ctx: Any, *, response_state: AnnualResponseState,
) -> tuple[float | None, float | None, float | None]:
    """Runoff and actual (not runoff-day-corrected) precipitation, in mm/yr.

    Parameters
    ----------
    inputs : Mapping
        Prepared animal-feeding-operation inputs, including operation, animal,
        and receiving-field data when configured.
    pid : str
        Canonical parcel identifier; a host identifies the physical placement
        site.
    state : PletRusleState or None
        Realized PLET state; ``None`` selects prepared statistical AFO
        hydrology and per-realization caching.
    idx : int
        Full-domain parcel index matching ``pid``, used to address realized
        PLET parameters.
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.

    Returns
    -------
    tuple of float or None
        Annual runoff depth in mm/yr, actual precipitation depth in mm/yr, and
        rain-day count. Statistical inputs may omit unused quantities. PLET
        returns no separate rain-day count, and precipitation is ``None`` when
        it cannot be reconstructed from AVG_RAIN because the rainfall
        correction is zero.

    Raises
    ------
    ValueError
        If a statistical AFO parcel lacks the prepared hydrology inputs
        required by its configured source-loading method.
    """
    if state is None:
        supplied = inputs["hydrology"].get(pid)
        if not supplied:
            raise ValueError(f"Statistical AFO parcel {pid} is missing runoff/precipitation inputs")
        # Inherited hydrology draws are shared, and each parcel's draw is reused
        # when multiple operations use that field.
        cache = response_state.afo.hydrology_cache
        key = id(supplied)
        if key not in cache:
            source_pid = min(str(p) for p, row in inputs["hydrology"].items() if row is supplied)
            with scientific_stream(ctx, "afo_hydrology", source_pid):
                cache[key] = (
                    _draw(ctx, supplied, "annual_runoff_mm") if "annual_runoff_mm" in supplied else None,
                    _draw(ctx, supplied, "annual_precip_mm") if "annual_precip_mm" in supplied else None,
                    _draw(ctx, supplied, "rain_days", minimum=1., maximum=366.)
                    if "rain_days" in supplied else None,
                )
        return cache[key]
    params = state.parameters[idx]
    runoff_mm = parcel_surface_runoff_in(params)[3] * 25.4
    rain = params.get("annual_precip_in")
    if rain is None:
        correction = float(params.get("rain_correction_fraction", 1.0))
        if correction == 0.0:
            # AVG_RAIN still determines runoff, but actual annual rainfall
            # cannot be recovered by undoing a zero correction. PLET manure
            # export needs only the runoff component of this result.
            return runoff_mm, None, None
        rain = (
            float(params["avg_rain_in"])
            * float(params["rain_days"])
            * float(params["runoff_day_fraction"])
            / correction
        )
    return runoff_mm, float(rain) * 25.4, None
