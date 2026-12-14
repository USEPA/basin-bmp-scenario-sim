"""Annual AFO baseline using manure concentration increments and direct feedlot loads."""

from __future__ import annotations

from typing import Any

import numpy as np

from basin_bmp_sim.common.units import INCH_OVER_HA_TO_LITERS
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.hydrology.plet_runoff import parcel_surface_runoff_in
from basin_bmp_sim.science.random_streams import scientific_stream

from .feedlot import _feedlot_runoff_kg
from .manure_allocation import _select_manure_fields
from .parameters import _finite
from .sampling import sample_animal_counts


def initialize_concentration_increment_baseline(
    ctx: Any, state: Any, *, response_state: AnnualResponseState,
) -> list[dict[str, Any]]:
    """Apply operation runoff and manure-exposure to sampled PLET pathway loads.

    Called only for enabled AFO runs, once per worker before BMPs. The sampled
    manure assignment is shared by that worker's baseline and BMP trajectory.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    state : PletRusleState
        Mutable sampled PLET parameter/concentration/pathway state to which
        direct-feedlot and field manure-exposure loads are added.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.

    Returns
    -------
    list of dict
        Realized operation-to-receiving-field assignments, including eligible
        area in ha and manure exposure duration in months. The supplied pathway
        state is updated in place.

    Notes
    -----
    The supplied PLET pathway arrays, concentrations, baseline snapshots, and AFO response arrays are initialized in place. No physical inventory placement is generated.
    """
    inputs = getattr(ctx.inputs, "afo_inputs", None)
    if not inputs:
        return []
    pid_to_index = {pid: k for k, pid in enumerate(state.parcel_ids)}
    operations = inputs["operations"]
    animals = sample_animal_counts(ctx, inputs["animals"])
    areas = inputs["area_ha"]
    # The sampled parcel PLET classification decides eligibility, not a static
    # shapefile field. Purely urban/forest parcels cannot receive field manure.
    agricultural = {pid for pid, idx in pid_to_index.items()
                    if state.parameters[idx]["land_cover"] in {"cropland", "pastureland"}}
    feedlot_area = {pid: 0. for pid in pid_to_index}
    for op in operations:
        feedlot_area[str(op["pid"])] += float(op["feedlot_area_ha"])
    eligible_area = {pid: areas[pid] - feedlot_area[pid] for pid in agricultural
                     if areas[pid] - feedlot_area[pid] > 1e-10}
    assignments = _select_manure_fields(ctx, inputs, eligible_area)
    manure_months = {}
    for rec in assignments:
        pid = rec["receiving_pid"]
        manure_months[pid] = max(manure_months.get(pid, 0.), rec["manure_months"])
    # An increment is a standalone nonnegative concentration added to each
    # parcel's sampled non-manured concentration. It is deliberately NOT an
    # absolute manured concentration, and is drawn independently of the base.
    # Multiple AFOs on the same field do not create repeated full increments.
    manure_increment_rows = {
        (r["land_cover"], r["pollutant"]): r
        for r in inputs["manure_concentration_increments"]
    }
    drawn_increments = {}
    pathway_load_rates = response_state.pathway_load_rates
    field_component = pathway_load_rates.copy()
    manure_component = np.zeros_like(pathway_load_rates)
    for pid, months in manure_months.items():
        if months == 0.:
            continue
        idx = pid_to_index[pid]
        cover = state.parameters[idx]["land_cover"]
        for pol_idx, pol in enumerate(ctx.inputs.pollutants):
            pol = str(pol).upper()
            if pol not in {"TN", "TP", "BOD"}:
                continue
            key = (cover, pol)
            if key not in manure_increment_rows:
                raise ValueError(f"Missing manure concentration increment for {cover}/{pol}")
            if key not in drawn_increments:
                with scientific_stream(ctx, "manure_concentration", *key):
                    increment = ctx._sample_from_stats(
                        manure_increment_rows[key]["statistics"], kind="nonnegative"
                    )
                drawn_increments[key] = _finite(
                    increment, f"sampled manure concentration increment {cover}/{pol}"
                )
            base = float(state.concentrations[idx][pol])
            fraction = float(months) / 12.
            # The parcel-average concentration reflects only the eligible
            # non-feedlot agricultural acreage of this receiving parcel.
            area_fraction = eligible_area[pid] / areas[pid]
            incremental_concentration = fraction * drawn_increments[key] * area_fraction
            state.concentrations[idx][pol] = base + incremental_concentration
            runoff_in = parcel_surface_runoff_in(state.parameters[idx])[3]
            increment = runoff_in * INCH_OVER_HA_TO_LITERS * incremental_concentration / 1_000_000.
            pathway_load_rates[idx, pol_idx, 0] += increment * float(state.parameters[idx][f"load_multiplier_{pol.lower()}"])
            # Field component is later restricted to non-feedlot acreage.
            field_component[idx, pol_idx, 0] += (increment / area_fraction) * float(state.parameters[idx][f"load_multiplier_{pol.lower()}"])
            manure_component[idx, pol_idx, 0] += (increment / area_fraction) * float(state.parameters[idx][f"load_multiplier_{pol.lower()}"])
    # Separate direct feedlot source so feedlot-only and agricultural BMPs do
    # not automatically treat one another's loads.
    feedlot_component = np.zeros_like(pathway_load_rates)
    for op in operations:
        pid = str(op["pid"])
        idx = pid_to_index[pid]
        loads = _feedlot_runoff_kg(op, animals, state.parameters[idx], ctx.inputs.pollutants)
        for pol_idx, pol in enumerate(ctx.inputs.pollutants):
            pol = str(pol).upper()
            kg_ha = loads.get(pol, 0.) / areas[pid]
            feedlot_component[idx, pol_idx, 0] += kg_ha
    for pid, fraction_area in feedlot_area.items():
        if fraction_area <= 0.:
            continue
        idx = pid_to_index[pid]
        fraction = fraction_area / areas[pid]
        # Displace background PLET loads over the feedlot footprint. The
        # feedlot groundwater pathway is not modeled; avoid double counting.
        field_component[idx, :, :] *= (1. - fraction)
        manure_component[idx, :, :] *= (1. - fraction)
    pathway_load_rates[:, :, :] = field_component + feedlot_component
    state.baseline_pathway_load_rates = pathway_load_rates.copy()
    state.baseline_concentrations = [dict(x) for x in state.concentrations]
    response_state.afo.feedlot_pathway_rates = feedlot_component
    response_state.afo.manure_pathway_rates = manure_component
    response_state.afo.baseline_feedlot_pathway_rates = feedlot_component.copy()
    response_state.afo.baseline_manure_pathway_rates = manure_component.copy()
    return assignments
