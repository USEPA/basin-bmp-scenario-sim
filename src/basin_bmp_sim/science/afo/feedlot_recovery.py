"""Feedlot BMP manure recovery response."""

from __future__ import annotations

from basin_bmp_sim.science.annual.state import AnnualResponseState
from typing import Any
import numpy as np

from .manure_allocation import validate_field_export
from .parameters import _finite
from .sampling import _draw


def apply_afo_feedlot_manure_effect(
    ctx: Any, host_pid: str, cps: int, load_rates: np.ndarray,
    *, response_state: AnnualResponseState, bmp_effect_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Apply an explicitly configured manure-collection gain after a feedlot BMP.

    The gain is the recovered fraction of the *remaining uncollected* manure,
    applied sequentially. The returned changes in kg/year are signed increases
    in receiving-field surface exports, after earlier field BMP treatment.
    No recovery effect is inferred from a CPS code or a runoff efficiency.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    host_pid : str
        Canonical parcel identifier; a host identifies the physical placement
        site.
    cps : int
        Conservation practice code identifying the physical or response method.
    load_rates : np.ndarray
        Parcel-by-pollutant areal loads in kg/ha/yr; mutable arrays are updated
        when applying treatment.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    bmp_effect_scale : float
        Realized multiplier on the BMP effect, including the configured failure
        reduction.

    Returns
    -------
    list of dict
        Receiver-level changes with operation, practice, parcel/pollutant
        indices, and added surface export in kg/yr. Pathway loads, total areal
        loads, and collection state are updated in place.
    """
    inputs = getattr(ctx.inputs, "afo_inputs", None) or {}
    if inputs.get("method") != "mass_based":
        return []
    operation_state = response_state.afo.operations
    if not operation_state:
        return []
    bmp_effect_scale = _finite(bmp_effect_scale, "bmp_effect_scale", 0, 1)
    rows = response_state.afo.effects_by_host_cps.get(
        (str(host_pid), int(cps)), []
    )
    changes: list[dict[str, Any]] = []
    for effect in rows:
        op_id = str(effect["afo_id"])
        op = operation_state[op_id]
        gain = _draw(ctx, effect, "additional_collection_fraction", fraction=True)
        gain *= bmp_effect_scale
        old = op["current_collection"]
        new = old + (1. - old) * gain
        # Re-evaluate the capped loss at the new supply, retaining every
        # installed treatment multiplier. Only the difference from the
        # already-treated host load is attributable to this recovery.
        avoided = {}
        for nutrient, direct in op["direct"].items():
            avoided[nutrient] = direct.recover(new)
            idx, pol_idx, _ = direct.index
            rates = response_state.afo.feedlot_pathway_rates
            # Rebuild the host cell so full recovery leaves exactly zero
            # and co-located operations retain their own supplies.
            updated = sum(s.rate for s in response_state.afo.direct_by_cell[direct.index])
            delta_rate = updated - rates[direct.index]
            rates[direct.index] = updated
            response_state.pathway_load_rates[direct.index] += delta_rate
            load_rates[idx, pol_idx] += delta_rate
        for source in op["sources"]:
            updated_rate = source["full_rate"] * new
            delta_rate = updated_rate - source["current_rate"]
            source["current_rate"] = updated_rate
            source["applied_kg"] = source["applied_full_kg"] * new
            validate_field_export(source)
            idx, pol_idx, path_idx = source["parcel_idx"], source["pol_idx"], source["path_idx"]
            response_state.pathway_load_rates[idx, pol_idx, path_idx] += delta_rate
            response_state.afo.manure_pathway_rates[idx, pol_idx, path_idx] += delta_rate
            load_rates[idx, pol_idx] += delta_rate
            if delta_rate:
                changes.append(dict(afo_id=op_id, cps=int(cps),
                                    receiving_pid=str(ctx.inputs.parcel_ids[idx]),
                                    parcel_idx=idx, pol_idx=pol_idx,
                                    added_export_kg=delta_rate * float(ctx.inputs.parcel_area_ha[idx])))
        op["current_collection"] = new
        response_state.afo.effect_records.append(dict(
            afo_id=op_id, cps=int(cps), host_pid=str(host_pid),
            recovery_fraction=gain, collection_before=old,
            collection_after=new,
            avoided_direct_tn_kg=avoided.get("TN", 0.),
            avoided_direct_tp_kg=avoided.get("TP", 0.),
            added_available_tn_kg=(new - old) * op["available_full"]["TN"],
            added_available_tp_kg=(new - old) * op["available_full"]["TP"],
            added_surface_tn_kg=sum(rec["added_export_kg"] for rec in changes
                                    if rec["afo_id"] == op_id and
                                    str(ctx.inputs.pollutants[rec["pol_idx"]]).upper() == "TN"),
            added_surface_tp_kg=sum(rec["added_export_kg"] for rec in changes
                                    if rec["afo_id"] == op_id and
                                    str(ctx.inputs.pollutants[rec["pol_idx"]]).upper() == "TP"),
        ))
    return changes
