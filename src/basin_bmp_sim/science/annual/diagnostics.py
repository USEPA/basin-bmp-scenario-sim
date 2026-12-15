"""JSON-safe scientific diagnostics from one completed annual inventory evaluation.

These tables describe the same realization that produced the declared metric
values. They do not initialize a second model, sample physical inventories, or
write model-specific output directories.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd

from basin_bmp_sim.science.accounting.afo import build_load_component_rows, build_operation_budget_rows
from basin_bmp_sim.science.accounting.bmp_summaries import BMPSummaryCollector
from basin_bmp_sim.science.formulations.plet_rusle.diagnostics import build_parameter_diagnostics


def _json_value(value):
    """Convert scientific table scalars to finite JSON values.

    Parameters
    ----------
    value : object
        Scalar or nested scientific diagnostic value. Undefined table cells
        represented by NaN or pandas NA become JSON null.

    Returns
    -------
    object
        JSON-compatible value containing no nonfinite numbers.

    Raises
    ------
    ValueError
        If a diagnostic contains an infinite numeric value.
    TypeError
        If a diagnostic contains an unsupported Python object.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise ValueError("Annual diagnostic values must not be infinite")
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Unsupported annual diagnostic value: {type(value).__name__}")


def _rows(records):
    """Normalize table records and use physical inventory identity consistently.

    Parameters
    ----------
    records : iterable of mapping
        Scientific table rows, including any internal scenario identifier.

    Returns
    -------
    list of dict
        JSON-safe rows using ``realization_id`` for the physical inventory ID.
    """
    rows = []
    for record in records:
        row = dict(record)
        if "scenario" in row:
            row["realization_id"] = row.pop("scenario")
        rows.append(_json_value(row))
    return rows


def build_diagnostics(model, inventory, bmp_records, sequence):
    """Collect annual scientific tables and actual ordered placement states.

    Parameters
    ----------
    model : AnnualModelRealization
        Completed scientific realization with baseline/final loads, process
        parameters and animal-feeding-operation accounting.
    inventory : dict
        Fixed physical inventory whose placements and costs were evaluated.
    bmp_records : list of dict
        Scientific mass-accounting records in inventory order, with their
        physical placement IDs and known or unknown implementation costs.
    sequence : list of dict
        Actual outlet scenario values after every original-order placement.
        The baseline is already included in the evaluator's metric values.

    Returns
    -------
    dict
        Versioned annual diagnostics containing JSON-safe tables, the original
        modeled sequence and any positive observed outlet reference means.
    """
    sid = inventory["realization_id"]
    ctx = model.ctx
    tables = {"bmps": _rows(bmp_records)}
    if ctx.exposure_rows is not None:
        tables["bmp_exposure"] = _rows(ctx.exposure_rows)
    if ctx.background_pathways is not None:
        # Snapshot taken before manure additions or any placement. Fractions
        # describe mass, which has no defined split for a zero-load source.
        background = []
        for idx, pid in enumerate(ctx.inputs.parcel_ids):
            for p, pollutant in enumerate(ctx.inputs.pollutants):
                rates = ctx.background_pathways[idx, p]
                total = float(rates.sum())
                for pathway, rate in zip(ctx.inputs.pathway_names, rates, strict=True):
                    background.append(dict(
                        realization_id=sid, pid=str(pid), pollutant=pollutant,
                        pathway=pathway, landscape_seed=ctx.landscape_seed,
                        load_rate_kg_ha_yr=float(rate), mass_kg_yr=float(rate) * ctx.inputs.parcel_area_ha[idx],
                        mass_fraction=float(rate) / total if total else None,
                    ))
        tables["background_pathways"] = _rows(background)
    parcels = []
    for idx, pid in enumerate(ctx.inputs.parcel_ids):
        row = {"realization_id": sid, "pid": str(pid)}
        for p, pollutant in enumerate(ctx.inputs.pollutants):
            row[f"baseline_load_rate_{pollutant}_kg_ha_yr"] = float(model.baseline_load_rates[idx, p])
            row[f"final_load_rate_{pollutant}_kg_ha_yr"] = float(model.load_rates[idx, p])
        parcels.append(row)
    tables["parcels"] = _rows(parcels)
    collector = BMPSummaryCollector(list(ctx.inputs.pollutants), scenario_id=sid)
    for row in bmp_records:
        collector.add_bmp_record(row)
    summaries = collector.generate_summary_dataframe().to_dict("records")
    summaries.append(collector.generate_rollup_summary())
    tables["bmp_summary"] = _rows(summaries)
    parameters = build_parameter_diagnostics(
        ctx, sid, model.load_state, process_methods=model.method_plan.process_methods,
        afo=model.response_state.afo,
    )
    if parameters:
        tables["load_parameters"] = _rows(parameters)
    if model.afo_assignments:
        tables["afo_manure_assignments"] = _rows(
            dict(realization_id=sid, **row) for row in model.afo_assignments
        )
        tables["afo_load_components"] = _rows(
            build_load_component_rows(ctx, sid, response_state=model.response_state)
        )
    if model.manure_mass_ledger:
        ledger = pd.DataFrame([dict(scenario=sid, **row) for row in model.manure_mass_ledger])
        tables["afo_mass_ledger"] = _rows(ledger.to_dict("records"))
        tables["afo_operation_states"] = _rows(
            dict(realization_id=sid, **row) for row in model.response_state.afo.budget_states
        )
        tables["afo_operation_budgets"] = _rows(
            build_operation_budget_rows(ctx, sid, ledger, response_state=model.response_state)
        )
    if model.response_state.afo.effect_records:
        tables["afo_manure_bmp_effects"] = _rows(
            dict(realization_id=sid, **row) for row in model.response_state.afo.effect_records
        )
    references = {}
    for pollutant in ctx.inputs.pollutants:
        values = {}
        for oid in ctx.inputs.outlet_oids:
            mean = ctx.inputs.outlet_mean_map.get((str(oid), pollutant))
            if mean is not None and math.isfinite(float(mean)) and float(mean) > 0:
                values[str(oid)] = {"outlet_mean": float(mean)}
        if values:
            references[f"{pollutant}_export"] = values
    diagnostics = {"schema_version": 1, "model": "annual", "tables": tables,
                   "sequence": _json_value(sequence)}
    if references:
        diagnostics["reference_values"] = references
    return diagnostics
