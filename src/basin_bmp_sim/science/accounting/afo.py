"""AFO source accounting and conservation checks owned by the scientific model."""
from __future__ import annotations

from math import fsum, isclose

from basin_bmp_sim.science.annual.state import AnnualResponseState


def _operation_totals(op_id, operation, *, baseline=None):
    """Reconcile nutrient destinations without counting intermediate transfers.

    Parameters
    ----------
    op_id : str
        Operation identifier for conservation errors.
    operation : dict
        Per-operation management, direct and receiver sources.
    baseline : pandas.DataFrame or None, optional
        Original receiver ledger for the pre-treatment calculation. Otherwise
        use the actual field and feedlot sources at the current step.

    Returns
    -------
    dict
        Annual TN and TP flows in kg, collection and field export fractions,
        supply flags and signed residuals.
    """
    initial = baseline is not None
    collection = operation["initial_collection" if initial else "current_collection"]
    result = {"collection_fraction": collection}
    for nutrient in ("TN", "TP"):
        label = nutrient.lower()
        direct = operation["direct"][nutrient]
        produced = direct.produced_kg
        collected = produced * collection
        offsite = collected * operation["export_fraction"]
        retained = operation["retention"][nutrient]
        handling_loss = (collected - offsite) * (1. - retained)
        available = operation["available_full"][nutrient] * collection
        supply = produced * (1. - collection)
        demand = direct.demand_kg
        before = min(supply, demand)
        runoff = before if initial else direct.runoff_kg
        # A negative efficiency may mobilize extra uncollected mass. Keep
        # treatment and unused supply disjoint and nonnegative in either case.
        treated = max(0., before - runoff)
        residual = supply - max(before, runoff)
        if initial:
            applied = fsum(baseline[f"{label}_applied_kg"])
            exported = fsum(baseline[f"{label}_exported_kg"])
        else:
            sources = [s for s in operation["sources"] if s["nutrient"] == nutrient]
            applied = fsum(s["applied_kg"] for s in sources)
            exported = fsum(s["current_rate"] * s["area_ha"] for s in sources)
        destinations = fsum((offsite, handling_loss, applied, runoff, treated, residual))
        if not isclose(available, applied, rel_tol=1e-10, abs_tol=1e-8):
            raise AssertionError(f"AFO {op_id}: non-conserved {label} allocation")
        if residual < -1e-8 or not isclose(produced, destinations, rel_tol=1e-10, abs_tol=1e-8):
            raise AssertionError(f"AFO {op_id}: unexplained {label} mass {produced - destinations} kg")
        flows = dict(
            produced_kg=produced, collected_kg=collected, offsite_kg=offsite,
            handling_loss_kg=handling_loss, available_kg=available, applied_kg=applied,
            exported_kg=exported, field_export_fraction=exported / applied if applied else None,
            uncollected_kg=supply, direct_demand_kg=demand, direct_limited=demand > supply,
            direct_shortfall_kg=demand - before, direct_before_treatment_kg=before,
            direct_runoff_kg=runoff, direct_treated_kg=treated,
            direct_mobilized_kg=max(0., runoff - before),
            uncollected_residual_kg=residual, unexplained_kg=produced - destinations,
        )
        result.update({f"{label}_{key}": value for key, value in flows.items()})
    return result


def record_operation_states(response_state, step, placement_id=None):
    """Snapshot the baseline or the completed response to one placement.

    Parameters
    ----------
    response_state : AnnualResponseState
        Current realized source arrays and operation accounts.
    step : int
        Zero for the baseline, then one-based inventory order.
    placement_id : int or None, optional
        Placement that produced this state, absent for the baseline.
    """
    afo = response_state.afo
    # Reconcile the independent operation accounts to the parcel arrays
    # used for load generation, including overlapping receiver assignments.
    for index, sources in afo.direct_by_cell.items():
        if not isclose(fsum(s.rate for s in sources), afo.feedlot_pathway_rates[index],
                       rel_tol=1e-10, abs_tol=1e-10):
            raise AssertionError(f"Direct runoff mismatch at {index}, step {step}")
    for idx, sources in afo.sources_by_parcel.items():
        totals = {}
        for source in sources:
            key = (idx, source["pol_idx"], source["path_idx"])
            totals[key] = totals.get(key, 0.) + source["current_rate"]
        for index, rate in totals.items():
            if not isclose(rate, afo.manure_pathway_rates[index], rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(f"Manure export mismatch at {index}, step {step}")
    for op_id, operation in afo.operations.items():
        afo.budget_states.append(dict(
            afo_id=op_id, step=step, placement_id=placement_id,
            **_operation_totals(op_id, operation),
        ))


def build_operation_budget_rows(ctx, sid: int, manure_df, *, response_state: AnnualResponseState) -> list[dict]:
    """Report initial and final operation flows and frequency of supply limits.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Scientific context associated with this realization.
    sid : int
        Physical inventory realization ID.
    manure_df : pandas.DataFrame
        Baseline receiver ledger with operation, application and export masses.
    response_state : AnnualResponseState
        Realized operation sources, management draws and placement states.

    Returns
    -------
    list of dict
        One row per operation. Unprefixed flows describe the baseline.
        Final flows include all installed practices. Frequency counts include
        the baseline and every placement recorded for this operation.
    """
    afo = response_state.afo
    histories = {}
    for state in afo.budget_states:
        histories.setdefault(state["afo_id"], []).append(state)
    rows = []
    for op_id, grouped in manure_df.groupby("afo_id", sort=True):
        op = afo.operations[op_id]
        initial = _operation_totals(op_id, op, baseline=grouped)
        final = _operation_totals(op_id, op)
        row = dict(scenario=sid, afo_id=op_id, receiver_count=len(grouped), **initial)
        row.update({f"final_{key}": value for key, value in final.items()})
        states = histories.get(op_id, [initial])
        row["state_count"] = len(states)
        for label in ("tn", "tp"):
            count = sum(state[f"{label}_direct_limited"] for state in states)
            row[f"{label}_direct_limited_count"] = count
            row[f"{label}_direct_limited_fraction"] = count / len(states)
        rows.append(row)
    return rows


def build_load_component_rows(ctx, sid: int, *, response_state: AnnualResponseState) -> list[dict]:
    """Expose initial and final direct-feedlot/manure-field source contributions.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    sid : int
        One-based realization identifier used in outputs or reproducible random
        streams.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.

    Returns
    -------
    list of dict
        One row per parcel and pollutant containing initial and final direct-
        feedlot and manure-field mass by pathway, in kg/yr; empty when AFO
        source accounting is inactive.
    """
    if response_state.afo.feedlot_pathway_rates is None:
        return []
    component_rows = []
    for idx, pid in enumerate(ctx.inputs.parcel_ids):
        area_ha = float(ctx.inputs.parcel_area_ha[idx])
        for pol_idx, pollutant in enumerate(ctx.inputs.pollutants):
            row = {"scenario": sid, "pid": str(pid), "pollutant": pollutant}
            for label, initial, final in (
                ("direct_feedlot", response_state.afo.baseline_feedlot_pathway_rates,
                 response_state.afo.feedlot_pathway_rates),
                ("manure_field", response_state.afo.baseline_manure_pathway_rates,
                 response_state.afo.manure_pathway_rates),
            ):
                for path_idx, path in enumerate(ctx.inputs.pathway_names):
                    row[f"baseline_{label}_{path}_kg_yr"] = float(initial[idx, pol_idx, path_idx]) * area_ha
                    row[f"final_{label}_{path}_kg_yr"] = float(final[idx, pol_idx, path_idx]) * area_ha
            component_rows.append(row)
    return component_rows
