"""Apply each physical design to eligible source loads, accounting for partial exposure."""
from __future__ import annotations

from basin_bmp_sim.common.validation import finite
from basin_bmp_sim.science.bmp_response.pathway_efficiency import (
    _apply_pathway_reduction, _get_current_total_load_rate, _get_pathway_load_rates,
)
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED


def _source_response(ctx, idx, pollutant, record, rates, effects, area, coverage):
    """Resolve conditional efficiency once per pathway and retain its mass budget.

    Parameters
    ----------
    ctx : AnnualScientificContext
        Exposure resolver and optional diagnostic rows for this realization.
    idx : int
        Source index, which can differ from the host at a wetland.
    pollutant : str
        Constituent being treated.
    record : dict
        Placement record identifying the host and practice.
    rates, effects : dict
        Current eligible rates and signed efficiencies after failure adjustment,
        both indexed by pathway.
    area, coverage : float
        Source hectares and fraction of that area within the design.

    Returns
    -------
    tuple
        Effective signed fractions on design mass and signed removal rates in
        kg/ha/yr per design hectare, both indexed by pathway. Only explicitly
        configured entries have an independently identified exposed mass.
    """
    adjusted = dict(effects)
    removed = {}
    for path, rate in rates.items():
        key = dict(source_pid=str(ctx.inputs.parcel_ids[idx]), host_pid=str(record["pid"]),
                   cps=record["cps"], pollutant=pollutant, pathway=path)
        exposure = ctx.exposure(**key)
        if exposure is None:
            removed[path] = rate * adjusted[path]
            continue
        basis, value = exposure
        fraction = finite(value, "exposure fraction")
        if basis not in ("contact", "susceptible") or not 0. <= fraction <= 1.:
            raise ValueError("Expected contact or susceptible exposure fraction in [0, 1]")
        adjusted[path] *= fraction
        removed[path] = rate * adjusted[path]
        if ctx.exposure_rows is not None:
            eligible = rate * area
            design = eligible * coverage
            exposed = design * fraction
            other = design - exposed
            change = removed[path] * (area * coverage)
            ctx.exposure_rows.append(dict(
                **key, basis=basis, fraction=fraction, efficiency_after_failure=effects[path],
                eligible_kg_yr=eligible, design_kg_yr=design, outside_design_kg_yr=eligible - design,
                exposed_kg_yr=exposed, bypassed_kg_yr=other if basis == "contact" else None,
                unaffected_kg_yr=other if basis == "susceptible" else None,
                removed_kg_yr=change, residual_kg_yr=eligible - change,
            ))
    return adjusted, removed


def _apply_source_response(
    ctx, idx, coverage, eff_maps, load_rates, record, outputs, *,
    response_state, targets_feedlot=False, receiving_outlets=None,
):
    """Apply one placement to a single contributing source on its original pathways.

    Parameters
    ----------
    ctx : AnnualScientificContext
        Realization with prepared parcel and pollutant identities.
    idx : int
        Contributing parcel index.
    coverage : float
        Physical design fraction of this parcel, independent of exposure.
    eff_maps : sequence of dict
        Signed efficiencies after failure adjustment, by pollutant and pathway.
    load_rates : numpy.ndarray
        Current parcel and pollutant loads in kg/ha/yr, updated in place.
    record : dict
        Placement record identifying the host and practice.
    outputs : dict
        Mutable design mass and signed removal totals in kg/yr.
    response_state : AnnualResponseState
        Live pathway loads, upstream gauge links and AFO accounting.
    targets_feedlot : bool, optional
        Apply the existing direct feedlot treatment with its supply limit.
    receiving_outlets : set of str, optional
        Restrict the effect of a wetland to gauges at or below its host.
    """
    area = float(ctx.inputs.parcel_area_ha[idx])
    design_area = area * coverage
    use_exposure = not targets_feedlot and getattr(ctx, "exposure", None) is not None
    for pol_idx, pollutant in enumerate(ctx.inputs.pollutants):
        total = float(load_rates[idx, pol_idx])
        rates = _get_pathway_load_rates(
            ctx, idx, pol_idx, total, response_state=response_state, targets_feedlot=targets_feedlot,
        )
        effects = eff_maps[pol_idx]
        if use_exposure:
            effects, removed = _source_response(ctx, idx, pollutant, record, rates, effects, area, coverage)
            change = design_area * sum(removed.values())
        else:
            change = design_area * sum(rate * effects[path] for path, rate in rates.items())

        # State, manure reductions and nested gauges use the same adjusted
        # factors. Never reduce coverage or move bypass to a different path.
        applied_rate = _apply_pathway_reduction(
            ctx, idx, pol_idx, coverage, effects, response_state=response_state,
            targets_feedlot=targets_feedlot, receiving_outlets=receiving_outlets,
        )
        if targets_feedlot and response_state.pathway_load_rates is not None:
            change = applied_rate * area
        outputs[OUTPUT_TREATED][pol_idx] += sum(rates.values()) * design_area
        outputs[OUTPUT_REMOVED][pol_idx] += change
        load_rates[idx, pol_idx] = _get_current_total_load_rate(
            ctx, idx, pol_idx, total - change / area, response_state=response_state,
        )
