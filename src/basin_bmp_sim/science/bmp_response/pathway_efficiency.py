"""Read and update pathway-resolved loads during a BMP response."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from basin_bmp_sim.science.afo.manure_allocation import validate_field_export
from basin_bmp_sim.science.annual.parameters import PATHWAY_VALUES, aggregate_pathway_fractions
from basin_bmp_sim.science.annual.state import AnnualResponseState


def _active_pathways(self: Any) -> List[str]:
    """Return the model's active pathways, using the configured pathways or the standard three-path default.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context carrying the optional ordered ``pathway_names``
        declaration.

    Returns
    -------
    List[str]
        Active pathway names in model order.
    """
    configured = getattr(self.inputs, "pathway_names", None)
    return list(configured) if configured else list(PATHWAY_VALUES)


def _get_pathway_load_rates(
    self: Any, parcel_idx: int, pol_idx: int, total_load_rate: float,
    *, response_state: AnnualResponseState, targets_feedlot: bool = False,
) -> Dict[str, float]:
    """Return current parcel areal load rate contributions by active pathway.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context supplying ordered pollutants/pathways, parcel areas
        in hectares, configured load fractions, and the diagnostic logger;
        mutable loads are supplied separately.
    parcel_idx : int
        Zero-based index of the parcel.
    pol_idx : int
        Zero-based index of the pollutant.
    total_load_rate : float
        Current total pollutant load rate for the parcel.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.

    Returns
    -------
    Dict[str, float]
        Current load rate for each active pathway.

    Raises
    ------
    ValueError
        If multiple pathways are active but neither pathway-resolved state nor pathway fractions are available.
    """
    pathways = _active_pathways(self)
    pathway_load_rates = response_state.pathway_load_rates
    if pathway_load_rates is not None:
        values = pathway_load_rates[parcel_idx, pol_idx, :]
        feedlot = response_state.afo.feedlot_pathway_rates
        if feedlot is not None:
            direct = feedlot[parcel_idx, pol_idx, :]
            values = direct if targets_feedlot else values - direct
        return {pathways[i]: float(values[i]) for i in range(len(pathways))}

    fractions = aggregate_pathway_fractions(self.inputs, pol_idx)
    if not fractions:
        if len(pathways) != 1:
            raise ValueError("Multiple active pathways require tracked pathway load_rates or pathway fractions")
        fractions = {pathways[0]: 1.0}
    return {path: float(total_load_rate) * float(fractions[path]) for path in pathways}


def _get_current_total_load_rate(
    self: Any, parcel_idx: int, pol_idx: int, fallback_load_rate: float,
    *, response_state: AnnualResponseState,
) -> float:
    """Return the current total across tracked pathways.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context supplying ordered pollutants/pathways, parcel areas
        in hectares, configured load fractions, and the diagnostic logger;
        mutable loads are supplied separately.
    parcel_idx : int
        Zero-based index of the parcel.
    pol_idx : int
        Zero-based index of the pollutant.
    fallback_load_rate : float
        Load rate to use when pathway-resolved state is unavailable.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.

    Returns
    -------
    float
        Current total pollutant load rate across tracked pathways.
    """
    pathway_load_rates = response_state.pathway_load_rates
    if pathway_load_rates is None:
        return float(fallback_load_rate)
    return float(np.sum(pathway_load_rates[parcel_idx, pol_idx, :]))


def _apply_pathway_reduction(
    self: Any,
    parcel_idx: int,
    pol_idx: int,
    treatment_fraction: float,
    eff_map: Dict[str, float],
    *,
    response_state: AnnualResponseState,
    targets_feedlot: bool = False,
    receiving_outlets: set[str] | None = None,
) -> float:
    """Apply pathway-specific BMP reduction to in-memory pathway load_rates.

    The reduction is applied only when the model is tracking pathway-specific
    loads. Each pathway is reduced by ``treatment_fraction * eff_map[path]``.
    Hydrologic partitioning and BMP treatability are intentionally independent.
    Each active pathway is affected only by its own pathway-specific efficiency.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context supplying ordered pollutants/pathways, parcel areas
        in hectares, configured load fractions, and the diagnostic logger;
        mutable loads are supplied separately.
    parcel_idx : int
        Index of the parcel being treated.
    pol_idx : int
        Index of the pollutant being treated.
    treatment_fraction : float
        Fraction of the parcel or drainage area treated by the BMP.
    eff_map : dict[str, float]
        Pathway-specific effectiveness values keyed by pathway name.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.
    receiving_outlets : set of str, optional
        Outlets at or below a wetland host. A local practice reaches all
        of the source parcel's outlets.

    Returns
    -------
    float
        Total load removed across all pathways.
    """
    pathway_load_rates = response_state.pathway_load_rates
    if pathway_load_rates is None:
        return 0.0

    removed_load_rate = 0.0
    direct_component = response_state.afo.feedlot_pathway_rates
    for path_idx, path in enumerate(_active_pathways(self)):
        index = (parcel_idx, pol_idx, path_idx)
        total_load_rate = float(pathway_load_rates[index])
        if direct_component is None:
            current_load_rate = total_load_rate
        elif targets_feedlot:
            current_load_rate = float(direct_component[index])
        else:
            current_load_rate = total_load_rate - float(direct_component[index])
        eff = float(eff_map[path])
        if current_load_rate < 0.0:
            raise RuntimeError("Current pathway load rate cannot be negative")
        if not 0.0 <= float(treatment_fraction) <= 1.0:
            raise RuntimeError("Treatment fraction must remain in [0, 1]")
        if eff > 1.0:
            raise RuntimeError("BMP efficiency must not exceed 1 after input validation")
        multiplier = 1.0 - treatment_fraction * eff
        new_value = current_load_rate * multiplier
        sources = response_state.afo.direct_by_cell.get(index) if targets_feedlot else None
        if sources:
            # Apply the response separately under each operation's supply
            # ceiling even when several feedlots share one parcel.
            for source in sources:
                source.treat(multiplier)
            new_value = sum(source.rate for source in sources)
        if not targets_feedlot:
            # The same realized treatment acts on the remaining eligible
            # mass at each gauge reached by this intervention.
            for oid, load in response_state.upstream.links.get(parcel_idx, {}).items():
                if receiving_outlets is None or oid in receiving_outlets:
                    load.remaining[pol_idx, path_idx] *= multiplier
        removed_load_rate += current_load_rate - new_value

        if direct_component is None:
            pathway_load_rates[index] = new_value
        elif targets_feedlot:
            direct_component[index] = new_value
            pathway_load_rates[index] = (total_load_rate - current_load_rate) + new_value
        else:
            manure = response_state.afo.manure_pathway_rates
            if manure is not None:
                manure[index] *= multiplier
            for source in response_state.afo.sources_by_parcel.get(parcel_idx, ()):
                if source["pol_idx"] == pol_idx and source["path_idx"] == path_idx:
                    source["field_multiplier"] *= multiplier
                    source["full_rate"] *= multiplier
                    source["current_rate"] *= multiplier
                    if multiplier > 1.:
                        validate_field_export(source)
            pathway_load_rates[index] = float(direct_component[index]) + new_value
    return float(removed_load_rate)

