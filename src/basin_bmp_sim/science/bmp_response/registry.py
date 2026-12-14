"""Scientific BMP-response dispatch for approved formulation methods.

Practice/CPS resolution lives in domain.practices. This registry selects
how a practice changes scientific model state, without embedding CPS branches
in the watershed model or allowing arbitrary method mixing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from basin_bmp_sim.science.bmp_response.grassed_waterway import _simulate_grassed
from basin_bmp_sim.science.bmp_response.infield import _simulate_infield
from basin_bmp_sim.science.bmp_response.wetland import _simulate_wetland
from basin_bmp_sim.science.annual.state import AnnualResponseState


def _plet_wetland(
    ctx, parcel_idx, efficiencies, loads, record, mass_rates, design,
    *, response_state: AnnualResponseState, targets_feedlot: bool = False,
):
    """Apply the registered wetland response to the current pathway state.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    parcel_idx : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    efficiencies : sequence of mapping
        One pathway-to-efficiency mapping per pollutant, with signed fractional
        efficiencies.
    loads : numpy.ndarray
        Parcel-by-pollutant areal loads in kg/ha/yr; mutable arrays are updated
        when applying treatment.
    record : dict
        Placement record containing the host, practice, design, and derived
        accounting fields used here.
    mass_rates : dict of str to numpy.ndarray
        Mutable per-pollutant arrays of removed mass used for BMP accounting.
    design : BMPDesign
        Realized physical design, with treatment fractions, geometry metadata,
        and cost quantity.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.
    """
    _simulate_wetland(
        ctx, parcel_idx, efficiencies, loads, record, mass_rates, design=design,
        response_state=response_state, targets_feedlot=targets_feedlot,
    )


def _plet_grassed(
    ctx, parcel_idx, efficiencies, loads, record, mass_rates, design,
    *, response_state: AnnualResponseState, targets_feedlot: bool = False,
):
    """Apply the registered grassed practice response to the current pathway state.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    parcel_idx : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    efficiencies : sequence of mapping
        One pathway-to-efficiency mapping per pollutant, with signed fractional
        efficiencies.
    loads : numpy.ndarray
        Parcel-by-pollutant areal loads in kg/ha/yr; mutable arrays are updated
        when applying treatment.
    record : dict
        Placement record containing the host, practice, design, and derived
        accounting fields used here.
    mass_rates : dict of str to numpy.ndarray
        Mutable per-pollutant arrays of removed mass used for BMP accounting.
    design : BMPDesign
        Realized physical design, with treatment fractions, geometry metadata,
        and cost quantity.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.
    """
    _simulate_grassed(
        ctx, parcel_idx, efficiencies, loads, record, mass_rates, design=design,
        response_state=response_state, targets_feedlot=targets_feedlot,
    )


def _plet_infield(
    ctx, parcel_idx, efficiencies, loads, record, mass_rates, design,
    *, response_state: AnnualResponseState, targets_feedlot: bool = False,
):
    # In-field response treats the full host parcel.
    """Apply the registered infield response to the current pathway state.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    parcel_idx : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    efficiencies : sequence of mapping
        One pathway-to-efficiency mapping per pollutant, with signed fractional
        efficiencies.
    loads : numpy.ndarray
        Parcel-by-pollutant areal loads in kg/ha/yr; mutable arrays are updated
        when applying treatment.
    record : dict
        Placement record containing the host, practice, design, and derived
        accounting fields used here.
    mass_rates : dict of str to numpy.ndarray
        Mutable per-pollutant arrays of removed mass used for BMP accounting.
    design : BMPDesign
        Realized physical design, with treatment fractions, geometry metadata,
        and cost quantity.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.
    """
    _simulate_infield(
        ctx, parcel_idx, efficiencies, loads, record, mass_rates,
        response_state=response_state, targets_feedlot=targets_feedlot,
    )


@dataclass(frozen=True)
class BMPResponseMethod:
    family: str
    identifier: str
    apply: Callable


RESPONSE_IMPLEMENTATIONS: Mapping[str, Mapping[str, BMPResponseMethod]] = {
    "wetland": {
        "plet_pathway_efficiency": BMPResponseMethod(
            "wetland", "plet_pathway_efficiency", _plet_wetland),
    },
    "grassed": {
        "plet_pathway_efficiency": BMPResponseMethod(
            "grassed", "plet_pathway_efficiency", _plet_grassed),
    },
    "infield": {
        "plet_pathway_efficiency": BMPResponseMethod(
            "infield", "plet_pathway_efficiency", _plet_infield),
    },
}


def resolve_response_method(family: str, identifier: str) -> BMPResponseMethod:
    """Resolve an actual registered response implementation, or fail fast.

    Parameters
    ----------
    family : str
        Physical response family, such as infield, grassed, or wetland.
    identifier : str
        Persistent response implementation identifier registered for that
        physical family.

    Returns
    -------
    BMPResponseMethod
        Registered response descriptor with its physical family, persistent
        identifier, and callable implementation.

    Raises
    ------
    ValueError
        If the family/identifier combination has no registered response
        implementation.
    """
    method = RESPONSE_IMPLEMENTATIONS.get(family, {}).get(identifier)
    if method is None:
        raise ValueError(
            f"Unregistered BMP response method {family}={identifier!r}; "
            f"available: {sorted(RESPONSE_IMPLEMENTATIONS.get(family, {}))}"
        )
    return method
