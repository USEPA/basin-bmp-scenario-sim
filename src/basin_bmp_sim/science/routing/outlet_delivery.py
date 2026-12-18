"""Scientifically defined pollutant delivery to outlets.

The driver consumes the resulting outlet reductions; it does not recompute
parcel delivery factors or decide which outlets receive BMP benefits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from basin_bmp_sim.common.columns import (
    COL_SDR_F_TO_S,
    COL_SDR_S_TO_O,
    COL_NDR_F_TO_S,
    COL_NDR_S_TO_O,
)


def _accumulate_delivered_bmp_reductions(
    ctx: Any,
    changes: List[Tuple[int, np.ndarray]],
    cumul: Dict[str, Dict[str, float]],
    *, link_masses: dict[tuple[int, str], np.ndarray] | None = None,
) -> None:
    """Credit each changed parcel's signed mass only to its linked outlets.

    The parcel-level delivery convention applies the two sediment factors for
    TSS and the two nutrient factors for other pollutants. At gauges above a
    wetland, the source's mass can differ from its fully treated mass.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    changes : List[Tuple[int, np.ndarray]]
        Affected parcel indices paired with pollutant mass-reduction vectors in
        kg/yr.
    cumul : Dict[str, Dict[str, float]]
        Mutable pollutant/outlet map accumulating delivered signed reductions
        in kg/yr.
    link_masses : dict, optional
        Source index and outlet ID mapped to the mass vector for that link.
        These replace the source-wide mass on upstream links only.
    """
    link_masses = link_masses or {}
    for idx, parcel_mass in changes:
        pid = str(ctx.inputs.parcel_ids[idx])
        for oid in ctx.inputs.parcel_out_oids[idx]:
            removed_mass_kg = link_masses.get((idx, oid), parcel_mass)
            dr = ctx.inputs.delivery_coeffs[(pid, str(oid))]
            for pol_idx, pol in enumerate(ctx.inputs.pollutants):
                if pol == 'TSS':
                    factor = dr[COL_SDR_F_TO_S] * dr[COL_SDR_S_TO_O]
                else:
                    factor = dr[COL_NDR_F_TO_S] * dr[COL_NDR_S_TO_O]
                cumul[pol][oid] += float(removed_mass_kg[pol_idx]) * factor


@dataclass
class _UpstreamLoad:
    """Eligible pathway rates when a source first bypasses treatment at a gauge.

    A later BMP can affect this gauge even when a downstream wetland has
    removed the entire load. Keep the pre-wetland rates, including applied
    manure, and the fraction remaining after subsequent local treatments.
    Direct feedlot discharge is always taken from the live AFO state.
    """

    background: np.ndarray
    remaining: np.ndarray
    manure: tuple[tuple[str, int, int, float, float], ...]

    @classmethod
    def capture(cls, state, idx):
        """Capture the source just before the first excluded wetland.

        Parameters
        ----------
        state : AnnualResponseState
            Realized parcel pathways and source-specific manure rates.
        idx : int
            Source parcel index in the full hydrologic domain.

        Returns
        -------
        _UpstreamLoad
            Independent pathway state for one source and receiving gauge.
        """
        rates = state.pathway_load_rates[idx].copy()
        afo = state.afo
        if afo.feedlot_pathway_rates is not None:
            rates -= afo.feedlot_pathway_rates[idx]
        # Full-collection rates already include practices preceding this
        # wetland. Collection itself is shared across all receiving gauges.
        manure = tuple(
            (s["op_id"], s["pol_idx"], s["path_idx"], s["full_rate"],
             afo.operations[s["op_id"]]["current_collection"])
            for s in afo.sources_by_parcel.get(idx, ())
        )
        return cls(rates, np.ones_like(rates), manure)

    def mass(self, afo, idx, area_ha):
        """Compute the current mass subject to this source's delivery factors.

        Parameters
        ----------
        afo : AFOResponseState
            Current manure collection fractions and direct feedlot rates.
        idx : int
            Source parcel index.
        area_ha : float
            Source parcel area in hectares.

        Returns
        -------
        numpy.ndarray
            Annual mass by pollutant in kg/yr, before delivery.
        """
        rates = self.background.copy()
        for op, pol, path, full_rate, initial in self.manure:
            rates[pol, path] += full_rate * (afo.operations[op]["current_collection"] - initial)
        rates *= self.remaining
        if afo.feedlot_pathway_rates is not None:
            rates += afo.feedlot_pathway_rates[idx]
        return rates.sum(axis=1) * area_ha


@dataclass
class NestedOutletLoads:
    """Store only source–outlet links that skip at least one wetland."""

    links: dict[int, dict[str, _UpstreamLoad]] = field(default_factory=dict)

    def preserve(self, inputs, state, host, treated):
        """Retain each source's pre-treatment contribution at upstream gauges.

        Parameters
        ----------
        inputs : PreparedAnnualInputs
            Validated parcel links. All outlets of a downstream host also
            receive its upstream sources.
        state : AnnualResponseState
            Current pathway and AFO state before the wetland.
        host : int
            Wetland host parcel index.
        treated : sequence of tuple
            Source parcel indices and treated fractions from the design.
        """
        receiving = set(inputs.parcel_out_oids[host])
        for idx, fraction in treated:
            if fraction == 0:
                continue
            for oid in inputs.parcel_out_oids[idx]:
                if oid not in receiving:
                    gauges = self.links.setdefault(idx, {})
                    if oid not in gauges:
                        gauges[oid] = _UpstreamLoad.capture(state, idx)

    def masses(self, inputs, afo, indices=None):
        """Return pre-delivery masses for the requested upstream links.

        Parameters
        ----------
        inputs : PreparedAnnualInputs
            Parcel areas in hectares.
        afo : AFOResponseState
            Current operation and direct feedlot state.
        indices : iterable of int, optional
            Limit a placement snapshot to affected sources. By default
            include all links with separate upstream state.

        Returns
        -------
        dict
            Mass vectors in kg/yr keyed by source index and outlet ID.
        """
        return {
            (idx, oid): load.mass(afo, idx, float(inputs.parcel_area_ha[idx]))
            for idx in (self.links if indices is None else indices)
            for oid, load in self.links.get(idx, {}).items()
        }
