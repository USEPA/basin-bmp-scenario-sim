"""Scientifically defined pollutant delivery to outlets.

The driver consumes the resulting outlet reductions; it does not recompute
parcel delivery factors or decide which outlets receive BMP benefits.
"""
from __future__ import annotations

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
