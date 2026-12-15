"""Apply partial-area responses for grassed waterways and filter strips."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from basin_bmp_sim.science.bmp_response.source_response import _apply_source_response
from basin_bmp_sim.common.logging import log_scope
from basin_bmp_sim.domain.placement import (
    BMPDesign, OUTPUT_BUFFER_AREA, OUTPUT_CONTRIBUTING_AREA, OUTPUT_LINEAR_LENGTH, OUTPUT_WIDTH,
)
from basin_bmp_sim.science.annual.state import AnnualResponseState


def _simulate_grassed(
    self: Any,
    parcel_idx: int,
    eff_maps: Sequence[Dict[str, float]],
    load_rates: np.ndarray,
    bmp_rec: Dict[str, Any],
    bmp_mass_rate_outputs: Dict[str, np.ndarray],
    *,
    design: BMPDesign,
    response_state: AnnualResponseState,
    targets_feedlot: bool = False,
) -> None:
    """Apply a grassed waterway or filter strip to the selected parcel.

    Use the treated area fraction in the supplied grassed design to
    compute the treated and removed pollutant loads for the parcel.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context supplying ordered pollutants/pathways, parcel areas
        in hectares, configured load fractions, and the diagnostic logger;
        mutable loads are supplied separately.
    parcel_idx : int
        Index of the parcel receiving the BMP.
    eff_maps : sequence of dict[str, float]
        Effectiveness maps, one per pollutant, keyed by pathway name.
    load_rates : numpy.ndarray
        Areal load-rate array shaped ``(n_parcels, n_pollutants)``, in
        kg/ha/yr, updated in place.
    bmp_rec : dict[str, Any]
        Record for the current BMP placement, updated with buffer metadata.
    bmp_mass_rate_outputs : dict[str, numpy.ndarray]
        Per-pollutant vectors of treated and signed removed annual mass,
        in kg/yr, updated in place.
    design : BMPDesign
        Grassed practice geometry and treated area fraction for this placement.
    response_state : AnnualResponseState
        Mutable response state for the current realization, including pathway
        loads and AFO accounting.
    targets_feedlot : bool
        Whether treatment applies to the direct feedlot source rather than the
        parcel background source.

    Returns
    -------
    None
        Load arrays, pathway response state, and treatment/removal accumulators
        are updated in place.
    """
    with log_scope(label="simulate_grassed", logger=self.logger):
        self.logger.verbose("calling simulate_grassed")

        if design is None:
            raise ValueError("Grassed response requires a physical design")
        if design.family != "grassed":
            raise ValueError(f"Expected grassed design, got {design.family!r}")
        bmp_rec.update(design.record_fields())
        treated_area_fraction = design.treated[0][1]
        parcel_area_ha = float(self.inputs.parcel_area_ha[parcel_idx])
        # Populate the equivalent diagnostics for earlier saved inventories
        # without changing their physical records or redrawing the design.
        bmp_rec[OUTPUT_CONTRIBUTING_AREA] = parcel_area_ha * treated_area_fraction
        bmp_rec.setdefault(OUTPUT_WIDTH, bmp_rec[OUTPUT_BUFFER_AREA] * 10000. / bmp_rec[OUTPUT_LINEAR_LENGTH])
        _apply_source_response(
            self, parcel_idx, treated_area_fraction, eff_maps, load_rates, bmp_rec,
            bmp_mass_rate_outputs, response_state=response_state, targets_feedlot=targets_feedlot,
        )
