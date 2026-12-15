"""Apply pathway-specific pollutant reductions from in-field BMPs."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from basin_bmp_sim.science.bmp_response.source_response import _apply_source_response
from basin_bmp_sim.common.logging import log_scope
from basin_bmp_sim.science.annual.state import AnnualResponseState


def _simulate_infield(
    self: Any,
    parcel_idx: int,
    eff_maps: Sequence[Dict[str, float]],
    load_rates: np.ndarray,
    bmp_rec: Dict[str, Any],
    bmp_mass_rate_outputs: Dict[str, np.ndarray],
    *,
    response_state: AnnualResponseState,
    targets_feedlot: bool = False,
) -> None:
    """Apply an in-field BMP to the selected parcel.

    In-field BMPs are treated as covering the whole parcel. The function
    therefore applies each pollutant's pathway-specific effectiveness across
    the full parcel area and updates both the output accumulators and the
    areal load-rate array in place.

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
        Record for the current BMP placement.
    bmp_mass_rate_outputs : dict[str, numpy.ndarray]
        Per-pollutant vectors of treated and signed removed annual mass,
        in kg/yr, updated in place.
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
    with log_scope(label="simulate_infield", logger=self.logger):
        self.logger.verbose("calling _simulate_infield")

        _apply_source_response(
            self, parcel_idx, 1., eff_maps, load_rates, bmp_rec, bmp_mass_rate_outputs,
            response_state=response_state, targets_feedlot=targets_feedlot,
        )
