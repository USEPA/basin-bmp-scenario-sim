"""Select physical host/practice pairs from explicit eligibility and weights."""
from typing import Any, Sequence

import numpy as np

from basin_bmp_sim.bmp_generation.eligibility import BMPEligibilityPool
from basin_bmp_sim.domain.placement import PlacementChoice


def sample_parcel_index(ctx: Any, eligible_indices: Sequence[int]) -> int:
    """Choose a site using weights conditional on the remaining active pool.

    Parameters
    ----------
    ctx : object
        Physical placement state with selection IDs, relative site weights,
        a NumPy random generator and a logger.
    eligible_indices : Sequence[int]
        Selection-table indices with at least one selectable practice.

    Returns
    -------
    int
        Selected index in the physical selection table.

    Raises
    ------
    ValueError
        If no active site remains or its weights have no finite positive sum.
    """
    indices = np.asarray(sorted({int(i) for i in eligible_indices}), dtype=int)
    if len(indices) == 0:
        raise ValueError("Cannot select a parcel: no eligible parcels remain")
    probabilities = np.asarray(ctx.parcel_selection_probs, dtype=float)[indices]
    total = float(probabilities.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Cannot select a parcel: active parcel weights sum to zero")
    idx = int(ctx.rng.choice(indices, p=probabilities / total))
    ctx.logger.verbose(f"selected parcel idx={idx} with pid={ctx.parcel_selection_ids[idx]}")
    return idx


class PhysicalPlacementSelector:
    """Own physical eligibility and stochastic site-first selection state."""

    def __init__(self, ctx, *, eligible_cps_by_pid):
        """Prepare weighted selection from explicit site/practice eligibility.

        Parameters
        ----------
        ctx : object
            Physical placement state with site IDs, index mapping, configured
            practices, relative site/practice weights and random generator.
        eligible_cps_by_pid : mapping of str to iterable of int
            Eligible practice codes for every physical selection site.
        """
        self._pool = BMPEligibilityPool(
            selection_pids=ctx.parcel_selection_ids,
            bmp_cps=ctx.bmp_cps,
            bmp_probabilities=ctx.bmp_selection_probs,
            parcel_probabilities=ctx.parcel_selection_probs,
            eligible_cps_by_pid=eligible_cps_by_pid,
        )

    def next_placement(self, ctx) -> PlacementChoice | None:
        """Choose the next eligible site and practice, or report exhaustion.

        Parameters
        ----------
        ctx : object
            Physical placement state providing IDs, selection index mapping,
            weights, the current random generator and a logger.

        Returns
        -------
        PlacementChoice or None
            Selected source index, site ID and practice code; None when no
            positively weighted eligible pair remains.
        """
        indices = self._pool.active_selection_indices()
        if len(indices) == 0:
            return None
        selection_index = sample_parcel_index(ctx, indices)
        parcel_index = int(ctx.selection_source_idxs[selection_index])
        pid = str(ctx.parcel_ids[parcel_index])
        cps = self._pool.select_bmp(pid, ctx.rng)
        return PlacementChoice(parcel_index, pid, int(cps))

    def mark_applied(self, placement: PlacementChoice) -> None:
        """Consume an accepted site/practice pair after its physical validation.

        Parameters
        ----------
        placement : PlacementChoice
            Accepted placement whose site/practice pair is no longer available.
        """
        self._pool.record_placement(placement.pid, placement.cps)
