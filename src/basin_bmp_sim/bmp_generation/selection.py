"""Select physical host/practice pairs from explicit eligibility and weights."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from basin_bmp_sim.domain.placement import PlacementChoice


class BMPEligibilityPool:
    """Track eligible physical pairs and exclude exhausted sites from sampling."""

    def __init__(
        self,
        selection_pids: Sequence[str],
        bmp_cps: Sequence[int],
        bmp_probabilities: Sequence[float],
        parcel_probabilities: Sequence[float],
        *,
        eligible_cps_by_pid: Mapping[str, Iterable[int]],
    ) -> None:
        """Prepare the physical site/practice eligibility state for one realization.

        Parameters
        ----------
        selection_pids : Sequence[str]
            Selectable site identifiers in the original selection-table order.
        bmp_cps : Sequence[int]
            Available practice codes in their configured order.
        bmp_probabilities : Sequence[float]
            Relative practice-selection weights aligned with configured practice
            codes.
        parcel_probabilities : Sequence[float]
            Relative site-selection weights aligned with selection identifiers.
        eligible_cps_by_pid : Mapping[str, Iterable[int]]
            Explicit eligible practice codes for each physical selection site.
        """
        self.selection_pids = tuple(str(pid) for pid in selection_pids)
        self.bmp_cps = tuple(int(cps) for cps in bmp_cps)
        self.bmp_probabilities = np.asarray(bmp_probabilities, dtype=float)
        self.parcel_probabilities = np.asarray(parcel_probabilities, dtype=float)
        if len(self.bmp_probabilities) != len(self.bmp_cps):
            raise ValueError("BMP CPS codes and selection probabilities must align")
        if len(self.parcel_probabilities) != len(self.selection_pids):
            raise ValueError("Parcel IDs and selection probabilities must align")
        self.eligible_cps_by_pid = {
            str(pid): frozenset(codes) for pid, codes in eligible_cps_by_pid.items()
        }
        self.applied_by_pid: dict[str, set[int]] = defaultdict(set)
        self._selection_indices_by_pid: dict[str, list[int]] = defaultdict(list)
        for idx, pid in enumerate(self.selection_pids):
            self._selection_indices_by_pid[pid].append(idx)
        self._active = np.asarray(
            [
                self._parcel_has_selection_weight(idx)
                and bool(self.selectable_indices(pid))
                for idx, pid in enumerate(self.selection_pids)
            ],
            dtype=bool,
        )

    def eligible_indices(self, pid: str) -> list[int]:
        """Indices of CPS codes physically eligible on ``pid``.

        The supplied mapping owns siting constraints. Previously accepted
        pairs are excluded regardless of their remaining probability weights.

        Parameters
        ----------
        pid : str
            Canonical parcel identifier; a host identifies the physical placement
            site.

        Returns
        -------
        list[int]
            Indices of CPS codes physically eligible on ``pid``.
        """
        pid = str(pid)
        applied = self.applied_by_pid[pid]
        return [
            idx for idx, cps in enumerate(self.bmp_cps)
            if cps not in applied
            and cps in self.eligible_cps_by_pid.get(pid, ())
        ]

    def selectable_indices(self, pid: str) -> list[int]:
        """Return eligible practice indices with positive sampling weight.

        A zero weight preserves physical eligibility but excludes sampling;
        such a practice cannot keep an exhausted site active.

        Parameters
        ----------
        pid : str
            Canonical parcel identifier; a host identifies the physical placement
            site.

        Returns
        -------
        list[int]
            Eligible practice indices with positive sampling weight.
        """
        eligible = self.eligible_indices(pid)
        return [idx for idx in eligible if np.isfinite(self.bmp_probabilities[idx])
                and self.bmp_probabilities[idx] > 0.0]

    def _parcel_has_selection_weight(self, selection_index: int) -> bool:
        """Check whether a selectable parcel has usable weight under its policy.

        Parameters
        ----------
        selection_index : int
            Zero-based index into the ordered selection-site arrays.

        Returns
        -------
        bool
            Whether the selection row carries finite positive sampling weight.
        """
        weight = self.parcel_probabilities[selection_index]
        return bool(np.isfinite(weight) and weight > 0.0)

    def active_selection_indices(self) -> np.ndarray:
        """Indices of selectable parcels, in original input-table order.

        Returns
        -------
        np.ndarray
            Indices of selectable parcels, in original input-table order.
        """
        return np.flatnonzero(self._active)

    def select_bmp(self, pid: str, rng: np.random.Generator) -> int:
        """Choose a practice conditional on one selected site's eligibility.

        Parameters
        ----------
        pid : str
            Canonical physical site identifier.
        rng : np.random.Generator
            Generator supplying this inventory's physical selection draws.

        Returns
        -------
        int
            Selected practice code from the site's positive-weight candidates.

        Raises
        ------
        ValueError
            If no selectable practice remains at the supplied site.
        """
        indices = self.selectable_indices(pid)
        if not indices:
            raise ValueError(f"Parcel {pid} has no selectable BMPs")
        probabilities = self.bmp_probabilities[indices]
        probabilities = probabilities / probabilities.sum()
        selected = int(rng.choice(len(indices), p=probabilities))
        return self.bmp_cps[indices[selected]]

    def record_placement(self, pid: str, cps: int) -> None:
        """Consume a parcel/CPS combination after successful implementation.

        Parameters
        ----------
        pid : str
            Canonical parcel identifier; a host identifies the physical placement
            site.
        cps : int
            Conservation practice code identifying the physical or response method.
        """
        pid, cps = str(pid), int(cps)
        if cps not in {self.bmp_cps[i] for i in self.selectable_indices(pid)}:
            raise ValueError(f"CPS {cps} is not selectable on parcel {pid}")
        self.applied_by_pid[pid].add(cps)
        still_active = bool(self.selectable_indices(pid))
        for idx in self._selection_indices_by_pid.get(pid, ()):
            self._active[idx] = self._parcel_has_selection_weight(idx) and still_active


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
