"""Track explicit physical eligibility and exhausted sites during sampling.

A site/practice pair can be accepted once. Positive site and practice weights
make eligible pairs selectable; no scientific model state enters these rules.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np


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
