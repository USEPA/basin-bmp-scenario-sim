"""Check that one cached scientific draw has one physical specification."""
from __future__ import annotations

import math
from typing import Any, Mapping


class SharedDraws:
    """Compare effective rows within one scientific sampling process."""

    def __init__(self) -> None:
        """Start a fresh registry for an independent cache of shared values."""
        self._rows: dict[tuple[str, str], tuple[dict, str]] = {}

    def check(self, key: tuple[str, str], stats: Mapping[str, Any], source: str) -> None:
        """Reject a shared value defined by incompatible rows.

        Parameters
        ----------
        key : tuple of str
            Variable and group from the sampler's own cache key. Independent
            parcel or cohort draws are ignored.
        stats : mapping
            Effective statistics after alias resolution and unit conversion,
            or a normalized fixed classification.
        source : str
            Row description including the parcel or cohort identity.

        Raises
        ------
        ValueError
            If another row requesting the same draw has different statistics.
        """
        variable, group = key
        if not group.startswith("group:"):
            return
        spec = {name: value for name, value in stats.items() if name != "sample_group"}
        prior = self._rows.get(key)
        if prior is None:
            self._rows[key] = (spec, source)
            return
        first, origin = prior
        # Permit floating-point roundoff from converting equivalent units.
        # No absolute tolerance, so positive spread cannot become zero.
        if first.keys() == spec.keys() and all(
            value == first[name] or (
                not isinstance(value, str) and not isinstance(first[name], str)
                and math.isclose(value, first[name], rel_tol=1e-15, abs_tol=0.)
            )
            for name, value in spec.items()
        ):
            return
        raise ValueError(
            f"Conflicting sample_group {group[6:]!r} for {variable}: "
            f"{origin} specifies {first}, {source} specifies {spec}. "
            "Supply identical statistics in compatible units or use separate groups."
        )
