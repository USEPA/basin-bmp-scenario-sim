"""Scientific response inputs and mass-rate fields for one physical BMP.

Response inputs have no economic value and are not serialized as a physical
inventory or a completed evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

from basin_bmp_sim.domain.placement import BMPDesign, PlacementChoice


# Keys for in-memory arrays of treated and removed pollutant mass per year.
OUTPUT_TREATED = "treated"
OUTPUT_REMOVED = "removed"


@dataclass(frozen=True)
class BMPResponseInputs:
    """Fixed physical design and sampled scientific response inputs for one BMP."""

    choice: PlacementChoice
    design: BMPDesign
    efficiency_by_pollutant: tuple[tuple[tuple[str, float], ...], ...]
    failed: bool
    recovery_effect_scale: float

    def efficiency_maps(self) -> list[dict[str, float]]:
        """Copy the immutable response-efficiency tuples into pathway mappings.

        Returns
        -------
        list of dict of str to float
            Fresh mutable pathway-efficiency mappings in pollutant order; changing
            these mappings does not change the stored immutable response tuples.
        """
        return [dict(row) for row in self.efficiency_by_pollutant]
