"""Physical BMP placement and design values shared by generation and science.

These records contain geometry and identifiers, never scientific response draws.
The physical inventory JSON has its own validated public schema in inventory.py.
"""
from __future__ import annotations

from dataclasses import dataclass


# Physical design metadata shared by inventories and annual BMP records.
OUTPUT_LINEAR_LENGTH = "linear_length_m"
OUTPUT_BUFFER_AREA = "buffer_area_ha"
OUTPUT_WIDTH = "width_m"
OUTPUT_CONTRIBUTING_AREA = "contributing_area_ha"
OUTPUT_PORTION_TREATED = "portion_treated"
OUTPUT_WETLAND_AREA = "wetland_area_ha"
OUTPUT_CATCHMENT_RATIO = "catchment_to_wetland_ratio"
OUTPUT_IMPACTED_PIDS = "impacted_pids"


@dataclass(frozen=True)
class PlacementChoice:
    """Selected practice and host, addressed by full-domain index and parcel ID."""

    parcel_index: int
    pid: str
    cps: int



@dataclass(frozen=True)
class BMPDesign:
    """Physical implementation, independent of pollutant model state.

    ``treated`` uses indices into the full hydrologic parcel universe, not
    the BMP-eligible selection sub-universe. ``metadata`` contains existing
    BMP output fields, so model responses do not have to sample or infer them.
    """
    family: str
    metadata: tuple[tuple[str, float | str | None], ...]
    treated: tuple[tuple[int, float], ...]
    cost_quantity_ha: float

    def record_fields(self) -> dict[str, float | str | None]:
        """Return the design metadata as independent record fields.

        Returns
        -------
        dict[str, float | str | None]
            The design metadata as independent record fields.
        """
        return dict(self.metadata)
