"""Mutable pathway and AFO response data for one annual realization."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from basin_bmp_sim.science.afo.direct import DirectSource
from basin_bmp_sim.science.routing.outlet_delivery import NestedOutletLoads


@dataclass
class AFOResponseState:
    """Track feedlot and manure sources as successive BMPs change their loads."""

    feedlot_pathway_rates: np.ndarray | None = None
    manure_pathway_rates: np.ndarray | None = None
    baseline_feedlot_pathway_rates: np.ndarray | None = None
    baseline_manure_pathway_rates: np.ndarray | None = None
    operations: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources_by_parcel: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    direct_by_cell: dict[tuple[int, int, int], list[DirectSource]] = field(default_factory=dict)
    budget_states: list[dict[str, Any]] = field(default_factory=list)
    effects_by_host_cps: dict[tuple[str, int], list[dict[str, Any]]] = field(default_factory=dict)
    effect_records: list[dict[str, Any]] = field(default_factory=list)
    hydrology_cache: dict[int, tuple[float | None, float | None, float | None]] = field(default_factory=dict)


@dataclass
class AnnualResponseState:
    """Current load rates by parcel, pollutant and pathway, including AFO sources."""

    pathway_load_rates: np.ndarray | None = None
    afo: AFOResponseState = field(default_factory=AFOResponseState)
    upstream: NestedOutletLoads = field(default_factory=NestedOutletLoads)
