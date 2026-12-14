"""Generate physical BMP inventories without any environmental response model.

The strategy is validated once. Each realization owns its RNG and eligibility
state. The exported inventory contains only physical placement and cost data.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np

from basin_bmp_sim.common.logging import log_scope  # installs Logger.verbose
from basin_bmp_sim.common.money import cents_usd, placement_cents, usd_cents
from basin_bmp_sim.common.validation import fields as _fields, integer as _integer, finite, list_value
from basin_bmp_sim.bmp_generation.designs import (
    DESIGN_FAMILIES,
    sample_bmp_design,
)
from basin_bmp_sim.config.keys import (
    CFG_BUFFER_DEPTH_FT,
    CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS,
    DEFAULT_BUFFER_DEPTH_FT,
)
from basin_bmp_sim.domain.placement import OUTPUT_LINEAR_LENGTH, BMPDesign
from basin_bmp_sim.domain.parcel_graph import immediate_upstream_indices, validate_acyclic_downstream_map
from basin_bmp_sim.common.statistics_validation import validate_numeric_stats
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.bmp_generation.selection import PhysicalPlacementSelector
from basin_bmp_sim.common.sampling import (
    _sample_from_stats, _piecewise_quantile_sample, _trunc_normal,
)

from basin_bmp_sim.domain.landscape import landscape_fingerprint, normalize_landscape_id
from basin_bmp_sim.domain.inventory import INVENTORY_SCHEMA_VERSION, validate_inventory, validate_design_dimensions
SEED_POLICY = "numpy-seedsequence-spawn-uint64-v1"


def _number(value, label, *, positive=False):
    """Validate a nonnegative scalar, optionally requiring strict positivity.

    Parameters
    ----------
    value : float
        Physical quantity or stopping threshold that must be finite and
        nonnegative, and optionally strictly positive.
    label : str
        Input/table label included in validation errors and diagnostics.
    positive : bool, optional
        Whether zero is rejected in addition to negative or nonfinite values.

    Returns
    -------
    float
        The finite validated scalar.
    """
    result = finite(value, label, nonnegative=True)
    if positive and result == 0:
        raise ValueError(f"{label}: expected a finite positive number")
    return result


def _rows(value, label, *, empty=False):
    """Validate an input list and its permitted emptiness.

    Parameters
    ----------
    value : list
        Expected sequence of configuration records; actual list type and
        allowed emptiness are validated.
    label : str
        Input/table label included in validation errors and diagnostics.
    empty : bool, optional
        Whether an empty list is permitted.

    Returns
    -------
    list
        The validated input list.
    """
    return list_value(value, label, nonempty=not empty)


def _cost_components(value, cps, family):
    """Validate and normalize additive cost components for a physical practice.

    Parameters
    ----------
    value : list of dict
        Additive cost entries, each containing ``unit`` and canonical
        ``statistics`` fields.
    cps : int or str
        Conservation practice code identifying the physical or response method.
    family : str
        Physical design family used to reject unsupported length-based costs;
        required, not an optional selector.

    Returns
    -------
    tuple
        Ordered ``(canonical unit, statistics)`` cost components.
    """
    result = []
    for row in _rows(value, "cost_components", empty=True):
        _fields(row, {"unit", "statistics"}, set(), "cost component")
        unit = row["unit"]
        if unit not in ("usd/ha", "usd/project", "usd/m"):
            raise ValueError("cost unit must be usd/ha, usd/project or usd/m")
        if unit == "usd/m" and family not in {"grassed", "feature"}:
            raise ValueError("usd/m requires a grassed or feature practice with a realized design length")
        raw = row["statistics"]
        keys = {"value", "mean", "sd", "min", "max"} | {f"p{i}" for i in range(1, 100)}
        _fields(raw, set(), keys, "cost statistics")
        stats = {key: _number(val, f"cost {key}") for key, val in raw.items()}
        validate_numeric_stats(stats, f"CPS {cps} cost")
        result.append((unit, stats))
    return tuple(result)


class _PlacementState(SimpleNamespace):
    _sample_from_stats = _sample_from_stats
    _piecewise_quantile_sample = _piecewise_quantile_sample
    _trunc_normal = _trunc_normal


class BMPStrategy:
    """Validated parcel/practice strategy; no pollutant or model inputs required.

    Input schema is documented in docs/standalone_generation.md. A strategy can
    generate multiple inventories without changing its prepared domain.
    """

    def __init__(self, config: dict, logger=None):
        """Validate and prepare a reusable model-independent inventory strategy.

        Parameters
        ----------
        config : dict
            Physical strategy configuration with parcel/feature choices, practices,
            design/cost assumptions, selection policy, and stopping controls; paths
            are resolved relative to the supplied base when external assets are
            allowed.
        logger : logging.Logger
            Logger receiving validation, preparation, or realization diagnostics;
            framework loggers also support the verbose level.
        """
        _fields(config, {"schema_version", "base_seed", "n_realizations", "max_placements", "parcels", "practices"},
                {"budget_usd", "buffer_depth_ft", "deterministic_design", "complete_landscape", "features"}, "standalone strategy")
        if _integer(config["schema_version"], "schema_version") != INVENTORY_SCHEMA_VERSION:
            raise ValueError("Unsupported standalone strategy schema version")
        self.base_seed = _integer(config["base_seed"], "base_seed", high=2**64-1)
        self.n_realizations = _integer(config["n_realizations"], "n_realizations", low=1)
        self.max_placements = _integer(config["max_placements"], "max_placements")
        self._budget_cents = (usd_cents(_number(config["budget_usd"], "budget_usd"))
                              if "budget_usd" in config else None)
        deterministic = config.get("deterministic_design", False)
        if type(deterministic) is not bool:
            raise ValueError("deterministic_design must be boolean")
        self._cfg = {CFG_BUFFER_DEPTH_FT: _number(config.get("buffer_depth_ft", DEFAULT_BUFFER_DEPTH_FT), "buffer_depth_ft", positive=True),
                     CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS: deterministic}
        self.logger = logger or logging.getLogger(__name__)
        self._cps, weights, self._costs, self._families = [], [], {}, {}
        for row in _rows(config["practices"], "practices"):
            _fields(row, {"cps", "weight"}, {"cost_components", "design_family"}, "practice")
            cps = _integer(row["cps"], "cps", low=1)
            if cps in self._costs:
                raise ValueError(f"Duplicate CPS {cps}")
            family = row.get("design_family", design_family(cps))
            if not isinstance(family, str) or family not in DESIGN_FAMILIES | {"feature"}:
                raise ValueError(f"CPS {cps}: unknown physical design_family {family!r}")
            self._families[cps] = family
            self._cps.append(cps)
            weights.append(_number(row["weight"], "practice weight"))
            self._costs[cps] = (_cost_components(row["cost_components"], cps, family) if "cost_components" in row else None)
        self._bmp_weights = np.array(weights, dtype=float)
        if not math.isfinite(sum(weights)):
            raise ValueError("Practice weight sum must be finite")
        self._ids, self._areas, self._perims, parcel_weights = [], [], [], []
        self._eligible, downstream = {}, {}
        wetland = "wetland" in self._families.values()
        for row in _rows(config["parcels"], "parcels"):
            _fields(row, {"pid", "area_ha", "perim_m", "weight", "eligible_cps"}, {"downstream_pid"}, "parcel")
            pid = normalize_landscape_id(row["pid"])
            if pid in downstream:
                raise ValueError(f"Duplicate parcel ID {pid}")
            if wetland and "downstream_pid" not in row:
                raise ValueError("Wetland designs require explicit downstream_pid for every parcel (null for terminal parcels)")
            downstream[pid] = None if row.get("downstream_pid") is None else normalize_landscape_id(row["downstream_pid"], "downstream_pid")
            self._ids.append(pid)
            self._areas.append(_number(row["area_ha"], "area_ha", positive=True))
            self._perims.append(_number(row["perim_m"], "perim_m", positive=True))
            parcel_weights.append(_number(row["weight"], "parcel weight"))
            eligible = [_integer(v, "eligible_cps", low=1) for v in _rows(row["eligible_cps"], "eligible_cps", empty=True)]
            if len(set(eligible)) != len(eligible) or set(eligible) - self._costs.keys():
                raise ValueError(f"Parcel {pid}: duplicate or unknown eligible CPS")
            if any(self._families[c] == "feature" for c in eligible):
                raise ValueError("Feature practices must be eligible on features, not parcels")
            self._eligible[pid] = frozenset(eligible)
        self.complete_landscape = config.get("complete_landscape", False)
        if type(self.complete_landscape) is not bool:
            raise ValueError("complete_landscape must be boolean")
        if self.complete_landscape and any("downstream_pid" not in row for row in config["parcels"]):
            raise ValueError("complete_landscape requires explicit downstream_pid for every parcel")
        validate_acyclic_downstream_map(downstream)
        self.landscape_sha256 = landscape_fingerprint(self._ids, self._areas, self._perims, downstream)
        index = {pid: i for i, pid in enumerate(self._ids)}
        self._up = immediate_upstream_indices(downstream, index)
        # Selection units are separate from the hydrologic parcel universe.
        # Features use their own IDs/weights, but retain their host parcel ID.
        self._features = []
        feature_ids = set()
        for row in _rows(config.get("features", []), "features", empty=True):
            _fields(row, {"feature_id", "pid", "weight", "eligible_cps"}, {"area_ha", "length_m"}, "feature")
            fid = normalize_landscape_id(row["feature_id"], "feature_id")
            pid = normalize_landscape_id(row["pid"])
            if fid in feature_ids or pid not in index:
                raise ValueError("Duplicate feature ID or unknown feature host parcel")
            feature_ids.add(fid)
            dims = {k: _number(row[k], k, positive=True) for k in ("area_ha", "length_m") if k in row}
            if not dims or dims.get("area_ha", 0.) > self._areas[index[pid]] + 1e-9:
                raise ValueError("Feature requires positive dimensions within host area")
            codes = [_integer(c, "feature eligible_cps", low=1) for c in _rows(row["eligible_cps"], "feature eligible_cps", empty=True)]
            if len(set(codes)) != len(codes) or any(self._families.get(c) != "feature" for c in codes):
                raise ValueError("Feature eligibility requires unique feature design practices")
            for c in codes:
                for unit, _ in self._costs[c] or ():
                    if (unit == "usd/ha" and "area_ha" not in dims) or (unit == "usd/m" and "length_m" not in dims):
                        raise ValueError("Feature cost requires the corresponding physical dimension")
            self._features.append((fid, index[pid], dims, frozenset(codes)))
            parcel_weights.append(_number(row["weight"], "feature weight"))
        self._parcel_weights = np.array(parcel_weights, dtype=float)
        if not math.isfinite(sum(parcel_weights)):
            raise ValueError("Parcel weight sum must be finite")
        if self._budget_cents is not None:
            positive_codes = {cps for cps, weight in zip(self._cps, weights) if weight > 0}
            selectable = {cps for pid, weight in zip(self._ids, parcel_weights) if weight > 0
                          for cps in self._eligible[pid] if cps in positive_codes}
            selectable.update(c for j, (_, _, _, codes) in enumerate(self._features, len(self._ids))
                              if parcel_weights[j] > 0 for c in codes if c in positive_codes)
            if any(self._costs[cps] is None for cps in selectable):
                raise ValueError("Budget requires cost_components for every selectable practice")

    @property
    def budget(self) -> float | None:
        """Return the effective spending limit in dollars.

        Returns
        -------
        float or None
            Generation budget rounded to cents, or no spending limit.
        """
        return cents_usd(self._budget_cents) if self._budget_cents is not None else None

    def worker_seeds(self):
        """Stable independent child seeds, in realization order.

        Returns
        -------
        generator of int
            Unsigned 64-bit child seeds yielded in realization order.
        """
        return (self.worker_seed(i) for i in range(1, self.n_realizations + 1))

    def worker_seed(self, realization_id):
        """Address a child directly, without allocating all SeedSequence children.

        Parameters
        ----------
        realization_id : int
            One-based realization identifier used in outputs or reproducible random
            streams.

        Returns
        -------
        int
            Unsigned 64-bit child seed for the addressed realization.
        """
        _integer(realization_id, "realization_id", 1, self.n_realizations)
        child = np.random.SeedSequence(self.base_seed, spawn_key=(realization_id - 1,))
        return int(child.generate_state(1, dtype=np.uint64)[0])

    def generate(self, realization_id: int, seed: int) -> dict:
        """Generate one inventory, with no model response or RNG exchange.

        Parameters
        ----------
        realization_id : int
            One-based realization identifier used in outputs or reproducible random
            streams.
        seed : int
            Unsigned 64-bit seed for reproducible initialization of the
            realization.

        Returns
        -------
        dict
            A version-1 physical inventory with placement records, total cost, and
            stopping reason.
        """
        _integer(realization_id, "realization_id", low=1)
        _integer(seed, "seed", high=2**64-1)
        physical_seed, cost_seed = np.random.SeedSequence(seed).spawn(2)
        cost_state = _PlacementState(rng=np.random.default_rng(cost_seed))
        ctx = _PlacementState(
            cfg=self._cfg, logger=self.logger, rng=np.random.default_rng(physical_seed),
            parcel_ids=self._ids, parcel_area_ha=self._areas, parcel_perim_m=self._perims,
            parcel_up_idxs=self._up, parcel_selection_ids=self._ids,
            parcel_selection_probs=self._parcel_weights, selection_source_idxs=range(len(self._ids)),
            bmp_cps=self._cps, bmp_selection_probs=self._bmp_weights,
        )
        # Use the shared parcel-first selector over physical implementation sites.
        # With no features this is exactly the original selection universe.
        selection = ctx
        eligible = self._eligible
        if self._features:
            site_ids = [str(i) for i in range(len(self._ids) + len(self._features))]
            eligible = {site_ids[i]: self._eligible[pid] for i, pid in enumerate(self._ids)}
            eligible.update({site_ids[i]: f[3] for i, f in enumerate(self._features, len(self._ids))})
            selection = _PlacementState(**vars(ctx))
            selection.parcel_ids = selection.parcel_selection_ids = site_ids
            selection.selection_source_idxs = range(len(site_ids))
        selector = PhysicalPlacementSelector(selection, eligible_cps_by_pid=eligible)
        placements = []
        total_cents = 0
        all_costed = True
        reason = "placement_limit"
        with log_scope("standalone_inventory", self.logger):
            for _ in range(self.max_placements):
                choice = selector.next_placement(selection)
                if choice is None:
                    reason = "eligibility_exhausted"
                    break
                feature_id = None
                host = choice.parcel_index
                if host >= len(self._ids):
                    feature_id, host, dimensions, _ = self._features[host - len(self._ids)]
                    design = BMPDesign("feature", tuple(dimensions.items()), (), dimensions.get("area_ha", 0.))
                else:
                    design = sample_bmp_design(ctx, host, choice.cps, family=self._families[choice.cps])
                components = self._costs[choice.cps]
                cost = None
                if components is not None:
                    quantities = {"usd/ha": design.cost_quantity_ha, "usd/project": 1.0,
                                  "usd/m": design.record_fields().get("length_m" if feature_id is not None else OUTPUT_LINEAR_LENGTH)}
                    cents = placement_cents(
                        (cost_state._sample_from_stats(stats, kind="nonnegative"), quantities[unit])
                        for unit, stats in components
                    )
                    cost = cents_usd(cents)
                    if self._budget_cents is not None and total_cents + cents > self._budget_cents:
                        reason = "budget_limit"
                        break
                    total_cents += cents
                else:
                    all_costed = False
                validate_design_dimensions(design.family, design.record_fields(), design.cost_quantity_ha,
                                           host, design.treated, self._ids,
                                           self._areas, self._perims, self._up)
                selector.mark_applied(choice)
                placements.append({
                    "placement_id": len(placements) + 1, "pid": self._ids[host], "cps": choice.cps,
                    **({"feature_id": feature_id} if feature_id is not None else {}),
                    "design": {"family": design.family, "metadata": design.record_fields(),
                               "cost_quantity_ha": design.cost_quantity_ha,
                               "treated": [{"pid": self._ids[i], "fraction": fraction}
                                           for i, fraction in design.treated]},
                    "cost_usd": cost,
                })
        inventory = {"schema_version": INVENTORY_SCHEMA_VERSION, "kind": "bmp_inventory",
                "realization_id": realization_id, "seed": seed, "stop_reason": reason,
                "bmp_count": len(placements), "total_cost_usd": cents_usd(total_cents) if all_costed else None,
                "placements": placements}
        if self.complete_landscape:
            inventory["landscape_sha256"] = self.landscape_sha256
        validate_inventory(inventory)
        return inventory
