"""Physical BMP inventory contract, shared by generation and evaluation."""
from __future__ import annotations

import json
import math
import re

from basin_bmp_sim.common.money import usd_cents
from basin_bmp_sim.common.validation import fields, finite, integer, list_value, text
from basin_bmp_sim.domain.parcel_graph import iter_full_upstream_by_distance
from basin_bmp_sim.domain.placement import (
    OUTPUT_BUFFER_AREA,
    OUTPUT_CONTRIBUTING_AREA,
    OUTPUT_WIDTH,
    OUTPUT_CATCHMENT_RATIO,
    OUTPUT_IMPACTED_PIDS,
    OUTPUT_LINEAR_LENGTH,
    OUTPUT_PORTION_TREATED,
    OUTPUT_WETLAND_AREA,
)

INVENTORY_SCHEMA_VERSION = 1


def validate_inventory(inventory: dict) -> None:
    """Validate the physical inventory v1 exchange (not scientific suitability).

    Built-in design families have common physical invariants. Custom design
    semantics and landscape-dependent dimensions remain evaluator-owned.

    Parameters
    ----------
    inventory : dict
        Validated version-1 physical inventory containing the ordered BMP
        placements.
    """
    fields(inventory, {"schema_version", "kind", "realization_id", "seed", "stop_reason",
                       "bmp_count", "total_cost_usd", "placements"}, {"landscape_sha256"}, "inventory")
    if "landscape_sha256" in inventory and not re.fullmatch(r"[0-9a-f]{64}", text(inventory["landscape_sha256"], "landscape_sha256")):
        raise ValueError("Invalid landscape_sha256")
    if integer(inventory["schema_version"], "inventory schema") != INVENTORY_SCHEMA_VERSION or inventory["kind"] != "bmp_inventory":
        raise ValueError("Expected physical BMP inventory schema v1")
    integer(inventory["realization_id"], "realization_id", 1)
    integer(inventory["seed"], "inventory seed", high=2**64-1)
    if inventory["stop_reason"] not in ("placement_limit", "eligibility_exhausted", "budget_limit"):
        raise ValueError("Unknown inventory stop_reason")
    placements = list_value(inventory["placements"], "placements")
    if integer(inventory["bmp_count"], "bmp_count") != len(placements):
        raise ValueError("bmp_count does not match placements")
    pairs, costs, features = set(), [], {}
    for index, placement in enumerate(placements, 1):
        fields(placement, {"placement_id", "pid", "cps", "cost_usd", "design"}, {"feature_id"}, "placement")
        if integer(placement["placement_id"], "placement_id", 1) != index:
            raise ValueError("placement_id must follow inventory order")
        pair = (text(placement["pid"], "pid"), integer(placement["cps"], "cps", 1))
        feature_id = placement.get("feature_id")
        if "feature_id" in placement:
            text(feature_id, "feature_id")
        pair += (feature_id,)
        if pair in pairs:
            raise ValueError("Duplicate parcel/CPS placement")
        pairs.add(pair)
        cost = placement["cost_usd"]
        costs.append(None if cost is None else finite(cost, "cost_usd", nonnegative=True))
        design = fields(placement["design"], {"family", "metadata", "cost_quantity_ha", "treated"}, set(), "design")
        text(design["family"], "design family")
        if not isinstance(design["metadata"], dict):
            raise ValueError("design metadata must be a mapping")
        finite(design["cost_quantity_ha"], "cost_quantity_ha", nonnegative=True)
        seen = set()
        for treatment in list_value(design["treated"], "treated"):
            fields(treatment, {"pid", "fraction"}, set(), "treatment")
            pid = text(treatment["pid"], "treated pid")
            fraction = finite(treatment["fraction"], "treated fraction", nonnegative=True)
            if pid in seen or fraction > 1:
                raise ValueError("Duplicate treated parcel or fraction outside [0, 1]")
            seen.add(pid)
        if (design["family"] == "feature") != (feature_id is not None):
            raise ValueError("Feature designs require feature_id and vice versa")
        validate_builtin_design(placement["pid"], design)
        if feature_id is not None:
            signature = (placement["pid"], design["metadata"])
            if features.setdefault(feature_id, signature) != signature:
                raise ValueError("Feature identity must have consistent host and dimensions")
    total = inventory["total_cost_usd"]
    if any(cost is None for cost in costs):
        if total is not None:
            raise ValueError("Inventory with unknown placement costs must have unknown total cost")
    else:
        booked = sum(usd_cents(cost) for cost in costs)
        if total is None:
            raise ValueError("Inventory total cost does not match placements")
        declared = finite(total, "total_cost_usd", nonnegative=True)
        if usd_cents(declared) != booked:
            # Older generators used repeated float additions. Python's
            # built-in sum can differ from that saved sequence on 3.12+.
            legacy = 0.
            for cost in costs:
                legacy += cost
            if declared != legacy and not math.isclose(declared, sum(costs), rel_tol=0., abs_tol=1e-9):
                raise ValueError("Inventory total cost does not match placements")
    # Reject non-JSON metadata and nonfinite quantities before invoking a model.
    try:
        json.dumps(inventory, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Inventory must contain finite JSON data") from exc


def validate_builtin_design(host_pid, design):
    """Shared local invariants for generated and imported built-in designs.

    Parameters
    ----------
    host_pid : str
        Canonical parcel identifier; a host identifies the physical placement
        site.
    design : BMPDesign
        Realized physical design, with treatment fractions, geometry metadata,
        and cost quantity.
    """
    family = design["family"]
    if family == "feature":
        meta = fields(design["metadata"], set(), {"area_ha", "length_m"}, "feature dimensions")
        if not meta or any(finite(value, key, nonnegative=True) <= 0 for key, value in meta.items()):
            raise ValueError("Feature requires positive area_ha and/or length_m")
        if design["treated"] or not math.isclose(design["cost_quantity_ha"], meta.get("area_ha", 0.), rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError("Feature design must not imply parcel treatment; area cost quantity must match feature area")
        return
    if family not in {"infield", "grassed", "wetland"}:
        return
    treated, meta, quantity = design["treated"], design["metadata"], design["cost_quantity_ha"]
    if not treated or treated[0]["pid"] != host_pid or treated[0]["fraction"] <= 0:
        raise ValueError("Built-in design must treat its host first with positive fraction")
    def agrees(a, b):
        """Compare physical dimensions using relative and absolute tolerances.

        Parameters
        ----------
        a : float
            Numeric quantity compared using the shared physical-design tolerance.
        b : float
            Numeric quantity compared using the shared physical-design tolerance.

        Returns
        -------
        bool
            Whether both physical quantities agree within the design tolerance.
        """
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)
    if family == "infield":
        fields(meta, set(), set(), "infield metadata")
        if len(treated) != 1 or treated[0]["fraction"] != 1 or quantity <= 0:
            raise ValueError("Infield design requires positive host area and full host treatment")
    elif family == "grassed":
        fields(meta, {OUTPUT_LINEAR_LENGTH, OUTPUT_BUFFER_AREA, OUTPUT_PORTION_TREATED},
               {OUTPUT_WIDTH, OUTPUT_CONTRIBUTING_AREA}, "grassed metadata")
        length = finite(meta[OUTPUT_LINEAR_LENGTH], "buffer length", nonnegative=True)
        area = finite(meta[OUTPUT_BUFFER_AREA], "buffer area", nonnegative=True)
        fraction = finite(meta[OUTPUT_PORTION_TREATED], "portion treated", nonnegative=True)
        if (length <= 0 or area <= 0 or quantity <= 0 or len(treated) != 1
                or not agrees(fraction, treated[0]["fraction"])
                or not math.isclose(quantity, area, rel_tol=1e-10)):
            raise ValueError("Grassed design requires positive length and area and consistent treatment fraction and cost quantity")
        # Version 1 designs can omit width and contributing area. Validate
        # the explicit values when present, including on imported designs.
        if OUTPUT_WIDTH in meta:
            width = finite(meta[OUTPUT_WIDTH], OUTPUT_WIDTH, nonnegative=True)
            if not math.isclose(length * width / 10000., area, rel_tol=1e-10):
                raise ValueError("Grassed footprint must equal length times width in hectares")
        if OUTPUT_CONTRIBUTING_AREA in meta:
            if finite(meta[OUTPUT_CONTRIBUTING_AREA], OUTPUT_CONTRIBUTING_AREA, nonnegative=True) <= 0:
                raise ValueError("Grassed contributing area must be positive")
    else:
        fields(meta, {OUTPUT_WETLAND_AREA, OUTPUT_CATCHMENT_RATIO, OUTPUT_IMPACTED_PIDS}, set(), "wetland metadata")
        area = finite(meta[OUTPUT_WETLAND_AREA], "wetland area", nonnegative=True)
        finite(meta[OUTPUT_CATCHMENT_RATIO], "catchment ratio", nonnegative=True)
        ids = [t["pid"] for t in treated]
        if (area <= 0 or quantity <= 0 or not agrees(area, quantity)
                or meta[OUTPUT_IMPACTED_PIDS] != (",".join(ids) if len(ids) > 1 else "")):
            raise ValueError("Wetland design area, cost quantity or impacted parcels are inconsistent")


def validate_grassed_footprint(pid, length_m, footprint_ha, quantity_ha, area_ha, perimeter_m):
    """Check necessary host limits before pricing or using a grassed design.

    Parameters
    ----------
    pid : str
        Host parcel identifier.
    length_m : float
        Proposed length along the parcel, in metres.
    footprint_ha : float
        Physical installation area in hectares.
    quantity_ha : float
        Area used to price the installation, in hectares.
    area_ha : float
        Total host area in hectares, independent of the contributing fraction.
    perimeter_m : float
        Host perimeter in metres.
    """
    if not all(math.isfinite(x) and x > 0 for x in (length_m, footprint_ha, quantity_ha)):
        raise ValueError(f"Grassed design on parcel {pid} requires positive finite dimensions")
    if length_m > perimeter_m + 4 * math.ulp(perimeter_m):
        raise ValueError(f"Grassed inventory geometry exceeds host perimeter on parcel {pid}")
    if max(footprint_ha, quantity_ha) > area_ha + 4 * math.ulp(area_ha):
        raise ValueError(
            f"Grassed footprint or cost quantity exceeds host area on parcel {pid}: "
            f"footprint {footprint_ha * 10000:g} m², cost area {quantity_ha * 10000:g} m², "
            f"host {area_ha * 10000:g} m². Revise the design or parcel eligibility."
        )
    if not math.isclose(footprint_ha, quantity_ha, rel_tol=1e-10):
        raise ValueError("Grassed cost quantity must match the installed footprint")
    # A straight cross-section cannot span more than half the perimeter.
    if footprint_ha * 10000. / length_m > perimeter_m / 2 + 4 * math.ulp(perimeter_m):
        raise ValueError(f"Grassed width exceeds half the host perimeter on parcel {pid}")


def validate_design_dimensions(family, meta, quantity, host, treated, ids, areas, perimeters, upstream):
    """Check a locally valid design against the prepared physical landscape.

    Parameters
    ----------
    family : str, optional
        Physical design family selecting infield, grassed, wetland, or
        supported feature semantics.
    meta : dict
        Physical design metadata with dimensions and family-specific treatment
        descriptors.
    quantity : float
        Serialized physical design cost quantity in hectares; checked against
        the corresponding design area/footprint.
    host : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    treated : sequence of tuple
        Parcel indices paired with their treated fractions, with the host
        first.
    ids : sequence of str
        Parcel identifiers in the order used by the corresponding arrays.
    areas : sequence of float
        Parcel areas in hectares, aligned with parcel identifiers.
    perimeters : sequence of float
        Parcel perimeters in meters, aligned with parcel identifiers.
    upstream : sequence of sequence of int
        Immediate upstream parcel indices for each parcel in model order.
    """
    area = float(areas[host])
    def agrees(a, b):
        """Compare physical dimensions using relative and absolute tolerances.

        Parameters
        ----------
        a : float
            Numeric quantity compared using the shared physical-design tolerance.
        b : float
            Numeric quantity compared using the shared physical-design tolerance.

        Returns
        -------
        bool
            Whether both physical quantities agree within the design tolerance.
        """
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)
    if family == "infield":
        if not agrees(quantity, area):
            raise ValueError("Infield inventory must treat the entire host area")
    elif family == "grassed":
        validate_grassed_footprint(
            ids[host], float(meta[OUTPUT_LINEAR_LENGTH]), float(meta[OUTPUT_BUFFER_AREA]),
            float(quantity), area, float(perimeters[host]),
        )
        if OUTPUT_CONTRIBUTING_AREA in meta and not math.isclose(
            meta[OUTPUT_CONTRIBUTING_AREA], area * treated[0][1], rel_tol=1e-10,
        ):
            raise ValueError("Grassed contributing area must match host area times the treated fraction")
    elif family == "wetland":
        wet_area = float(meta[OUTPUT_WETLAND_AREA])
        ratio = float(meta[OUTPUT_CATCHMENT_RATIO])
        total_area = sum(float(areas[i]) * f for i, f in treated)
        catchment = set(iter_full_upstream_by_distance(host, upstream, ids)) if len(treated) > 1 else set()
        if (wet_area > area * treated[0][1] + 1e-9
                or not agrees(total_area, wet_area * (1 + ratio))
                or any(i not in catchment for i, _ in treated[1:])):
            raise ValueError("Wetland inventory geometry or upstream treatment is inconsistent with the landscape")
