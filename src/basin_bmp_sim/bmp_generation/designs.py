"""Model-independent physical BMP placement designs.

Physical geometry, connectivity, configuration and the supplied stochastic
sampler determine the installation footprint and contributing area.
"""
from __future__ import annotations

from basin_bmp_sim.domain.placement import (
    BMPDesign,
    OUTPUT_BUFFER_AREA,
    OUTPUT_CONTRIBUTING_AREA,
    OUTPUT_WIDTH,
    OUTPUT_CATCHMENT_RATIO,
    OUTPUT_IMPACTED_PIDS,
    OUTPUT_LINEAR_LENGTH,
    OUTPUT_PORTION_TREATED,
    OUTPUT_WETLAND_AREA,
)
from typing import Any

from basin_bmp_sim.domain.inventory import validate_grassed_footprint
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.common.units import FT_TO_M
from basin_bmp_sim.config.keys import CFG_BUFFER_DEPTH_FT, CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS
from basin_bmp_sim.domain.parcel_graph import iter_full_upstream_by_distance


WETLAND_AREA_HA_STATS = {"min": 0.1, "p25": 0.4, "p50": 0.81, "p75": 2.0, "max": 4.0}
WETLAND_CATCHMENT_RATIO_STATS = {"min": 1.0, "p25": 2.0, "p50": 5.0, "p75": 10.0, "max": 100.0}
GRASSED_WATERWAY_PERIMETER_FRACTION_STATS = {"min": 0.1, "max": 0.3, "mean": 0.2}
GRASSED_WATERWAY_TREATED_FRACTION_STATS = {"min": 0.2, "max": 0.4, "mean": 0.3}

DESIGN_FAMILIES = frozenset({"infield", "grassed", "wetland"})


def sample_bmp_design(ctx: Any, parcel_idx: int, cps: int, *, family: str | None = None) -> BMPDesign:
    """Construct one physical design using the configured geometry assumptions.

    Design sampling uses only physical state and its random stream. Scientific
    loading, efficiency and failure draws occur later during evaluation.

    Parameters
    ----------
    ctx : object
        Placement context providing ordered site/practice candidates,
        eligibility, physical dimensions, configuration, RNG, and selection
        cursors; scientific loads are not required.
    parcel_idx : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    cps : int
        Conservation practice code identifying the physical or response method.
    family : str | None
        Physical design family selecting infield, grassed, wetland, or
        supported feature semantics.

    Returns
    -------
    BMPDesign
        Realized immutable design containing physical metadata, treated parcel
        fractions, and the cost quantity in hectares.
    """
    family = design_family(cps) if family is None else family
    if family not in DESIGN_FAMILIES:
        raise ValueError(f"Unknown physical design family: {family!r}")
    area_field_ha = float(ctx.parcel_area_ha[parcel_idx])
    deterministic = ctx.cfg.get(CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS, False)

    if family == "wetland":
        if deterministic:
            wet_area = 0.20 * area_field_ha
        else:
            wet_area_stats = WETLAND_AREA_HA_STATS.copy()
            wet_area = ctx._sample_from_stats(stats=wet_area_stats, kind=None)
            wet_area = min(wet_area, area_field_ha)
        ctx.logger.verbose(
            f"selected wetland area of {wet_area:.2f} ha in parcel idx={parcel_idx} of area={area_field_ha:.2f} ha"
        )
        if deterministic:
            cat_ratio = 4.0
        else:
            ratio_stats = WETLAND_CATCHMENT_RATIO_STATS.copy()
            cat_ratio = float(ctx._sample_from_stats(stats=ratio_stats, kind=None))

        impacted_idxs = [parcel_idx]
        impacted_area_ha = area_field_ha if deterministic else wet_area * (1.0 + cat_ratio)
        total_available_ha = float(ctx.parcel_area_ha[parcel_idx])
        for up_idx in iter_full_upstream_by_distance(parcel_idx, ctx.parcel_up_idxs, ctx.parcel_ids):
            if total_available_ha >= impacted_area_ha:
                break
            if up_idx not in impacted_idxs:
                impacted_idxs.append(up_idx)
                total_available_ha += float(ctx.parcel_area_ha[up_idx])
                ctx.logger.verbose(
                    f"added upgradient parcel (pid={ctx.parcel_ids[up_idx]}) with area "
                    f"{ctx.parcel_area_ha[up_idx]:.2f} ha to wetland-impacted parcels"
                )
                if total_available_ha >= impacted_area_ha:
                    break

        if impacted_area_ha > total_available_ha:
            ctx.logger.verbose(
                f"total available upgradient area ({total_available_ha:.2f} ha) < impacted area "
                f"(wetland+catchment) ({impacted_area_ha:.2f} ha)"
            )
            impacted_area_ha = total_available_ha
            cat_ratio = (impacted_area_ha - wet_area) / max(wet_area, 1e-9)
            ctx.logger.verbose(
                f"reduced impacted area to {impacted_area_ha:.2f} ha and catchment ratio to {cat_ratio:.2f}"
            )
        remaining = impacted_area_ha
        treated = []
        for p_idx in impacted_idxs:
            parcel_area_ha = float(ctx.parcel_area_ha[p_idx])
            if remaining <= 0:
                fraction = 0.0
            elif remaining < parcel_area_ha:
                fraction = remaining / parcel_area_ha
            else:
                fraction = 1.0
            treated.append((int(p_idx), float(fraction)))
            remaining -= parcel_area_ha
        return BMPDesign(
            family="wetland",
            metadata=((OUTPUT_WETLAND_AREA, float(wet_area)),
                      (OUTPUT_CATCHMENT_RATIO, float(cat_ratio)),
                      (OUTPUT_IMPACTED_PIDS, ",".join(
                          [ctx.parcel_ids[idx] for idx in impacted_idxs]
                          if len(impacted_idxs) > 1 else []))),
            treated=tuple(treated), cost_quantity_ha=float(wet_area),
        )

    if family == "grassed":
        perim_m = float(ctx.parcel_perim_m[parcel_idx])
        if deterministic:
            perim_frac = 0.25
        else:
            frac_stats = GRASSED_WATERWAY_PERIMETER_FRACTION_STATS.copy()
            perim_frac = ctx._sample_from_stats(stats=frac_stats, kind=None)
        length_m = perim_m * perim_frac
        ctx.logger.verbose(
            f"grassed practice length={length_m:.2f} m from fraction={perim_frac:.2f} of perimeter={perim_m:.2f} m"
        )
        depth_ft = float(ctx.cfg[CFG_BUFFER_DEPTH_FT])
        depth_m = depth_ft * FT_TO_M
        area_ha = (length_m * depth_m) / 10000.0
        validate_grassed_footprint(ctx.parcel_ids[parcel_idx], length_m, area_ha, area_ha,
                                   area_field_ha, perim_m)
        ctx.logger.verbose(
            f"grassed practice width={depth_ft:.2f} ft ({depth_m:.2f} m), area={area_ha:.4f} ha"
        )
        if deterministic:
            fraction = 0.25
        else:
            frac_stats = GRASSED_WATERWAY_TREATED_FRACTION_STATS.copy()
            fraction = ctx._sample_from_stats(stats=frac_stats, kind=None)
        return BMPDesign(
            family="grassed",
            metadata=((OUTPUT_LINEAR_LENGTH, float(length_m)),
                      (OUTPUT_WIDTH, depth_m),
                      (OUTPUT_BUFFER_AREA, float(area_ha)),
                      (OUTPUT_CONTRIBUTING_AREA, area_field_ha * float(fraction)),
                      (OUTPUT_PORTION_TREATED, float(fraction))),
            treated=((int(parcel_idx), float(fraction)),),
            cost_quantity_ha=float(area_ha),
        )

    return BMPDesign(
        family="infield", metadata=(), treated=((int(parcel_idx), 1.0),),
        cost_quantity_ha=area_field_ha,
    )
