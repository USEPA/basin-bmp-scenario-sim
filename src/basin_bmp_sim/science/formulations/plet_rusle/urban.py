"""Resolve urban water and pollutant fluxes for one sampled PLET parcel."""

from __future__ import annotations

from math import fsum
from typing import Any, Mapping, Sequence

from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in

from .parameters import RUSLE_REQUIRED_INPUTS


def resolve_urban_inputs(
    parameters: dict[str, Any],
    concentrations: dict[str, float],
    categories: Sequence[Mapping[str, Any]],
    pollutants: Sequence[str],
    *,
    process_methods=None,
) -> None:
    """Replace aggregate defaults in a fresh sample with category-derived inputs.

    Parameters
    ----------
    parameters : dict
        One urban parcel's sampled parameters. Store realized runoff depths
        and express infiltration over the full parcel for the pathway kernel.
    concentrations : dict
        Explicit parcel overrides in mg/L. Fill missing pollutants with
        runoff-weighted concentrations for this realization.
    categories : sequence of mappings
        Validated HUC land-use shares, curve numbers and concentrations.
    pollutants : sequence of str
        Configured surface pollutants.
    process_methods : PletProcessMethods or None, optional
        Use the same runoff method as the other PLET parcels.
    """
    if parameters["land_cover"] != "urban":
        raise ValueError("Urban categories require urban land cover")
    runoff = process_methods.runoff if process_methods is not None else plet_annual_surface_runoff_in
    cn_column = "cn_" + parameters["hsg"].lower()
    active = [row for row in categories if row["area_fraction"] > 0]
    # Category curve numbers already reflect imperviousness. Weight depths
    # by the entire category area, and restrict only infiltration to pervious land.
    depths = [
        runoff(dict(parameters, cn=row[cn_column])) for row in active
    ]
    # Allow only the tiny closure error accepted by the input validator.
    # Dividing the sums also keeps a fully pervious parcel at exactly one.
    total = fsum(row["area_fraction"] for row in active)
    weighted = tuple(
        fsum(row["area_fraction"] * depth for row, depth in zip(active, column))
        for column in zip(*depths)
    )
    parameters.pop("cn", None)
    parameters["_urban_runoff"] = tuple(value / total for value in weighted)
    pervious = fsum(row["area_fraction"] * (1 - row["impervious_fraction"]) for row in active) / total
    parameters["urban_pervious_fraction"] = pervious
    parameters["urban_pervious_infiltration_fraction"] = parameters["infiltration_fraction"]
    parameters["infiltration_fraction"] *= pervious

    # The common pathway kernel multiplies by annual runoff and converts
    # units once. Using sum(area * depth * C) / sum(area * depth) preserves
    # category mass. Zero flow carries no mass at any concentration.
    for pollutant in pollutants:
        pol = pollutant.upper()
        if pol not in concentrations:
            column = pol.lower() + "_mg_l"
            flux = fsum(row["area_fraction"] * depth[3] * row[column]
                        for row, depth in zip(active, depths))
            concentrations[pol] = flux / weighted[3] if weighted[3] else 0.0

    # Urban event mean concentrations already include particulate material.
    # Never replace their TSS or add a second sediment-bound nutrient load.
    for name in RUSLE_REQUIRED_INPUTS:
        parameters.pop(name, None)
