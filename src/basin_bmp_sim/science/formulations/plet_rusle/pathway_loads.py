"""Assemble PLET/RUSLE surface and subsurface pollutant loads."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from basin_bmp_sim.common.parameter_bounds import NONNEGATIVE_DOMAIN, validate_scalar_in_domain
from basin_bmp_sim.common.units import INCH_OVER_HA_TO_LITERS
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    PLET_PATHWAY_VALUES as PLET_PATHWAY_NAMES,
    PLET_REQUIRED_RESOLVED_INPUTS as _REQUIRED_RESOLVED_PLET,
    RUSLE_REQUIRED_INPUTS as _REQUIRED_RUSLE,
    apply_plet_parameter_defaults,
)
from basin_bmp_sim.science.annual.parameters import validate_parameter_value
from basin_bmp_sim.science.hydrology.plet_infiltration import plet_annual_infiltration_in
from basin_bmp_sim.science.hydrology.plet_runoff import parcel_surface_runoff_in
from basin_bmp_sim.science.sediment.rusle_delivery import rusle_sediment_load_rate_kg_ha_yr


def _runoff_and_kernels(parameters, process_methods):
    """Resolve one parcel's runoff depths and the remaining process kernels.

    Parameters
    ----------
    parameters : mapping
        Resolved parcel parameters, including any urban runoff depths.
    process_methods : PletProcessMethods or None
        Selected methods, or None for the standard equations.

    Returns
    -------
    tuple
        Runoff depths, infiltration function and sediment function. Loads
        and diagnostics call the latter two in different orders.
    """
    infiltration = process_methods.infiltration if process_methods is not None else plet_annual_infiltration_in
    sediment = process_methods.sediment if process_methods is not None else rusle_sediment_load_rate_kg_ha_yr
    depths = parcel_surface_runoff_in(parameters, process_methods=process_methods)
    return depths, infiltration, sediment


def _rusle_load(parameters: Mapping[str, Any], sediment: Callable) -> tuple[bool, float]:
    """Distinguish missing RUSLE inputs from a calculated zero sediment load.

    Parameters
    ----------
    parameters : mapping
        Resolved parcel parameters.
    sediment : callable
        Selected sediment kernel.

    Returns
    -------
    tuple of bool and float
        Whether RUSLE supplied TSS and the sediment load rate in kg/ha/yr.
    """
    if all(name in parameters for name in _REQUIRED_RUSLE):
        return True, sediment(parameters)
    return False, 0.0


def calculate_plet_pathway_load_rates(
    parameters: Mapping[str, Any],
    concentrations: Mapping[str, float],
    groundwater_concentrations: Optional[Mapping[str, float]],
    pollutants: Sequence[str],
    *,
    process_methods=None,
) -> np.ndarray:
    """Calculate the two PLET/RUSLE pathways: surface and subsurface.

    Surface nutrient load is runoff-derived load plus any RUSLE sediment-bound
    nutrient contribution. Subsurface nutrient load is groundwater concentration
    multiplied by PLET annual infiltration volume. The infiltration fraction in
    ``parameters`` is resolved from the PLET land-cover/HSG lookup table before
    this function is called. TSS has no subsurface component.

    Parameters
    ----------
    parameters : Mapping[str, Any]
        Model parameter values keyed by canonical parameter name.
    concentrations : Mapping[str, float]
        Pollutant concentrations keyed by pollutant.
    groundwater_concentrations : Optional[Mapping[str, float]]
        Groundwater pollutant concentrations or concentration table, if configured.
    pollutants : Sequence[str]
        Pollutant names in model order.
    process_methods : PletProcessMethods or None, optional
        Resolved runoff, infiltration, sediment, and nutrient kernels; ``None``
        selects the registered PLET/RUSLE implementations.

    Returns
    -------
    np.ndarray
        Areal pollutant load rates for the surface and subsurface pathways.

    Raises
    ------
    ValueError
        If required resolved PLET parameters are missing.
    """
    parameters = apply_plet_parameter_defaults(parameters, pollutants)
    missing = [
        name for name in _REQUIRED_RESOLVED_PLET
        if name not in parameters and not (name == "cn" and "_urban_runoff" in parameters)
    ]
    if missing:
        raise ValueError(f"PLET inputs are missing required parameters: {missing}")

    depths, infiltration, sediment = _runoff_and_kernels(parameters, process_methods)
    _, _, _, annual_runoff_in = depths
    runoff_l_ha = annual_runoff_in * INCH_OVER_HA_TO_LITERS
    infiltration_l_ha = infiltration(parameters) * INCH_OVER_HA_TO_LITERS
    has_rusle, sediment_load_rate_kg_ha_yr = _rusle_load(parameters, sediment)
    enrichment_ratio = validate_parameter_value(
        "enrichment_ratio", parameters["enrichment_ratio"]
    )
    groundwater_concentrations = groundwater_concentrations or {}

    pathway_load_rates = np.zeros((len(pollutants), len(PLET_PATHWAY_NAMES)), dtype=float)
    for idx, pollutant in enumerate(pollutants):
        pol = str(pollutant).upper()
        runoff_areal_load_rate = 0.0
        if pol != "TSS" or not has_rusle:
            runoff_concentration = validate_scalar_in_domain(
                concentrations[pol], NONNEGATIVE_DOMAIN, f"{pol} runoff concentration"
            )
            runoff_areal_load_rate = runoff_concentration * runoff_l_ha / 1_000_000.0
        subsurface_areal_load_rate = 0.0
        if pol != "TSS":
            groundwater_concentration = validate_scalar_in_domain(
                groundwater_concentrations[pol],
                NONNEGATIVE_DOMAIN,
                f"{pol} groundwater concentration",
            )
            subsurface_areal_load_rate = (
                groundwater_concentration * infiltration_l_ha / 1_000_000.0
            )

        if pol == "TSS":
            surface_areal_load_rate = sediment_load_rate_kg_ha_yr if has_rusle else runoff_areal_load_rate
        elif pol == "TN":
            sediment_fraction = validate_parameter_value(
                "sediment_n_pct", parameters["sediment_n_pct"]
            ) / 100.0
            surface_areal_load_rate = runoff_areal_load_rate + sediment_load_rate_kg_ha_yr * sediment_fraction * enrichment_ratio
        elif pol == "TP":
            sediment_fraction = validate_parameter_value(
                "sediment_p_pct", parameters["sediment_p_pct"]
            ) / 100.0
            surface_areal_load_rate = runoff_areal_load_rate + sediment_load_rate_kg_ha_yr * sediment_fraction * enrichment_ratio
        else:
            surface_areal_load_rate = runoff_areal_load_rate

        multiplier_name = f"load_multiplier_{pol.lower()}"
        multiplier = validate_parameter_value(
            multiplier_name, parameters[multiplier_name]
        )
        pathway_load_rates[idx, 0] = surface_areal_load_rate * multiplier
        pathway_load_rates[idx, 1] = subsurface_areal_load_rate * multiplier
    return pathway_load_rates
