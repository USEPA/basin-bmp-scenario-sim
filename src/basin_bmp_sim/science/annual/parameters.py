"""Time step, pathways, response defaults and named parameters for annual models."""

import math
from typing import Any, Mapping, Optional

from basin_bmp_sim.common.parameter_bounds import (
    CN_DOMAIN,
    FRACTION_DOMAIN,
    IA_RATIO_DOMAIN,
    NONNEGATIVE_DOMAIN,
    PERCENT_DOMAIN,
    POSITIVE_DOMAIN,
    ParameterBounds,
    validate_scalar_in_domain,
)


CURRENT_TIMESTEP_YEARS = 1.0
PATHWAY_VALUES = ("surface", "shallow subsurface", "deep subsurface")


def aggregate_pathway_fractions(inputs: Any, pol_idx: int) -> Mapping[str, float]:
    """Select the pathway fractions for a single aggregate pollutant draw.

    Parameters
    ----------
    inputs : PreparedAnnualInputs or object
        Model-order pollutants and shared or pollutant-specific fractions.
    pol_idx : int
        Pollutant index in model order.

    Returns
    -------
    mapping
        The selected pathway fractions, or an empty mapping if unspecified.
    """
    fractions = getattr(inputs, "pollutant_load_rate_pathway_fractions", None) or {}
    if fractions and isinstance(next(iter(fractions.values())), Mapping):
        return fractions[inputs.pollutants[pol_idx]]
    return fractions


_PARAMETER_KINDS: dict[str, str] = {
    "annual_precip_in": "precip",
    "avg_rain_in": "event_precip",
    "rain_days": "days_per_year",
    "rain_correction_fraction": "fraction",
    "runoff_day_fraction": "fraction",
    "cn": "dimensionless",
    "ia_ratio": "fraction",
    "infiltration_fraction": "fraction",
    "runoff_multiplier": "dimensionless",
    "groundwater_multiplier": "dimensionless",
    "r": "rusle_r",
    "k": "rusle_k",
    "ls": "dimensionless",
    "c": "dimensionless",
    "p": "dimensionless",
    "sdr": "fraction",
    "sediment_multiplier": "dimensionless",
    "sediment_delivery_multiplier": "dimensionless",
    "sediment_n_pct": "percent",
    "sediment_p_pct": "percent",
    "enrichment_ratio": "dimensionless",
    "fraction_subsurface_shallow": "fraction",
    "tn_kg_1000kg_day": "excretion_rate",
    "tp_kg_1000kg_day": "excretion_rate",
    "representative_mass_kg": "animal_mass",
}

_PARAMETER_PHYSICAL_DOMAINS: dict[str, ParameterBounds] = {
    "annual_precip_in": NONNEGATIVE_DOMAIN,
    "avg_rain_in": NONNEGATIVE_DOMAIN,
    "rain_days": NONNEGATIVE_DOMAIN,
    "rain_correction_fraction": FRACTION_DOMAIN,
    "runoff_day_fraction": FRACTION_DOMAIN,
    "cn": CN_DOMAIN,
    "ia_ratio": IA_RATIO_DOMAIN,
    "infiltration_fraction": FRACTION_DOMAIN,
    "runoff_multiplier": NONNEGATIVE_DOMAIN,
    "groundwater_multiplier": NONNEGATIVE_DOMAIN,
    "r": NONNEGATIVE_DOMAIN,
    "k": NONNEGATIVE_DOMAIN,
    "ls": NONNEGATIVE_DOMAIN,
    "c": NONNEGATIVE_DOMAIN,
    "p": NONNEGATIVE_DOMAIN,
    "sdr": FRACTION_DOMAIN,
    "sediment_multiplier": NONNEGATIVE_DOMAIN,
    "sediment_delivery_multiplier": NONNEGATIVE_DOMAIN,
    "sediment_n_pct": PERCENT_DOMAIN,
    "sediment_p_pct": PERCENT_DOMAIN,
    "enrichment_ratio": NONNEGATIVE_DOMAIN,
    "fraction_subsurface_shallow": FRACTION_DOMAIN,
    "tn_kg_1000kg_day": NONNEGATIVE_DOMAIN,
    "tp_kg_1000kg_day": NONNEGATIVE_DOMAIN,
    "representative_mass_kg": POSITIVE_DOMAIN,
}


def parameter_unit_kind(parameter: Any) -> Optional[str]:
    """Return the expected unit kind for a canonical model parameter.

    Parameters
    ----------
    parameter : str
        Scientific parameter name used to select its units or physical domain.

    Returns
    -------
    str or None
        Canonical unit kind used for conversion, or ``None`` when the parameter
        has no registered unit kind.
    """
    name = str(parameter).strip().lower()
    if name.startswith("load_multiplier_"):
        return "dimensionless"
    return _PARAMETER_KINDS.get(name)


def physical_parameter_domain(parameter: Any) -> Optional[ParameterBounds]:
    """Return the physical domain for a canonical model parameter, if known.

    Parameters
    ----------
    parameter : str
        Scientific parameter name used to select its units or physical domain.

    Returns
    -------
    ParameterBounds or None
        Registered interval and inclusivity flags, or ``None`` when the
        parameter has no registered physical bounds.
    """
    name = str(parameter).strip().lower()
    if name.startswith("load_multiplier_"):
        return NONNEGATIVE_DOMAIN
    return _PARAMETER_PHYSICAL_DOMAINS.get(name)


def sampling_kind_for_parameter(parameter: Any) -> Optional[str]:
    """Return the sampler semantic required by a physical parameter domain.

    Parameters
    ----------
    parameter : str
        Scientific parameter name used to select its units or physical domain.

    Returns
    -------
    str or None
        Sampler domain name such as ``fraction`` or ``nonnegative``, or
        ``None`` when no supported sampling domain applies.
    """
    name = str(parameter).strip().lower()
    if name == "cn":
        return "cn"
    if name == "ia_ratio":
        return "ia_ratio"
    if name in {"infiltration_fraction", "rain_correction_fraction", "runoff_day_fraction", "sdr", "fraction_subsurface_shallow"}:
        return "fraction"
    if name in {"sediment_n_pct", "sediment_p_pct"}:
        return "percent"
    domain = physical_parameter_domain(name)
    if domain == NONNEGATIVE_DOMAIN:
        return "nonnegative"
    return None


def validate_parameter_value(parameter: Any, value: Any, *, label: Optional[str] = None) -> float:
    """Validate one model parameter value against its centralized physical domain.

    Parameters
    ----------
    parameter : str
        Scientific parameter name used to select its units or physical domain.
    value : float
        Candidate scalar in the units registered for ``parameter``; no unit
        conversion is performed here.
    label : str
        Input/table label included in validation errors and diagnostics.

    Returns
    -------
    float
        Finite numeric value satisfying the parameter-specific physical bounds,
        when registered. Unknown parameters are required only to be finite.

    Raises
    ------
    ValueError
        If the value is nonfinite or violates the registered physical domain.
    """
    name = str(parameter).strip().lower()
    domain = physical_parameter_domain(name)
    if domain is None:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{label or name} must be finite")
        return numeric
    return validate_scalar_in_domain(value, domain, label or name)
