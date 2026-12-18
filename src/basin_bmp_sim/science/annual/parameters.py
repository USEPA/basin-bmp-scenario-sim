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


# Each parameter has an explicit unit, physical domain and sampling rule.
# A physical bound alone does not imply a distribution for that parameter.
_PARAMETER_SPECS: dict[str, tuple[str, ParameterBounds, str | None]] = {
    "annual_precip_in": ("precip", NONNEGATIVE_DOMAIN, "nonnegative"),
    "avg_rain_in": ("event_precip", NONNEGATIVE_DOMAIN, "nonnegative"),
    "rain_days": ("days_per_year", NONNEGATIVE_DOMAIN, "nonnegative"),
    "rain_correction_fraction": ("fraction", FRACTION_DOMAIN, "fraction"),
    "runoff_day_fraction": ("fraction", FRACTION_DOMAIN, "fraction"),
    "cn": ("dimensionless", CN_DOMAIN, "cn"),
    "ia_ratio": ("fraction", IA_RATIO_DOMAIN, "ia_ratio"),
    "infiltration_fraction": ("fraction", FRACTION_DOMAIN, "fraction"),
    "runoff_multiplier": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "groundwater_multiplier": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "r": ("rusle_r", NONNEGATIVE_DOMAIN, "nonnegative"),
    "k": ("rusle_k", NONNEGATIVE_DOMAIN, "nonnegative"),
    "ls": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "c": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "p": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "sdr": ("fraction", FRACTION_DOMAIN, "fraction"),
    "sediment_multiplier": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "sediment_delivery_multiplier": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "sediment_n_pct": ("percent", PERCENT_DOMAIN, "percent"),
    "sediment_p_pct": ("percent", PERCENT_DOMAIN, "percent"),
    "enrichment_ratio": ("dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
    "fraction_subsurface_shallow": ("fraction", FRACTION_DOMAIN, "fraction"),
    "tn_kg_1000kg_day": ("excretion_rate", NONNEGATIVE_DOMAIN, "nonnegative"),
    "tp_kg_1000kg_day": ("excretion_rate", NONNEGATIVE_DOMAIN, "nonnegative"),
    "representative_mass_kg": ("animal_mass", POSITIVE_DOMAIN, None),
}


def _parameter_spec(parameter):
    """Resolve a fixed or pollutant-specific parameter name.

    Parameters
    ----------
    parameter : str
        Scientific parameter name.

    Returns
    -------
    tuple
        Unit, physical domain and sampling rule, with absent entries set to None.
    """
    name = str(parameter).strip().lower()
    if name.startswith("load_multiplier_"):
        return "dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"
    return _PARAMETER_SPECS.get(name, (None, None, None))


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
    return _parameter_spec(parameter)[0]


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
    return _parameter_spec(parameter)[1]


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
    return _parameter_spec(parameter)[2]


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
