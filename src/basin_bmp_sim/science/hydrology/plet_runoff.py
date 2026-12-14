"""PLET curve-number annual runoff and rainfall-correction equations."""
from __future__ import annotations
from typing import Any, Mapping, Tuple
from basin_bmp_sim.science.formulations.plet_rusle.parameters import apply_plet_parameter_defaults
from basin_bmp_sim.common.parameter_bounds import NONNEGATIVE_DOMAIN, validate_scalar_in_domain
from basin_bmp_sim.science.annual.parameters import validate_parameter_value


def _plet_event_runoff_depth_in(
    event_rainfall_in: float,
    runoff_days: float,
    cn: float,
    ia_ratio: float = 0.0,
) -> Tuple[float, float, float]:
    """Calculate event and annual runoff from an event rainfall depth.

    Parameters
    ----------
    event_rainfall_in : float
        Representative runoff-producing event precipitation depth in inches.
    runoff_days : float
        Nonnegative annual count of runoff-producing rain days after
        correction.
    cn : float
        Curve number in the interval (0, 100].
    ia_ratio : float, optional
        Initial-abstraction/retention ratio in [0, 0.2]; defaults to the PLET
        value 0.

    Returns
    -------
    event_rainfall_in : float
        Representative runoff-producing event precipitation, in inches.
    event_runoff_in : float
        Runoff depth for that event, in inches.
    annual_storm_runoff_in : float
        Event runoff multiplied by corrected runoff days, in inches/year.

    Raises
    ------
    ValueError
        If a supplied rainfall, frequency, fraction, curve-number, or
        multiplier input is outside its declared physical domain, or required
        forcing is incomplete.
    """
    event_rainfall = validate_parameter_value("avg_rain_in", event_rainfall_in)
    runoff_days = validate_scalar_in_domain(
        runoff_days, NONNEGATIVE_DOMAIN, "corrected runoff days"
    )
    cn = validate_parameter_value("cn", cn)
    ia_ratio = validate_parameter_value("ia_ratio", ia_ratio)

    if runoff_days <= 0.0:
        return event_rainfall, 0.0, 0.0

    retention = (1000.0 / cn) - 10.0
    # CN is validated in (0, 100]; max() only guards floating-point roundoff
    # in this derived state and never repairs a user input.
    retention = max(0.0, retention)
    initial_abstraction = ia_ratio * retention
    if event_rainfall <= initial_abstraction:
        event_runoff = 0.0
    else:
        numerator = (event_rainfall - initial_abstraction) ** 2
        denominator = event_rainfall - initial_abstraction + retention
        event_runoff = numerator / denominator if denominator > 0.0 else 0.0

    return event_rainfall, event_runoff, event_runoff * runoff_days


def plet_runoff_depth_in(
    annual_precip_in: float,
    rain_days: float,
    rain_correction_fraction: float,
    runoff_day_fraction: float,
    cn: float,
    ia_ratio: float = 0.0,
) -> Tuple[float, float, float]:
    """Calculate PLET runoff using annual rainfall and correction factors.

    This is the original PLET forcing form. ``plet_annual_surface_runoff_in``
    also accepts ``avg_rain_in`` directly, matching the ``AVG_RAIN`` field
    supplied by the PLET Input Data Server.

    Parameters
    ----------
    annual_precip_in : float
        Nonnegative total annual precipitation depth in inches.
    rain_days : float
        Nonnegative number of rain days represented in the modeled year.
    rain_correction_fraction : float
        Fraction in [0, 1] of annual precipitation assigned to runoff-producing
        events.
    runoff_day_fraction : float
        Fraction in [0, 1] of rain days counted as runoff-producing days.
    cn : float
        Curve number in the interval (0, 100].
    ia_ratio : float, optional
        Initial-abstraction/retention ratio in [0, 0.2]; defaults to the PLET
        value 0.

    Returns
    -------
    event_rainfall_in : float
        Representative runoff-producing event precipitation, in inches.
    event_runoff_in : float
        Runoff depth for that event, in inches.
    annual_storm_runoff_in : float
        Event runoff multiplied by corrected runoff days, in inches/year.

    Raises
    ------
    ValueError
        If a supplied rainfall, frequency, fraction, curve-number, or
        multiplier input is outside its declared physical domain, or required
        forcing is incomplete.
    """
    annual_precip_in = validate_parameter_value("annual_precip_in", annual_precip_in)
    rain_days = validate_parameter_value("rain_days", rain_days)
    rain_correction_fraction = validate_parameter_value(
        "rain_correction_fraction", rain_correction_fraction
    )
    runoff_day_fraction = validate_parameter_value(
        "runoff_day_fraction", runoff_day_fraction
    )
    cn = validate_parameter_value("cn", cn)
    ia_ratio = validate_parameter_value("ia_ratio", ia_ratio)
    runoff_days = rain_days * runoff_day_fraction
    if runoff_days <= 0.0:
        return 0.0, 0.0, 0.0
    event_rainfall = annual_precip_in * rain_correction_fraction / runoff_days
    return _plet_event_runoff_depth_in(event_rainfall, runoff_days, cn, ia_ratio)


def plet_avg_rain_runoff_depth_in(
    avg_rain_in: float,
    rain_days: float,
    runoff_day_fraction: float,
    cn: float,
    ia_ratio: float = 0.0,
) -> Tuple[float, float, float]:
    """Calculate PLET runoff using Input Data Server ``AVG_RAIN`` directly.

    ``AVG_RAIN`` is the representative runoff-producing event rainfall depth
    (PLET Equation 3). Annual runoff still uses the corrected number of rain
    days, ``rain_days * runoff_day_fraction`` (PLET Equation 5).

    Parameters
    ----------
    avg_rain_in : float
        Representative runoff-producing event precipitation depth in inches.
    rain_days : float
        Nonnegative number of rain days represented in the modeled year.
    runoff_day_fraction : float
        Fraction in [0, 1] of rain days counted as runoff-producing days.
    cn : float
        Curve number in the interval (0, 100].
    ia_ratio : float, optional
        Initial-abstraction/retention ratio in [0, 0.2]; defaults to the PLET
        value 0.

    Returns
    -------
    event_rainfall_in : float
        Representative runoff-producing event precipitation, in inches.
    event_runoff_in : float
        Runoff depth for that event, in inches.
    annual_storm_runoff_in : float
        Event runoff multiplied by corrected runoff days, in inches/year.

    Raises
    ------
    ValueError
        If a supplied rainfall, frequency, fraction, curve-number, or
        multiplier input is outside its declared physical domain, or required
        forcing is incomplete.
    """
    avg_rain_in = validate_parameter_value("avg_rain_in", avg_rain_in)
    rain_days = validate_parameter_value("rain_days", rain_days)
    runoff_day_fraction = validate_parameter_value(
        "runoff_day_fraction", runoff_day_fraction
    )
    runoff_days = rain_days * runoff_day_fraction
    return _plet_event_runoff_depth_in(avg_rain_in, runoff_days, cn, ia_ratio)


def plet_annual_surface_runoff_in(
    parameters: Mapping[str, Any],
) -> Tuple[float, float, float, float]:
    """Estimate annual surface runoff depth from PLET precipitation inputs.

    Two precipitation forms are supported:

    * ``avg_rain_in`` + ``rain_days`` + ``runoff_day_fraction``; or
    * ``annual_precip_in`` + ``rain_correction_fraction`` + ``rain_days`` +
      ``runoff_day_fraction``.

    If ``avg_rain_in`` is present it is used directly as event rainfall.

    Parameters
    ----------
    parameters : mapping
        PLET runoff inputs: ``cn``, ``rain_days``, ``runoff_day_fraction``, and
        either ``avg_rain_in`` or annual precipitation/correction fields.
        Rainfall depths are inches; optional ``ia_ratio`` and
        ``runoff_multiplier`` use registered defaults.

    Returns
    -------
    event_rainfall_in : float
        Representative runoff-producing event precipitation, in inches.
    event_runoff_in : float
        Runoff depth for that event, in inches.
    annual_storm_runoff_in : float
        Event runoff multiplied by corrected runoff days, in inches/year.
    annual_total_runoff_in : float
        Annual storm runoff multiplied by ``runoff_multiplier``, in inches/year.

    Raises
    ------
    ValueError
        If a supplied rainfall, frequency, fraction, curve-number, or
        multiplier input is outside its declared physical domain, or required
        forcing is incomplete.
    """
    parameters = apply_plet_parameter_defaults(parameters)
    if parameters.get("avg_rain_in") is not None:
        event_rainfall, event_runoff, annual_storm_runoff = (
            plet_avg_rain_runoff_depth_in(
                parameters["avg_rain_in"],
                parameters["rain_days"],
                parameters["runoff_day_fraction"],
                parameters["cn"],
                parameters["ia_ratio"],
            )
        )
    else:
        missing = [
            name
            for name in ("annual_precip_in", "rain_correction_fraction")
            if parameters.get(name) is None
        ]
        if missing:
            raise ValueError(
                "PLET precipitation inputs must provide avg_rain_in (PLET AVG_RAIN) "
                "or both annual_precip_in and rain_correction_fraction; "
                f"missing {missing}"
            )
        event_rainfall, event_runoff, annual_storm_runoff = plet_runoff_depth_in(
            parameters["annual_precip_in"],
            parameters["rain_days"],
            parameters["rain_correction_fraction"],
            parameters["runoff_day_fraction"],
            parameters["cn"],
            parameters["ia_ratio"],
        )
    runoff_multiplier = validate_parameter_value(
        "runoff_multiplier", parameters["runoff_multiplier"]
    )
    annual_total_runoff = annual_storm_runoff * runoff_multiplier
    return event_rainfall, event_runoff, annual_storm_runoff, annual_total_runoff


def parcel_surface_runoff_in(parameters: Mapping[str, Any], *, process_methods=None):
    """Use the parcel's resolved category depths or evaluate its single curve number.

    Parameters
    ----------
    parameters : mapping
        Sampled parcel parameters, including resolved depths for urban mixtures.
    process_methods : PletProcessMethods or None, optional
        Selected runoff method for single-curve-number parcels.

    Returns
    -------
    tuple of float
        Event rain, event runoff, annual storm runoff and annual total runoff
        in inches. Separate feedlot footprints use their own curve number.
    """
    if "_urban_runoff" in parameters:
        return parameters["_urban_runoff"]
    runoff = process_methods.runoff if process_methods is not None else plet_annual_surface_runoff_in
    return runoff(parameters)
