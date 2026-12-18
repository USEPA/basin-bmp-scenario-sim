"""Validate the canonical numeric statistics used by model and economic inputs."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from basin_bmp_sim.common.distributions import require_mean_for_sd, stats_from_row
from basin_bmp_sim.common.table_normalization import is_nonblank


def validate_named_parameter_stats(
    row: Mapping[str, Any],
    parameter: str,
    label: str,
    *,
    required: bool = False,
    low: Optional[float] = None,
    high: Optional[float] = None,
    exclusive_low: bool = False,
) -> Dict[str, float]:
    """Validate one wide-format parameter using the standard model validator.

    ``parameter`` may be supplied as a fixed column (e.g. ``count``) OR as
    prefixed inline statistics (``count_value``, ``count_mean``, ...). Both
    formats cannot be populated together. Standard long-format model inputs
    and these named inputs share :func:`validate_numeric_distribution_rows`.

    Only the *supplied* center, value, endpoints and percentiles are checked
    against ``low``/``high``. A nonnegative ``sd`` is allowed for a normal
    distribution because bounded sampling truncates to the physical domain.

    Parameters
    ----------
    row : mapping
        One input row, including its statistics and optional unit metadata.
    parameter : str
        Wide-format parameter prefix, for example count or export_fraction.
    label : str
        Context included in validation errors and diagnostics.
    required : bool, optional
        Whether an absent fixed value and absent distribution is an error.
    low : float or None, optional
        Optional physical lower bound for supplied centers, endpoints and
        percentiles.
    high : float or None, optional
        Optional inclusive physical upper bound for supplied statistics other
        than sd.
    exclusive_low : bool, optional
        Whether values must be strictly greater than low.

    Returns
    -------
    dict of str to float
        Normalized canonical statistics, or an empty mapping when optional input
        is absent.
    """
    name = str(parameter).strip().lower()
    columns = {str(k).strip().lower(): v for k, v in row.items()}
    base = columns.get(name)
    prefix = name + "_"
    supplied = {
        key[len(prefix):]: value for key, value in columns.items()
        if key.startswith(prefix) and is_nonblank(value)
    }
    if is_nonblank(base):
        if supplied:
            raise ValueError(
                f"{label}: {name} mixes fixed value with distribution statistics "
                f"({name} and {sorted(prefix + key for key in supplied)}); "
                "provide exactly one representation"
            )
        supplied = {"value": base}
    if not supplied:
        if required:
            raise ValueError(f"{label}: {name} requires a fixed value or distribution")
        return {}
    stats = stats_from_row({"parameter": name, **supplied})
    if not stats:
        raise ValueError(f"{label}: {name} has no supported distribution statistics")
    validate_numeric_stats(stats, f"{label} {name}")
    for statistic, value in stats.items():
        if statistic == "sd":
            continue
        if low is not None and (value <= low if exclusive_low else value < low):
            relation = ">" if exclusive_low else ">="
            raise ValueError(
                f"{label}: {name}.{statistic}={value:g} is outside physical domain "
                f"({relation} {low:g})"
            )
        if high is not None and value > high:
            raise ValueError(
                f"{label}: {name}.{statistic}={value:g} is outside physical domain "
                f"(<= {high:g})"
            )
    return stats


def validate_numeric_distribution_rows(df: pd.DataFrame, label: str) -> None:
    """Validate the standardized numeric value/distribution contract row-by-row.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        label : str
            Context label used in diagnostics and validation errors.

        Raises
        ------
        ValueError
            If a row contains incomplete, conflicting, non-finite, or non-monotonic distribution statistics.

    """
    if df is None or df.empty:
        return
    for index, row in df.iterrows():
        stats = stats_from_row(row)
        validate_numeric_stats(stats, f"{label} row {index}")


def validate_numeric_stats(stats: Mapping[str, float], label: str) -> None:
    """Check canonical statistics without building an intermediate table.

    Parameters
    ----------
    stats : mapping of str to float
        Fixed value or canonical distribution statistics to validate or convert.
    label : str
        Context included in validation errors and diagnostics.
    """
    if not stats:
        raise ValueError(f"{label} has no fixed value or distribution statistics")
    has_value = "value" in stats
    distribution_keys = set(stats) - {"value"}
    if has_value and distribution_keys:
        raise ValueError(
            f"{label} mixes fixed value with distribution statistics; "
            "use either value or a distribution, not both"
        )
    for key, value in stats.items():
        if not np.isfinite(float(value)):
            raise ValueError(f"{label} statistic {key!r} must be finite")
    if has_value:
        return
    has_mean = "mean" in stats
    has_sd = "sd" in stats
    has_min = "min" in stats
    has_max = "max" in stats
    percentiles = sorted((q, stats[f"p{q}"]) for q in range(1, 100) if f"p{q}" in stats)
    if has_sd and float(stats["sd"]) < 0.0:
        raise ValueError(f"{label} sd must be >= 0")
    require_mean_for_sd(stats, label)
    if has_min != has_max:
        raise ValueError(f"{label} must provide both min and max when either is supplied")
    if has_min and float(stats["min"]) > float(stats["max"]):
        raise ValueError(f"{label} has min > max")
    if not ((has_mean and has_sd) or (has_min and has_max)):
        raise ValueError(
            f"{label} needs value, mean+sd, or min+max (with optional percentiles)"
        )
    if percentiles and not (has_min and has_max):
        raise ValueError(f"{label} percentile distributions require min and max endpoints")
    if percentiles and (has_mean or has_sd):
        raise ValueError(
            f"{label} mixes percentile and normal-distribution statistics; "
            "use min/max + percentile columns OR mean/sd (optionally with min/max)"
        )
    if has_min and has_max:
        points = [(0, float(stats["min"]))]
        points.extend((q, float(value)) for q, value in percentiles)
        points.append((100, float(stats["max"])))
        for (p0, q0), (p1, q1) in zip(points[:-1], points[1:]):
            if q1 < q0:
                raise ValueError(
                    f"{label} distribution is not monotonic: p{p0}={q0} > p{p1}={q1}"
                )
        if has_mean and not (float(stats["min"]) <= float(stats["mean"]) <= float(stats["max"])):
            raise ValueError(f"{label} mean must lie between min and max")


def validate_distribution_bounds(
    df: pd.DataFrame,
    label: str,
    *,
    parameter_col: str,
    bounds: Mapping[str, Tuple[Optional[float], Optional[float]]],
) -> None:
    """Validate fixed/support statistics against parameter-specific bounds.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        label : str
            Context label used in diagnostics and validation errors.
        parameter_col : str
            Column containing canonical parameter names.
        bounds : Mapping[str, Tuple[Optional[float], Optional[float]]]
            Allowed lower and upper bounds keyed by parameter name.

        Raises
        ------
        ValueError
            If a fixed value, mean, endpoint, or percentile lies outside the allowed parameter bounds.

    """
    if df is None or df.empty:
        return
    for index, row in df.iterrows():
        parameter = str(row[parameter_col]).strip().lower()
        if parameter not in bounds:
            continue
        low, high = bounds[parameter]
        stats = stats_from_row(row)
        for name, value in stats.items():
            if name == "sd":
                continue
            numeric = float(value)
            if low is not None and numeric < low:
                raise ValueError(f"{label} row {index} {parameter}.{name}={numeric} is below minimum {low}")
            if high is not None and numeric > high:
                raise ValueError(f"{label} row {index} {parameter}.{name}={numeric} exceeds maximum {high}")
