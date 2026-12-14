"""Apply configured table and parameter bounds after validating numeric statistics."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from basin_bmp_sim.common.distributions import stats_from_row
from basin_bmp_sim.common.parameter_bounds import (
    EFFICIENCY_DOMAIN,
    NONNEGATIVE_DOMAIN,
    ParameterBounds,
    validate_scalar_in_domain,
)
from basin_bmp_sim.common.statistics_validation import validate_numeric_stats
from basin_bmp_sim.common.table_normalization import is_nonblank
from basin_bmp_sim.config.keys import (
    CFG_BMP_COST,
    CFG_BMP_EFFICIENCY,
    CFG_POLLUTANT_LOAD_RATE,
    LOAD_CONCENTRATIONS,
    LOAD_GROUNDWATER_CONCENTRATIONS,
)


_TABLE_PHYSICAL_DOMAINS: dict[str, ParameterBounds] = {
    CFG_POLLUTANT_LOAD_RATE: NONNEGATIVE_DOMAIN,
    CFG_BMP_EFFICIENCY: EFFICIENCY_DOMAIN,
    CFG_BMP_COST: NONNEGATIVE_DOMAIN,
    LOAD_CONCENTRATIONS: NONNEGATIVE_DOMAIN,
    LOAD_GROUNDWATER_CONCENTRATIONS: NONNEGATIVE_DOMAIN,
}


def _validate_physical_distribution_row(
    row: pd.Series,
    index: Any,
    label: str,
    table_domain: ParameterBounds | None,
    *,
    stats: Mapping[str, float] | None = None,
) -> None:
    """Check one row's supplied statistics against its applicable domain.

    Parameters
    ----------
    row : pandas.Series
        Source row providing the optional parameter name and unit metadata.
    index : Any
        Original row label included unchanged in diagnostics.
    label : str
        Input/table label identifying validation errors.
    table_domain : ParameterBounds or None
        Table-level physical bounds, overridden by a known named parameter.
    stats : mapping of str to float or None, optional
        Already parsed statistics in canonical units. When absent, statistics
        are extracted only if the row has an applicable physical domain.

    Raises
    ------
    ValueError
        If a supplied statistic other than standard deviation violates its
        physical domain, or extraction encounters invalid statistics or units.
    """
    domain = table_domain
    parameter = None
    if "parameter" in row.index and is_nonblank(row.get("parameter")):
        from basin_bmp_sim.science.annual.parameters import physical_parameter_domain

        parameter = str(row.get("parameter")).strip().lower()
        domain = physical_parameter_domain(parameter) or domain
    if domain is None:
        return
    if stats is None:
        stats = stats_from_row(row)
    for statistic, value in stats.items():
        if statistic == "sd":
            continue
        item = f"{parameter}.{statistic}" if parameter else statistic
        validate_scalar_in_domain(value, domain, f"{label} row {index} {item}")


def validate_physical_distribution_rows(df: pd.DataFrame, label: str) -> None:
    """Validate supplied distribution statistics against physical input domains.

    Normal rows are allowed for bounded quantities because the sampler treats
    the physical domain as explicit truncation support. The supplied mean and
    any explicit endpoints/percentiles must nevertheless be physically valid.
    Standard deviation is a spread parameter and is checked separately by
    :func:`basin_bmp_sim.common.statistics_validation.validate_numeric_distribution_rows`.

    Parameters
    ----------
    df : pandas.DataFrame or None
        Canonical fixed/distribution statistics to check against the table or
        named-parameter domain; an absent or empty frame is accepted.
    label : str
        Input/table label included in validation errors and diagnostics.
    """
    if df is None or df.empty:
        return
    table_domain = _TABLE_PHYSICAL_DOMAINS.get(str(label).strip().lower())
    for index, row in df.iterrows():
        _validate_physical_distribution_row(row, index, label, table_domain)


def validate_stats_rows(df: pd.DataFrame, label: str) -> None:
    """Validate numeric and physical statistics with one extraction per row.

    Parameters
    ----------
    df : pandas.DataFrame or None
        Input rows containing one valid numeric distribution specification per
        row, with optional parameter-specific bounds; absent or empty frames
        are accepted.
    label : str
        Logical table name selecting any table-level physical domain and
        identifying validation errors.

    Notes
    -----
    Numeric-schema and unit errors anywhere in the table retain priority over
    physical-domain errors. Only the first physical error message is retained
    until every row has passed numeric validation; parsed statistics and source
    rows are not cached or mutated.
    """
    if df is None or df.empty:
        return
    table_domain = _TABLE_PHYSICAL_DOMAINS.get(str(label).strip().lower())
    physical_error = None
    for index, row in df.iterrows():
        stats = stats_from_row(row)
        validate_numeric_stats(stats, f"{label} row {index}")
        if physical_error is None:
            try:
                _validate_physical_distribution_row(
                    row, index, label, table_domain, stats=stats,
                )
            except ValueError as exc:
                physical_error = str(exc)
    if physical_error is not None:
        raise ValueError(physical_error)
