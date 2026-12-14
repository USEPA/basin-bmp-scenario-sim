"""Read annual outlet statistics and complete parcel-to-outlet delivery ratios."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from basin_bmp_sim.common.columns import (
    COL_MEAN, COL_NDR_F_TO_S, COL_NDR_S_TO_O, COL_OID, COL_PID, COL_POLLUTANT,
    COL_SDR_F_TO_S, COL_SDR_S_TO_O, COL_TARGET,
)
from basin_bmp_sim.common.io import MissingInputTableError
from basin_bmp_sim.common.parameter_bounds import (
    FRACTION_DOMAIN,
    NONNEGATIVE_DOMAIN,
    validate_numeric_columns_in_domain,
)
from basin_bmp_sim.config.annual.geopackage_schema import GPKG_DELIVERY_RATIO_TABLES, GPKG_OUTLET_STATS_TABLE
from basin_bmp_sim.config.annual.spatial import _load_parcel_outlets
from basin_bmp_sim.config.annual.tables import (
    _load_fixed_numeric_variable_table, _normalize_pollutant_column, _read_gpkg_input_table,
)
from basin_bmp_sim.config.keys import CFG_DELIVERY_RATIOS, CFG_OUTLETS, ci_get
from basin_bmp_sim.common.table_normalization import is_nonblank, require_columns, validate_unique_rows
from basin_bmp_sim.common.units import convert_statistics


def load_outlet_statistics(
    cfg: Dict[str, Any], logger: Any,
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Read optional outlet targets and means from a single table snapshot.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    tuple of pandas.DataFrame or None
        Prepared target rows and observed-mean rows, respectively; each entry
        is ``None`` if no values of that type are supplied.
    """
    package = ci_get(cfg, CFG_OUTLETS)
    try:
        table = _read_gpkg_input_table(
            package, GPKG_OUTLET_STATS_TABLE, [COL_OID, COL_POLLUTANT], "outlet_stats", logger,
        )
    except MissingInputTableError:
        logger.verbose("outlet_stats table not present; skipping optional outlet statistics")
        return None, None

    target = _outlet_statistic_column(table, COL_TARGET, logger)
    mean = _outlet_statistic_column(table, COL_MEAN, logger)
    return target, mean


def _outlet_statistic_column(
    df: pd.DataFrame, value_col: str, logger: Any,
) -> Optional[pd.DataFrame]:
    """Validate the populated rows in one outlet statistic column.

    Parameters
    ----------
    df : pandas.DataFrame
        Normalized outlet statistics with ``oid`` and ``pollutant`` keys and
        optional mean/target values.
    value_col : str
        Numeric outlet statistic to retain and validate, ordinarily ``mean`` or
        ``target``.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame or None
        Validated rows whose requested statistic is populated, retaining the
        outlet/pollutant keys; ``None`` when no such values occur.
    """
    label = f"{GPKG_OUTLET_STATS_TABLE}.{value_col}"
    required_cols = [COL_OID, COL_POLLUTANT, value_col]
    if value_col not in df.columns:
        logger.verbose(f"outlet_stats does not contain {value_col}; skipping {label}")
        return None
    df = df[df[value_col].notna()].copy()
    if df.empty:
        return None
    require_columns(df, required_cols, label, logger)
    df = _normalize_pollutant_column(df, COL_POLLUTANT, label, logger)
    validate_numeric_columns_in_domain(df, [value_col], NONNEGATIVE_DOMAIN, label)
    validate_unique_rows(df, [COL_OID, COL_POLLUTANT], label)
    return df[list(required_cols)].reset_index(drop=True)


def _normalize_delivery_fractions(table: pd.DataFrame, label: str) -> None:
    """Convert fixed delivery ratios in place and validate their physical range.

    Parameters
    ----------
    table : pandas.DataFrame
        Working copy of a delivery table. Blank units denote fractions.
    label : str
        Table name used in diagnostics.

    Notes
    -----
    Scoped inputs are checked before precedence is applied. Mark converted
    values as fractions so the same check on resolved rows is idempotent.
    """
    unit_columns = [key for key in ("units", "unit") if key in table]
    if unit_columns:
        factors = pd.Series(index=table.index, dtype=float)
        for column in unit_columns:
            # A single unit often covers thousands of parcel/outlet pairs.
            for unit in table[column].dropna().unique():
                if not is_nonblank(unit):
                    continue
                mask = table[column].eq(unit)
                try:
                    converted, _ = convert_statistics({"value": 1.}, unit, expected_kind="fraction")
                except ValueError as exc:
                    raise ValueError(f"{label} row {table.index[mask][0]}: {exc}") from exc
                factor = converted["value"]
                conflict = mask & factors.notna() & factors.ne(factor)
                if conflict.any():
                    raise ValueError(f"{label} row {table.index[conflict][0]} has conflicting unit and units")
                factors.loc[mask] = factor
        table["value"] = pd.to_numeric(table["value"], errors="raise") * factors.fillna(1.)
        table[unit_columns] = "fraction"
    validate_numeric_columns_in_domain(table, ["value"], FRACTION_DOMAIN, label)


def _load_delivery_ratios(
    cfg: Dict[str, Any], logger: Any,
    *, input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
    parcel_outlets: Optional[pd.DataFrame] = None,
) -> Optional[pd.DataFrame]:
    """Load the four parcel-to-outlet delivery variables from dedicated tables.

    A global default row is represented by ``pid IS NULL AND oid IS NULL``.
    Partial-NULL keys are invalid. Use the full source relationship table for
    key validation, including parcels outside the clipped model domain.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.
    parcel_outlets : Optional[pd.DataFrame]
        Parcel-to-outlet relationship rows with ``pid`` and ``oid`` columns.

    Returns
    -------
    pandas.DataFrame
        One row for every source parcel/outlet relationship with all four
        sediment/nutrient delivery factors; absent factors use neutral values
        of one.
    """
    if parcel_outlets is None:
        parcel_outlets = _load_parcel_outlets(cfg, logger)
    base = parcel_outlets[[COL_PID, COL_OID]].copy()
    base[COL_PID] = base[COL_PID].astype("int64")
    base[COL_OID] = base[COL_OID].astype(str).str.strip()
    result = base.copy()
    any_supplied = False
    valid_pairs = set(zip(base[COL_PID], base[COL_OID]))

    for column, table_name in GPKG_DELIVERY_RATIO_TABLES.items():
        table = _load_fixed_numeric_variable_table(
            cfg, table_name, [COL_PID, COL_OID], logger,
            required=False,
            input_tables=input_tables,
        )
        if table is None or table.empty:
            result[column] = 1.0
            continue
        any_supplied = True
        table = table.copy()
        _normalize_delivery_fractions(table, table_name)
        default_mask = table[COL_PID].isna() & table[COL_OID].isna()
        defaults = table[default_mask]
        if len(defaults) > 1:
            raise ValueError(f"{table_name} may contain at most one NULL/NULL default row")
        partial_null = table[COL_PID].isna() ^ table[COL_OID].isna()
        if partial_null.any():
            raise ValueError(
                f"{table_name} supports exact pid/oid rows or one row with both pid and oid NULL"
            )
        default = 1.0 if defaults.empty else float(defaults.iloc[0]["value"])
        exact_rows = table[~default_mask]
        exact = {
            (int(row[COL_PID]), str(row[COL_OID])): float(row["value"])
            for _, row in exact_rows.iterrows()
        }
        unknown = sorted(set(exact) - valid_pairs, key=lambda pair: (pair[0], pair[1]))
        if unknown:
            raise ValueError(
                f"{table_name} references parcel/outlet relationships not present in parcel_outlets: {unknown[:10]}"
            )
        result[column] = [exact.get(pair, default) for pair in zip(result[COL_PID], result[COL_OID])]

    if not any_supplied:
        logger.verbose("No delivery-ratio input tables present; using neutral defaults")
    return result.reset_index(drop=True)


def _complete_delivery_ratio_defaults(
    delivery_ratios: Optional[pd.DataFrame],
    parcel_out_map: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Return a complete parcel/outlet delivery table with neutral defaults.

    Parameters
    ----------
    delivery_ratios : Optional[pd.DataFrame]
        Parcel-to-outlet delivery-ratio table, if configured.
    parcel_out_map : Mapping[str, Sequence[str]]
        Mapping from parcel IDs to connected outlet IDs.

    Returns
    -------
    pd.DataFrame
        Complete parcel-to-outlet delivery-ratio table.

    Raises
    ------
    ValueError
        If any configured delivery-ratio value lies outside ``[0, 1]``.
    """
    columns = [COL_PID, COL_OID, COL_SDR_F_TO_S, COL_SDR_S_TO_O, COL_NDR_F_TO_S, COL_NDR_S_TO_O]
    if delivery_ratios is None:
        out = pd.DataFrame(columns=columns)
    else:
        out = delivery_ratios.copy()
    existing = {(str(row[COL_PID]), str(row[COL_OID])) for _, row in out.iterrows()}
    rows: List[Dict[str, Any]] = []
    for pid, outlet_ids in parcel_out_map.items():
        for oid in outlet_ids:
            key = (str(pid), str(oid))
            if key in existing:
                continue
            rows.append({
                COL_PID: pid,
                COL_OID: key[1],
                COL_SDR_F_TO_S: 1.0,
                COL_SDR_S_TO_O: 1.0,
                COL_NDR_F_TO_S: 1.0,
                COL_NDR_S_TO_O: 1.0,
            })
    if rows:
        defaults = pd.DataFrame(rows, columns=columns)
        out = defaults if out.empty else pd.concat([out, defaults], ignore_index=True)
    for column in (COL_SDR_F_TO_S, COL_SDR_S_TO_O, COL_NDR_F_TO_S, COL_NDR_S_TO_O):
        if column not in out.columns:
            out[column] = pd.Series(dtype=float)
        out[column] = pd.to_numeric(out[column], errors="raise")
        validate_numeric_columns_in_domain(
            out, [column], FRACTION_DOMAIN, CFG_DELIVERY_RATIOS
        )
    return out.reset_index(drop=True)
