"""Validate HUC-specific PLET urban inputs and expand them to urban parcels."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from basin_bmp_sim.common.parameter_bounds import (
    CN_DOMAIN,
    FRACTION_DOMAIN,
    NONNEGATIVE_DOMAIN,
    validate_numeric_columns_in_domain,
)
from basin_bmp_sim.common.table_normalization import require_columns, validate_unique_rows


URBAN_TABLE = "plet_urban_categories"
URBAN_CATEGORIES = frozenset({
    "commercial", "industrial", "institutional", "transportation",
    "multi_family", "single_family", "urban_cultivated", "vacant_developed", "open_space",
})
_FRACTIONS = ["area_fraction", "impervious_fraction"]
_CURVE_NUMBERS = ["cn_a", "cn_b", "cn_c", "cn_d"]
_CONCENTRATIONS = ["tn_mg_l", "tp_mg_l", "tss_mg_l"]


def resolve_urban_categories(
    table: pd.DataFrame,
    urban_mapping: pd.DataFrame,
    huc_ids: Iterable[str],
    pollutants: Iterable[str] | str,
) -> pd.DataFrame:
    """Expand each active HUC's nine category rows to its urban parcels.

    Parameters
    ----------
    table : pandas.DataFrame
        HUC category inputs with normalized text HUC identifiers.
    urban_mapping : pandas.DataFrame
        Parcel-to-HUC assignments restricted to modeled urban parcels.
    huc_ids : iterable of str
        Identifiers from the validated polygon layer.
    pollutants : iterable of str or str
        Requested constituents. BOD requires its own concentration column.

    Returns
    -------
    pandas.DataFrame
        One row per urban parcel and category, including the parent HUC.

    Raises
    ------
    ValueError
        If keys or physical values are invalid, or any modeled urban HUC
        lacks a complete set of categories with area shares summing to one.
    """
    if "pid" in table:
        raise ValueError(f"{URBAN_TABLE} must omit pid and use huc_id for parcel assignment")
    if isinstance(pollutants, str):
        pollutants = [pollutants]
    concentrations = _CONCENTRATIONS.copy()
    if "bod_mg_l" in table or any(str(p).strip().upper() == "BOD" for p in pollutants):
        concentrations.append("bod_mg_l")
    keys = ["huc_id", "category"]
    numeric = _FRACTIONS + _CURVE_NUMBERS + concentrations
    require_columns(table, keys + numeric, URBAN_TABLE)
    rows = table[keys + numeric].copy()
    unknown = set(rows.huc_id) - set(huc_ids)
    if unknown:
        raise ValueError(f"{URBAN_TABLE} references HUCs absent from the spatial layer: {sorted(unknown)[:10]}")
    rows["category"] = rows.category.astype("string").str.strip().str.lower()
    invalid = ~rows.category.isin(URBAN_CATEGORIES)
    if invalid.any():
        raise ValueError(f"{URBAN_TABLE} has unknown category values: {rows.category[invalid].unique()[:10].tolist()}")
    validate_unique_rows(rows, keys, URBAN_TABLE)
    validate_numeric_columns_in_domain(rows, _FRACTIONS, FRACTION_DOMAIN, URBAN_TABLE)
    validate_numeric_columns_in_domain(rows, _CURVE_NUMBERS, CN_DOMAIN, URBAN_TABLE)
    validate_numeric_columns_in_domain(rows, concentrations, NONNEGATIVE_DOMAIN, URBAN_TABLE)
    rows[numeric] = rows[numeric].astype(float)

    # Uniqueness and the restricted vocabulary make nine rows a complete set.
    active = rows[rows.huc_id.isin(urban_mapping.huc_id)]
    groups = active.groupby("huc_id")
    counts = groups.size().reindex(urban_mapping.huc_id.unique(), fill_value=0)
    incomplete = counts[counts != len(URBAN_CATEGORIES)]
    if not incomplete.empty:
        raise ValueError(f"{URBAN_TABLE} requires all nine categories for urban HUCs: {incomplete.index[:10].tolist()}")
    totals = groups.area_fraction.sum()
    bad = totals[(totals - 1.0).abs() > 1e-9]
    if not bad.empty:
        raise ValueError(f"{URBAN_TABLE} area_fraction must sum to 1 per urban HUC: {bad.head(10).to_dict()}")
    return urban_mapping[["pid", "huc_id"]].merge(active, on="huc_id")
