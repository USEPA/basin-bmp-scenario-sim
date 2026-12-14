"""Convert the three detailed PLET urban reference sheets to category inputs."""

from __future__ import annotations

import math

import pandas as pd


TABLE = "plet_urban_categories"
CURVES = "6a. Detailed Urban Reference"
SHARES = "8. Urban Land Use Distribution"
CONCENTRATIONS = "Urban pollutant concentration"

# Canonical category (normalized Table 6a SHG), Table 8 percent column,
# event mean concentration column and impervious fraction. The last is
# EPA PLET User's Guide, October 2024, Appendix C, Equation 55 (p. C-11).
CATEGORIES = {
    "commercial": ("COMMERCIAL_PERC", "COMMERCIAL", .85),
    "industrial": ("INDUSTRIAL_PERC", "INDUSTRIAL", .70),
    "institutional": ("INSTITUTIONAL_PERC", "INSTITUTIONAL", .50),
    "transportation": ("TRANSPORTATION_PERC", "TRANSPORT", .95),
    "multi_family": ("MULTI_FAMILY_PERC", "MULTI_FAMILY", .75),
    "single_family": ("SINGLE_FAMILY_PERC", "SINGLE_FAMILY", .30),
    "urban_cultivated": ("URBAN_CULTIVATED", "URBAN_CULTIVATED", .01),
    "vacant_developed": ("VACANT", "VACANT", .70),
    "open_space": ("OPEN_SPACE_PERC", "OPEN_SPACE", .01),
}
SHARE_COLUMNS = {share for share, _, _ in CATEGORIES.values()}
EMC_COLUMNS = {emc for _, emc, _ in CATEGORIES.values()}
CN_COLUMNS = ("cn_a", "cn_b", "cn_c", "cn_d")
POLLUTANT_COLUMNS = ("tn_mg_l", "tp_mg_l", "tss_mg_l")


def urban_categories(hucs: set[str], shares: pd.DataFrame, curves: pd.DataFrame,
                     concentrations: pd.DataFrame) -> pd.DataFrame:
    """Join categories by label, retaining each CN for nonlinear runoff evaluation.

    Parameters
    ----------
    hucs : set of str
        Retained HUC12 identifiers.
    shares : pandas.DataFrame
        Table 8 indexed by HUC12, with urban area shares in percent.
    curves : pandas.DataFrame
        Table 6a curve numbers with the export's SHG category column.
    concentrations : pandas.DataFrame
        Urban pollutant rows with category concentrations in mg/L.

    Returns
    -------
    pandas.DataFrame
        Fixed urban properties keyed by HUC12 and canonical category.
    """
    if missing := hucs - set(shares.index):
        raise ValueError(f"PLET Table 8 missing HUC12s: {sorted(missing)}")
    curves = curves.set_index(
        curves["SHG"].astype(str).str.strip().str.lower().str.replace(r"[-_\s]+", "_", regex=True)
    )
    if not curves.index.is_unique or set(curves.index) != CATEGORIES.keys():
        raise ValueError("PLET Table 6a requires exactly one curve row for each urban category")
    emc = concentrations.set_index(concentrations["POLLUTANT"].astype(str).str.strip().str.upper())
    pollutants = ["TN", "TP", "TSS"]
    if "BOD" in emc.index:
        pollutants.append("BOD")
    for pollutant in pollutants:
        if (emc.index == pollutant).sum() != 1:
            raise ValueError(f"PLET urban concentrations require exactly one {pollutant} row")

    records = []
    for huc in sorted(hucs):
        for category, (share, column, impervious) in CATEGORIES.items():
            records.append({
                "huc_id": huc, "category": category,
                "area_fraction": shares.at[huc, share], "impervious_fraction": impervious,
                **{f"cn_{group.lower()}": curves.at[category, group] for group in "ABCD"},
                **{f"{pol.lower()}_mg_l": emc.at[pol, column] for pol in pollutants},
            })
    rows = pd.DataFrame.from_records(records)
    rows["area_fraction"] = pd.to_numeric(rows["area_fraction"], errors="coerce") / 100
    return validate_categories(rows)


def validate_categories(rows: pd.DataFrame) -> pd.DataFrame:
    """Check the detail table on import and before a GeoPackage refresh.

    Parameters
    ----------
    rows : pandas.DataFrame
        Urban categories for the retained watersheds.

    Returns
    -------
    pandas.DataFrame
        Numeric inputs with the optional BOD column preserved.
    """
    columns = ["huc_id", "category", "area_fraction", "impervious_fraction",
               *CN_COLUMNS, *POLLUTANT_COLUMNS]
    if "bod_mg_l" in rows:
        columns.append("bod_mg_l")
    if missing := set(columns) - set(rows):
        raise ValueError(f"{TABLE} missing columns: {sorted(missing)}")
    rows = rows[columns].copy()
    rows["category"] = rows.category.astype("string").str.strip().str.lower()
    for column in columns[2:]:
        values = pd.to_numeric(rows[column], errors="coerce").astype(float)
        valid = values.map(math.isfinite) & (values >= 0)
        if column in CN_COLUMNS:
            valid &= (values > 0) & (values <= 100)
        elif column.endswith("_fraction"):
            valid &= values <= 1
        if not valid.all():
            bad = rows.loc[~valid].iloc[0]
            raise ValueError(f"{TABLE} invalid {column} in {bad.huc_id} {bad.category}")
        rows[column] = values
    for huc, group in rows.groupby("huc_id"):
        if not group.category.is_unique or set(group.category) != CATEGORIES.keys():
            raise ValueError(f"{TABLE} requires nine unique categories in {huc}")
        if not math.isclose(group.area_fraction.sum(), 1., rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{TABLE} area fractions in {huc} must sum to one (Table 8 total 100%)")
    return rows
