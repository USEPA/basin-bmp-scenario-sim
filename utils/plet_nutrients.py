"""Read annual agricultural and nonagricultural chemistry from EPA PLET Tables 7 and 7a."""

from __future__ import annotations

import math

import pandas as pd


# Table 2 and Animal Weight do not use the same label for hogs. Some exports
# also include young animals without corresponding reference weights.
ANIMAL_FIELDS = ("BEEF_CATTLE", "DAIRY_CATTLE", "SWINE", "SHEEP", "HORSE",
                 "CHICKEN", "TURKEY", "DUCK")
OPTIONAL_COHORTS = ("YOUNG_BEEF", "YOUNG_DAIRY_STOCK", "FEEDER_PIG")
MONTH_FIELDS = {"cropland": "NUM_MON_MANURE_CROP", "pastureland": "NUM_MON_MANURE_PAST"}
DENSITY_AREAS = ("agricultural", "watershed")
MANURE_SOURCES = ("external", "workbook")
# The six manured rows all have the same description. The numbered label
# (e.g. 2a) ties each to its parent even when the worksheet has been sorted.
AG_ROWS = {"cropland": ("1. l-cropland", "2. m-cropland", "3. h-cropland"),
           "pastureland": ("4. l-pastureland", "5. m-pastureland", "6. h-pastureland")}
OTHER_ROWS = {"forest": "7. forest", "user_defined": "8. user defined"}


def _nonnegative(value: object, label: str) -> float:
    """Read an observed quantity without treating blank cells as zero.

    Parameters
    ----------
    value : object
        Workbook cell value.
    label : str
        Location for error messages.

    Returns
    -------
    float
        Finite nonnegative measurement.
    """
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric, got {value!r}") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and nonnegative, got {value!r}")
    return number


def _chemistry(rows: pd.DataFrame, sheet: str) -> dict[str, tuple[float, float]]:
    """Index concentrations by the full export label, independently of row order.

    Parameters
    ----------
    rows : pandas.DataFrame
        Exported LANDUSE, N and P columns.
    sheet : str
        Worksheet number.

    Returns
    -------
    dict
        Normalized label to nitrogen and phosphorus in mg/L.
    """
    values = {}
    for row in rows.itertuples(index=False):
        key = " ".join(str(row.LANDUSE).lower().replace("_", " ").split())
        if sheet == "7a" and key == "feedlots":
            continue
        if key in values:
            raise ValueError(f"Duplicate PLET Table {sheet} LANDUSE {row.LANDUSE!r}")
        values[key] = (_nonnegative(row.N, f"Table {sheet} {key} N"),
                       _nonnegative(row.P, f"Table {sheet} {key} P"))
    if sheet == "7":
        expected = set(OTHER_ROWS.values())
        for labels in AG_ROWS.values():
            expected.update(labels)
            expected.update(f"{label[0]}a. w/ manure" for label in labels)
    else:
        expected = {"urban", "cropland", "pastureland", "forest", "user defined"}
    if expected != values.keys():
        raise ValueError(f"PLET Table {sheet} LANDUSE mismatch. Missing {sorted(expected - values.keys())}, "
                         f"unexpected {sorted(values.keys() - expected)}")
    return values


def _density_class(pounds: float, acres: float) -> int:
    """Apply the low, medium and high live-weight boundaries in Table 7.

    Parameters
    ----------
    pounds : float
        Total live animal weight in the HUC.
    acres : float
        Positive reference acreage.

    Returns
    -------
    int
        Index into the ordered Table 7 classes.
    """
    density = pounds / acres
    return 0 if density <= 1500 else 2 if density >= 2500 else 1


def _livestock(huc: str, land: pd.Series, animals: pd.Series, weights: pd.Series,
               density_area: str | None) -> tuple[int, str]:
    """Resolve the HUC livestock class and record the acreage basis.

    Parameters
    ----------
    huc : str
        Watershed identifier.
    land, animals, weights : pandas.Series
        Table 1, Table 2 and Animal Weight records.
    density_area : str or None
        Explicit acreage convention, or require agreement between conventions.

    Returns
    -------
    tuple
        Table 7 class index and provenance for the output row.
    """
    pounds = 0.0
    for field in (*ANIMAL_FIELDS, *OPTIONAL_COHORTS):
        count = _nonnegative(animals.get(field, 0), f"{huc} {field} count")
        if not count:
            continue
        key = "HOG" if field == "SWINE" else field
        if key not in weights or pd.isna(weights[key]):
            raise ValueError(f"{huc} needs Animal Weight {key} for positive {field} count")
        weight = _nonnegative(weights[key], f"{huc} Animal Weight {key}")
        if not weight:
            raise ValueError(f"{huc} Animal Weight {key} must be positive")
        pounds += count * weight
    areas = {"agricultural": _nonnegative(land.CROPLAND, f"{huc} CROPLAND")
             + _nonnegative(land.PASTURELAND, f"{huc} PASTURELAND"),
             "watershed": _nonnegative(land.TOTAL, f"{huc} TOTAL")}
    if not pounds:
        return 0, "no livestock"
    if density_area is None:
        if not all(areas.values()) or len({_density_class(pounds, a) for a in areas.values()}) != 1:
            raise ValueError(f"{huc} Table 7 livestock class depends on acreage. "
                             "Specify --density-area agricultural or watershed")
        return _density_class(pounds, areas["agricultural"]), (
            f"{pounds:g} lb, same class on {areas['agricultural']:g} agricultural "
            f"and {areas['watershed']:g} watershed acres")
    acres = areas[density_area]
    if not acres:
        raise ValueError(f"{huc} needs positive {density_area} acreage for livestock density")
    return _density_class(pounds, acres), f"{pounds:g} lb / {acres:g} {density_area} acres"


def nutrient_tables(
    hucs: set[str], watershed: pd.DataFrame, animals: pd.DataFrame, weights: pd.DataFrame,
    runoff: pd.DataFrame, groundwater: pd.DataFrame, *,
    manure_source: str | None, density_area: str | None,
) -> dict[str, pd.DataFrame]:
    """Resolve Table 7 runoff and Table 7a shallow groundwater separately.

    Parameters
    ----------
    hucs : set of str
        Retained HUC12 identifiers.
    watershed, animals : pandas.DataFrame
        Tables 1 and 2 keyed by HUC12.
    weights, runoff, groundwater : pandas.DataFrame
        Animal Weight and the two concentration reference sheets.
    manure_source : str or None
        Include workbook exposure or leave manure for an external calculation.
    density_area : str or None
        Livestock density acreage convention.

    Returns
    -------
    dict
        HUC12 concentration tables in mg/L, excluding surface TSS.
    """
    if manure_source is not None and manure_source not in MANURE_SOURCES:
        raise ValueError(f"manure_source must be one of {MANURE_SOURCES}")
    if density_area is not None and density_area not in DENSITY_AREAS:
        raise ValueError(f"density_area must be one of {DENSITY_AREAS}")
    if len(weights) != 1:
        raise ValueError("Expected one Animal Weight reference row")
    for sheet, frame in (("1", watershed), ("2", animals)):
        missing = hucs - set(frame.index)
        if missing:
            raise ValueError(f"PLET sheet {sheet} missing HUC12s: {sorted(missing)}")
    surface = _chemistry(runoff, "7")
    subsurface = _chemistry(groundwater, "7a")
    rows = {"surface_concentration": [], "subsurface_concentration": []}
    for huc in sorted(hucs):
        livestock = animals.loc[huc]
        level, basis = _livestock(huc, watershed.loc[huc], livestock, weights.iloc[0], density_area)
        for label, pair in subsurface.items():
            for pollutant, value in zip(("TN", "TP"), pair):
                rows["subsurface_concentration"].append(dict(
                    huc_id=huc, land_cover=label.replace(" ", "_"), pollutant=pollutant,
                    value=value, units="mg/L", notes=f"PLET Table 7a groundwater, {label}"))
        for cover in (*AG_ROWS, *OTHER_ROWS):
            months = 0.0
            if cover in AG_ROWS:
                label = AG_ROWS[cover][level]
                field = MONTH_FIELDS[cover]
                reported = _nonnegative(livestock[field], f"{huc} {field}")
                if reported > 12:
                    raise ValueError(f"{huc} {field} must be between 0 and 12 months")
                if reported and manure_source is None:
                    raise ValueError(f"{huc} {field} is positive. Choose --manure-source external "
                                     "for separate manure loads or workbook for Table 7 only")
                months = reported if manure_source == "workbook" else 0.0
                note = (f"PLET Table 7 runoff, {label}, {basis}, "
                        f"manure months reported {reported:g}, included {months:g}")
            else:
                label = OTHER_ROWS[cover]
                note = f"PLET Table 7 runoff, {label}"
            pair = surface[label]
            if months:
                # EPA PLET Appendix C, Eq. 15. Exposure affects surface water only.
                manured = surface[f"{label[0]}a. w/ manure"]
                pair = tuple((1 - months / 12) * a + (months / 12) * b
                             for a, b in zip(pair, manured))
            for pollutant, value in zip(("TN", "TP"), pair):
                record = dict(huc_id=huc, land_cover=cover, pollutant=pollutant,
                              value=value, units="mg/L", notes=note)
                if months:
                    record["plet_manure_months"] = months
                rows["surface_concentration"].append(record)
    return {name: pd.DataFrame.from_records(records) for name, records in rows.items()}
