"""Practice labels and default physical design families for conservation practice codes.

Scientific response methods are selected separately by the scientific model.
An unlisted code defaults to a full-host (infield) physical design.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from basin_bmp_sim.common.columns import COL_CPS

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class PracticeDefinition:
    """Default physical design for a conservation practice standard."""

    cps: int
    name: str
    design_family: str


CPS_FILTER_STRIP = 393
CPS_GRASSED_WATERWAY = 412
GRASSED_CODES = frozenset({CPS_GRASSED_WATERWAY, CPS_FILTER_STRIP})
CPS_CONSTRUCTED_WETLAND = 656

# Labels used in reports and selection logs.
BMP_CPS_NAME_MAP = {
    313: "Waste Storage Facility",
    329: "Residue Management (No-Till)",
    340: "Cover Crop",
    CPS_FILTER_STRIP: "Filter Strip",
    CPS_GRASSED_WATERWAY: "Grassed Waterway",
    590: "Nutrient Management",
    656: "Constructed Wetland",
}

CONSTRUCTED_WETLAND = PracticeDefinition(CPS_CONSTRUCTED_WETLAND, "Constructed wetland", "wetland")
WETLAND_RESTORATION = PracticeDefinition(657, "Wetland restoration", "wetland")
FILTER_STRIP = PracticeDefinition(CPS_FILTER_STRIP, "Filter strip", "grassed")
GRASSED_WATERWAY = PracticeDefinition(CPS_GRASSED_WATERWAY, "Grassed waterway", "grassed")
COVER_CROP = PracticeDefinition(340, "Cover crop", "infield")
NO_TILL = PracticeDefinition(329, "No till", "infield")
NUTRIENT_MANAGEMENT = PracticeDefinition(590, "Nutrient management", "infield")

PRACTICES = {p.cps: p for p in (
    CONSTRUCTED_WETLAND, WETLAND_RESTORATION, GRASSED_WATERWAY, FILTER_STRIP,
    COVER_CROP, NO_TILL, NUTRIENT_MANAGEMENT,
)}


def practice_report_name(cps: int | str) -> str:
    """Return the display label used in annual BMP records and summaries.

    Parameters
    ----------
    cps : int | str
        Conservation practice code identifying the physical or response method.

    Returns
    -------
    str
        The display label used in annual BMP records and summaries.
    """
    code = int(cps)
    return BMP_CPS_NAME_MAP.get(code, f"CPS {code}")


def resolve_practice(cps: int) -> PracticeDefinition:
    """Resolve a known practice or construct its generic infield definition.

    Parameters
    ----------
    cps : int
        Conservation practice code identifying the physical or response method.

    Returns
    -------
    PracticeDefinition
        Registered practice metadata, or a generic infield definition for an
        otherwise valid unregistered practice code.
    """
    code = int(cps)
    return PRACTICES.get(code, PracticeDefinition(code, f"CPS {code}", "infield"))


def design_family(cps: int) -> str:
    """Return the physical design family assigned to a practice.

    Parameters
    ----------
    cps : int
        Conservation practice code identifying the physical or response method.

    Returns
    -------
    str
        The physical design family assigned to a practice.
    """
    return resolve_practice(cps).design_family


def validate_grassed_labels(table: pd.DataFrame, label: str) -> None:
    """Reject explicitly conflicting practice identities in active input rows.

    Parameters
    ----------
    table : pandas.DataFrame
        Selected cost or response rows with normalized CPS and column names.
    label : str
        Input table for error messages.

    Notes
    -----
    Labels are optional. Check only recognized conflicts. A name alone
    cannot establish an alternative practice code or validate its rates.
    """
    for column in ("name", "bmp name", "bmp_name", "cps_name"):
        if column not in table:
            continue
        for index, row in table.loc[table[COL_CPS].isin(GRASSED_CODES), [COL_CPS, column]].iterrows():
            code = int(row[COL_CPS])
            name = re.sub("[^a-z0-9]+", " ", str(row[column]).lower()).strip()
            conflicts = (("filter strip", "grass buffer", "buffer grass", "vegetative filter strip")
                         if code == CPS_GRASSED_WATERWAY else ("grassed waterway", "grass waterway"))
            if any(name == term or name.startswith(term + " ") for term in conflicts):
                raise ValueError(
                    f"{label} row {index}: {row[column]!r} conflicts with CPS {code} "
                    f"({practice_report_name(code)}). Verify practice-specific inputs."
                )


def normalize_cps_column(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Normalize a CPS column and reject booleans, fractions, and non-finite codes.

    Parameters
    ----------
    df : pandas.DataFrame
        Table optionally containing a ``cps`` column; other attributes are
        retained without conversion.
    label : str
        Input/table label included in validation errors and diagnostics.

    Returns
    -------
    pandas.DataFrame
        Copy with finite integral ``cps`` values converted to integers and all
        other columns preserved. If ``cps`` is absent, the original frame is
        returned.
    """
    if COL_CPS not in df.columns:
        return df
    import numpy as np

    out = df.copy()
    normalized: list[int] = []
    for index, value in out[COL_CPS].items():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{label} row {index} cps must be a finite integer, not a boolean")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} row {index} cps={value!r} must be a finite integer") from exc
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"{label} row {index} cps={value!r} must be a finite integer")
        normalized.append(int(numeric))
    out[COL_CPS] = normalized
    return out
