"""Unit validation and conversion for model numeric inputs.

The model uses canonical internal units. When a numeric input row supplies a
``unit`` or ``units`` value, this module validates that unit and converts all
statistics for the row to the canonical internal unit before sampling. Rows
that omit unit metadata are assumed to already use the documented canonical
units for their scientific quantity.

Only unambiguous multiplicative conversions are supported. In particular,
RUSLE R and K factors are not independently converted between empirical unit
systems because those factors are coupled in the RUSLE equation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


FT_TO_M = 0.3048
M2_PER_HA = 10_000.0
INCH_OVER_HA_TO_LITERS = 254_000.0
TON_PER_ACRE_TO_KG_PER_HA = 907.18474 / 0.40468564224


@dataclass(frozen=True)
class UnitSpec:
    """Describe one canonical unit and accepted conversion aliases."""

    canonical: str
    aliases: Mapping[str, float]


def _unit_key(value: object) -> str:
    """Normalize a human-authored unit label for comparison.

    Parameters
    ----------
    value : object
        Unit label normalized for case, whitespace and spelling aliases.

    Returns
    -------
    str
        Normalized key used to compare supported unit labels.
    """
    text = str(value).strip().lower()
    text = text.replace("µ", "u").replace("μ", "u")
    text = text.replace("²", "2").replace("^2", "2")
    text = text.replace("·", "*").replace("×", "*")
    text = text.replace("$", "usd")
    text = text.replace("_", " ")
    text = re.sub(r"\bper\b", "/", text)
    return re.sub(r"\s+", "", text)


def _spec(canonical: str, aliases: Mapping[str, float]) -> UnitSpec:
    """Create a unit specification with normalized aliases.

    Parameters
    ----------
    canonical : str
        Canonical output unit label.
    aliases : mapping of str to float
        Aliases mapped to their multiplicative conversion factors.

    Returns
    -------
    UnitSpec
        Immutable unit definition with normalized aliases.
    """
    normalized = {_unit_key(canonical): 1.0}
    normalized.update({_unit_key(label): float(factor) for label, factor in aliases.items()})
    return UnitSpec(canonical=canonical, aliases=normalized)


FRACTION_SPEC = _spec(
    "fraction",
    {
        "ratio": 1.0, "decimal": 1.0, "dimensionless": 1.0, "unitless": 1.0, "1": 1.0,
        "percent": 0.01, "pct": 0.01, "%": 0.01,
    },
)
PERCENT_SPEC = _spec(
    "percent",
    {
        "pct": 1.0, "%": 1.0, "fraction": 100.0, "ratio": 100.0, "decimal": 100.0,
        "dimensionless": 100.0, "unitless": 100.0, "1": 100.0,
    },
)
DIMENSIONLESS_SPEC = _spec(
    "dimensionless", {"unitless": 1.0, "1": 1.0, "ratio": 1.0, "index": 1.0}
)
PRECIP_SPEC = _spec(
    "in/year",
    {
        "in/yr": 1.0, "inch/year": 1.0, "inches/year": 1.0, "inch/yr": 1.0,
        "inches/yr": 1.0, "mm/year": 1.0 / 25.4, "mm/yr": 1.0 / 25.4,
        "cm/year": 1.0 / 2.54, "cm/yr": 1.0 / 2.54, "m/year": 100.0 / 2.54,
        "m/yr": 100.0 / 2.54,
    },
)
EVENT_PRECIP_SPEC = _spec(
    "in/event",
    {
        "in": 1.0, "inch": 1.0, "inches": 1.0, "inch/event": 1.0,
        "inches/event": 1.0, "in/storm": 1.0, "inch/storm": 1.0,
        "inches/storm": 1.0, "mm": 1.0 / 25.4, "mm/event": 1.0 / 25.4,
        "mm/storm": 1.0 / 25.4, "cm": 1.0 / 2.54, "cm/event": 1.0 / 2.54,
        "cm/storm": 1.0 / 2.54,
    },
)
DAYS_PER_YEAR_SPEC = _spec(
    "days/year",
    {"day/year": 1.0, "days/yr": 1.0, "day/yr": 1.0, "d/year": 1.0, "d/yr": 1.0},
)
CONCENTRATION_SPEC = _spec(
    "mg/L",
    {
        "mg/liter": 1.0, "mg/litre": 1.0, "ug/L": 1.0e-3, "ug/liter": 1.0e-3,
        "ug/litre": 1.0e-3, "g/L": 1.0e3, "g/liter": 1.0e3, "g/litre": 1.0e3,
        "mg/m3": 1.0e-3, "g/m3": 1.0, "kg/m3": 1.0e3,
    },
)
LOAD_RATE_SPEC = _spec(
    "kg/ha/yr",
    {
        "kg/ha/year": 1.0, "kg/hectare/yr": 1.0, "kg/hectare/year": 1.0,
        "kg/ac/yr": 1.0 / 0.40468564224, "kg/acre/yr": 1.0 / 0.40468564224,
        "lb/ha/yr": 0.45359237, "lb/hectare/yr": 0.45359237,
        "lb/ac/yr": 0.45359237 / 0.40468564224,
        "lb/acre/yr": 0.45359237 / 0.40468564224,
        "lb/ac/year": 0.45359237 / 0.40468564224,
        "lb/acre/year": 0.45359237 / 0.40468564224, "g/m2/yr": 10.0,
        "g/m2/year": 10.0, "mg/m2/yr": 0.01, "mg/m2/year": 0.01,
        "kg/km2/yr": 0.01, "kg/km2/year": 0.01,
    },
)
MASS_RATE_SPEC = _spec(
    "kg/yr",
    {
        "kg/year": 1.0, "g/yr": 1.0e-3, "g/year": 1.0e-3, "mg/yr": 1.0e-6,
        "mg/year": 1.0e-6, "lb/yr": 0.45359237, "lb/year": 0.45359237,
        "ton/yr": 907.18474, "ton/year": 907.18474, "tons/yr": 907.18474,
        "tons/year": 907.18474, "metric ton/yr": 1000.0, "metric ton/year": 1000.0,
        "tonne/yr": 1000.0, "tonne/year": 1000.0,
    },
)
EXCRETION_RATE_SPEC = _spec(
    "kg/1000kg/day",
    {
        "kg/1000 kg live animal mass/day": 1.0,
        "g/1000kg/day": 1.0e-3,
    },
)
ANIMAL_MASS_SPEC = _spec("kg", {"g": 1.0e-3, "lb": 0.45359237})
COST_AREA_SPEC = _spec(
    "usd/ha",
    {
        "usd/hectare": 1.0, "usd/ac": 1.0 / 0.40468564224,
        "usd/acre": 1.0 / 0.40468564224, "usd/m2": 10000.0,
        "usd per unit area": 1.0,
    },
)
COST_LENGTH_SPEC = _spec(
    "usd/m",
    {
        "usd/meter": 1.0, "usd/metre": 1.0, "usd/ft": 1.0 / 0.3048,
        "usd/foot": 1.0 / 0.3048, "usd/km": 0.001, "usd per unit length": 1.0,
    },
)
COST_PROJECT_SPEC = _spec(
    "usd/project",
    {"usd/bmp": 1.0, "usd/practice": 1.0, "usd/each": 1.0, "usd/unit": 1.0},
)
RUSLE_R_SPEC = _spec(
    "rusle-r-us-customary",
    {
        "us customary rusle r": 1.0, "us-customary-rusle-r": 1.0, "plet-r": 1.0,
        "index": 1.0,
    },
)
RUSLE_K_SPEC = _spec(
    "rusle-k-us-customary",
    {
        "us customary rusle k": 1.0, "us-customary-rusle-k": 1.0, "plet-k": 1.0,
        "ton acre hour/(acre foot ton inch)": 1.0,
    },
)

_KIND_SPECS: Dict[str, Tuple[UnitSpec, ...]] = {
    "fraction": (FRACTION_SPEC,),
    "percent": (PERCENT_SPEC,),
    "dimensionless": (DIMENSIONLESS_SPEC,),
    "precip": (PRECIP_SPEC,),
    "event_precip": (EVENT_PRECIP_SPEC,),
    "days_per_year": (DAYS_PER_YEAR_SPEC,),
    "concentration": (CONCENTRATION_SPEC,),
    "load_rate": (LOAD_RATE_SPEC,),
    "mass_rate": (MASS_RATE_SPEC,),
    "excretion_rate": (EXCRETION_RATE_SPEC,),
    "animal_mass": (ANIMAL_MASS_SPEC,),
    "cost": (COST_AREA_SPEC, COST_LENGTH_SPEC, COST_PROJECT_SPEC),
    "rusle_r": (RUSLE_R_SPEC,),
    "rusle_k": (RUSLE_K_SPEC,),
}


def row_unit(row: Mapping[str, Any]) -> Optional[Any]:
    """Return a supplied ``units``/``unit`` value, if any.

    Parameters
    ----------
    row : mapping
        One input row, including its statistics and optional unit metadata.

    Returns
    -------
    object or None
        Supplied unit/units metadata, or None when neither field is populated.
    """
    from basin_bmp_sim.common.table_normalization import is_nonblank

    for column in ("units", "unit"):
        if column in row and is_nonblank(row.get(column)):
            return row.get(column)
    return None


def _find_spec(unit: Any, specs: Sequence[UnitSpec]) -> Tuple[UnitSpec, float]:
    """Resolve a unit label against candidate physical unit categories.

    Parameters
    ----------
    unit : str
        User-supplied physical or economic unit label.
    specs : sequence of UnitSpec
        Candidate categories compatible with the input quantity.

    Returns
    -------
    tuple of UnitSpec and float
        Matching specification and factor converting the input to its canonical
        unit.
    """
    key = _unit_key(unit)
    matches = [(spec, spec.aliases[key]) for spec in specs if key in spec.aliases]
    if not matches:
        allowed = sorted({spec.canonical for spec in specs})
        raise ValueError(
            f"Unsupported or dimensionally incompatible unit {unit!r}; "
            f"expected a unit convertible to {allowed}"
        )
    first_spec, first_factor = matches[0]
    if any(abs(factor - first_factor) > 0.0 for _, factor in matches[1:]):
        raise ValueError(f"Ambiguous unit label {unit!r}; provide a more explicit unit")
    return first_spec, float(first_factor)


def infer_unit_kind(
    row: Mapping[str, Any], *, expected_kind: Optional[str] = None
) -> Optional[str]:
    """Infer an expected unit kind from model-row metadata when possible.

    Parameters
    ----------
    row : mapping
        One input row, including its statistics and optional unit metadata.
    expected_kind : str or None, optional
        Expected physical unit category; None infers the category from row
        metadata or the supplied label.

    Returns
    -------
    str or None
        Unit category inferred from explicit context or recognized row metadata.
    """
    from basin_bmp_sim.common.table_normalization import is_nonblank

    if expected_kind is not None:
        return expected_kind
    if "parameter" in row and is_nonblank(row.get("parameter")):
        from basin_bmp_sim.science.annual.parameters import parameter_unit_kind

        return parameter_unit_kind(row.get("parameter"))
    if "cps" in row and "pollutant" in row:
        return "fraction"
    if "cps" in row and row_unit(row) is not None:
        return "cost"
    if "pathway" in row and "pollutant" in row:
        return "load_rate"
    return None


def convert_statistics(
    stats: Mapping[str, Any],
    unit: Any,
    *,
    expected_kind: Optional[str] = None,
) -> Tuple[Dict[str, float], str]:
    """Convert numeric statistics from ``unit`` to a canonical model unit.

    Parameters
    ----------
    stats : mapping of str to float
        Fixed value or canonical distribution statistics to validate or convert.
    unit : str
        User-supplied physical or economic unit label.
    expected_kind : str or None, optional
        Expected physical unit category; None infers the category from row
        metadata or the supplied label.

    Returns
    -------
    tuple of dict and str
        Canonical numeric statistics and the canonical unit label.
    """
    from basin_bmp_sim.common.table_normalization import is_nonblank

    numeric = {str(key).strip().lower(): float(value) for key, value in stats.items()}
    if not is_nonblank(unit):
        return numeric, ""
    if expected_kind is not None:
        if expected_kind not in _KIND_SPECS:
            raise ValueError(f"Unknown expected unit kind {expected_kind!r}")
        spec, factor = _find_spec(unit, _KIND_SPECS[expected_kind])
    else:
        candidates = []
        for kind, specs in _KIND_SPECS.items():
            try:
                spec, factor = _find_spec(unit, specs)
            except ValueError:
                continue
            candidates.append((kind, spec, factor))
        unique = {(spec.canonical, factor) for _, spec, factor in candidates}
        if len(unique) != 1:
            raise ValueError(
                f"Unit {unit!r} requires table or parameter context to determine "
                "the intended physical dimension"
            )
        _, spec, factor = candidates[0]
    return {key: float(value) * factor for key, value in numeric.items()}, spec.canonical


def convert_row_statistics(
    row: Mapping[str, Any],
    stats: Mapping[str, Any],
    *,
    expected_kind: Optional[str] = None,
) -> Dict[str, float]:
    """Convert one input row's statistics to canonical internal units.

    Parameters
    ----------
    row : mapping
        One input row, including its statistics and optional unit metadata.
    stats : mapping of str to float
        Fixed value or canonical distribution statistics to validate or convert.
    expected_kind : str or None, optional
        Expected physical unit category; None infers the category from row
        metadata or the supplied label.

    Returns
    -------
    dict of str to float
        Statistics converted using this row's unit metadata, or unchanged
        numeric values when no unit was supplied.
    """
    unit = row_unit(row)
    if unit is None:
        return {str(key).strip().lower(): float(value) for key, value in stats.items()}
    kind = infer_unit_kind(row, expected_kind=expected_kind)
    converted, _ = convert_statistics(stats, unit, expected_kind=kind)
    return converted


def convert_sampling_mapping(
    stats: Mapping[str, Any],
    *,
    expected_kind: Optional[str] = None,
) -> Dict[str, float]:
    """Extract and unit-normalize statistics from a runtime sampling mapping.

    Parameters
    ----------
    stats : mapping of str to float
        Fixed value or canonical distribution statistics to validate or convert.
    expected_kind : str or None, optional
        Expected physical unit category; None infers the category from row
        metadata or the supplied label.

    Returns
    -------
    dict of str to float
        Recognized numeric statistics expressed in canonical physical units.
    """
    import pandas as pd

    metadata = {"unit", "units", "notes", "sample_group"}
    numeric: Dict[str, float] = {}
    for key, value in stats.items():
        label = str(key).strip().lower()
        if label in metadata or pd.isna(value):
            continue
        if label in {
            "value", "mean", "average", "avg", "sd", "std",
            "min", "minimum", "max", "maximum",
        }:
            numeric[label] = float(value)
        elif label.startswith("p") and label[1:].isdigit():
            numeric[label] = float(value)
    unit = row_unit(stats)
    if unit is None:
        return numeric
    converted, _ = convert_statistics(numeric, unit, expected_kind=expected_kind)
    return converted


def canonical_cost_unit(unit: Any) -> Tuple[str, float]:
    """Return canonical BMP cost unit and conversion factor.

    Parameters
    ----------
    unit : str
        User-supplied physical or economic unit label.

    Returns
    -------
    tuple of str and float
        Canonical USD/ha, USD/m or USD/project unit and its conversion factor.
    """
    spec, factor = _find_spec(unit, _KIND_SPECS["cost"])
    return spec.canonical, factor


def convert_cost_value(value: Any, unit: Any) -> float:
    """Convert one BMP cost-rate value to its canonical rate unit.

    Parameters
    ----------
    value : float
        Cost rate in the supplied economic unit.
    unit : str
        User-supplied physical or economic unit label.

    Returns
    -------
    float
        Cost rate converted to the matching canonical unit.
    """
    _, factor = canonical_cost_unit(unit)
    return float(value) * factor
