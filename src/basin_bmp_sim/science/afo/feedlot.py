"""PLET feedlot concentrations and direct runoff loads."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from basin_bmp_sim.common.units import INCH_OVER_HA_TO_LITERS
from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in

from .parameters import (
    AFO_FEEDLOT_CURVE_NUMBERS as _FEEDLOT_CN,
    AFO_FEEDLOT_MAX_CONCENTRATIONS as _FEEDLOT_MAX_CONC,
    _finite,
)

# Screening assumptions for statistical-mode feedlot rainfall, not PLET defaults.
STAT_FEEDLOT_RAIN_DAYS = 120.0
STAT_FEEDLOT_RAIN_CORRECTION = 0.90
STAT_FEEDLOT_RUNOFF_DAY_FRACTION = 0.50


def annual_feedlot_exposure(animals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert realized mass-based cohorts to annual average feedlot counts.

    Assume occupancy is spread uniformly across the year's runoff events.
    Weight each cohort before summing equivalent animal units and applying
    the concentration ceiling. A 366-day cohort contributes 366/365 of
    the nominal annual exposure, consistent with excretion by animal-days.

    Parameters
    ----------
    animals : sequence of mapping
        Realized head counts and days per head used to calculate production.

    Returns
    -------
    list of dict
        Cohort copies with occupancy-adjusted counts for feedlot demand.
        The production inventory retains its original counts.
    """
    result = []
    for animal in animals:
        days = _finite(animal.get("animal_days", 365.), "animal_days", high=366.)
        count = _finite(animal["count"], "count")
        result.append(dict(animal, count=count * (days / 365.)))
    return result


def _feedlot_concentration(op: Mapping[str, Any], animals: Sequence[Mapping[str, Any]], pol: str) -> float:
    """PLET feedlot mg/L from pollutant-specific equivalent animal density.

    Parameters
    ----------
    op : Mapping[str, Any]
        One operation record containing the feedlot area and manure-pack
        assumptions.
    animals : Sequence[Mapping[str, Any]]
        Animal cohort rows, identified by operation and species, with counts
        and annual occupancy inputs.
    pol : str
        Canonical pollutant name, usually TN, TP, or TSS.

    Returns
    -------
    float
        Feedlot runoff concentration in mg/L for the requested pollutant,
        capped at the PLET reference maximum; zero for pollutants without a
        feedlot concentration model.
    """
    if pol not in _FEEDLOT_MAX_CONC:
        return 0.
    area_ac = float(op["feedlot_area_ha"]) / 0.40468564224
    eau = sum(float(animal["count"]) * float(animal[f"factor_{pol.lower()}"])
              for animal in animals if str(animal["afo_id"]) == str(op["afo_id"]))
    return min(eau / area_ac, 100.) / 100. * _FEEDLOT_MAX_CONC[pol]


def _feedlot_runoff_kg(op: Mapping[str, Any], animals: Sequence[Mapping[str, Any]],
                       parameters: Mapping[str, Any], pollutants: Sequence[str]) -> dict[str, float]:
    """PLET feedlot CN (91–94), EAU density, manure pack, concentration and load.

    Parameters
    ----------
    op : Mapping[str, Any]
        One operation record containing the feedlot area and manure-pack
        assumptions.
    animals : Sequence[Mapping[str, Any]]
        Animal cohort rows, identified by operation and species, with counts
        and annual occupancy inputs.
    parameters : Mapping[str, Any]
        Scientific parameters keyed by their canonical names, with values in
        the formulation's declared units.
    pollutants : Sequence[str]
        Canonical pollutant names, in the order used by load arrays.

    Returns
    -------
    dict of str to float
        Annual direct-feedlot load in kg/yr for each supported configured
        pollutant, using the operation footprint and its paved-area curve
        number.
    """
    paved = float(op["paved_pct"])
    cn = _FEEDLOT_CN[min(int(paved // 25), 3)]
    forcing = dict(parameters)
    forcing["cn"] = cn
    # PLET's feedlot uses same event rainfall/day forcing as other land uses.
    _, _, _, annual_runoff_in = plet_annual_surface_runoff_in(forcing)
    area_ha = float(op["feedlot_area_ha"])
    outputs = {}
    for pollutant in pollutants:
        pol = str(pollutant).upper()
        if pol not in _FEEDLOT_MAX_CONC:
            continue
        concentration = _feedlot_concentration(op, animals, pol)
        # mg/L * L/ha * ha -> kg/yr, using same unit handling as PLET/RUSLE.
        outputs[pol] = annual_runoff_in * INCH_OVER_HA_TO_LITERS * area_ha * concentration / 1_000_000.
    return outputs
