"""Regression tests for groundwater."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.infield import _simulate_infield
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED
from basin_bmp_sim.common.units import INCH_OVER_HA_TO_LITERS
from basin_bmp_sim.science.hydrology.plet_infiltration import plet_annual_infiltration_in


def _plet_parameters() -> dict[str, float]:
    """Build valid fixed hydrologic coefficients for the groundwater tests.

    Returns
    -------
    dict[str, float]
        Fixture mapping containing ``annual_precip_in``, ``rain_days``,
        ``rain_correction_fraction``, ``runoff_day_fraction``, ``cn``, ``ia_ratio``,
        ``infiltration_fraction``.
    """
    return {
        "annual_precip_in": 10.0,
        "rain_days": 100.0,
        "rain_correction_fraction": 0.5,
        "runoff_day_fraction": 0.5,
        "cn": 70.0,
        "ia_ratio": 0.2,
        "infiltration_fraction": 0.2,
    }


def test_plet_infiltration_uses_rain_corrected_precipitation() -> None:
    """Verify PLET infiltration uses rain corrected precipitation."""
    parameters = _plet_parameters() | {"groundwater_multiplier": 1.25}
    assert plet_annual_infiltration_in(parameters) == pytest.approx(
        10.0 * 0.5 * 0.2 * 1.25
    )



def test_infield_bmp_preserves_subsurface_load_with_zero_efficiency() -> None:
    """Verify infield BMP preserves subsurface load with zero efficiency."""
    model = SimpleNamespace(
        inputs=SimpleNamespace(
            pollutants=['TN'],
            parcel_area_ha=np.array([2.0]),
            pathway_names=['surface', 'subsurface'],
        ),
        logger=logging.getLogger('test-groundwater'),
    )
    response_state = AnnualResponseState(pathway_load_rates=np.array([[[10.0, 4.0]]]))

    load_rates = np.array([[14.0]])
    outputs = {
        OUTPUT_TREATED: np.zeros(1, dtype=float),
        OUTPUT_REMOVED: np.zeros(1, dtype=float),
    }
    efficiency = [
        {
            "surface": 0.5,
            "subsurface": 0.0,
        }
    ]

    _simulate_infield(model, 0, efficiency, load_rates, {}, outputs, response_state=response_state)

    assert response_state.pathway_load_rates[0, 0] == pytest.approx([5.0, 4.0])
    assert load_rates[0, 0] == pytest.approx(9.0)
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(28.0)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(10.0)
