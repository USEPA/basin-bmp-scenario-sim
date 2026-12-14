"""Regression tests for serial stacking live."""

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _apply_pathway_reduction, _get_current_total_load_rate, _get_pathway_load_rates

import math
import logging
import numpy as np
import pandas as pd

from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.domain.annual_input_keys import (
    DATA_PARCELS,
    DATA_POLLUTANTS,
    DATA_CPS,
    DATA_PARCEL_OUT_MAP,
    DATA_PARCEL_DOWN_MAP,
    DATA_OUTLET_LOC,
    DATA_POLLUTANT_LOAD_RATE,
    DATA_POLLUTANT_LOAD_RATE_IS_AGGREGATE,
    DATA_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS,
    DATA_BMP_EFFICIENCY,
    DATA_LOAD_GENERATION,
)


def _minimal_cfg():
    """Construct scientific settings for serial BMP response tests.

    Returns
    -------
    dict
        Empty settings selecting default scientific process assumptions.
    """
    return {}


def _minimal_data():
    """Build parcel, loading and efficiency tables for serial BMP tests.

    Returns
    -------
    dict
        Synthetic field values used by the regression.
    """
    parcels = pd.DataFrame(
        {
            "pid": ["P1"],
            "area_ha": [1.0],
            "perim_m": [100.0],
        }
    )

    outlet_loc = pd.DataFrame(
        {
            "oid": ["O1"],
        }
    )

    pollutant_load_rate = pd.DataFrame(
        {
            "pid": ["P1"],
            "pollutant": ["TN"],
            "value": [100.0],
        }
    )

    bmp_eff = pd.DataFrame(
        {
            "cps": [340, 340, 340],
            "pollutant": ["TN", "TN", "TN"],
            "pathway": ["surface", "shallow subsurface", "deep subsurface"],
            "value": [0.5, 0.5, 0.5],
        }
    )

    return {
        DATA_PARCELS: parcels,
        DATA_POLLUTANTS: ["TN"],
        DATA_CPS: [340],
        DATA_PARCEL_OUT_MAP: {"P1": ["O1"]},
        DATA_PARCEL_DOWN_MAP: {"P1": None},
        DATA_OUTLET_LOC: outlet_loc,
        DATA_POLLUTANT_LOAD_RATE: pollutant_load_rate,
        DATA_POLLUTANT_LOAD_RATE_IS_AGGREGATE: True,
        DATA_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS: {
            "surface": 0.5,
            "shallow subsurface": 0.25,
            "deep subsurface": 0.25,
        },
        DATA_BMP_EFFICIENCY: bmp_eff,
        DATA_LOAD_GENERATION: {"mode": "statistical"},
    }


def _pathway_case(*, surface, shallow, deep):
    """Create a scientific context and specified initial pathway loads.

    Parameters
    ----------
    surface : object
        Surface supplied by the fixture or patched caller.
    shallow : object
        Shallow supplied by the fixture or patched caller.
    deep : object
        Deep supplied by the fixture or patched caller.

    Returns
    -------
    tuple
        Ordered fixture values assembled for the regression.
    """
    logger = logging.getLogger("test_serial_stacking_live")
    cfg = _minimal_cfg()
    data = _minimal_data()
    data["pathways"] = ["surface", "shallow subsurface", "deep subsurface"]
    prepared = PreparedAnnualInputs.from_loaded(cfg, data, logger)
    model = AnnualScientificContext(cfg, prepared, logger, rng=np.random.default_rng(1), scientific_seed=1)
    rates = np.array([[[surface, shallow, deep]]], dtype=float)
    return model, AnnualResponseState(pathway_load_rates=rates)


def test_apply_pathway_reduction_two_full_50_percent_reductions_produce_75_percent_total_reduction():
    """Verify apply pathway reduction two full 50 percent reductions produce 75 percent total reduction."""
    model, response_state = _pathway_case(surface=50.0, shallow=25.0, deep=25.0)

    baseline = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)
    assert math.isclose(baseline, 100.0, rel_tol=0.0, abs_tol=1e-12)

    eff = {
        "surface": 0.50,
        "shallow subsurface": 0.50,
        "deep subsurface": 0.50,
    }

    _apply_pathway_reduction(model, 0, 0, 1.0, eff, response_state=response_state)
    after_first = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    _apply_pathway_reduction(model, 0, 0, 1.0, eff, response_state=response_state)
    after_second = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    assert math.isclose(after_first, 50.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(after_second, 25.0, rel_tol=0.0, abs_tol=1e-12)


def test_apply_pathway_reduction_second_application_acts_on_remaining_load_not_original_load():
    """Verify apply pathway reduction second application acts on remaining load not original load."""
    model, response_state = _pathway_case(surface=50.0, shallow=25.0, deep=25.0)

    eff_1 = {
        "surface": 0.40,
        "shallow subsurface": 0.40,
        "deep subsurface": 0.40,
    }
    eff_2 = {
        "surface": 0.25,
        "shallow subsurface": 0.25,
        "deep subsurface": 0.25,
    }

    _apply_pathway_reduction(model, 0, 0, 1.0, eff_1, response_state=response_state)
    after_first = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    _apply_pathway_reduction(model, 0, 0, 1.0, eff_2, response_state=response_state)
    after_second = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    expected = 100.0 * (1.0 - 0.40) * (1.0 - 0.25)

    assert math.isclose(after_first, 60.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(after_second, expected, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(after_second, 45.0, rel_tol=0.0, abs_tol=1e-12)


def test_apply_pathway_reduction_partial_treatment_fraction_only_reduces_treated_portion():
    """Verify apply pathway reduction partial treatment fraction only reduces treated portion."""
    model, response_state = _pathway_case(surface=50.0, shallow=25.0, deep=25.0)

    eff = {
        "surface": 0.40,
        "shallow subsurface": 0.40,
        "deep subsurface": 0.40,
    }

    _apply_pathway_reduction(model, 0, 0, 0.50, eff, response_state=response_state)
    updated = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    assert math.isclose(updated, 80.0, rel_tol=0.0, abs_tol=1e-12)


def test_apply_pathway_reduction_negative_efficiency_increases_load():
    """Verify apply pathway reduction negative efficiency increases load."""
    model, response_state = _pathway_case(surface=50.0, shallow=25.0, deep=25.0)

    eff = {
        "surface": -0.20,
        "shallow subsurface": -0.20,
        "deep subsurface": -0.20,
    }

    _apply_pathway_reduction(model, 0, 0, 1.0, eff, response_state=response_state)
    updated = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    assert math.isclose(updated, 120.0, rel_tol=0.0, abs_tol=1e-12)


def test_apply_pathway_reduction_failure_adjusted_efficiency_scales_before_application():
    """Verify apply pathway reduction failure adjusted efficiency scales before application."""
    model, response_state = _pathway_case(surface=50.0, shallow=25.0, deep=25.0)

    sampled_eff = 0.50
    failure_reduction = 0.25
    effective_eff = sampled_eff * failure_reduction

    eff = {
        "surface": effective_eff,
        "shallow subsurface": effective_eff,
        "deep subsurface": effective_eff,
    }

    _apply_pathway_reduction(model, 0, 0, 1.0, eff, response_state=response_state)
    updated = _get_current_total_load_rate(model, 0, 0, 100.0, response_state=response_state)

    assert math.isclose(effective_eff, 0.125, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(updated, 87.5, rel_tol=0.0, abs_tol=1e-12)


def test_get_pathway_load_rates_returns_tracked_live_pathways():
    """Verify get pathway load rates returns tracked live pathways."""
    model, response_state = _pathway_case(surface=40.0, shallow=35.0, deep=25.0)

    by_path = _get_pathway_load_rates(model, 0, 0, 100.0, response_state=response_state)

    assert set(by_path.keys()) == {"surface", "shallow subsurface", "deep subsurface"}
    assert math.isclose(by_path["surface"], 40.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(by_path["shallow subsurface"], 35.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(by_path["deep subsurface"], 25.0, rel_tol=0.0, abs_tol=1e-12)


def test_get_current_total_load_rate_sums_current_tracked_pathways():
    """Verify get current total load rate sums current tracked pathways."""
    model, response_state = _pathway_case(surface=10.0, shallow=20.0, deep=30.0)

    total = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)

    assert math.isclose(total, 60.0, rel_tol=0.0, abs_tol=1e-12)