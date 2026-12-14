"""Regression tests for BMP additions."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _apply_pathway_reduction, _get_current_total_load_rate, _get_pathway_load_rates


def _pathway_case(*, surface: float, shallow: float, deep: float):
    """Create a scientific context and specified initial pathway loads.

    Parameters
    ----------
    surface : float
        Surface supplied by the fixture or patched caller.
    shallow : float
        Shallow supplied by the fixture or patched caller.
    deep : float
        Deep supplied by the fixture or patched caller.

    Returns
    -------
    tuple
        Ordered fixture values assembled for the regression.
    """
    model = SimpleNamespace(
        inputs=SimpleNamespace(
            pathway_names=['surface', 'shallow subsurface', 'deep subsurface'],
        ),
    )
    rates = np.array([[[surface, shallow, deep]]], dtype=float)
    return model, AnnualResponseState(pathway_load_rates=rates)


def test_apply_pathway_reduction_zero_treatment_fraction_leaves_loads_unchanged() -> None:
    """Verify apply pathway reduction zero treatment fraction leaves loads unchanged."""
    model, response_state = _pathway_case(surface=10.0, shallow=20.0, deep=30.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        0.0,
        {
            "surface": 0.5,
            "shallow subsurface": 0.5,
            "deep subsurface": 0.5,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(response_state.pathway_load_rates[0, 0, :], np.array([10.0, 20.0, 30.0]))
    assert removed == pytest.approx(0.0)


def test_apply_pathway_reduction_zero_efficiencies_leave_loads_unchanged() -> None:
    """Verify apply pathway reduction zero efficiencies leave loads unchanged."""
    model, response_state = _pathway_case(surface=12.0, shallow=8.0, deep=5.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        1.0,
        {
            "surface": 0.0,
            "shallow subsurface": 0.0,
            "deep subsurface": 0.0,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(response_state.pathway_load_rates[0, 0, :], np.array([12.0, 8.0, 5.0]))
    assert removed == pytest.approx(0.0)


def test_apply_pathway_reduction_full_treatment_fraction_applies_per_pathway_scaling() -> None:
    """Verify apply pathway reduction full treatment fraction applies per pathway scaling."""
    model, response_state = _pathway_case(surface=50.0, shallow=30.0, deep=20.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        1.0,
        {
            "surface": 0.20,
            "shallow subsurface": 0.50,
            "deep subsurface": 1.00,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(
        response_state.pathway_load_rates[0, 0, :],
        np.array([40.0, 15.0, 0.0]),
    )
    assert removed == pytest.approx(45.0)


def test_apply_pathway_reduction_partial_treatment_fraction_scales_removed_amount() -> None:
    """Verify apply pathway reduction partial treatment fraction scales removed amount."""
    model, response_state = _pathway_case(surface=40.0, shallow=20.0, deep=10.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        0.25,
        {
            "surface": 0.40,
            "shallow subsurface": 0.40,
            "deep subsurface": 0.40,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(
        response_state.pathway_load_rates[0, 0, :],
        np.array([36.0, 18.0, 9.0]),
    )
    assert removed == pytest.approx(7.0)


def test_apply_pathway_reduction_negative_efficiency_increases_only_targeted_pathway() -> None:
    """Verify apply pathway reduction negative efficiency increases only targeted pathway."""
    model, response_state = _pathway_case(surface=10.0, shallow=5.0, deep=1.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        0.5,
        {
            "surface": -0.40,
            "shallow subsurface": 0.0,
            "deep subsurface": 0.0,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(
        response_state.pathway_load_rates[0, 0, :],
        np.array([12.0, 5.0, 1.0]),
    )
    assert removed == pytest.approx(-2.0)


def test_apply_pathway_reduction_missing_pathway_key_raises_keyerror() -> None:
    """Verify apply pathway reduction missing pathway key raises keyerror."""
    model, response_state = _pathway_case(surface=30.0, shallow=20.0, deep=10.0)

    with pytest.raises(KeyError, match="shallow subsurface"):
        _apply_pathway_reduction(model,
            0,
            0,
            1.0,
            {
                "surface": 0.10,
                "deep subsurface": 0.50,
            },
            response_state=response_state,
        )


def test_apply_pathway_reduction_ignores_extra_efficiency_keys_not_in_active_pathways() -> None:
    """Verify apply pathway reduction ignores extra efficiency keys not in active pathways."""
    model, response_state = _pathway_case(surface=10.0, shallow=10.0, deep=10.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        1.0,
        {
            "surface": 0.10,
            "shallow subsurface": 0.20,
            "deep subsurface": 0.30,
            "not-a-real-pathway": 1.00,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(
        response_state.pathway_load_rates[0, 0, :],
        np.array([9.0, 8.0, 7.0]),
    )
    assert removed == pytest.approx(6.0)


def test_apply_pathway_reduction_preserves_mass_balance_relative_to_total_load() -> None:
    """Verify apply pathway reduction preserves mass balance relative to total load."""
    model, response_state = _pathway_case(surface=25.0, shallow=15.0, deep=10.0)

    before = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)
    removed = _apply_pathway_reduction(model,
        0,
        0,
        0.5,
        {
            "surface": 0.20,
            "shallow subsurface": 0.40,
            "deep subsurface": 0.60,
        },
        response_state=response_state,
    )
    after = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)

    assert before == pytest.approx(50.0)
    assert after == pytest.approx(before - removed)


def test_apply_pathway_reduction_with_adverse_effect_produces_negative_removed_mass_balance() -> None:
    """Verify apply pathway reduction with adverse effect produces negative removed mass balance."""
    model, response_state = _pathway_case(surface=20.0, shallow=0.0, deep=0.0)

    before = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)
    removed = _apply_pathway_reduction(model,
        0,
        0,
        1.0,
        {
            "surface": -0.25,
            "shallow subsurface": 0.0,
            "deep subsurface": 0.0,
        },
        response_state=response_state,
    )
    after = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)

    assert removed == pytest.approx(-5.0)
    assert after == pytest.approx(25.0)
    assert after == pytest.approx(before - removed)


def test_get_pathway_load_rates_returns_live_pathway_mapping() -> None:
    """Verify get pathway load rates returns live pathway mapping."""
    model, response_state = _pathway_case(surface=4.0, shallow=5.5, deep=6.25)

    mapping = _get_pathway_load_rates(model, 0, 0, 999.0, response_state=response_state)

    assert mapping == {
        "surface": pytest.approx(4.0),
        "shallow subsurface": pytest.approx(5.5),
        "deep subsurface": pytest.approx(6.25),
    }


def test_get_current_total_load_rate_sums_tracked_pathways_not_fallback_total() -> None:
    """Verify get current total load rate sums tracked pathways not fallback total."""
    model, response_state = _pathway_case(surface=1.25, shallow=2.50, deep=3.75)

    total = _get_current_total_load_rate(model, 0, 0, 999.0, response_state=response_state)

    assert math.isclose(total, 7.5, rel_tol=0.0, abs_tol=1e-12)


def test_apply_pathway_reduction_can_zero_out_all_pathways() -> None:
    """Verify apply pathway reduction can zero out all pathways."""
    model, response_state = _pathway_case(surface=3.0, shallow=4.0, deep=5.0)

    removed = _apply_pathway_reduction(model,
        0,
        0,
        1.0,
        {
            "surface": 1.0,
            "shallow subsurface": 1.0,
            "deep subsurface": 1.0,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(response_state.pathway_load_rates[0, 0, :], np.zeros(3))
    assert removed == pytest.approx(12.0)