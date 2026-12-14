"""Regression tests for signed efficiencies."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _apply_pathway_reduction
from basin_bmp_sim.common.sampling import _piecewise_quantile_sample
from basin_bmp_sim.common.sampling import _sample_from_stats
from basin_bmp_sim.common.sampling import _trunc_normal


class _Sampler:
    """Minimal sampling context with the helpers used by the model."""

    _trunc_normal = _trunc_normal
    _piecewise_quantile_sample = _piecewise_quantile_sample

    def __init__(self, seed: int = 1234) -> None:
        """Initialize the test double and its stored inputs.

        Parameters
        ----------
        seed : int, optional
            Seed selecting the reproducible random sequence. Defaults to ``1234``.
        """
        self.rng = np.random.default_rng(seed)


@pytest.mark.parametrize(
    "stats",
    [
        {"value": -0.25},
        {"mean": -0.25, "sd": 0.0},
        {"min": -0.40, "max": -0.20},
        {"min": -0.40, "mean": -0.30, "max": -0.20},
        {"min": -0.40, "p50": -0.30, "max": -0.20},
    ],
)
def test_efficiency_sampler_preserves_negative_values(stats: dict[str, float]) -> None:
    """Verify efficiency sampler preserves negative values.

    Parameters
    ----------
    stats : dict[str, float]
        Fixed or stochastic specification used by the sampling fixture.
    """
    sampled = _sample_from_stats(_Sampler(), stats, kind="efficiency")
    assert sampled < 0.0


def test_efficiency_sampler_rejects_value_above_upper_bound() -> None:
    """Verify efficiency sampler rejects value above upper bound."""
    with pytest.raises(ValueError, match="allowed physical domain"):
        _sample_from_stats(_Sampler(), {"value": 1.25}, kind="efficiency")


def test_cross_zero_efficiency_distribution_retains_adverse_outcomes() -> None:
    """Verify cross zero efficiency distribution retains adverse outcomes."""
    sampler = _Sampler()
    stats = {"min": -0.30, "mean": -0.05, "max": 0.15}
    sampled = np.array(
        [_sample_from_stats(sampler, stats, kind="efficiency") for _ in range(250)]
    )
    assert np.all(sampled >= stats["min"])
    assert np.all(sampled <= stats["max"])
    assert np.any(sampled < 0.0)
    assert np.any(sampled > 0.0)


def test_negative_efficiency_increases_pathway_load() -> None:
    """Verify negative efficiency increases pathway load."""
    model = SimpleNamespace(inputs=SimpleNamespace())
    response_state = AnnualResponseState(
        pathway_load_rates=np.array([[[10.0, 20.0, 30.0]]], dtype=float)
    )

    removed_load_rate = _apply_pathway_reduction(
        model,
        parcel_idx=0,
        pol_idx=0,
        treatment_fraction=0.5,
        eff_map={
            "surface": -0.40,
            "shallow subsurface": 0.0,
            "deep subsurface": 0.0,
        },
        response_state=response_state,
    )

    np.testing.assert_allclose(
        response_state.pathway_load_rates[0, 0, :],
        np.array([12.0, 20.0, 30.0]),
    )
    assert removed_load_rate == pytest.approx(-2.0)
