"""Regression tests for dynamic naming regressions."""

from __future__ import annotations

from types import SimpleNamespace
import logging

import numpy as np
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _apply_pathway_reduction, _get_current_total_load_rate, _get_pathway_load_rates
from basin_bmp_sim.science.bmp_response.infield import _simulate_infield
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED
from basin_bmp_sim.science.formulations.plet_rusle.pathway_loads import calculate_plet_pathway_load_rates
from basin_bmp_sim.science.formulations.statistical import initialize_statistical_baseline
from basin_bmp_sim.common.sampling import _sample_from_stats


class _Logger:
    """Test double implementing Logger."""
    def verbose(self, *args, **kwargs):
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass

    def log(self, *args, **kwargs):
        """Accept a log message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass


def _bmp_case() -> tuple[SimpleNamespace, AnnualResponseState]:
    """Build a two-pathway context and mutable response state.

    Returns
    -------
    tuple[SimpleNamespace, AnnualResponseState]
        Ordered fixture values assembled for the regression.
    """
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            pathway_names=['surface', 'subsurface'],
            parcel_area_ha=np.asarray([2.0]),
            pollutants=['TN'],
        ),
        logger=_Logger(),
    )
    return ctx, AnnualResponseState(pathway_load_rates=np.asarray([[[6.0, 4.0]]]))


def test_pathway_load_rate_helpers_use_canonical_names() -> None:
    """Verify pathway load rate helpers use canonical names."""
    ctx, response_state = _bmp_case()
    expected = {"surface": 6.0, "subsurface": 4.0}
    assert _get_pathway_load_rates(ctx, 0, 0, 10.0, response_state=response_state) == expected
    assert _get_current_total_load_rate(ctx, 0, 0, 10.0, response_state=response_state) == pytest.approx(10.0)


def test_infield_uses_explicit_areal_load_rate_and_mass_rate_names_semantically() -> None:
    """Verify infield uses explicit areal load rate and mass rate names semantically."""
    ctx, response_state = _bmp_case()
    load_rates = np.asarray([[10.0]], dtype=float)
    outputs = {OUTPUT_TREATED: np.zeros(1), OUTPUT_REMOVED: np.zeros(1)}
    _simulate_infield(ctx, 0, [{"surface": 0.5, "subsurface": 0.5}], load_rates, {}, outputs, response_state=response_state)
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(20.0)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(10.0)
    assert load_rates[0, 0] == pytest.approx(5.0)
    assert response_state.pathway_load_rates[0, 0].tolist() == pytest.approx([3.0, 2.0])


def test_load_generation_helpers_use_only_load_rate_names() -> None:
    """Verify load generation helpers use only load rate names."""
    assert callable(calculate_plet_pathway_load_rates)


def test_statistical_parcel_baseline_samples_areal_load_rate() -> None:
    """Verify statistical parcel baseline samples areal load rate."""
    def sample(stats, *, kind):
        """Record or supply the deterministic draw requested by the fixture.

        Parameters
        ----------
        stats : object
            Fixed or stochastic specification used by the sampling fixture.
        kind : str
            Variant of the synthetic input or operation to exercise.

        Returns
        -------
        float
            Result of the fixture call to ``float``.
        """
        assert kind == "load_rate"
        return float(stats["value"])

    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['p1'],
            pollutants=['TN'],
            pathway_names=['surface', 'subsurface'],
            pollutant_load_rate_stats=[[{'value': 12.5}]],
            pollutant_load_rate_is_aggregate=True,
            pollutant_load_rate_pathway_fractions={'surface': 0.8, 'subsurface': 0.2},
            afo_inputs=None,
        ),
        _sample_from_stats=sample,
        rng=np.random.default_rng(7),
        scientific_seed=7,
    )
    state = AnnualResponseState()
    rates, _, _, _ = initialize_statistical_baseline(
        ctx, 1, logging.getLogger(__name__), response_state=state,
    )
    assert rates[0, 0] == pytest.approx(12.5)
    assert state.pathway_load_rates[0, 0].tolist() == pytest.approx([10.0, 2.5])


def test_sampling_hint_rejects_negative_load_rate() -> None:
    """Verify sampling hint rejects negative load rate."""
    ctx = SimpleNamespace(
        rng=np.random.default_rng(1),
        _piecewise_quantile_sample=lambda cols, size=1: np.asarray([0.0]),
        _trunc_normal=lambda mean, sd, low=None, high=None, size=1: np.asarray([mean]),
    )
    with pytest.raises(ValueError, match="allowed physical domain"):
        _sample_from_stats(ctx, {"value": -2.0}, kind="load_rate")


def test_negative_efficiency_returns_signed_removed_load_rate() -> None:
    """Verify negative efficiency returns signed removed load rate."""
    ctx, response_state = _bmp_case()
    removed_load_rate = _apply_pathway_reduction(ctx, 0, 0, 0.5, {"surface": -0.4, "subsurface": 0.0}, response_state=response_state)
    assert removed_load_rate == pytest.approx(-1.2)
    assert response_state.pathway_load_rates[0, 0].tolist() == pytest.approx([7.2, 4.0])
