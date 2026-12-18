"""Check alias-equivalent draws, PLET defaults and bounded normal sampling."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.common.distributions import sample_stats_bounded, stats_from_row
from basin_bmp_sim.common.statistics_validation import validate_named_parameter_stats
from basin_bmp_sim.config.annual.bmp_response import _complete_plet_bmp_efficiency_coverage
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.science.annual.inputs import _efficiency_statistics, _load_rate_statistics
from test_sampling_additions import DummySampler


@pytest.mark.parametrize(("canonical", "aliased"), [
    (dict(mean=.1, sd=0., min=0., max=1.), dict(average=.1, std=0., p0=0., p100=1.)),
    (dict(mean=.5, sd=.1, min=0., max=1.), dict(avg=.5, std=.1, p00=0., p100=1.)),
    (dict(mean=.4, min=.1, max=.9), dict(avg=.4, minimum=.1, maximum=.9)),
    (dict(min=.1, max=.9), dict(p0=.1, p100=.9)),
    (dict(min=.1, p5=.25, p73=.5, max=.9), dict(p0=.1, p05=.25, p073=.5, p100=.9)),
])
def test_same_fixed_seed_draws_under_equivalent_aliases(canonical, aliased):
    """Require matching distribution family and random stream in each sampling path.

    Parameters
    ----------
    canonical : dict
        Canonical input labels and numeric values.
    aliased : dict
        Equivalent inputs under accepted aliases.
    """
    assert stats_from_row(aliased) == canonical
    left, right = DummySampler(42), DummySampler(42)
    for _ in range(8):
        assert left._sample_from_stats(canonical) == right._sample_from_stats(aliased)
        assert sample_stats_bounded(left, canonical) == sample_stats_bounded(right, aliased)
    assert left.rng.random() == right.rng.random()


@pytest.mark.parametrize("stats", [
    dict(min=0., max=10., sd=1.),
    dict(p0=0., p100=10., std=0.),
    dict(minimum=0., maximum=10., std=1., avg=np.nan),
    dict(min=0., max=10., p50=5., sd=1.),
])
def test_spread_without_mean_rejected_before_any_draw(stats):
    """Require a center for supplied spread even when endpoints are present.

    Parameters
    ----------
    stats : dict
        Raw or normalized statistics with no populated mean.
    """
    table = pd.DataFrame([stats], index=[17])
    with pytest.raises(ValueError, match="pollutant_load_rate row 17.*sd requires mean"):
        validate_stats_rows(table, "pollutant_load_rate")
    wide = {f"count_{key}": value for key, value in stats.items()}
    with pytest.raises(ValueError, match="animals row 9.*count.*sd requires mean"):
        validate_named_parameter_stats(wide, "count", "animals row 9")

    sampler = DummySampler(42)
    with pytest.raises(ValueError, match="sd requires mean"):
        sampler._sample_from_stats(stats, kind="nonnegative")
    with pytest.raises(ValueError, match="sd requires mean"):
        sample_stats_bounded(sampler, stats, low=0., high=10.)
    assert sampler.rng.random() == DummySampler(42).rng.random()


def test_unpopulated_spread_preserves_uniform_sampling():
    """An empty SD cell in a mixed table does not supply a spread."""
    stats = dict(min=1., max=4., sd=np.nan)
    validate_stats_rows(pd.DataFrame([stats]), "pollutant_load_rate")
    sampler, control = DummySampler(7), DummySampler(7)
    assert sampler._sample_from_stats(stats) == control.rng.uniform(1., 4.)
    assert sample_stats_bounded(sampler, stats) == control.rng.uniform(1., 4.)


def test_statistical_endpoint_aliases_preserve_deterministic_mean():
    """Endpoint aliases alone cannot turn a constant TN rate into a uniform draw."""
    table = pd.DataFrame([dict(pid=1, pollutant="TN", mean=.1, sd=0., p0=0., p100=1.)])
    rates = _load_rate_statistics(table, {"1": 0}, {"TN": 0}, True, "statistical")
    for seed in (123, 124, 125):
        assert DummySampler(seed)._sample_from_stats(rates[0][0], "load_rate") == .1


@pytest.mark.parametrize("stats", [
    dict(average=75., std=0.), dict(avg=75., sd=0.), dict(minimum=75., maximum=75.),
    dict(p0=75., p100=75.), dict(p00=75., p27=75., p100=75.),
])
def test_supplied_subsurface_efficiency_survives_coverage_completion(stats):
    """Use every recognized statistic column when testing subsurface coverage.

    Parameters
    ----------
    stats : dict
        Supplied distribution with a deterministic 75 percent draw.
    """
    logger = Mock()
    frame = pd.DataFrame([
        dict(cps=340, pollutant="TN", pathway="surface", value=.3, units="fraction"),
        dict(cps=340, pollutant="TN", pathway="subsurface", units="%", **stats),
    ])
    completed = _complete_plet_bmp_efficiency_coverage(frame, [340], ["TN"], logger)
    logger.warning.assert_not_called()
    rates = _efficiency_statistics(completed, [340], {"TN": 0})[340][0]
    assert DummySampler()._sample_from_stats(rates["subsurface"], "efficiency") == .75


@pytest.mark.parametrize("stats", [
    dict(average=40., std=0.), dict(mean=25., sd=1.), dict(minimum=25., maximum=50.),
    dict(p0=10., p05=20., p35=35., p87=60., p100=80.),
])
def test_missing_subsurface_has_independent_fixed_zero(stats):
    """Build zero coverage independently of surface aliases, units and group.

    Parameters
    ----------
    stats : dict
        Surface distribution with no fixed-value column.
    """
    logger = Mock()
    frame = pd.DataFrame([
        dict(cps=340, pollutant="TN", pathway="surface", sample_group="S", units="%", **stats),
    ])
    completed = _complete_plet_bmp_efficiency_coverage(frame, [340], ["TN"], logger)
    logger.warning.assert_called_once()
    sub = completed.loc[completed.pathway == "subsurface"].iloc[0]
    assert sub.units == "fraction"
    assert pd.isna(sub.sample_group)
    assert stats_from_row(sub) == {"value": 0.}
    rates = _efficiency_statistics(completed, [340], {"TN": 0})[340][0]
    assert DummySampler()._sample_from_stats(rates["subsurface"], "efficiency") == 0.


def test_incomplete_alias_row_is_rejected_instead_of_overwritten():
    """Keep malformed subsurface distributions visible to schema validation."""
    frame = pd.DataFrame([
        dict(cps=340, pollutant="TN", pathway="surface", value=.4),
        dict(cps=340, pollutant="TN", pathway="subsurface", average=.75),
    ])
    with pytest.raises(ValueError, match="needs value"):
        _complete_plet_bmp_efficiency_coverage(frame, [340], ["TN"], Mock())


def test_inferred_spread_scales_with_the_interval():
    """The inferred SD is a quarter of the width even in small physical units."""
    bounds = dict(min=0., mean=2e-14, max=4e-14)
    explicit = dict(bounds, sd=1e-14)
    for seed in (5, 10, 15):
        left, right = DummySampler(seed), DummySampler(seed)
        assert left._sample_from_stats(bounds) == right._sample_from_stats(explicit)
        assert sample_stats_bounded(left, bounds) == sample_stats_bounded(right, explicit)


def test_narrow_normal_remains_continuous_and_reproducible():
    """Draws across a tiny central interval should have essentially uniform spread."""
    low, high = .499999, .500001
    sampler = DummySampler(42)
    draws = np.array([
        sampler._sample_from_stats(dict(mean=.5, sd=1., min=low, max=high), "fraction")
        for _ in range(100)
    ])
    assert np.unique(draws).size == 100
    assert np.all((low < draws) & (draws < high))
    batch = DummySampler(42)._trunc_normal(.5, 1., low, high, 8192)
    np.testing.assert_array_equal(batch, DummySampler(42)._trunc_normal(.5, 1., low, high, 8192))
    scaled = (batch - low) / (high - low)
    assert scaled.mean() == pytest.approx(.5, abs=.02)
    assert scaled.std() == pytest.approx(1. / np.sqrt(12), abs=.01)


def test_narrow_tail_samples_follow_the_conditional_normal_density():
    """In a tail, uniform proposals must favor the higher-density end."""
    # At 10 SD the conditional probability in the first half of a
    # 0.2-SD interval is about 0.73. Direct CDF subtraction loses precision.
    from math import erfc, sqrt

    masses = [erfc(x / sqrt(2)) for x in (10., 10.1, 10.2)]
    expected = (masses[0] - masses[1]) / (masses[0] - masses[2])
    batch = DummySampler(42)._trunc_normal(0., 1., 10., 10.2, 8192)
    assert (batch < 10.1).mean() == pytest.approx(expected, abs=.02)


def test_truncated_normal_distinguishes_deterministic_and_numerical_limits():
    """Return deterministic inputs exactly and reject unsupported numerical draws."""
    sampler = DummySampler(123)
    np.testing.assert_array_equal(sampler._trunc_normal(.5, 1., .5, .5, 5), np.full(5, .5))
    np.testing.assert_array_equal(sampler._trunc_normal(.5, 0., .4, .6, 5), np.full(5, .5))
    with pytest.raises(RuntimeError, match="representable"):
        sampler._trunc_normal(.5, 1., .5, np.nextafter(.5, 1.))
    with pytest.raises(RuntimeError, match="Could not draw"):
        sampler._trunc_normal(.5, 1., 100., 101.)
