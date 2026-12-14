"""Regression tests for physical input validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.config.keys import (
    CFG_BMP_COST, CFG_BMP_EFFICIENCY, CFG_POLLUTANT_LOAD_RATE, LOAD_CONCENTRATIONS,
)
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in
from basin_bmp_sim.science.sediment.rusle_delivery import rusle_sediment_load_rate_kg_ha_yr
import basin_bmp_sim.common.sampling as sampling


class DummySampler:
    """Test double implementing Dummy Sampler."""
    _trunc_normal = sampling._trunc_normal
    _piecewise_quantile_sample = sampling._piecewise_quantile_sample
    _sample_from_stats = sampling._sample_from_stats

    def __init__(self, seed=1):
        """Initialize the test double and its stored inputs.

        Parameters
        ----------
        seed : int, optional
            Seed selecting the reproducible random sequence. Defaults to ``1``.
        """
        self.rng = np.random.default_rng(seed)


def _one(**values):
    """Build a one-row DataFrame containing the supplied physical inputs.

    Parameters
    ----------
    **values : dict
        Keyword options used to configure the synthetic input or patched call.

    Returns
    -------
    pandas.DataFrame
        Result of the fixture call to ``pd.DataFrame``.
    """
    return pd.DataFrame([values])


def test_default_load_rate_rejects_negative_fixed_value():
    """Verify default load rate rejects negative fixed value."""
    with pytest.raises(ValueError, match="allowed physical domain"):
        validate_stats_rows(_one(value=-0.01), CFG_POLLUTANT_LOAD_RATE)


def test_default_load_rate_rejects_negative_explicit_support():
    """Verify default load rate rejects negative explicit support."""
    with pytest.raises(ValueError, match="allowed physical domain"):
        validate_stats_rows(_one(mean=2.0, sd=1.0, min=-0.1, max=5.0), CFG_POLLUTANT_LOAD_RATE)


def test_negative_bmp_efficiency_is_valid_but_efficiency_above_one_is_not():
    """Verify negative BMP efficiency is valid but efficiency above one is not."""
    validate_stats_rows(_one(value=-0.25), CFG_BMP_EFFICIENCY)
    with pytest.raises(ValueError, match="allowed physical domain"):
        validate_stats_rows(_one(value=1.01), CFG_BMP_EFFICIENCY)


def test_bmp_cost_and_concentration_are_nonnegative():
    """Verify BMP cost and concentration are nonnegative."""
    with pytest.raises(ValueError):
        validate_stats_rows(_one(value=-1.0), CFG_BMP_COST)
    with pytest.raises(ValueError):
        validate_stats_rows(_one(value=-1.0), LOAD_CONCENTRATIONS)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("ia_ratio", -0.001),
        ("ia_ratio", 0.201),
        ("cn", 0.0),
        ("cn", 100.01),
        ("infiltration_fraction", -0.01),
        ("infiltration_fraction", 1.01),
        ("sdr", 1.01),
        ("avg_rain_in", -0.01),
        ("r", -0.01),
        ("sediment_n_pct", 100.01),
    ],
)
def test_plet_rusle_parameter_domains_are_enforced(parameter, value):
    """Verify PLET RUSLE parameter domains are enforced.

    Parameters
    ----------
    parameter : str
        Scientific or configuration parameter selected for the test.
    value : object
        Candidate value supplied to the behavior under test.
    """
    with pytest.raises(ValueError, match="allowed physical domain"):
        validate_stats_rows(_one(parameter=parameter, value=value), "plet_rusle_parameter")


def test_ia_ratio_boundaries_are_valid():
    """Verify ia ratio boundaries are valid."""
    validate_stats_rows(_one(parameter="ia_ratio", value=0.0), "plet_inputs")
    validate_stats_rows(_one(parameter="ia_ratio", value=0.20), "plet_inputs")


def test_bounded_normal_is_truncated_not_clipped_after_sampling():
    """Verify bounded normal is truncated not clipped after sampling."""
    sampler = DummySampler(seed=8)
    samples = [
        sampler._sample_from_stats({"mean": 0.05, "sd": 0.50}, kind="fraction")
        for _ in range(200)
    ]
    assert all(0.0 <= value <= 1.0 for value in samples)
    assert len(set(round(value, 8) for value in samples)) > 20


def test_invalid_fixed_value_is_rejected_by_sampler_instead_of_clipped():
    """Verify invalid fixed value is rejected by sampler instead of clipped."""
    sampler = DummySampler()
    with pytest.raises(ValueError, match="allowed physical domain"):
        sampler._sample_from_stats({"value": -3.0}, kind="nonnegative")
    with pytest.raises(ValueError, match="allowed physical domain"):
        sampler._sample_from_stats({"value": 1.2}, kind="efficiency")


def _physical_strategy(**overrides):
    """Define a valid physical strategy with separately owned execution limits.

    Parameters
    ----------
    **overrides : dict
        Physical settings replaced to exercise validation.

    Returns
    -------
    dict
        Complete strategy with one eligible, costed field practice.
    """
    return dict({'schema_version': 1, 'base_seed': 42, 'n_realizations': 1,
                 'max_placements': 1, 'practices': [{'cps': 340, 'weight': 1,
                    'cost_components': [{'unit': 'usd/project', 'statistics': {'value': 10}}]}],
                 'parcels': [{'pid': 'a', 'area_ha': 1, 'perim_m': 400,
                              'weight': 1, 'eligible_cps': [340]}]}, **overrides)


@pytest.mark.parametrize('key,value', [
    ('n_realizations', 0), ('n_realizations', 1.5), ('n_realizations', True),
    ('max_placements', -1), ('max_placements', 1.5),
    ('budget_usd', -1), ('buffer_depth_ft', 0),
])
def test_strategy_rejects_invalid_physical_counts_and_limits(key, value):
    """Physical count, dimension and budget constraints are validated at preparation.

    Parameters
    ----------
    key : str
        Physical configuration field being validated.
    value : object
        Invalid candidate value for that field.
    """
    with pytest.raises(ValueError):
        BMPStrategy(_physical_strategy(**{key: value}))


@pytest.mark.parametrize('value', [True, False])
def test_strategy_accepts_boolean_deterministic_design(value):
    """Deterministic design changes geometry sampling, not placement eligibility.

    Parameters
    ----------
    value : bool
        Whether physical design quantities use fixed illustrative rules.
    """
    inventory = BMPStrategy(_physical_strategy(deterministic_design=value)).generate(1, 42)
    assert inventory['bmp_count'] == 1


@pytest.mark.parametrize('value', ['true', 1])
def test_strategy_rejects_non_boolean_deterministic_design(value):
    """Design determinism uses an explicit boolean setting.

    Parameters
    ----------
    value : object
        Invalid boolean-like value supplied by a configuration.
    """
    with pytest.raises(ValueError, match='deterministic_design must be boolean'):
        BMPStrategy(_physical_strategy(deterministic_design=value))


def test_plet_runoff_rejects_invalid_inputs_instead_of_sanitizing():
    """Verify PLET runoff rejects invalid inputs instead of sanitizing."""
    with pytest.raises(ValueError, match="ia_ratio"):
        plet_annual_surface_runoff_in(dict(avg_rain_in=0.8, rain_days=100,
                                           runoff_day_fraction=0.5, cn=75, ia_ratio=0.25))
    with pytest.raises(ValueError, match="avg_rain_in"):
        plet_annual_surface_runoff_in(dict(avg_rain_in=-1, rain_days=100,
                                           runoff_day_fraction=0.5, cn=75, ia_ratio=0.1))


def test_rusle_rejects_negative_factor_instead_of_clipping():
    """Verify RUSLE rejects negative factor instead of clipping."""
    params = {
        "r": -1.0,
        "k": 0.2,
        "ls": 1.0,
        "c": 0.1,
        "p": 1.0,
        "sdr": 0.5,
    }
    with pytest.raises(ValueError, match="r="):
        rusle_sediment_load_rate_kg_ha_yr(params)


def test_delivery_ratio_nan_is_rejected():
    """Verify delivery ratio NaN is rejected."""
    from basin_bmp_sim.config.annual.delivery import _complete_delivery_ratio_defaults

    table = pd.DataFrame(
        [{
            "pid": "1",
            "oid": "A",
            "sdr_f_to_s": np.nan,
            "sdr_s_to_o": 1.0,
            "ndr_f_to_s": 1.0,
            "ndr_s_to_o": 1.0,
        }]
    )
    with pytest.raises(ValueError, match="allowed physical domain"):
        _complete_delivery_ratio_defaults(table, {"1": ["A"]})


def test_aggregate_pathway_fraction_nan_is_rejected():
    """Verify aggregate pathway fraction NaN is rejected."""
    from basin_bmp_sim.config.keys import CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS
    from basin_bmp_sim.config.annual.statistical import _resolve_aggregate_pathway_fractions

    cfg = {
        CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS: {
            "surface": np.nan,
            "shallow subsurface": 1.0,
        }
    }
    with pytest.raises(ValueError, match="must be finite"):
        _resolve_aggregate_pathway_fractions(
            cfg, {}, ["surface", "shallow subsurface"]
        )
