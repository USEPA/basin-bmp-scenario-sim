"""Regression tests for input distribution standardization."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import basin_bmp_sim.common.sampling as sampling
from basin_bmp_sim.config.annual.statistical import _expand_pollutant_load_rate_defaults
from basin_bmp_sim.config.annual.plet_rusle import _load_plet_hydrology_lookup, _load_plet_parameter_table
from basin_bmp_sim.common.statistics_validation import validate_numeric_distribution_rows
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    PLET_HSG_VALUES,
    PLET_LAND_COVERS,
)
from basin_bmp_sim.science.formulations.plet_rusle.sampling import _sample_parameter_table, _sample_plet_hydrology
from basin_bmp_sim.science.formulations.plet_rusle.baseline import initialize_plet_rusle_state


class Logger:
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
    def info(self, *args, **kwargs):
        """Accept a info-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass
    def warning(self, *args, **kwargs):
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass


class Ctx:
    """Test double implementing Ctx."""
    def __init__(self, seed=1):
        """Initialize the test double and its stored inputs.

        Parameters
        ----------
        seed : int, optional
            Seed selecting the reproducible random sequence. Defaults to ``1``.
        """
        self.inputs = SimpleNamespace()
        self.rng = np.random.default_rng(seed)
        self.scientific_seed = seed

    def _trunc_normal(self, *args, **kwargs):
        """Delegate truncated-normal sampling through the test context.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Result of the fixture call to ``sampling._trunc_normal``.
        """
        return sampling._trunc_normal(self, *args, **kwargs)

    def _piecewise_quantile_sample(self, *args, **kwargs):
        """Delegate piecewise-quantile sampling through the test context.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Result of the fixture call to ``sampling._piecewise_quantile_sample``.
        """
        return sampling._piecewise_quantile_sample(self, *args, **kwargs)

    def _sample_from_stats(self, *args, **kwargs):
        """Sample from stats for this regression.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Result of the fixture call to ``sampling._sample_from_stats``.
        """
        return sampling._sample_from_stats(self, *args, **kwargs)


def hydrology_rows(default_cn=70.0, default_inf=0.25):
    """Build curve-number and infiltration rows for every land-cover/HSG pair.

    Parameters
    ----------
    default_cn : float, optional
        Default curve number supplied to the input-preparation helper. Defaults to
        ``70.0``.
    default_inf : float, optional
        Default infiltration fraction supplied to the preparation helper. Defaults
        to ``0.25``.

    Returns
    -------
    pandas.DataFrame
        Result of the fixture call to ``pd.DataFrame``.
    """
    rows = []
    for land_cover in PLET_LAND_COVERS:
        for hsg in PLET_HSG_VALUES:
            rows.append({"land_cover": land_cover, "hsg": hsg, "parameter": "cn", "value": default_cn})
            rows.append({"land_cover": land_cover, "hsg": hsg, "parameter": "infiltration_fraction", "value": default_inf})
    return pd.DataFrame(rows)


def test_numeric_schema_rejects_mixed_fixed_and_distribution():
    """Verify numeric schema rejects mixed fixed and distribution."""
    with pytest.raises(ValueError, match="mixes fixed value"):
        validate_numeric_distribution_rows(pd.DataFrame([{"value": 1, "mean": 1, "sd": 0.1}]), "x")



def test_hydrology_lookup_requires_full_pair_parameter_coverage(tmp_path):
    """Verify hydrology lookup requires full pair parameter coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    table = hydrology_rows().iloc[:-1]
    path = tmp_path / "hydrology.csv"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="must define cn and infiltration_fraction"):
        _load_plet_hydrology_lookup(path, Logger())


def test_hydrology_lookup_accepts_stochastic_cn_and_infiltration(tmp_path):
    """Verify hydrology lookup accepts stochastic cn and infiltration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    table = hydrology_rows()
    mask_cn = (table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "cn")
    mask_inf = (table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "infiltration_fraction")
    table.loc[mask_cn, "value"] = np.nan
    table.loc[mask_cn, ["mean", "sd", "min", "max"]] = [78, 2, 70, 86]
    table.loc[mask_inf, "value"] = np.nan
    table.loc[mask_inf, ["mean", "sd", "min", "max"]] = [0.30, 0.03, 0.20, 0.40]
    path = tmp_path / "hydrology.csv"
    table.to_csv(path, index=False)
    loaded = _load_plet_hydrology_lookup(path, Logger())
    ctx = Ctx(seed=123)
    ctx.inputs.load_generation = {"_hydrology_lookup_table": loaded}
    result = _sample_plet_hydrology(ctx, "cropland", "B", pid="P1", cache={})
    assert 70 <= result["cn"] <= 86
    assert 0.20 <= result["infiltration_fraction"] <= 0.40


def test_wildcard_parameter_distributions_are_independent_without_sample_group():
    """Verify wildcard parameter distributions are independent without sample group."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame([{"pid": None, "parameter": "annual_precip_in", "mean": 42.0, "sd": 3.0}])
    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")
    assert values[0]["annual_precip_in"] != values[1]["annual_precip_in"]


def test_pid_specific_distribution_overrides_default_distribution():
    """Verify PID specific distribution overrides default distribution."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame([
        {"pid": None, "parameter": "annual_precip_in", "mean": 42.0, "sd": 0.0},
        {"pid": "P2", "parameter": "annual_precip_in", "mean": 50.0, "sd": 0.0},
    ])
    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")
    assert values[0]["annual_precip_in"] == pytest.approx(42.0)
    assert values[1]["annual_precip_in"] == pytest.approx(50.0)


def test_sample_group_explicitly_shares_parameter_draw():
    """Verify sample group explicitly shares parameter draw."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame([{"pid": None, "parameter": "annual_precip_in", "mean": 42.0, "sd": 3.0, "sample_group": "watershed_year"}])
    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")
    assert values[0]["annual_precip_in"] == values[1]["annual_precip_in"]


def test_pollutant_load_rate_wildcard_defaults_expand_with_exact_override():
    """Verify pollutant load rate wildcard defaults expand with exact override."""
    table = pd.DataFrame([
        {"pid": None, "pollutant": "TN", "pathway": "surface", "value": 10.0},
        {"pid": "P2", "pollutant": "TN", "pathway": "surface", "value": 20.0},
    ])
    out = _expand_pollutant_load_rate_defaults(table, ["P1", "P2"], ["TN"])
    got = dict(zip(out.pid, out.value))
    assert got == {"P1": 10.0, "P2": 20.0}


def test_generic_mean_sd_respects_row_min_max():
    """Verify generic mean sd respects row min max."""
    ctx = Ctx(seed=22)
    for _ in range(100):
        value = sampling._sample_from_stats(ctx, {"mean": 0, "sd": 100, "min": 4, "max": 6})
        assert 4 <= value <= 6


def test_signed_efficiency_still_allows_negative_values():
    """Verify signed efficiency still allows negative values."""
    ctx = Ctx(seed=1)
    assert sampling._sample_from_stats(ctx, {"value": -0.25}, kind="efficiency") == -0.25


def test_plet_initializer_uses_configured_hydrology_table():
    """Verify PLET initializer uses configured hydrology table."""
    ctx = Ctx(seed=5)

    ctx.inputs.parcel_ids = ["P1"]
    ctx.inputs.pollutants = ["TN"]
    ctx.inputs.plet_inputs = pd.DataFrame([
        {"pid": None, "parameter": "annual_precip_in", "value": 42.0},
        {"pid": None, "parameter": "rain_days", "value": 120.0},
        {"pid": None, "parameter": "rain_correction_fraction", "value": 0.9},
        {"pid": None, "parameter": "runoff_day_fraction", "value": 0.35},
        {"pid": None, "parameter": "land_cover", "value": "cropland"},
        {"pid": None, "parameter": "hsg", "value": "B"},
    ])
    ctx.inputs.rusle_inputs = None
    ctx.inputs.pollutant_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 3.0}])
    ctx.inputs.groundwater_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 5.5}])
    table = hydrology_rows()
    table.loc[(table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "cn"), "value"] = 61.0
    table.loc[(table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "infiltration_fraction"), "value"] = 0.41
    ctx.inputs.load_generation = {"_hydrology_lookup_table": table}
    _, state = initialize_plet_rusle_state(ctx)
    assert state.parameters[0]["cn"] == 61.0
    assert state.parameters[0]["infiltration_fraction"] == 0.41
    assert state.pathway_load_rates.shape == (1, 1, 2)



def test_numeric_schema_rejects_mixed_percentile_and_normal_forms():
    """Verify numeric schema rejects mixed percentile and normal forms."""
    table = pd.DataFrame([
        {"mean": 10.0, "sd": 2.0, "min": 4.0, "p50": 10.0, "max": 16.0}
    ])
    with pytest.raises(ValueError, match="mixes percentile and normal"):
        validate_numeric_distribution_rows(table, "x")


def test_plet_classifications_reject_distribution_statistics(tmp_path):
    """Verify PLET classifications reject distribution statistics.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "plet_inputs.csv"
    pd.DataFrame([
        {"pid": None, "parameter": "annual_precip_in", "value": 42.0},
        {"pid": None, "parameter": "land_cover", "value": "cropland", "mean": 1.0},
        {"pid": None, "parameter": "hsg", "value": "B"},
    ]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="classifications and must use only a fixed value"):
        _load_plet_parameter_table(path, ["P1"], Logger())


def test_numeric_schema_rejects_negative_sd():
    """Verify numeric schema rejects negative sd."""
    table = pd.DataFrame([{"mean": 5.0, "sd": -0.1}])
    with pytest.raises(ValueError, match="sd must be >= 0"):
        validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_rejects_min_greater_than_max():
    """Verify numeric schema rejects min greater than max."""
    table = pd.DataFrame([{"min": 10.0, "max": 5.0}])
    with pytest.raises(ValueError, match="min > max"):
        validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_rejects_mean_outside_explicit_bounds():
    """Verify numeric schema rejects mean outside explicit bounds."""
    table = pd.DataFrame([{"mean": 12.0, "sd": 1.0, "min": 0.0, "max": 10.0}])
    with pytest.raises(ValueError, match="mean must lie between min and max"):
        validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_rejects_nonmonotonic_percentiles():
    """Verify numeric schema rejects nonmonotonic percentiles."""
    table = pd.DataFrame(
        [{"min": 0.0, "p05": 2.0, "p50": 6.0, "p95": 5.0, "max": 10.0}]
    )
    with pytest.raises(ValueError, match="distribution is not monotonic"):
        validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_accepts_monotonic_percentiles():
    """Verify numeric schema accepts monotonic percentiles."""
    table = pd.DataFrame(
        [{"min": 0.0, "p05": 2.0, "p50": 5.0, "p95": 8.0, "max": 10.0}]
    )
    validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_rejects_duplicate_named_statistic_aliases():
    """Verify numeric schema rejects duplicate named statistic aliases."""
    table = pd.DataFrame([{"mean": 10.0, "avg": 11.0, "sd": 1.0}])
    with pytest.raises(ValueError, match="Multiple populated columns define statistic 'mean'"):
        validate_numeric_distribution_rows(table, "x")


def test_numeric_schema_rejects_duplicate_percentile_aliases():
    """Verify numeric schema rejects duplicate percentile aliases."""
    table = pd.DataFrame(
        [{"min": 0.0, "p05": 2.0, "p5": 3.0, "max": 10.0}]
    )
    with pytest.raises(ValueError, match="Multiple populated columns define statistic 'p5'"):
        validate_numeric_distribution_rows(table, "x")


@pytest.mark.parametrize("column", ["p-5", "p5.5", "p105"])
def test_numeric_schema_rejects_invalid_percentile_labels(column):
    """Verify numeric schema rejects invalid percentile labels.

    Parameters
    ----------
    column : str
        Column selected for the input transformation or validation.
    """
    table = pd.DataFrame([{"min": 0.0, column: 2.0, "max": 10.0}])
    with pytest.raises(ValueError, match="Invalid percentile statistic column"):
        validate_numeric_distribution_rows(table, "x")





