"""Regression tests for PLET RUSLE additions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import basin_bmp_sim.common.sampling as sampling
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    PLET_HSG_VALUES,
    PLET_LAND_COVERS,
    PLET_PATHWAY_VALUES as PLET_PATHWAY_NAMES,
)
from basin_bmp_sim.science.formulations.plet_rusle.sampling import _sample_parameter_table, _sample_plet_hydrology
from basin_bmp_sim.science.formulations.plet_rusle.baseline import initialize_plet_rusle_state
from basin_bmp_sim.config.annual.plet_rusle import plet_hydrology_from_classifications


class Ctx:
    """Test double implementing Ctx."""
    def __init__(self, seed: int = 1) -> None:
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


def hydrology_rows(default_cn: float = 70.0, default_inf: float = 0.25) -> pd.DataFrame:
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
    rows: list[dict[str, object]] = []
    for land_cover in PLET_LAND_COVERS:
        for hsg in PLET_HSG_VALUES:
            rows.append({"land_cover": land_cover, "hsg": hsg, "parameter": "cn", "value": default_cn})
            rows.append(
                {
                    "land_cover": land_cover,
                    "hsg": hsg,
                    "parameter": "infiltration_fraction",
                    "value": default_inf,
                }
            )
    return pd.DataFrame(rows)


def test_plet_pathway_names_are_surface_and_subsurface_only() -> None:
    """Verify PLET pathway names are surface and subsurface only."""
    assert tuple(PLET_PATHWAY_NAMES) == ("surface", "subsurface")


@pytest.mark.parametrize(
    ("land_cover", "expected"),
    [
        ("developed", "urban"),
        ("crop", "cropland"),
        ("row_crop", "cropland"),
        ("pasture", "pastureland"),
        ("woods", "forest"),
        ("userdefined", "user_defined"),
    ],
)
def test_plet_hydrology_from_classifications_normalizes_land_cover_aliases(land_cover, expected, tmp_path) -> None:
    """Verify PLET hydrology from classifications normalizes land cover aliases.

    Parameters
    ----------
    land_cover : str
        Land cover selected by the parameterized test.
    expected : str
        Expected result for this parameterized case.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    lookup_path = tmp_path / "hydrology.csv"
    hydrology_rows().to_csv(lookup_path, index=False)
    params = plet_hydrology_from_classifications(land_cover, "b", lookup_path=lookup_path)
    assert params["land_cover"] == expected
    assert params["hsg"] == "B"
    assert "cn" in params
    assert "infiltration_fraction" in params


def test_sample_plet_hydrology_uses_cached_value_for_same_pid_and_pair() -> None:
    """Verify sample PLET hydrology uses cached value for same PID and pair."""
    ctx = Ctx(seed=123)
    table = hydrology_rows()
    mask_cn = (table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "cn")
    mask_inf = (table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "infiltration_fraction")
    table.loc[mask_cn, "value"] = np.nan
    table.loc[mask_cn, ["mean", "sd", "min", "max"]] = [78.0, 2.0, 70.0, 86.0]
    table.loc[mask_inf, "value"] = np.nan
    table.loc[mask_inf, ["mean", "sd", "min", "max"]] = [0.30, 0.03, 0.20, 0.40]
    ctx.inputs.load_generation = {"_hydrology_lookup_table": table}

    cache: dict[object, object] = {}
    first = _sample_plet_hydrology(ctx, "cropland", "B", pid="P1", cache=cache)
    second = _sample_plet_hydrology(ctx, "cropland", "B", pid="P1", cache=cache)

    assert first == second
    assert 70.0 <= first["cn"] <= 86.0
    assert 0.20 <= first["infiltration_fraction"] <= 0.40


def test_wildcard_parameter_distributions_are_independent_without_sample_group() -> None:
    """Verify wildcard parameter distributions are independent without sample group."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame([{"pid": None, "parameter": "annual_precip_in", "mean": 42.0, "sd": 3.0}])

    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")

    assert values[0]["annual_precip_in"] != values[1]["annual_precip_in"]


def test_sample_group_explicitly_shares_parameter_draw() -> None:
    """Verify sample group explicitly shares parameter draw."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame(
        [
            {
                "pid": None,
                "parameter": "annual_precip_in",
                "mean": 42.0,
                "sd": 3.0,
                "sample_group": "watershed_year",
            }
        ]
    )

    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")

    assert values[0]["annual_precip_in"] == values[1]["annual_precip_in"]


def test_sample_parameter_table_exact_pid_override_wins_over_wildcard_default() -> None:
    """Verify sample parameter table exact PID override wins over wildcard default."""
    ctx = Ctx(seed=7)
    table = pd.DataFrame(
        [
            {"pid": None, "parameter": "annual_precip_in", "value": 42.0},
            {"pid": "P2", "parameter": "annual_precip_in", "value": 55.0},
            {"pid": None, "parameter": "rain_days", "value": 120.0},
            {"pid": None, "parameter": "rain_correction_fraction", "value": 0.9},
            {"pid": None, "parameter": "runoff_day_fraction", "value": 0.35},
            {"pid": None, "parameter": "land_cover", "value": "cropland"},
            {"pid": None, "parameter": "hsg", "value": "B"},
        ]
    )

    values = _sample_parameter_table(ctx, table, ["P1", "P2"], cache_prefix="plet")

    assert values[0]["annual_precip_in"] == pytest.approx(42.0)
    assert values[1]["annual_precip_in"] == pytest.approx(55.0)
    assert values[0]["land_cover"] == "cropland"
    assert values[1]["hsg"] == "B"


def test_initialize_plet_rusle_state_returns_baseline_and_surface_subsurface_state() -> None:
    """Verify initialize PLET RUSLE state returns baseline and surface subsurface state."""
    ctx = Ctx(seed=5)

    ctx.inputs.parcel_ids = ["P1"]
    ctx.inputs.pollutants = ["TN"]
    ctx.inputs.plet_inputs = pd.DataFrame(
        [
            {"pid": None, "parameter": "annual_precip_in", "value": 42.0},
            {"pid": None, "parameter": "rain_days", "value": 120.0},
            {"pid": None, "parameter": "rain_correction_fraction", "value": 0.9},
            {"pid": None, "parameter": "runoff_day_fraction", "value": 0.35},
            {"pid": None, "parameter": "land_cover", "value": "cropland"},
            {"pid": None, "parameter": "hsg", "value": "B"},
        ]
    )
    ctx.inputs.rusle_inputs = None
    ctx.inputs.pollutant_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 3.0}])
    ctx.inputs.groundwater_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 5.5}])

    table = hydrology_rows()
    table.loc[(table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "cn"), "value"] = 61.0
    table.loc[
        (table.land_cover == "cropland") & (table.hsg == "B") & (table.parameter == "infiltration_fraction"),
        "value",
    ] = 0.41
    ctx.inputs.load_generation = {"_hydrology_lookup_table": table}

    baseline, state = initialize_plet_rusle_state(ctx)

    assert tuple(PLET_PATHWAY_NAMES) == ("surface", "subsurface")
    assert baseline.shape == (1, 1)
    assert state.pathway_load_rates.shape == (1, 1, 2)
    assert state.parameters[0]["cn"] == pytest.approx(61.0)
    assert state.parameters[0]["infiltration_fraction"] == pytest.approx(0.41)


def test_initialize_plet_rusle_state_preserves_one_parameter_mapping_per_selected_parcel() -> None:
    """Verify initialize PLET RUSLE state preserves one parameter mapping per selected parcel."""
    ctx = Ctx(seed=9)

    ctx.inputs.parcel_ids = ["P1", "P2"]
    ctx.inputs.pollutants = ["TN"]
    ctx.inputs.plet_inputs = pd.DataFrame(
        [
            {"pid": None, "parameter": "annual_precip_in", "value": 42.0},
            {"pid": None, "parameter": "rain_days", "value": 120.0},
            {"pid": None, "parameter": "rain_correction_fraction", "value": 0.9},
            {"pid": None, "parameter": "runoff_day_fraction", "value": 0.35},
            {"pid": None, "parameter": "land_cover", "value": "cropland"},
            {"pid": None, "parameter": "hsg", "value": "B"},
            {"pid": "P2", "parameter": "annual_precip_in", "value": 50.0},
        ]
    )
    ctx.inputs.rusle_inputs = None
    ctx.inputs.pollutant_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 3.0}])
    ctx.inputs.groundwater_concentrations = pd.DataFrame([{"pid": None, "pollutant": "TN", "value": 5.5}])
    ctx.inputs.load_generation = {"_hydrology_lookup_table": hydrology_rows()}

    baseline, state = initialize_plet_rusle_state(ctx)

    assert tuple(PLET_PATHWAY_NAMES) == ("surface", "subsurface")
    assert baseline.shape == (2, 1)
    assert state.pathway_load_rates.shape == (2, 1, 2)
    assert len(state.parameters) == 2
    assert state.parameters[0]["annual_precip_in"] == pytest.approx(42.0)
    assert state.parameters[1]["annual_precip_in"] == pytest.approx(50.0)
