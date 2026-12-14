"""Regressions for exact parcel IDs and annual scientific input validation."""

import numpy as np
import pandas as pd
import pytest
import logging
from types import SimpleNamespace

from basin_bmp_sim.config.annual.inputs import _load_pollutants
from basin_bmp_sim.config.annual.afo import _integer_pid
from basin_bmp_sim.config.annual.statistical import _expand_pollutant_load_rate_defaults
from basin_bmp_sim.config.annual.plet_rusle import _load_parameter_stats_table
from basin_bmp_sim.science.formulations.plet_rusle.parameters import _rows_for_pid
from basin_bmp_sim.config.annual.tables import (
    _normalize_identifier_columns,
    _normalize_integer_identifier_value,
)
from basin_bmp_sim.science.hydrology.plet_runoff import plet_runoff_depth_in
from basin_bmp_sim.science.hydrology.plet_runoff import plet_annual_surface_runoff_in
from basin_bmp_sim.science.afo.mass_balance import _hydrology
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance
from basin_bmp_sim.science.annual.state import AnnualResponseState


@pytest.mark.parametrize("value", [9007199254740993, np.int64(9007199254740993), "9007199254740993", "9.007199254740993e15"])
def test_large_integer_parcel_ids_remain_exact(value):
    """Preserve a valid 64-bit PID beyond binary64's exact integer range.

    Parameters
    ----------
    value : int, numpy.int64 or str
        Equivalent representations of the same exactly integral parcel ID.
    """
    assert _normalize_integer_identifier_value(value, "pid") == 9007199254740993


def test_adjacent_large_ids_remain_distinct_in_nullable_columns():
    """Preserve distinct exact parcel IDs while allowing a default row."""
    frame = pd.DataFrame({"pid": pd.Series([9007199254740992, 9007199254740993, None], dtype=object)})
    normalized = _normalize_identifier_columns(frame, ["pid"], "input", allow_null_pid=True)
    assert normalized.pid.tolist()[:2] == [9007199254740992, 9007199254740993]
    assert normalized.pid.iloc[:2].nunique() == 2
    assert pd.isna(normalized.pid.iloc[2])


def test_afo_host_pid_preserves_exact_large_integer_identity():
    """Keep an operation's host PID distinct from its adjacent parcel."""
    assert _integer_pid("9007199254740993", "host") == "9007199254740993"
    with pytest.raises(ValueError, match="finite integer parcel identifier"):
        _integer_pid("9007199254740992.1", "host")
    with pytest.raises(ValueError, match="integer parcel identifier"):
        _integer_pid(True, "host")


def test_large_pid_override_is_not_assigned_to_its_adjacent_parcel():
    """Apply a load-rate override to its exact PID while retaining defaults."""
    first, second = 9007199254740992, 9007199254740993
    frame = pd.DataFrame({
        "pid": pd.Series([None, second], dtype=object),
        "pollutant": ["TN", "TN"],
        "value": [2.0, 9.0],
    })
    expanded = _expand_pollutant_load_rate_defaults(frame, [first, second], ["TN"])
    values = dict(zip(expanded["pid"], expanded["value"]))
    assert values == {first: 2.0, second: 9.0}


def test_csv_parameter_override_preserves_large_pid_before_validation(tmp_path):
    """Preserve a CSV override's exact PID alongside a null-PID default.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the synthetic scientific parameter CSV.
    """
    first, second = 9007199254740992, 9007199254740993
    source = tmp_path / "parameters.csv"
    source.write_text(
        "pid,parameter,value\n,annual_precip_in,40\n"
        "9007199254740993,annual_precip_in,55\n", encoding="utf-8",
    )
    table = _load_parameter_stats_table(
        source, "plet_inputs", logging.getLogger(__name__),
        parcel_ids=[first, second],
    )
    explicit = table.loc[table["pid"].notna()]
    assert int(explicit["pid"].iloc[0]) == second
    assert [row["value"] for row in _rows_for_pid(table, first)] == [40.0]
    assert [row["value"] for row in _rows_for_pid(table, second)] == [55.0]


@pytest.mark.parametrize("value", ["9007199254740992.1", "9.0071992547409921e15", "1.00000000000000001"])
def test_fractional_identifier_text_is_not_rounded_to_an_integer(value):
    """Reject fractional PID text even when binary64 would erase the fraction.

    Parameters
    ----------
    value : str
        Nonintegral numeric text that rounds to an integer as a float.
    """
    with pytest.raises(ValueError, match="finite integer parcel identifier"):
        _normalize_integer_identifier_value(value, "pid")


@pytest.mark.parametrize("cn,ia_ratio", [(0.0, 0.0), (100.1, 0.0), (75.0, -0.01), (75.0, 0.21)])
def test_zero_runoff_days_do_not_bypass_parameter_validation(cn, ia_ratio):
    """Validate curve-number inputs even when there are no runoff days.

    Parameters
    ----------
    cn : float
        Curve number, including invalid boundary cases.
    ia_ratio : float
        Initial abstraction ratio, including values outside its physical domain.
    """
    with pytest.raises(ValueError, match="allowed physical domain"):
        plet_runoff_depth_in(40.0, 0.0, 0.8, 0.5, cn, ia_ratio)


@pytest.mark.parametrize("pollutants", [["TN", "tn"], ["TN", "nitrogen"]])
def test_pollutants_have_unique_normalized_names(pollutants):
    """Reject duplicate normalized model response labels.

    Parameters
    ----------
    pollutants : list of str
        Configured labels that collapse to the same pollutant.
    """
    with pytest.raises(ValueError, match="duplicate"):
        _load_pollutants({"pollutants": pollutants})


def test_avg_rain_manure_runoff_does_not_require_invertible_rain_correction():
    """Keep authoritative AVG_RAIN runoff when actual rainfall is undefined."""
    parameters = {
        "avg_rain_in": 1.5,
        "rain_days": 100.0,
        "runoff_day_fraction": 0.5,
        "rain_correction_fraction": 0.0,
        "cn": 75.0,
    }
    state = SimpleNamespace(parameters=[parameters])
    runoff, actual_precipitation, rain_days = _hydrology(
        {}, "1", state, 0, None, response_state=AnnualResponseState(),
    )
    expected_runoff = plet_annual_surface_runoff_in(parameters)[3] * 25.4
    assert runoff == pytest.approx(expected_runoff)
    assert runoff > 0.0
    assert actual_precipitation is None
    assert rain_days is None


def test_runoff_adjusted_manure_loading_accepts_zero_unused_rain_correction(tmp_path):
    """Preserve the mass-based PLET result when AVG_RAIN controls runoff.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the synthetic AFO GeoPackage.
    """
    from test_afo import _ctx, _state
    from test_afo_mass import _load, _mass_package

    inputs = _load(
        _mass_package(tmp_path), runoff_adjusted_export=True,
        reference_runoff_mm=200.0,
    )
    responses = []
    ledgers = []
    for correction in (0.0, 1.0):
        state = _state()
        for parameters in state.parameters:
            parameters["rain_correction_fraction"] = correction
        context = _ctx(inputs)
        context.inputs.parcel_ids = state.parcel_ids
        response = AnnualResponseState(state.pathway_load_rates)
        assignments, ledger = initialize_mass_balance(
            context, response_state=response, state=state,
        )
        assert len(assignments) == 2
        assert all(row["runoff_mm"] > 0.0 for row in ledger)
        responses.append(response.pathway_load_rates.copy())
        ledgers.append(ledger)
    np.testing.assert_array_equal(responses[0], responses[1])
    assert ledgers[0] == ledgers[1]
