"""Preserve distribution diagnostics and units while extracting each row once."""
from copy import deepcopy
from unittest.mock import Mock

import pandas as pd
import pytest

from basin_bmp_sim.common import distributions
from basin_bmp_sim.common.parameter_bounds import (
    EFFICIENCY_DOMAIN, NONNEGATIVE_DOMAIN, validate_scalar_in_domain,
)
from basin_bmp_sim.common.statistics_validation import validate_numeric_distribution_rows
from basin_bmp_sim.common.table_normalization import is_nonblank
from basin_bmp_sim.config import input_distributions
from basin_bmp_sim.config.keys import (
    CFG_BMP_COST, CFG_BMP_EFFICIENCY, CFG_POLLUTANT_LOAD_RATE,
    LOAD_CONCENTRATIONS, LOAD_GROUNDWATER_CONCENTRATIONS,
)
from basin_bmp_sim.science.annual.parameters import physical_parameter_domain


def _reference_physical_rows(frame, label):
    """Apply the preceding independent physical-validation pass as an oracle.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        Source rows with optional parameter and unit metadata.
    label : str
        Table-domain key and diagnostic prefix.
    """
    if frame is None or frame.empty:
        return
    table_domain = {
        CFG_POLLUTANT_LOAD_RATE: NONNEGATIVE_DOMAIN,
        CFG_BMP_EFFICIENCY: EFFICIENCY_DOMAIN,
        CFG_BMP_COST: NONNEGATIVE_DOMAIN,
        LOAD_CONCENTRATIONS: NONNEGATIVE_DOMAIN,
        LOAD_GROUNDWATER_CONCENTRATIONS: NONNEGATIVE_DOMAIN,
    }.get(str(label).strip().lower())
    for index, row in frame.iterrows():
        domain, parameter = table_domain, None
        if "parameter" in row.index and is_nonblank(row.get("parameter")):
            parameter = str(row.get("parameter")).strip().lower()
            domain = physical_parameter_domain(parameter) or domain
        if domain is None:
            continue
        for statistic, value in distributions.stats_from_row(row).items():
            if statistic != "sd":
                item = f"{parameter}.{statistic}" if parameter else statistic
                validate_scalar_in_domain(value, domain, f"{label} row {index} {item}")


def _reference_stats_rows(frame, label):
    """Run complete numeric validation before the previous physical pass.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        Unmodified distribution input rows.
    label : str
        Table-domain key and diagnostic prefix.
    """
    validate_numeric_distribution_rows(frame, label)
    _reference_physical_rows(frame, label)


def _outcome(function, frame, label):
    """Capture the public result or exact exception type and message.

    Parameters
    ----------
    function : callable
        Validator or baseline oracle accepting a frame and label.
    frame : pandas.DataFrame or None
        Distribution rows supplied to the validator.
    label : str
        Table-domain key and diagnostic prefix.

    Returns
    -------
    tuple
        Return value on success, otherwise the exception type and full text.
    """
    try:
        return "return", function(frame, label)
    except Exception as exc:
        return "error", type(exc), str(exc)


@pytest.mark.parametrize("later_row", [
    {},
    {"mean": 1.},
    {"value": float("inf")},
    {"value": "invalid"},
    {"value": 1., "units": "unsupported"},
    {"mean": 1., "sd": -1.},
    {"min": 1.},
    {"min": 2., "max": 1.},
    {"value": 1., "mean": 1., "sd": 0.},
    {"mean": 1., "avg": 1., "sd": 0.},
    {"min": 0., "p05": .1, "p5": .2, "max": 1.},
    {"mean": 2., "sd": 1., "min": 0., "max": 1.},
    {"min": 0., "p50": 2., "max": 1.},
    {"mean": 1., "sd": 1., "min": 0., "p50": .5, "max": 2.},
])
def test_later_numeric_or_unit_failure_precedes_earlier_physical_error(later_row):
    """Keep whole-table numeric and unit diagnostics ahead of physical errors.

    Parameters
    ----------
    later_row : dict
        Malformed distribution following a numerically valid negative load.
    """
    frame = pd.DataFrame([{"value": -1.}, later_row], index=["first", "later"])
    expected = _outcome(_reference_stats_rows, frame, CFG_POLLUTANT_LOAD_RATE)
    assert expected[0] == "error"
    assert expected == _outcome(validate_numeric_distribution_rows, frame, CFG_POLLUTANT_LOAD_RATE)
    assert _outcome(input_distributions.validate_stats_rows, frame, CFG_POLLUTANT_LOAD_RATE) == expected


@pytest.mark.parametrize("index", [
    pd.Index(["duplicate", "duplicate"], name="source"),
    pd.MultiIndex.from_tuples([("B", 2), ("A", 1)], names=["group", "row"]),
])
def test_first_physical_error_preserves_row_label_and_statistic_order(index):
    """Keep first source row and first supplied statistic in physical errors.

    Parameters
    ----------
    index : pandas.Index or pandas.MultiIndex
        Original row labels, including duplicates and compound labels.
    """
    frame = pd.DataFrame([{"max": -1., "min": -2.}, {"max": -.2, "min": -.3}], index=index)
    expected = _outcome(_reference_stats_rows, frame, CFG_POLLUTANT_LOAD_RATE)
    first_label = next(frame.iterrows())[0]
    assert expected == ("error", ValueError,
                        f"pollutant_load_rate row {first_label} max=-1 is outside the allowed physical domain >= 0")
    assert _outcome(input_distributions.validate_stats_rows, frame, CFG_POLLUTANT_LOAD_RATE) == expected


@pytest.mark.parametrize(("row", "label", "valid"), [
    ({"parameter": "ia_ratio", "value": 20., "units": "%"}, "plet_inputs", True),
    ({"parameter": "ia_ratio", "value": 21., "units": "%"}, "plet_inputs", False),
    ({"parameter": "ia_ratio", "value": 20., "units": "%", "unit": "unsupported"}, "plet_inputs", True),
    ({"parameter": "ia_ratio", "value": 20., "units": "", "unit": "%"}, "plet_inputs", True),
    ({"parameter": "ia_ratio", "value": 1., "units": "mg/L"}, "plet_inputs", False),
    ({"parameter": "infiltration_fraction", "mean": 20., "sd": 200., "units": "%"}, "plet_inputs", True),
    ({"parameter": "sediment_n_pct", "value": .5, "units": "fraction"}, CFG_BMP_EFFICIENCY, True),
    ({"parameter": "unknown", "value": 2.}, CFG_BMP_EFFICIENCY, False),
    ({"parameter": " ", "value": -1.}, CFG_POLLUTANT_LOAD_RATE, False),
    ({"parameter": "unknown", "value": -2.}, "unknown_table", True),
    ({"cps": 340, "pollutant": "TN", "value": -25., "units": "%"}, CFG_BMP_EFFICIENCY, True),
    ({"cps": 340, "pollutant": "TN", "value": 110., "units": "%"}, CFG_BMP_EFFICIENCY, False),
    ({"pollutant": "TN", "min": 100., "p50": 1000., "max": 3000., "units": "ug/L"}, LOAD_CONCENTRATIONS, True),
])
def test_unit_aware_bounds_and_parameter_precedence_match_reference(row, label, valid):
    """Apply unchanged physical bounds to converted values and explicit context.

    Parameters
    ----------
    row : dict
        Fixed or stochastic input with unit and parameter metadata.
    label : str
        Domain fallback and diagnostic prefix.
    valid : bool
        Whether the preceding validator accepts this complete input.
    """
    frame = pd.DataFrame([row])
    expected = _outcome(_reference_stats_rows, frame, label)
    assert (expected[0] == "return") is valid
    assert _outcome(input_distributions.validate_stats_rows, frame, label) == expected
    assert _outcome(input_distributions.validate_physical_distribution_rows, frame, label) == _outcome(
        _reference_physical_rows, frame, label,
    )


@pytest.mark.parametrize("frame", [None, pd.DataFrame(), pd.DataFrame([{}]), pd.DataFrame(columns=["value"])])
def test_empty_and_absent_inputs_keep_none_return(frame):
    """All validation entry points retain their absent/empty no-op behavior.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        Absent table or a frame empty along at least one axis.
    """
    for validator in (validate_numeric_distribution_rows,
                      input_distributions.validate_physical_distribution_rows,
                      input_distributions.validate_stats_rows):
        assert validator(frame, CFG_POLLUTANT_LOAD_RATE) is None


def test_standalone_physical_validation_skips_unknown_domains_before_parsing(monkeypatch):
    """Physical-only validation ignores unsupported statistics without a domain.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Guard the parser to detect unwanted extraction of unchecked rows.
    """
    frame = pd.DataFrame([
        {"parameter": "unknown", "p105": "invalid", "units": "unsupported"},
        {"parameter": None, "value": "invalid"},
    ])
    parser = Mock(side_effect=AssertionError("Unbounded rows must not be parsed"))
    monkeypatch.setattr(input_distributions, "stats_from_row", parser)
    assert input_distributions.validate_physical_distribution_rows(frame, "unknown_table") is None
    parser.assert_not_called()


@pytest.mark.parametrize("row", [
    {"mean": .2},
    {"mean": .2, "sd": -1.},
    {"value": .2, "mean": .2, "sd": .1},
])
def test_standalone_physical_validation_does_not_enforce_numeric_schema(row):
    """Keep physical-only and full numeric-schema validation as separate APIs.

    Parameters
    ----------
    row : dict
        Numerically incomplete or conflicting statistics within physical bounds.
    """
    frame = pd.DataFrame([{"parameter": "infiltration_fraction", **row}])
    assert input_distributions.validate_physical_distribution_rows(frame, "plet_inputs") is None
    expected = _outcome(validate_numeric_distribution_rows, frame, "plet_inputs")
    assert expected[0] == "error"
    assert _outcome(input_distributions.validate_stats_rows, frame, "plet_inputs") == expected


def test_successful_rows_extract_and_convert_once_without_mutating_inputs(monkeypatch):
    """Reuse canonical statistics while preserving source values, units and dtypes.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Count real parser and conversion calls and inspect numeric-check inputs.
    """
    frame = pd.DataFrame([
        {"parameter": "avg_rain_in", "mean": 25.4, "sd": 12.7, "units": "mm/event"},
        {"parameter": "infiltration_fraction", "min": 0., "p05": 5., "p50": 20., "max": 100., "units": "%"},
        {"parameter": "sediment_n_pct", "value": .1, "units": "fraction"},
        {"parameter": "unknown", "value": -2.},
    ])
    frame["pid"] = pd.Series([None, 9007199254740992, 9007199254740993, 4], dtype="Int64")
    frame.attrs["source"] = {"scope": "unchanged", "order": [3, 1, 2]}
    before = frame.copy(deep=True)
    before_attrs = deepcopy(frame.attrs)
    expected = [distributions.stats_from_row(row) for _, row in frame.iterrows()]
    parser = Mock(wraps=input_distributions.stats_from_row)
    converter = Mock(wraps=distributions.convert_row_statistics)
    numeric_check = Mock(wraps=input_distributions.validate_numeric_stats)
    monkeypatch.setattr(input_distributions, "stats_from_row", parser)
    monkeypatch.setattr(distributions, "convert_row_statistics", converter)
    monkeypatch.setattr(input_distributions, "validate_numeric_stats", numeric_check)

    assert input_distributions.validate_stats_rows(frame, "plet_inputs") is None
    assert parser.call_count == converter.call_count == numeric_check.call_count == len(frame)
    assert [call.args[0] for call in numeric_check.call_args_list] == expected
    pd.testing.assert_frame_equal(frame, before)
    assert frame.attrs == before_attrs


def test_annual_parameter_metadata_keeps_special_sampling_rules():
    """Keep physical bounds distinct from the supported sampling rules."""
    from basin_bmp_sim.common.parameter_bounds import CN_DOMAIN, IA_RATIO_DOMAIN, POSITIVE_DOMAIN
    from basin_bmp_sim.science.annual.parameters import parameter_unit_kind, sampling_kind_for_parameter

    for name, unit, domain, sampler in [
        (" CN ", "dimensionless", CN_DOMAIN, "cn"),
        ("ia_ratio", "fraction", IA_RATIO_DOMAIN, "ia_ratio"),
        ("representative_mass_kg", "animal_mass", POSITIVE_DOMAIN, None),
        ("load_multiplier_TP", "dimensionless", NONNEGATIVE_DOMAIN, "nonnegative"),
        ("unregistered", None, None, None),
    ]:
        assert parameter_unit_kind(name) == unit
        assert physical_parameter_domain(name) == domain
        assert sampling_kind_for_parameter(name) == sampler
