"""Preserve PLET row coercion, metadata ownership and sampling during materialization."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.science.formulations.plet_rusle import sampling
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _ParcelRowIndex, _parameter_row_index, _rows_for_pid, canonical_parameter_name,
)
from test_plet_row_selection import (
    ReferenceConcentrationRows, SamplingContext, reference_parameter_rows,
)


def _assert_rows_equal(actual, expected):
    """Compare row contents, metadata and both pandas scalar-access paths.

    Parameters
    ----------
    actual : list of pandas.Series
        Rows yielded from the per-pass matrix.
    expected : list of pandas.Series
        Rows yielded by the preceding selected-frame implementation.
    """
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        pd.testing.assert_series_equal(got, want, check_exact=True)
        assert got.attrs == want.attrs
        for (_, value), (_, reference) in zip(got.items(), want.items()):
            assert type(value) is type(reference)
            assert repr(value) == repr(reference)
        for key in want.index.unique():
            assert type(got[key]) is type(want[key])
            assert repr(got[key]) == repr(want[key])


def _source_rows(parameter, kind):
    """Build row fixtures exposing table-wide numeric and extension coercion.

    Parameters
    ----------
    parameter : bool
        Build a parameter table; otherwise build a concentration table.
    kind : str
        Column-dtype family whose iterrows behavior is under test.

    Returns
    -------
    pandas.DataFrame
        Source rows with source-column metadata and nested attributes.
    """
    key = "parameter" if parameter else "pollutant"
    labels = ["AR", "annual_rainfall_in", "rain_days"] if parameter else ["TN", " tn ", "TN"]
    if kind == "numeric":
        table = pd.DataFrame({"pid": np.array([1, 1, 2], dtype=np.int64),
                              key: np.array([7, 8, 7], dtype=np.int64),
                              "value": np.array([1., 2., 3.], dtype=np.float32),
                              "sample_group": np.array([9007199254740993, 7, 8], dtype=np.int64)})
    elif kind == "nullable_numeric":
        table = pd.DataFrame({"pid": pd.Series([None, 1, 2], dtype="Int64"),
                              key: pd.Series([7, 8, 7], dtype="Int64"),
                              "value": pd.Series([1., None, 3.], dtype="Float64"),
                              "sample_group": pd.Series([None, 9007199254740993, 7], dtype="Int64")})
    elif kind == "arrow":
        table = pd.DataFrame({"pid": pd.Series([None, 1, 2], dtype="int64[pyarrow]"),
                              key: pd.Series(labels, dtype="string[pyarrow]"),
                              "value": pd.Series([1., None, 3.], dtype="float32[pyarrow]"),
                              "sample_group": pd.Series([None, 9007199254740993, 7], dtype="uint64[pyarrow]")})
    elif kind == "categorical_datetime":
        table = pd.DataFrame({"pid": [None, "1", "2"], key: pd.Categorical(labels),
                              "value": [1., 2., 3.],
                              "date": pd.date_range("2020-01-01", periods=3, tz="UTC"),
                              "delta": pd.to_timedelta([1, 2, 3], unit="D")})
    else:
        table = pd.DataFrame({"pid": [None, "1", "2"], key: labels, "value": [1., 2., 3.]})
        table = table.set_flags(allows_duplicate_labels=False)
    table.columns.name = "source_columns"
    table.attrs = {"nested": {"order": [3, 1, 2]}}
    return table


@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("kind", ["numeric", "nullable_numeric", "arrow", "categorical_datetime", "strict_flags"])
def test_fresh_rows_match_selected_frame_coercion_and_metadata(parameter, kind):
    """Match pandas values and scalar boxing for both row-producing paths.

    Parameters
    ----------
    parameter : bool
        Whether canonical parameter metadata is included before row coercion.
    kind : str
        Source column-dtype family, including nullable and Arrow-backed values.
    """
    table = _source_rows(parameter, kind)
    before = table.copy(deep=True)
    index = _parameter_row_index(table) if parameter else _ParcelRowIndex(table, table["pollutant"])
    for pid in ("1", "2", 1.9):
        if parameter:
            expected = reference_parameter_rows(table, pid)
            actual = _rows_for_pid(table, pid, row_index=index)
        else:
            expected = list(ReferenceConcentrationRows(table).iter_rows(pid))
            actual = list(index.iter_rows(pid))
        _assert_rows_equal(actual, expected)
    pd.testing.assert_frame_equal(table, before)
    assert table.attrs == before.attrs


@pytest.mark.parametrize("parameter", [False, True])
def test_fresh_rows_keep_source_and_later_selections_independent(parameter):
    """Returned values, nested metadata and index names cannot alter the source.

    Parameters
    ----------
    parameter : bool
        Exercise canonical parameter rows or original concentration rows.
    """
    table = _source_rows(parameter, "numeric")
    before = table.copy(deep=True)
    index = _parameter_row_index(table) if parameter else _ParcelRowIndex(table, table["pollutant"])
    first = list(index.iter_rows("1", canonical_parameters=parameter))
    later = list(index.iter_rows("1", canonical_parameters=parameter))
    reference = deepcopy(later)
    first[0].iloc[-1] = 123
    first[0].attrs["nested"]["order"].append(99)
    first[0].index.name = "changed"
    first[0].name = "changed"
    _assert_rows_equal(later, reference)
    _assert_rows_equal(list(index.iter_rows("1", canonical_parameters=parameter)), reference)
    pd.testing.assert_frame_equal(table, before)
    assert table.attrs == before.attrs
    selected = index.select("1")
    selected.iloc[0, -1] = 456
    selected.attrs["nested"]["order"].append(99)
    selected.columns.name = "changed"
    pd.testing.assert_frame_equal(table, before)
    assert table.attrs == before.attrs


@pytest.mark.parametrize("custom_keys", [False, True])
def test_generic_index_derives_and_replaces_canonical_metadata(custom_keys):
    """Canonical row metadata derives from raw labels regardless of dedupe keys.

    Parameters
    ----------
    custom_keys : bool
        Supply custom survivor keys instead of omitting duplicate removal.
    """
    table = pd.DataFrame({"_canonical_parameter": [10, 20, 30], "pid": [None, 1, 2],
                          "parameter": ["AR", "annual_rainfall_in", "rain_days"], "value": [1, 2, 3]})
    keys = pd.Series(["shared", "shared", "other"]) if custom_keys else None
    index = _ParcelRowIndex(table, keys)
    selected = index.select("1")
    expected = [row for _, row in selected.assign(
        _canonical_parameter=selected["parameter"].map(canonical_parameter_name),
    ).iterrows()]
    _assert_rows_equal(_rows_for_pid(table, "1", row_index=index), expected)
    assert list(expected[0].index) == list(table.columns)


def test_interleaved_row_modes_keep_their_original_backing_matrix():
    """Switching an index's row mode cannot replace an active iterator's data."""
    table = pd.DataFrame({"pid": [None, None], "parameter": [7, 8], "value": [1., 2.]})
    index = _ParcelRowIndex(table)
    selected = index.select("1")
    expected_plain = [row for _, row in selected.iterrows()]
    expected_canonical = [row for _, row in selected.assign(
        _canonical_parameter=selected["parameter"].map(canonical_parameter_name),
    ).iterrows()]
    plain = index.iter_rows("1")
    canonical = index.iter_rows("1", canonical_parameters=True)
    plain_first = next(plain)
    canonical_first = next(canonical)
    _assert_rows_equal([plain_first, *plain], expected_plain)
    _assert_rows_equal([canonical_first, *canonical], expected_canonical)


@pytest.mark.parametrize("label_dtype", [object, None], ids=["object", "inferred"])
def test_duplicate_statistic_columns_and_raw_null_keys_match_frame_iteration(label_dtype):
    """Raw-label dedupe and duplicate column access retain pandas semantics.

    Parameters
    ----------
    label_dtype : type or None
        Preserve distinct null objects explicitly or use pandas inference.
    """
    table = pd.DataFrame({
        "pid": [None, None, None, 1],
        "pollutant": pd.Series([None, np.nan, pd.NA, "TN"], dtype=label_dtype),
        "first_value": [1., 2., 3., 4.],
        "second_value": [2., 3., 4., 5.],
    })
    table.columns = ["pid", "pollutant", "value", "value"]
    index = _ParcelRowIndex(table, table["pollutant"])
    for pid in ("1", "2"):
        expected = [row for _, row in index.select(pid).iterrows()]
        if label_dtype is object:
            assert len(expected) == (4 if pid == "1" else 3)
        _assert_rows_equal(list(index.iter_rows(pid)), expected)


def test_absent_selections_and_empty_parcel_iterables_do_not_materialize_rows():
    """No-match lookups leave unused table columns and statistics untouched."""
    table = pd.DataFrame({"pid": [1], "value": ["unused"]})
    index = _ParcelRowIndex(table)
    assert list(index.iter_rows("other", canonical_parameters=True)) == []
    assert _rows_for_pid(table, "other", row_index=index) == []
    ctx = SamplingContext(True)
    assert sampling._sample_parameter_table(ctx, table, iter(()), cache_prefix="plet") == []
    assert sampling._sample_concentrations(ctx, table, iter(())) == []


@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("named", [False, True])
def test_numeric_sampler_rows_preserve_group_identity_and_subsequent_rng(monkeypatch, parameter, named):
    """Keep each sampler's numeric-label coercion and resulting draw identity.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Substitute the preceding row-producing path for the paired call.
    parameter : bool
        Exercise parameter sampling or concentration sampling.
    named : bool
        Use named scientific streams or an order-sensitive custom sampler.
    """
    key = "parameter" if parameter else "pollutant"
    table = pd.DataFrame({"pid": np.array([1, 2], dtype=np.int64), key: [7, 7],
                          "min": [1., 1.], "max": [2., 2.],
                          "sample_group": np.array([9007199254740993]*2, dtype=np.int64)})
    actual_ctx, expected_ctx = SamplingContext(named), SamplingContext(named)
    if parameter:
        actual = sampling._sample_parameter_table(actual_ctx, table, [1, 2], cache_prefix="plet")
        with monkeypatch.context() as patch:
            patch.setattr(sampling, "_rows_for_pid", reference_parameter_rows)
            expected = sampling._sample_parameter_table(expected_ctx, table, [1, 2], cache_prefix="plet")
    else:
        actual = sampling._sample_concentrations(actual_ctx, table, [1, 2])
        with monkeypatch.context() as patch:
            patch.setattr(sampling, "_ParcelRowIndex", ReferenceConcentrationRows)
            expected = sampling._sample_concentrations(expected_ctx, table, [1, 2])
    assert actual == expected
    assert list(actual[0]) == (["7"] if parameter else ["7.0"])
    assert actual[0] == actual[1]
    np.testing.assert_array_equal(actual_ctx.rng.random(8), expected_ctx.rng.random(8))
    np.testing.assert_array_equal(actual_ctx.sequential_rng.random(8), expected_ctx.sequential_rng.random(8))


@pytest.mark.parametrize("parameter", [False, True])
def test_sampler_float_pid_queries_keep_their_distinct_existing_rules(parameter):
    """Parameter queries stringify floats while concentration queries truncate.

    Parameters
    ----------
    parameter : bool
        Exercise the sampler's existing query preparation before row selection.
    """
    key, variable = ("parameter", "rain_days") if parameter else ("pollutant", "TN")
    table = pd.DataFrame({"pid": [None, 1, "1.9"], key: [variable]*3, "value": [1., 2., 3.]})
    ctx = SamplingContext(True)
    actual = (sampling._sample_parameter_table(ctx, table, [1.9], cache_prefix="plet")
              if parameter else sampling._sample_concentrations(ctx, table, [1.9]))
    assert actual == [{variable: 3. if parameter else 2.}]


@pytest.mark.parametrize("parameter", [False, True])
def test_shared_draws_validate_cached_rows_and_skip_unused_rows(monkeypatch, parameter):
    """A cache hit cannot conceal a malformed effective row or force use of an inactive row.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Substitute the preceding row materialization for the reference call.
    parameter : bool
        Exercise parameters with aliases or raw concentration rows.
    """
    key = "parameter" if parameter else "pollutant"
    first_key, later_key = ("AR", "annual_rainfall_in") if parameter else ("TN", "TN")
    units = "mm/year" if parameter else "ug/L"
    table = pd.DataFrame([
        {"pid": "1", key: first_key, "min": 10., "max": 20., "units": units, "sample_group": "shared"},
        {"pid": "2", key: later_key, "value": "invalid", "units": "unsupported", "sample_group": "shared"},
        {"pid": "UNUSED", key: "land_cover" if parameter else "TP", "value": "invalid", "units": "unsupported"},
    ])
    with pytest.raises(ValueError, match="invalid"):
        if parameter:
            sampling._sample_parameter_table(SamplingContext(True), table, ["1", "2"], cache_prefix="plet")
        else:
            sampling._sample_concentrations(SamplingContext(True), table, ["1", "2"])
    # Keep the malformed row outside the active domain. The two active
    # definitions now agree and should use one draw just as before.
    table.loc[1, ["value", "min", "max", "units"]] = [None, 10., 20., units]
    actual_ctx, expected_ctx = SamplingContext(True), SamplingContext(True)
    if parameter:
        actual = sampling._sample_parameter_table(actual_ctx, table, ["1", "2"], cache_prefix="plet")
        with monkeypatch.context() as patch:
            patch.setattr(sampling, "_rows_for_pid", reference_parameter_rows)
            expected = sampling._sample_parameter_table(expected_ctx, table, ["1", "2"], cache_prefix="plet")
    else:
        actual = sampling._sample_concentrations(actual_ctx, table, ["1", "2"])
        with monkeypatch.context() as patch:
            patch.setattr(sampling, "_ParcelRowIndex", ReferenceConcentrationRows)
            expected = sampling._sample_concentrations(expected_ctx, table, ["1", "2"])
    assert actual == expected
    assert actual[0] == actual[1]
    np.testing.assert_array_equal(actual_ctx.rng.random(8), expected_ctx.rng.random(8))
