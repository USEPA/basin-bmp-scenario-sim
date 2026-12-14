"""Characterize PLET row precedence, RNG identity and transient lookup ownership."""
from copy import deepcopy
import logging
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.common.sampling import (
    _piecewise_quantile_sample, _sample_from_stats, _trunc_normal,
)
from basin_bmp_sim.science.formulations.plet_rusle import baseline, sampling
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _parameter_row_index, _rows_for_pid, canonical_parameter_name,
)


class SamplingContext:
    """Exercise named streams and an order-sensitive custom sampler."""

    _piecewise_quantile_sample = _piecewise_quantile_sample
    _trunc_normal = _trunc_normal

    def __init__(self, named):
        """Create identical generators for paired reference and indexed calls.

        Parameters
        ----------
        named : bool
            Use the selected named stream; otherwise use a sampler-owned
            sequential generator to make draw ordering observable.
        """
        self.rng = np.random.default_rng(813)
        self.scientific_seed = 613
        self.named = named
        self.sequential_rng = np.random.default_rng(713)

    def _sample_from_stats(self, stats, kind=None):
        """Sample through either the active stream or the sequential generator.

        Parameters
        ----------
        stats : dict
            Distribution statistics selected by the production sampler.
        kind : str or None, optional
            Physical support used by the shared sampling primitive.

        Returns
        -------
        float
            Draw produced by the unchanged shared sampling primitive.
        """
        previous = self.rng
        if not self.named:
            self.rng = self.sequential_rng
        try:
            return _sample_from_stats(self, stats, kind=kind)
        finally:
            self.rng = previous


def reference_parcel_rows(table, pid):
    """Resolve rows with the pre-indexing pandas comparison and concat rules.

    Parameters
    ----------
    table : pandas.DataFrame
        Source rows containing null defaults and exact PID overrides.
    pid : int or str
        Query identifier passed to the original numeric/string comparison.

    Returns
    -------
    pandas.DataFrame
        Default rows followed by exact rows, before duplicate removal.
    """
    defaults = table[table.pid.isna()]
    try:
        target = int(pid)
        numeric = pd.to_numeric(table.pid, errors="coerce")
        exact = table[table.pid.notna() & (numeric == target)]
    except (TypeError, ValueError):
        exact = table[table.pid.notna() & (table.pid.astype(str) == str(pid))]
    return pd.concat([defaults, exact], ignore_index=True)


def reference_parameter_rows(table, pid, **kwargs):
    """Retain the old last-survivor ordering as a compatibility oracle.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Unchanged source parameter rows.
    pid : int or str
        Query parcel identifier.
    kwargs : dict
        Ignored optional index argument accepted by the production helper.

    Returns
    -------
    list of pandas.Series
        Original effective rows after canonical alias deduplication.
    """
    if table is None or table.empty:
        return []
    selected = reference_parcel_rows(table, pid)
    if selected.empty:
        return []
    selected = selected.assign(
        _canonical_parameter=selected.parameter.map(canonical_parameter_name),
    ).drop_duplicates(subset=["_canonical_parameter"], keep="last")
    return [row for _, row in selected.iterrows()]


class ReferenceConcentrationRows:
    """Use the original raw-pollutant dedupe while leaving sampling unchanged."""

    def __init__(self, table, keys=None):
        """Keep the original table for the reference lookup.

        Parameters
        ----------
        table : pandas.DataFrame
            Concentration rows with original raw pollutant labels.
        keys : pandas.Series or None, optional
            Unused compatibility argument supplied by the production caller.
        """
        self.table = table

    def select(self, pid):
        """Select concentrations with the previous pandas filtering sequence.

        Parameters
        ----------
        pid : int or str
            Query parcel identifier.

        Returns
        -------
        pandas.DataFrame
            Last raw-label survivors in their original combined-row order.
        """
        selected = reference_parcel_rows(self.table, pid)
        if not selected.empty:
            selected = selected.drop_duplicates(subset=["pollutant"], keep="last")
        return selected

    def iter_rows(self, pid):
        """Yield reference rows through the preceding frame-based iterator.

        Parameters
        ----------
        pid : int or str
            Query parcel identifier passed unchanged to reference selection.

        Yields
        ------
        pandas.Series
            Raw-pollutant survivors with the original pandas scalar coercion.
        """
        for _, row in self.select(pid).iterrows():
            yield row


class ReferenceHydrologyRows:
    """Select each hydrology row by the original strict table comparisons."""

    def __init__(self, ctx):
        """Keep the unchanged validated hydrology input table.

        Parameters
        ----------
        ctx : SamplingContext or AnnualScientificContext
            Scientific context providing the hydrology table.
        """
        self.table = ctx.inputs.load_generation["_hydrology_lookup_table"]

    def matching(self, land_cover, hsg, parameter, pid):
        """Match hydrology keys by the original full-column masks.

        Parameters
        ----------
        land_cover : str
            Canonical land-cover class.
        hsg : str
            Canonical hydrologic soil group.
        parameter : str
            Requested hydrology variable.
        pid : str
            Strict parcel key when the source contains a PID column.

        Returns
        -------
        list of int
            Every matching source-row position, including duplicates.
        """
        matches = ((self.table.land_cover.astype(str) == land_cover)
                   & (self.table.hsg.astype(str) == hsg)
                   & (self.table.parameter.astype(str) == parameter))
        if "pid" in self.table:
            matches &= self.table.pid.map(str) == str(pid)
        return np.flatnonzero(matches.to_numpy()).tolist()


@pytest.mark.parametrize(("pids", "queries"), [
    (pd.Series([None, "01", "1.0", "P2"], dtype=object), ["1", "01", "1.0", "P2"]),
    (pd.Series([None, 1, 2, 1], dtype="Int64"), ["1", 1, 2, 1.9]),
    (pd.Series([None, 9007199254740992, 9007199254740993], dtype="Int64"),
     ["9007199254740992", "9007199254740993"]),
    (pd.Series([None, 9007199254740992, 9007199254740993], dtype=float),
     ["9007199254740992", "9007199254740993"]),
    (pd.Series([True, False, True], dtype=bool), ["1", "0", "2"]),
])
def test_indexed_parameter_rows_preserve_pid_dtype_and_survivor_order(pids, queries):
    """Numeric matching, aliases and row identity match the preceding behavior.

    Parameters
    ----------
    pids : pandas.Series
        Source parcel identifiers with the dtype under test.
    queries : list
        Numeric and textual lookup identifiers for this source dtype.
    """
    names = ["annual_precip_in", "rain_days", "AR", "annual_rainfall_in"][:len(pids)]
    table = pd.DataFrame({"pid": pids, "parameter": names, "value": range(len(pids))})
    table.index = [7] * len(table)
    before = table.copy(deep=True)
    row_index = _parameter_row_index(table)
    for pid in queries:
        expected = reference_parameter_rows(table, pid)
        actual = _rows_for_pid(table, pid, row_index=row_index)
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected):
            pd.testing.assert_series_equal(got, want)
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("named", [False, True])
def test_parameter_sampling_matches_reference_and_subsequent_rng(monkeypatch, named):
    """Overrides and shared draws preserve sequential and named RNG identities.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Substitute the original row-selection oracle for the paired call.
    named : bool
        Use named scientific streams or an order-sensitive custom sampler.
    """
    table = pd.DataFrame([
        {"pid": None, "parameter": "annual_precip_in", "value": "overridden"},
        {"pid": None, "parameter": "rain_days", "min": 80., "max": 120.,
         "sample_group": "shared-days"},
        {"pid": None, "parameter": "avg_rain_in", "min": 0.2, "max": 0.8},
        {"pid": "1.0", "parameter": "annual_rainfall_in", "min": 30., "max": 50.},
        {"pid": "UNUSED", "parameter": "rain_days", "value": "unused"},
    ])
    pids = ["01", "1"]
    before = table.copy(deep=True)
    actual_ctx, expected_ctx = SamplingContext(named), SamplingContext(named)
    original_rng = actual_ctx.rng
    actual = sampling._sample_parameter_table(actual_ctx, table, pids, cache_prefix="plet")
    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_rows_for_pid", reference_parameter_rows)
        expected = sampling._sample_parameter_table(expected_ctx, table, pids, cache_prefix="plet")
    assert actual == expected
    assert list(actual[0]) == ["rain_days", "avg_rain_in", "annual_precip_in"]
    assert actual[0]["rain_days"] == actual[1]["rain_days"]
    assert actual[0]["avg_rain_in"] != actual[1]["avg_rain_in"]
    assert actual_ctx.rng is original_rng
    assert actual_ctx.rng.bit_generator.state == expected_ctx.rng.bit_generator.state
    np.testing.assert_array_equal(actual_ctx.rng.random(8), expected_ctx.rng.random(8))
    np.testing.assert_array_equal(actual_ctx.sequential_rng.random(8), expected_ctx.sequential_rng.random(8))
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("named", [False, True])
def test_concentration_raw_labels_and_custom_context_match_reference(monkeypatch, named):
    """Raw labels dedupe before uppercase conversion, even without ctx.inputs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Substitute the original raw-label selection for the paired call.
    named : bool
        Use named scientific streams or an order-sensitive custom sampler.
    """
    table = pd.DataFrame([
        {"pid": None, "pollutant": "TN", "value": "overridden"},
        {"pid": None, "pollutant": " tn ", "min": 1., "max": 2.},
        {"pid": None, "pollutant": "TP", "min": 0.1, "max": 0.5,
         "sample_group": "shared-phosphorus"},
        {"pid": "1.0", "pollutant": "tn", "min": 3., "max": 4.},
        {"pid": "1.0", "pollutant": "TN", "min": 5., "max": 6.},
        {"pid": "UNUSED", "pollutant": "TP", "value": "unused"},
    ])
    actual_ctx, expected_ctx = SamplingContext(named), SamplingContext(named)
    before = table.copy(deep=True)
    actual = sampling._sample_concentrations(actual_ctx, table, ["01", "1"])
    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_ParcelRowIndex", ReferenceConcentrationRows)
        expected = sampling._sample_concentrations(expected_ctx, table, ["01", "1"])
    assert actual == expected
    assert 1 <= actual[0]["TN"] <= 2
    assert actual[0]["TN"] != actual[1]["TN"]
    assert actual[0]["TP"] == actual[1]["TP"]
    assert actual_ctx.rng.bit_generator.state == expected_ctx.rng.bit_generator.state
    np.testing.assert_array_equal(actual_ctx.rng.random(8), expected_ctx.rng.random(8))
    np.testing.assert_array_equal(actual_ctx.sequential_rng.random(8), expected_ctx.sequential_rng.random(8))
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("source_pid", [None, "1.0"])
@pytest.mark.parametrize("pollutant", ["TN", "tn", " TN "])
def test_runtime_concentration_coverage_retains_raw_labels(source_pid, pollutant):
    """Validation keeps raw-label coverage while sharing numeric PID selection.

    Parameters
    ----------
    source_pid : str or None
        Default-row PID or numeric override matching the query ``01``.
    pollutant : str
        Exact or noncanonical label to test against required TN coverage.
    """
    from basin_bmp_sim.config.annual.plet_rusle_validation import validate_plet_runtime_inputs

    plet = pd.DataFrame([
        {"pid": None, "parameter": parameter, "value": value}
        for parameter, value in (
            ("avg_rain", 0.5), ("rdays", 100), ("runoff_day_fraction", 0.6),
            ("land_use", "crop"), ("soil_group", "B"),
        )
    ])
    concentrations = pd.DataFrame([
        {"pid": source_pid, "pollutant": pollutant, "value": 1.0},
    ])
    arguments = (plet, None, concentrations, concentrations, ["01"], ["TN"])
    if pollutant == "TN":
        validate_plet_runtime_inputs(*arguments)
    else:
        with pytest.raises(ValueError, match="Surface concentration for pid=01, pollutant=TN is required"):
            validate_plet_runtime_inputs(*arguments)


def hydrology_table():
    """Include a valid pair and an unused row whose statistics must not parse.

    Returns
    -------
    pandas.DataFrame
        Two usable hydrology distributions and a malformed unused statistic.
    """
    return pd.DataFrame([
        {"land_cover": "cropland", "hsg": "B", "parameter": "cn", "min": 70., "max": 85.,
         "sample_group": "shared-cn"},
        {"land_cover": "cropland", "hsg": "B", "parameter": "infiltration_fraction",
         "min": 0.2, "max": 0.4},
        {"land_cover": "forest", "hsg": "D", "parameter": "cn", "value": "unused"},
    ])


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("per_parcel", [False, True])
def test_hydrology_lookup_preserves_draws_and_scoped_cache(monkeypatch, named, per_parcel):
    """A single lookup preserves exact keys, draw reuse, RNG state and ownership.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Substitute the original strict masks for the paired call.
    named : bool
        Use named scientific streams or an order-sensitive custom sampler.
    per_parcel : bool
        Include strict PID keys in addition to the hydrology class pair.
    """
    table = hydrology_table()
    if per_parcel:
        table["pid"] = ["1", "1", "UNUSED"]
    before = table.copy(deep=True)
    actual_ctx, expected_ctx = SamplingContext(named), SamplingContext(named)
    for ctx in (actual_ctx, expected_ctx):
        ctx.inputs = SimpleNamespace(load_generation={"_hydrology_lookup_table": table})
    actual_index = sampling._HydrologyRowIndex(actual_ctx)
    actual_cache, expected_cache = {}, {}
    actual = [sampling._sample_plet_hydrology(
        actual_ctx, "crop", "b", pid="1", cache=actual_cache, row_index=actual_index,
    ) for _ in range(2)]
    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_HydrologyRowIndex", ReferenceHydrologyRows)
        expected = [sampling._sample_plet_hydrology(
            expected_ctx, "crop", "b", pid="1", cache=expected_cache,
        ) for _ in range(2)]
    assert actual == expected
    assert actual[0] == actual[1]
    assert actual_cache == expected_cache
    assert actual_ctx.rng.bit_generator.state == expected_ctx.rng.bit_generator.state
    np.testing.assert_array_equal(actual_ctx.rng.random(8), expected_ctx.rng.random(8))
    np.testing.assert_array_equal(actual_ctx.sequential_rng.random(8), expected_ctx.sequential_rng.random(8))
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize(("mutation", "message"), [
    ("duplicate", "found 2"),
    ("missing", "found 0"),
    ("text_pid", "found 0"),
    ("null_pid", "found 0"),
])
def test_hydrology_index_keeps_duplicate_and_strict_pid_errors(mutation, message):
    """Hydrology never resolves duplicates or treats PID defaults as overrides.

    Parameters
    ----------
    mutation : str
        Missing, duplicate or strict-PID failure to introduce in the fixture.
    message : str
        Existing match-count error expected from direct and indexed calls.
    """
    table = hydrology_table().iloc[:2].copy()
    if mutation == "duplicate":
        table = pd.concat([table, table.iloc[:1]], ignore_index=True)
    elif mutation == "missing":
        table = table.iloc[:1]
    elif mutation == "text_pid":
        table["pid"] = "01"
    else:
        table["pid"] = None
    ctx = SamplingContext(True)
    ctx.inputs = SimpleNamespace(load_generation={"_hydrology_lookup_table": table})
    for index in (None, sampling._HydrologyRowIndex(ctx)):
        with pytest.raises(ValueError, match=message):
            sampling._sample_plet_hydrology(
                ctx, "cropland", "B", pid="1", cache={}, row_index=index,
            )


def test_baseline_matches_reference_row_resolution_without_mutating_prepared(monkeypatch):
    """The optimized path preserves the whole baseline and shared snapshot.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replace parameter, concentration and hydrology selection with the
        original rules for an otherwise identical scientific baseline.
    """
    from basin_bmp_sim.science.annual.context import AnnualScientificContext
    from basin_bmp_sim.science.annual.realization import AnnualModelRealization
    from test_annual_context_lifecycle import _scientific_case

    cfg, prepared, _ = _scientific_case("mixed_plet")
    before = pickle.dumps(prepared, protocol=5)
    logger = logging.getLogger(__name__)
    actual_ctx = AnnualScientificContext(deepcopy(cfg), prepared, logger,
                                         np.random.default_rng(53), scientific_seed=53)
    expected_ctx = AnnualScientificContext(deepcopy(cfg), prepared, logger,
                                           np.random.default_rng(53), scientific_seed=53)
    actual = AnnualModelRealization.initialize(actual_ctx, logger)
    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_rows_for_pid", reference_parameter_rows)
        patch.setattr(sampling, "_ParcelRowIndex", ReferenceConcentrationRows)
        patch.setattr(baseline, "_HydrologyRowIndex", ReferenceHydrologyRows)
        expected = AnnualModelRealization.initialize(expected_ctx, logger)
    np.testing.assert_array_equal(actual.baseline_load_rates, expected.baseline_load_rates)
    np.testing.assert_array_equal(actual.load_state.pathway_load_rates, expected.load_state.pathway_load_rates)
    assert actual.load_state.parameters == expected.load_state.parameters
    assert actual.load_state.concentrations == expected.load_state.concentrations
    assert actual.load_state.groundwater_concentrations == expected.load_state.groundwater_concentrations
    assert actual_ctx.rng.bit_generator.state == expected_ctx.rng.bit_generator.state
    assert pickle.dumps(prepared, protocol=5) == before
