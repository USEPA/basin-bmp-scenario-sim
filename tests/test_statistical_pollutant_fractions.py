"""Pollutant-specific transport fractions for aggregate statistical rates."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from annual_input_fixtures import evaluate_loaded
from test_input_scopes import Logger, inputs, write_tables

from basin_bmp_sim.config.annual import statistical
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.statistical import _resolve_aggregate_pathway_fractions
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _get_pathway_load_rates


_KEY = "pollutant_load_rate_pathway_fractions"
_PATHS = ["surface", "shallow subsurface", "deep subsurface"]


@pytest.mark.parametrize("invalid,reason", [
    ({"TN": {"surface": 1}}, "exactly the configured"),
    ({"TN": {"surface": 1}, "TP": {"surface": 1}, "TSS": {"surface": 1}}, "exactly the configured"),
    ({"TN": {"surface": 1}, "nitrogen": {"surface": 1}}, "Duplicate pollutant"),
    ({"TN": {"surface": 1}, "TSS": .7}, "cannot mix"),
    ({"TN": {"surface": 1}, "TSS": {"surface": .8}}, "sum to 1"),
    ({"TN": {"surface": 1}, "TSS": {"surface": True}}, "must be numeric"),
    ({"TN": {"surface": 1}, "TSS": {"surface": float("nan")}}, "finite"),
    ({"TN": {"surface": 1}, "TSS": {"surface": 1.1, "deep subsurface": -.1}}, "each be in"),
    ({"TN": {"surface": 1}, "TSS": {"tile": 1}}, "not defined"),
    ({"TN": {"surface": 1}, "TSS": {"deep_subsurface": 1, "Deep Subsurface": 1}}, "Duplicate pathway"),
])
def test_invalid_pollutant_splits_are_rejected(invalid, reason):
    """Reject ambiguous, incomplete or physically invalid declarations.

    Parameters
    ----------
    invalid : dict
        Candidate splits for TN and TSS.
    reason : str
        Expected input error.
    """
    with pytest.raises(ValueError, match=reason):
        _resolve_aggregate_pathway_fractions({_KEY: invalid}, {}, _PATHS, ["TN", "TSS"])


def test_duplicate_split_locations_are_rejected():
    """Avoid obscuring the pollutant split with a higher-priority common map."""
    with pytest.raises(ValueError, match="only once"):
        _resolve_aggregate_pathway_fractions(
            {_KEY: {"surface": 1}}, {_KEY: {"TN": {"surface": 1}}}, _PATHS, ["TN"])


def test_splits_follow_pollutant_names_in_fallback_pathway_response():
    """Select by canonical pollutant name even with a different pollutant order."""
    raw = {"nitrogen": {"surface": .75, "shallow_subsurface": .25}, "sediment": {"surface": 1.}}
    split = _resolve_aggregate_pathway_fractions({}, {_KEY: raw}, _PATHS, ["TSS", "TN"])
    model = SimpleNamespace(inputs=SimpleNamespace(pollutants=["TSS", "TN"], pathway_names=_PATHS,
                                                  pollutant_load_rate_pathway_fractions=split))
    for i, expected in enumerate(((100., 0., 0.), (75., 25., 0.))):
        actual = _get_pathway_load_rates(model, 0, i, 100., response_state=AnnualResponseState())
        assert actual == dict(zip(_PATHS, expected))


def test_statistical_treatment_acts_only_on_assigned_background(inputs):
    """Check changes in TSS treatment against independent weighted efficiencies.

    Parameters
    ----------
    inputs : tuple
        Five equal-area parcels draining to one outlet.
    """
    cfg, paths, _, _ = inputs
    cfg["pollutants"] = ["TSS", "TN", "TP"]
    common = dict(zip(_PATHS, [.3, .4, .3]))
    write_tables(paths["domain"], input_pollutant_load_rate=[
        {"pollutant": p, "value": 250.} for p in cfg["pollutants"]])
    pd.DataFrame([{"pollutant": p, "cps": 340, "pathway": path, "value": value}
                  for p in cfg["pollutants"] for path, value in zip(_PATHS, [.6, .15, 0.])]
                 ).to_csv(cfg["bmp_efficiency"], index=False)
    split = {"TN": common, "TP": {"shallow subsurface": 1.}, "TSS": {"surface": 1.}}
    for declaration, expected in [(common, [.24, .24, .24]), (split, [.60, .24, .15])]:
        cfg[_KEY] = declaration
        data = load_and_validate_all(cfg, Logger())
        values, _, _ = evaluate_loaded(cfg, data, codes=[340])
        for pollutant, fraction in zip(cfg["pollutants"], expected):
            result = values[pollutant + "_export"]["A"]
            # One of five equally loaded parcels receives the practice.
            assert result["scenario"] / result["baseline"] == pytest.approx(1. - fraction / 5.)


def test_pollutant_split_cannot_be_silently_ignored_with_explicit_pathways(inputs):
    """Reject competing pathway-specific rates and aggregate allocations.

    Parameters
    ----------
    inputs : tuple
        Single-pollutant spatial configuration.
    """
    cfg, paths, _, _ = inputs
    cfg[_KEY] = {"TN": {"surface": 1.}}
    write_tables(paths["domain"], input_pollutant_load_rate=[
        {"pollutant": "TN", "pathway": "surface", "value": 5.}])
    with pytest.raises(ValueError, match="require aggregate load rates"):
        load_and_validate_all(cfg, Logger())


def test_statistical_coverage_preserves_parcel_identity_and_custom_pathway_order():
    """Check mixed parcel IDs and pathways in the order encountered in the table."""
    ids = [9007199254740993, 9007199254740992, "2", 2]
    parcels = pd.DataFrame({"pid": ids})
    rates = pd.DataFrame([
        (pid, "TN", path) for path in ["tile drain", "deep", "surface"] for pid in reversed(ids)
    ], columns=["pid", "pollutant", "pathway"])
    assert statistical.validate_statistical_load_rates(rates, parcels, ["TN"]) == (
        ["tile drain", "deep", "surface"], False)
    with pytest.raises(ValueError) as exc:
        statistical.validate_statistical_load_rates(rates.drop(index=[0, 3]), parcels, ["TN"])
    assert str(exc.value) == (
        "pollutant_load_rate is missing required statistical-mode coverage: "
        "pid=9007199254740993, pollutant=TN, pathway=tile drain, "
        "pid=2, pollutant=TN, pathway=tile drain"
    )


def test_statistical_coverage_limits_missing_preview_and_checks_duplicates_first():
    """Keep the first twenty missing aggregate keys in configured order."""
    parcels = pd.DataFrame({"pid": list(range(13, 0, -1))})
    rates = pd.DataFrame({"pid": pd.array([13, pd.NA], dtype="Int64"),
                          "pollutant": ["TN", "TP"]})
    with pytest.raises(ValueError) as exc:
        statistical.validate_statistical_load_rates(rates, parcels, ["TP", "TN"])
    missing = ["pid=13, pollutant=TP"]
    missing.extend(f"pid={pid}, pollutant={p}" for pid in range(12, 3, -1) for p in ["TP", "TN"])
    missing.append("pid=3, pollutant=TP")
    assert str(exc.value) == (
        "pollutant_load_rate is missing required statistical-mode coverage: " + ", ".join(missing))
    with pytest.raises(ValueError, match="pollutant_load_rate contains duplicate rows"):
        statistical.validate_statistical_load_rates(rates.iloc[[0, 0]], parcels, ["TP", "TN"])


def test_expansion_reuses_validated_statistics_and_preserves_metadata(monkeypatch):
    """Preserve nullable columns, units and shared-draw labels on selected rows.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Count calls to distribution validation before default expansion.
    """
    raw = pd.DataFrame({
        "pid": pd.array([None, 2], dtype="Int64"), "pollutant": ["TN", "TN"],
        "pathway": ["tile", "tile"], "unit": ["lb/ac/yr", "kg/ha/yr"],
        "mean": pd.array([1., None], dtype="Float64"), "sd": pd.array([.1, None], dtype="Float64"),
        "value": pd.array([None, 2.], dtype="Float64"), "sample_group": ["region", None],
    }, index=[4, 4])
    check = Mock(wraps=statistical.validate_stats_rows)
    monkeypatch.setattr(statistical, "validate_stats_rows", check)
    parcels = pd.DataFrame({"pid": [3, 2, 1]})
    actual = statistical._load_pollutant_load_rate(
        {}, parcels, ["TN"], Logger(), input_tables={"input_pollutant_load_rate": raw})
    check.assert_called_once()
    expected = raw.iloc[[0, 1, 0]].reset_index(drop=True)
    expected["pid"] = [3, 2, 1]
    pd.testing.assert_frame_equal(actual, expected)
    # Even a default overridden everywhere must pass source validation.
    raw.iloc[0, raw.columns.get_loc("sd")] = -1.
    with pytest.raises(ValueError, match="pollutant_load_rate row 4"):
        statistical._load_pollutant_load_rate(
            {}, parcels.iloc[[1]], ["TN"], Logger(), input_tables={"input_pollutant_load_rate": raw})
