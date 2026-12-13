"""Pollutant-specific transport fractions for aggregate statistical rates."""
from types import SimpleNamespace

import pandas as pd
import pytest

from annual_input_fixtures import evaluate_loaded
from test_input_scopes import Logger, inputs, write_tables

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
