"""Stochastic statistical pathways, field overrides and mass conservation."""

from dataclasses import replace
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_payload, evaluate_loaded, fixed_inventory, science_inputs
from test_input_scopes import inputs, Logger, write_tables
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, validate_config
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.parameters import PATHWAY_VALUES
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.formulations.pathway_uncertainty import (
    parcel_fractions, validate_pathway_uncertainty,
)
from basin_bmp_sim.science.formulations.statistical import initialize_statistical_baseline


_CONTROL = dict(zip(PATHWAY_VALUES, (.3, .4, .3)))
_OPTIONS = dict(surface_concentration=20, shallow_given_subsurface_concentration=12)


def _fixture():
    """Build one hectare with nominal nitrogen responses for two practices.

    Returns
    -------
    tuple
        Scientific payload and base configuration with no failures.
    """
    payload, cfg, _ = _case("statistical_multi")
    payload.update(pollutants=["TN"], pollutant_load_rate_pathway_fractions=_CONTROL,
                   pollutant_load_rate_stats=[[{"value": 100}]], pathway_names=PATHWAY_VALUES,
                   bmp_cps=[340, 590], bmp_efficiency_stats={
                       code: [{path: {"value": x} for path, x in zip(PATHWAY_VALUES, values)}]
                       for code, values in [(340, (.35, .45, .25)), (590, (.30, .40, .35))]})
    return payload, cfg


def test_split_conserves_the_same_aggregate_draw_and_is_order_independent():
    """Hold the aggregate rate fixed across split settings, including shared draws."""
    payload, cfg = _fixture()
    logger = logging.getLogger("pathways")
    views = []
    for ids in (("P1", "P2"), ("P2", "P1")):
        payload.update(parcel_ids=ids, pid_to_index={pid: i for i, pid in enumerate(ids)},
                       pollutant_load_rate_stats=[[dict(min=1., max=10., sample_group="shared")]
                                                  for _ in ids])
        prepared = science_inputs(payload)
        for settings in ({}, {"pathway_uncertainty": {"TN": _OPTIONS}}):
            ctx = AnnualScientificContext(dict(cfg, **settings), prepared, logger,
                                          np.random.default_rng(4), scientific_seed=12)
            state = AnnualResponseState()
            rates, *_ = initialize_statistical_baseline(ctx, 1, logger, response_state=state)
            mass = state.pathway_load_rates[:, 0, :]
            np.testing.assert_allclose(mass.sum(axis=1), rates[:, 0])
            assert (mass >= 0).all()
            if not settings:
                original = rates.copy()
                np.testing.assert_allclose(mass[0], mass[1])
            else:
                np.testing.assert_allclose(rates, original)
                assert not np.allclose(mass[0], mass[1])
                views.append(dict(zip(ids, mass.tolist())))
    assert views[0] == views[1]


def test_landscape_seed_and_beta_moments():
    """Keep field shares across response draws and recover the expected fractions."""
    options = validate_pathway_uncertainty({"pathway_uncertainty": {"TN": _OPTIONS}})
    ctx = SimpleNamespace(scientific_seed=11, landscape_seed=0)
    first = parcel_fractions(ctx, options, "P1", "TN", _CONTROL)
    ctx.scientific_seed = 100
    assert first == parcel_fractions(ctx, options, "P1", "TN", _CONTROL)
    ctx.landscape_seed = 1
    assert first != parcel_fractions(ctx, options, "P1", "TN", _CONTROL)
    draws = np.array([list(parcel_fractions(ctx, options, str(pid), "TN", _CONTROL).values())
                      for pid in range(2048)])
    np.testing.assert_allclose(draws.sum(axis=1), 1.)
    np.testing.assert_allclose(draws.mean(axis=0), [.3, .4, .3], atol=.012)
    assert draws[:, 0].var() == pytest.approx(.3 * .7 / 21, abs=.0015)
    assert parcel_fractions(ctx, options, "P1", "TP", _CONTROL) == _CONTROL
    for shares in ((1., 0., 0.), (0., .5, .5), (.5, .5, 0.), (.5, 0., .5)):
        split = parcel_fractions(ctx, options, "P1", "TN", dict(zip(PATHWAY_VALUES, shares)))
        for path, share in zip(PATHWAY_VALUES, shares):
            if share == 0.:
                assert split[path] == 0.


@pytest.mark.parametrize("deep", [.3, 1/3, .4])
def test_nominal_matched_ranking_reverses_at_one_third_deep_mass(deep):
    """Check fixed parcel splits against an independent single-field calculation.

    Parameters
    ----------
    deep : float
        Fraction of total nitrogen load using the deep pathway.
    """
    payload, cfg = _fixture()
    cfg["pathway_uncertainty"] = {"TN": dict(_OPTIONS, by_pid={
        "P1": {"surface": .3, "shallow_given_subsurface": 1 - deep / .7}})}
    reductions = []
    for code in payload["bmp_cps"]:
        inv = fixed_inventory(payload, codes=[code])
        values, impacts, _ = evaluate_payload(payload, cfg, seed=code, inventory=inv)
        pair = values["TN_export"]["O1"]
        assert pair["baseline"] == pytest.approx(100.)
        reductions.append(pair["baseline"] - pair["scenario"])
        assert reductions[-1] == pytest.approx(-impacts[0]["changes"]["TN_export"]["O1"])
    assert reductions[0] - reductions[1] == pytest.approx(100 * (.05 - .15 * deep))


@pytest.mark.parametrize("row", [
    None, {}, {"typo": 2}, {"surface_concentration": 0}, {"surface_concentration": True},
    {"shallow_given_subsurface_concentration": float("inf")},
    {"by_pid": {}}, {"by_pid": {1: {"surface": .1}}},
    {"by_pid": {1: {"surface": 1.1, "shallow_given_subsurface": .2}}},
])
def test_invalid_declarations(row):
    """Reject invalid bounds, misspellings and incomplete overrides.

    Parameters
    ----------
    row : object
        Malformed pollutant configuration.
    """
    with pytest.raises(ValueError, match="pathway_uncertainty"):
        validate_pathway_uncertainty({"pathway_uncertainty": {"TN": row}})


def test_preflight_and_prepared_input_constraints():
    """Reject nonstatistical modes, explicit rates and unknown field references."""
    payload, cfg = _fixture()
    prepared = science_inputs(payload)
    cfg.update(pathway_uncertainty={"TN": _OPTIONS})
    validate_config(normalize_config(cfg))
    with pytest.raises(ValueError, match="requires statistical"):
        validate_config(dict(cfg, load_generation={"mode": "plet_rusle"}))
    incompatible = replace(prepared, pollutant_load_rate_is_aggregate=False,
                           pollutant_load_rate_stats=[[{"surface": {"value": 1.}}]])
    with pytest.raises(ValueError, match="aggregate"):
        validate_pathway_uncertainty(cfg, incompatible)
    with pytest.raises(ValueError, match="requires surface"):
        validate_pathway_uncertainty(cfg, replace(prepared, pathway_names=("surface",)))
    for spec, message in [
        ({"TN": _OPTIONS, "nitrogen": _OPTIONS}, "Duplicate pollutant"),
        ({"TP": _OPTIONS}, "configured pollutant"),
        ({"TN": {"by_pid": {"P2": dict(surface=.2, shallow_given_subsurface=1.)}}}, "Unknown parcel"),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_pathway_uncertainty({"pathway_uncertainty": spec}, prepared)
    surface_only = replace(prepared, pollutant_load_rate_pathway_fractions=dict(zip(PATHWAY_VALUES, (1, 0, 0))))
    spec = {"TN": {"by_pid": {"P1": dict(surface=.8, shallow_given_subsurface=0.)}}}
    with pytest.raises(ValueError, match="zero control share"):
        validate_pathway_uncertainty({"pathway_uncertainty": spec}, surface_only)


def test_loaded_overrides_reconcile_by_parcel_and_pathway_name(inputs):
    """Apply a fixed split to only one parcel with a shuffled efficiency table.

    Parameters
    ----------
    inputs : tuple
        Five equal-area parcels discharging to the same outlet.
    """
    cfg, paths, _, _ = inputs
    write_tables(paths["domain"], input_pollutant_load_rate=[{"pollutant": "TN", "value": 100.}])
    pd.DataFrame([dict(cps=340, pollutant="TN", pathway=path, value=float(path == "deep subsurface"))
                  for path in reversed(PATHWAY_VALUES)]).to_csv(cfg["bmp_efficiency"], index=False)
    override = dict(surface=.2, shallow_given_subsurface=.6)
    cfg.update(pollutant_load_rate_pathway_fractions=_CONTROL,
               pathway_uncertainty={"TN": {"by_pid": {1: override}}})
    data = load_and_validate_all(cfg, Logger())
    values, _, diagnostics = evaluate_loaded(cfg, data)
    deep = {row["pid"]: row["mass_fraction"] for row in diagnostics["tables"]["background_pathways"]
            if row["pathway"] == "deep subsurface"}
    assert deep["1"] == pytest.approx(.32)
    assert deep["2"] == pytest.approx(.30)
    pair = values["TN_export"]["A"]
    # The first of five 0.81 ha fields gets full removal of its 32% deep share.
    assert pair["baseline"] == pytest.approx(405.)
    assert pair["scenario"] == pytest.approx(405. - 81. * .32)
    cfg["pathway_uncertainty"]["TN"]["by_pid"] = {"2": override}
    values, _, _ = evaluate_loaded(cfg, data)
    assert values["TN_export"]["A"]["scenario"] == pytest.approx(405. - 81. * .3)
