"""Prepared AFO statistics feed scientific realizations without runtime reparsing."""
import sqlite3
import numpy as np
import pytest
import pandas as pd
from test_afo import _package, _parcels, _state
from test_afo_mass import _mass_package, _load
from test_afo_input_cost_validation import _alter
from test_input_distribution_standardization import Ctx
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.config.annual.afo import load_afo_inputs
from basin_bmp_sim.science.afo.concentration_increment import initialize_concentration_increment_baseline
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance
from basin_bmp_sim.science.afo.feedlot_recovery import apply_afo_feedlot_manure_effect

def _stochastic_package(root, mode):
    """Write an AFO package with sampled allocation and management inputs.

    Parameters
    ----------
    root : pathlib.Path
        Path used for the root fixture or test output.
    mode : str
        Scientific or execution mode selected for this test case.

    Returns
    -------
    object
        Constructed or selected ``path`` fixture value.
    """
    if mode == "concentration_increment":
        path = _package(root / "afo.gpkg", allocation="sampled", selection="random")
    else:
        path = _mass_package(root)
        with sqlite3.connect(path) as conn:
            conn.execute("DELETE FROM afo_manure_fields")
            conn.execute("UPDATE afo_operations SET allocation='sampled', selection='random'")
        management = {
            "collection_fraction": None,
            "collection_fraction_mean": .7,
            "collection_fraction_std": .1,
            "export_fraction": None,
            "export_fraction_min": .1,
            "export_fraction_max": .2,
            "n_retention_fraction": None,
            "n_retention_fraction_min": .4,
            "n_retention_fraction_p50": .7,
            "n_retention_fraction_max": .9,
            "p_retention_fraction": None,
            "p_retention_fraction_value": .8,
        }
        for field, value in management.items():
            _alter(path, "afo_manure_management", field, value)
        with sqlite3.connect(path) as conn:
            pd.DataFrame([dict(afo_id="A1", cps=313,
                               additional_collection_fraction_mean=.3,
                               additional_collection_fraction_sd=.1)]).to_sql(
                "afo_feedlot_manure_effects", conn, index=False,
            )
        if mode == "statistical":
            hydrology = {
                "annual_runoff_mm": None,
                "annual_runoff_mm_mean": 200,
                "annual_runoff_mm_sd": 30,
                "annual_precip_mm": None,
                "annual_precip_mm_min": 900,
                "annual_precip_mm_max": 1100,
                "rain_days_mean": 120,
                "rain_days_sd": 15,
            }
            for field, value in hydrology.items():
                _alter(path, "afo_hydrology", field, value)
        for field, value in {"representative_mass_kg_mean": 400,
                             "representative_mass_kg_sd": 35,
                             "tn_kg_1000kg_day": .4}.items():
            _alter(path, "afo_animals", field, value)
    for field, value in {"count": None, "count_mean": 10, "count_std": 2,
                         "animal_days_mean": 300, "animal_days_sd": 20}.items():
        _alter(path, "afo_animals", field, value)
    for field, value in {"n_fields_value": None, "n_fields_mean": 1.5,
                         "n_fields_sd": .1}.items():
        _alter(path, "afo_operations", field, value)
    if mode == "concentration_increment":
        for field, value in {"value": None, "mean": 2, "sd": .3}.items():
            _alter(path, "afo_manure_concentration_increments", field, value)
    return path


def _run(root, mode, monkeypatch):
    """Execute the configured synthetic model or evaluator test case.

    Parameters
    ----------
    root : pathlib.Path
        Path used for the root fixture or test output.
    mode : str
        Scientific or execution mode selected for this test case.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    path = _stochastic_package(root, mode)
    ctx = Ctx(seed=543)
    ctx.inputs.pollutants = ["TN", "TP"]
    ctx.inputs.parcel_ids = ["1", "2", "3", "4"]
    ctx.inputs.parcel_area_ha = np.ones(4)
    ctx.inputs.pathway_names = ["surface", "subsurface"]
    state = _state() if mode != "statistical" else None
    response_state = AnnualResponseState(
        pathway_load_rates=state.pathway_load_rates if state is not None else np.ones((4, 2, 2))
    )
    if mode == "concentration_increment":
        ctx.inputs.afo_inputs = load_afo_inputs(path, _parcels(), ctx.inputs.pollutants)
        _forbid_reparsing(monkeypatch)
        assignments = initialize_concentration_increment_baseline(ctx, state, response_state=response_state)
        ledger, recovery = [], []
    else:
        ctx.inputs.afo_inputs = _load(path, mode=mode, feedlot_bmp_cps=[313],
                               runoff_adjusted_export=True, reference_runoff_mm=200)
        _forbid_reparsing(monkeypatch)
        assignments, ledger = initialize_mass_balance(ctx, state=state, response_state=response_state)
        recovery = apply_afo_feedlot_manure_effect(
            ctx, "1", 313, response_state.pathway_load_rates.sum(axis=2),
            response_state=response_state,
        )
    return dict(
        assignments=assignments, ledger=ledger, recovery=recovery,
        loads=response_state.pathway_load_rates.tolist(),
        feedlot=response_state.afo.feedlot_pathway_rates.tolist(),
        manure=response_state.afo.manure_pathway_rates.tolist(),
    )


def _forbid_reparsing(monkeypatch):
    """A prepared realization must not consult raw input statistics again.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    from basin_bmp_sim.config.annual import afo
    from basin_bmp_sim.science.afo import excretion, sampling

    def forbidden(*args, **kwargs):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pytest.fail("Raw AFO input statistics were parsed or validated during a realization")

    for module in (sampling, excretion, afo):
        for name in ("stats_from_row", "validate_named_parameter_stats"):
            monkeypatch.setattr(module, name, forbidden, raising=False)


@pytest.mark.parametrize("mode", ["concentration_increment", "plet_rusle", "statistical"])
def test_stochastic_afo_uses_prepared_inputs_without_reparsing(tmp_path, mode, monkeypatch):
    """Keep preparation outside stochastic annual evaluation for every AFO method.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    mode : str
        Scientific or execution mode selected for this test case.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    actual = _run(tmp_path, mode, monkeypatch)
    assert actual["assignments"]
    for key in ("loads", "feedlot", "manure"):
        values = np.asarray(actual[key])
        assert values.shape == (4, 2, 2)
        assert np.isfinite(values).all()
        assert (values >= 0).all()
    # Both AFO formulations add nutrient mass only to the surface pathway.
    assert not np.asarray(actual["manure"])[..., 1].any()
    assert not np.asarray(actual["feedlot"])[..., 1].any()
    if mode == "concentration_increment":
        assert actual["ledger"] == actual["recovery"] == []
    else:
        assert actual["ledger"] and actual["recovery"]


def test_prepared_named_parameters_preserve_fixed_and_distribution_forms():
    """Verify prepared named parameters preserve fixed and distribution forms."""
    from basin_bmp_sim.config.annual.afo import _prepare_named
    raw = {"count": " ", "count_mean": 10, "count_std": 2, "other": "keep"}
    record = dict(raw)
    _prepare_named(record, raw, "count", "animals", required=True, low=0.)
    assert record == {"count": {"mean": 10., "sd": 2.}, "other": "keep"}
    for raw, expected in (({"count": 10}, 10.), ({"count_value": 10}, {"value": 10.})):
        record = dict(raw)
        _prepare_named(record, raw, "count", "animals", required=True, low=0.)
        assert record == {"count": expected}
    raw = {"animal_days": None, "animal_days_mean": None}
    record = dict(raw)
    _prepare_named(record, raw, "animal_days", "animals", low=0., high=366.)
    assert record == {}


def test_prepared_draw_keeps_runtime_physical_checks():
    """Verify prepared draw keeps runtime physical checks."""
    from basin_bmp_sim.science.afo.sampling import _draw
    ctx = Ctx(seed=6)
    with pytest.raises(ValueError, match="n_fields"):
        _draw(ctx, {"n_fields": 3.}, "n_fields", minimum=1., maximum=2.)
    with pytest.raises(ValueError, match="collection_fraction"):
        _draw(ctx, {"collection_fraction": 1.1}, "collection_fraction", fraction=True)
    assert _draw(ctx, {}, "animal_days", default=365., maximum=366.) == 365.
