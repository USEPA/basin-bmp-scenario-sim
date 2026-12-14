"""Regression tests for hydrologic parcel universe."""

from __future__ import annotations

from basin_bmp_sim.bmp_generation.designs import sample_bmp_design
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.wetland import _simulate_wetland
from basin_bmp_sim.science.bmp_response.grassed_waterway import _simulate_grassed

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.config.keys import CFG_BUFFER_DEPTH_FT, CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.domain.placement import (
    OUTPUT_BUFFER_AREA,
    OUTPUT_CATCHMENT_RATIO,
    OUTPUT_IMPACTED_PIDS,
    OUTPUT_LINEAR_LENGTH,
    OUTPUT_PORTION_TREATED,
    OUTPUT_WETLAND_AREA,
)
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED
from basin_bmp_sim.science.formulations.plet_rusle.baseline import initialize_plet_rusle_state
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from annual_input_fixtures import physical_design_context


def _three_parcel_data(*, host_area=1.0, downstream=None):
    """Build a landscape with two upstream parcels and one selectable host.

    Parameters
    ----------
    host_area : float, optional
        Host area supplied by the fixture or patched caller. Defaults to ``1.0``.
    downstream : object, optional
        Downstream supplied by the fixture or patched caller. Defaults to ``None``.

    Returns
    -------
    dict
        Synthetic field values used by the regression.
    """
    ids = ["A", "B", "C"]
    return {
        "parcels": pd.DataFrame({"pid": ids, "area_ha": [1., 1., host_area], "perim_m": [100.] * 3}),
        "parcel_out_map": {pid: ["1"] for pid in ids},
        "parcel_down_map": downstream if downstream is not None else {"A": "C", "B": "C", "C": None},
        "parcel_p": pd.DataFrame({"pid": ["C"], "probability": [1.]}),
        "outlet_loc": pd.DataFrame({"oid": ["1"]}),
        "pollutants": ["TN"],
        "pathways": ["surface"],
        "load_generation": {"mode": "statistical"},
        "pollutant_load_rate_is_aggregate": True,
        "pollutant_load_rate_pathway_fractions": {"surface": 1.},
        "pollutant_load_rate": pd.DataFrame({"pid": ids, "pollutant": ["TN"] * 3, "value": [10.] * 3}),
        "cps": [656],
        "bmp_eff": pd.DataFrame([{"cps": 656, "pollutant": "TN", "pathway": "surface", "value": .5}]),
    }


def _model_with_nonselectable_upstream_parcels(**kwargs):
    """Prepare annual inputs retaining nonselectable upstream parcels.

    Parameters
    ----------
    **kwargs : dict
        Keyword options used to configure the synthetic input or patched call.

    Returns
    -------
    object
        Result of the fixture call to ``PreparedAnnualInputs.from_loaded``.
    """
    return PreparedAnnualInputs.from_loaded({}, _three_parcel_data(**kwargs), logging.getLogger(__name__))


def test_preparation_separates_hydrologic_and_selection_universes() -> None:
    """Verify preparation separates hydrologic and selection universes."""
    data = _three_parcel_data()
    logger = logging.getLogger(__name__)
    science = PreparedAnnualInputs.from_loaded({}, data, logger)
    strategy = BMPStrategy({
        "schema_version": 1, "base_seed": 7, "n_realizations": 1, "max_placements": 1,
        "practices": [{"cps": 656, "weight": 1}],
        "parcels": [{"pid": row.pid, "area_ha": row.area_ha, "perim_m": row.perim_m,
                     "weight": 1, "eligible_cps": [656] if row.pid == "C" else [],
                     "downstream_pid": data["parcel_down_map"][row.pid]}
                    for row in data["parcels"].itertuples()],
    })
    inventory = strategy.generate(1, 7)
    assert tuple(science.parcel_ids) == ("A", "B", "C")
    assert science.pid_to_index == {"A": 0, "B": 1, "C": 2}
    assert tuple(science.parcel_up_idxs[2]) == (0, 1)
    assert inventory["bmp_count"] == 1
    assert inventory["placements"][0]["pid"] == "C"
    assert set(strategy._ids) == set(science.parcel_ids)
    assert len(science.pollutant_load_rate_stats) == 3
    assert science.afo_inputs is None
    assert not science.feedlot_bmp_cps


def test_preparation_preserves_configured_afo_state() -> None:
    """Verify preparation preserves configured AFO state."""
    data = _three_parcel_data()
    data["afo_inputs"] = {"operations": [{"afo_id": "farm-1", "pid": "A"}]}
    data["feedlot_bmp_cps"] = [341, 342]
    science = PreparedAnnualInputs.from_loaded({}, data, logging.getLogger(__name__))
    assert science.afo_inputs == data["afo_inputs"]
    assert science.feedlot_bmp_cps == {341, 342}


def test_wetland_treats_nonselectable_upstream_parcels() -> None:
    """Verify wetland treats nonselectable upstream parcels."""
    model = _model_with_nonselectable_upstream_parcels()
    logger = logging.getLogger("test_element18_wetland")
    ctx = AnnualScientificContext({}, model, logger, rng=np.random.default_rng(1), scientific_seed=1)

    # Force a 1-ha wetland with a 2:1 catchment ratio, requiring all three
    # 1-ha hydrologic parcels (C plus nonselectable A and B).
    draws = iter([1.0, 2.0])
    physical = physical_design_context(model, {}, logger, lambda stats, kind=None: next(draws))

    load_rates = np.full((3, 1), 10.0, dtype=float)
    response_state = AnnualResponseState(pathway_load_rates=np.full((3, 1, 1), 10.0, dtype=float))
    bmp_rec = {}
    bmp_outputs = {
        OUTPUT_TREATED: np.zeros(1, dtype=float),
        OUTPUT_REMOVED: np.zeros(1, dtype=float),
    }

    design = sample_bmp_design(physical, 2, 656)
    _simulate_wetland(ctx,
        2,
        [{"surface": 0.5}],
        load_rates,
        bmp_rec,
        bmp_outputs,
        design=design,
        response_state=response_state,
    )

    assert bmp_rec[OUTPUT_IMPACTED_PIDS] == "C,A,B"
    assert np.allclose(load_rates[:, 0], [5.0, 5.0, 5.0])
    assert bmp_outputs[OUTPUT_TREATED][0] == 30.0
    assert bmp_outputs[OUTPUT_REMOVED][0] == 15.0


def test_deterministic_wetland_design_uses_only_selected_parcel() -> None:
    """Verify deterministic wetland design uses only selected parcel."""
    model = _model_with_nonselectable_upstream_parcels(host_area=2.)
    cfg = {CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS: True}
    ctx = AnnualScientificContext(cfg, model, logging.getLogger("test_fixed_wetland"), rng=np.random.default_rng(1), scientific_seed=1)
    physical = physical_design_context(
        model, cfg, ctx.logger, lambda *args, **kwargs: pytest.fail("design must not be sampled"),
    )
    response_state = AnnualResponseState(pathway_load_rates=np.full((3, 1, 1), 10.0, dtype=float))
    load_rates = np.full((3, 1), 10.0, dtype=float)
    record = {}
    outputs = {
        OUTPUT_TREATED: np.zeros(1, dtype=float),
        OUTPUT_REMOVED: np.zeros(1, dtype=float),
    }

    design = sample_bmp_design(physical, 2, 656)
    _simulate_wetland(ctx, 2, [{"surface": 0.5}], load_rates, record, outputs,
                      design=design, response_state=response_state)

    assert record[OUTPUT_WETLAND_AREA] == pytest.approx(0.4)
    assert record[OUTPUT_CATCHMENT_RATIO] == pytest.approx(4.0)
    assert record[OUTPUT_IMPACTED_PIDS] == ""
    np.testing.assert_allclose(load_rates[:, 0], [10.0, 10.0, 5.0])
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(20.0)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("deterministic", "draws", "length_fraction", "treated_fraction"),
    [
        (True, [], 0.25, 0.25),
        (False, [0.1, 0.3], 0.1, 0.3),
    ],
)
def test_grassed_design_respects_config(
    deterministic, draws, length_fraction, treated_fraction
) -> None:
    """Verify grassed design respects config.

    Parameters
    ----------
    deterministic : bool
        Deterministic selected by the parameterized test.
    draws : list
        Draws selected by the parameterized test.
    length_fraction : float
        Length fraction selected by the parameterized test.
    treated_fraction : float
        Fraction of parcel area treated by the synthetic placement.
    """
    model = _model_with_nonselectable_upstream_parcels(host_area=2.)
    cfg = {
        CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS: deterministic,
        CFG_BUFFER_DEPTH_FT: 35.0,
    }
    ctx = AnnualScientificContext(cfg, model, logging.getLogger("test_grassed_design"), rng=np.random.default_rng(1), scientific_seed=1)
    draw_iter = iter(draws)
    sampled = []

    def sample(*args, **kwargs):
        """Record or supply the deterministic draw requested by the fixture.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Result of the fixture call to ``next``.
        """
        sampled.append(1)
        return next(draw_iter)

    physical = physical_design_context(model, cfg, ctx.logger, sample)
    response_state = AnnualResponseState(pathway_load_rates=np.full((3, 1, 1), 10.0, dtype=float))
    load_rates = np.full((3, 1), 10.0, dtype=float)
    record = {}
    outputs = {
        OUTPUT_TREATED: np.zeros(1, dtype=float),
        OUTPUT_REMOVED: np.zeros(1, dtype=float),
    }

    design = sample_bmp_design(physical, 2, 412)
    _simulate_grassed(ctx, 2, [{"surface": 0.5}], load_rates, record, outputs,
                      design=design, response_state=response_state)

    assert len(sampled) == len(draws)
    assert record[OUTPUT_LINEAR_LENGTH] == pytest.approx(100.0 * length_fraction)
    assert record[OUTPUT_BUFFER_AREA] == pytest.approx(100.0 * length_fraction * 35.0 * 0.3048 / 10000.0)
    assert record[OUTPUT_PORTION_TREATED] == pytest.approx(treated_fraction)
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(20.0 * treated_fraction)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(10.0 * treated_fraction)


def test_plet_initialization_uses_full_hydrologic_parcel_universe(monkeypatch) -> None:
    """Verify PLET initialization uses full hydrologic parcel universe.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    import basin_bmp_sim.science.formulations.plet_rusle.baseline as lg

    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['A', 'B', 'C'],
            plet_inputs=object(),
            rusle_inputs=None,
            pollutant_concentrations=object(),
            groundwater_concentrations=None,
            pollutants=['TSS'],
            load_generation={"_hydrology_lookup_table": pd.DataFrame([
                {"land_cover": "cropland", "hsg": "B", "parameter": "cn", "value": 75.0},
                {"land_cover": "cropland", "hsg": "B", "parameter": "infiltration_fraction", "value": 0.2},
            ])},
        ),
    )

    seen_parameter_calls = []

    def fake_sample_parameter_table(_ctx, _table, parcel_ids, *, cache_prefix):
        """Simulate sample parameter table for this regression.

        Parameters
        ----------
        _ctx : object
            Ctx supplied by the fixture or patched caller.
        _table : object
            Table supplied by the fixture or patched caller.
        parcel_ids : object
            Parcel ids supplied by the fixture or patched caller.
        cache_prefix : object
            Cache prefix supplied by the fixture or patched caller.

        Returns
        -------
        list
            Response supplied by the fixture for this regression.
        """
        ids = list(parcel_ids)
        seen_parameter_calls.append((cache_prefix, ids))
        if cache_prefix == "plet":
            return [
                {
                    "annual_precip_in": 40.0,
                    "rain_days": 100.0,
                    "rain_correction_fraction": 0.9,
                    "runoff_day_fraction": 0.3,
                    "land_cover": "cropland",
                    "hsg": "B",
                }
                for _ in ids
            ]
        return [{} for _ in ids]

    def fake_sample_concentrations(_ctx, table, parcel_ids, **kwargs):
        """Simulate sample concentrations for this regression.

        Parameters
        ----------
        _ctx : object
            Ctx supplied by the fixture or patched caller.
        table : str
            Table name requested by the reader or writer.
        parcel_ids : object
            Parcel ids supplied by the fixture or patched caller.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        list
            Response supplied by the fixture for this regression.
        """
        ids = list(parcel_ids)
        if table is ctx.inputs.pollutant_concentrations:
            return [{"TSS": 1.0} for _ in ids]
        return [{} for _ in ids]

    monkeypatch.setattr(lg, "_sample_parameter_table", fake_sample_parameter_table)
    monkeypatch.setattr(lg, "_sample_concentrations", fake_sample_concentrations)
    monkeypatch.setattr(
        lg,
        "_sample_plet_hydrology",
        lambda *_args, **_kwargs: {"cn": 75.0, "infiltration_fraction": 0.2},
    )
    monkeypatch.setattr(
        lg,
        "calculate_plet_pathway_load_rates",
        lambda *_args, **_kwargs: np.asarray([[1.0, 0.0]], dtype=float),
    )

    baseline, state = initialize_plet_rusle_state(ctx)

    assert seen_parameter_calls[0] == ("plet", ["A", "B", "C"])
    assert state.parcel_ids == ["A", "B", "C"]
    assert baseline.shape == (3, 1)
    assert np.allclose(baseline[:, 0], 1.0)
