"""Regression tests for two active annual realizations using the same prepared domain."""
import logging

import numpy as np
import pytest

from basin_bmp_sim.domain.placement import BMPDesign, PlacementChoice
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from basin_bmp_sim.science.bmp_response.records import BMPResponseInputs
from annual_input_fixtures import science_inputs
from test_plet_end_to_end_regression import _single_mass_afo_payload
from test_serial_stacking_live import _minimal_cfg, _minimal_data


@pytest.mark.parametrize("statistical", [True, False], ids=["statistical", "plet_rusle"])
def test_interleaved_realizations_keep_pathways_and_recovery_separate(statistical):
    """Verify interleaved realizations keep pathways and recovery separate.

    Parameters
    ----------
    statistical : bool
        Whether the fixture selects the statistical formulation.
    """
    payload = _single_mass_afo_payload(statistical=statistical)
    payload["afo_inputs"]["management"][0]["collection_fraction"] = 0.5
    payload["afo_inputs"]["feedlot_manure_effects"] = [
        {"afo_id": "demo", "cps": 340, "additional_collection_fraction": 0.5},
    ]
    logger = logging.getLogger(__name__)
    prepared = science_inputs(payload)
    ctx = AnnualScientificContext({}, prepared, logger, rng=np.random.default_rng(42), scientific_seed=42)
    first = AnnualModelRealization.initialize(ctx, logger)
    second = AnnualModelRealization.initialize(ctx, logger)
    first_state, second_state = first.response_state, second.response_state
    first_baseline = first_state.pathway_load_rates.copy()
    second_baseline = second_state.pathway_load_rates.copy()
    assert not np.shares_memory(first_state.pathway_load_rates, second_state.pathway_load_rates)
    assert first_state.afo.hydrology_cache is not second_state.afo.hydrology_cache

    request = BMPResponseInputs(
        choice=PlacementChoice(0, "P1", 340),
        design=BMPDesign("infield", (), ((0, 1.0),), float(ctx.inputs.parcel_area_ha[0])),
        efficiency_by_pollutant=tuple(tuple((path, 0.5) for path in ctx.inputs.pathway_names)
                                      for _ in ctx.inputs.pollutants),
        failed=False, recovery_effect_scale=1.0,
    )
    record = first.apply_placement(request, sid=1)
    assert record["pid"] == "P1"
    assert first.delivered_reductions
    assert not second.delivered_reductions
    assert first_state.afo.operations["demo"]["current_collection"] == pytest.approx(0.75)
    assert len(first_state.afo.effect_records) == 1
    assert not np.array_equal(first_state.pathway_load_rates, first_baseline)
    assert second_state.afo.operations["demo"]["current_collection"] == pytest.approx(0.5)
    assert second_state.afo.effect_records == []
    np.testing.assert_array_equal(second_state.pathway_load_rates, second_baseline)
    np.testing.assert_array_equal(second.load_rates, second.baseline_load_rates)
    np.testing.assert_allclose(first_state.pathway_load_rates.sum(axis=2), first.load_rates)
    if first.load_state is not None:
        assert first_state.pathway_load_rates is first.load_state.pathway_load_rates
        np.testing.assert_array_equal(first.load_state.baseline_pathway_load_rates, first_baseline)


@pytest.mark.parametrize(("mode", "pathways", "expected"), [
    ("plet_rusle", None, ("surface", "subsurface")),
    ("plet_rusle", [], ("surface", "subsurface")),
    ("statistical", None, ("surface",)),
    ("statistical", ["slow", "quick"], ("slow", "quick")),
])
def test_prepared_pathways_default_by_formulation(mode, pathways, expected):
    """Verify prepared pathways default by formulation.

    Parameters
    ----------
    mode : str
        Scientific or execution mode selected for this test case.
    pathways : None or list
        Pollutant pathway values used in the synthetic calculation.
    expected : tuple
        Expected result for this parameterized case.
    """
    data = _minimal_data()
    data["load_generation"]["mode"] = mode
    if pathways is not None:
        data["pathways"] = pathways

    prepared = PreparedAnnualInputs.from_loaded(_minimal_cfg(), data, logging.getLogger(__name__))

    assert prepared.pathway_names == expected
