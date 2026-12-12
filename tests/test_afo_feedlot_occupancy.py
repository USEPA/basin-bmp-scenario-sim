"""Check annual occupancy in feedlot runoff and manure nutrient production."""

from copy import deepcopy

import pytest

from basin_bmp_sim.science.afo.excretion import animal_production
from basin_bmp_sim.science.afo.feedlot import _feedlot_concentration, annual_feedlot_exposure
from basin_bmp_sim.science.afo.mass_balance import initialize_mass_balance
from basin_bmp_sim.science.afo.sampling import sample_animal_counts
from basin_bmp_sim.science.annual.state import AnnualResponseState
from test_afo import _ctx, _state
from test_afo_mass import _load, _mass_package
from test_input_distribution_standardization import Ctx


@pytest.mark.parametrize("mode", ["statistical", "plet_rusle"])
@pytest.mark.parametrize("days", [0., 30., 365., 366.])
def test_production_and_feedlot_demand_share_animal_days(tmp_path, mode, days):
    """Check both pathways against independent animal-day and CN calculations.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary input package directory.
    mode : str
        Annual formulation supplying feedlot rainfall.
    days : float
        Occupied days per head, including a leap-year exposure.
    """
    inputs = _load(_mass_package(tmp_path), mode=mode)
    inputs["animals"][0]["animal_days"] = days
    # Supply exceeds demand throughout this unsaturated case.
    inputs["management"][0]["collection_fraction"] = 0.
    ctx = _ctx(inputs)
    state = _state()
    ctx.inputs.parcel_ids = state.parcel_ids
    ctx.inputs.parcel_area_ha = [1.] * 4
    response = AnnualResponseState(state.pathway_load_rates)
    _, ledger = initialize_mass_balance(
        ctx, response_state=response, state=state if mode == "plet_rusle" else None,
    )
    assert ledger[0]["animal_n_produced_kg"] == pytest.approx(10 * days * .36 * .34)
    assert ledger[0]["animal_p_produced_kg"] == pytest.approx(10 * days * .36 * .092)
    # Ten head, 0.2 ha, 30% paved (CN 92) and unit EAU factors.
    rain, events = (1., 30.) if mode == "plet_rusle" else (1000. * .9 / 25.4 / 60., 60.)
    runoff_in = events * rain**2 / (rain + 1000. / 92. - 10.)
    liters = runoff_in * 254000. * .2
    density = 10. * days / 365. / (.2 / .40468564224)
    expected = [liters * density / 100. * limit / 1.e6 for limit in (1500., 300.)]
    assert response.afo.feedlot_pathway_rates[0, :, 0] == pytest.approx(expected)


def test_cohort_exposure_precedes_density_ceiling():
    """Weight each cohort before capping the combined nutrient-specific density."""
    op = dict(afo_id="A", feedlot_area_ha=.40468564224)
    cohorts = [
        dict(afo_id="A", count=150., animal_days=182.5, factor_tn=1., factor_tp=2.),
        dict(afo_id="A", count=10., factor_tn=2., factor_tp=1.),
        dict(afo_id="B", count=100., factor_tn=1., factor_tp=1.),
    ]
    exposure = annual_feedlot_exposure(cohorts)
    assert _feedlot_concentration(op, exposure, "TN") == pytest.approx(.95 * 1500.)
    assert _feedlot_concentration(op, exposure, "TP") == pytest.approx(300.)
    assert cohorts[0]["count"] == 150.


def test_shared_stochastic_occupancy_preserves_cohort_streams():
    """Use named draws for counts and days without mutating concentration inputs."""
    ctx = Ctx(seed=153)
    ctx.inputs.afo_inputs = {"excretion_factors": {"beef": {
        "representative_mass_kg": {"value": 360.},
        "tn_kg_1000kg_day": {"value": .34},
        "tp_kg_1000kg_day": {"value": .092},
    }}}
    animals = [dict(afo_id="A", species="beef", count=dict(min=1., max=20.),
                    animal_days=dict(min=30., max=330.)) for _ in range(2)]
    original = deepcopy(animals)
    counts = sample_animal_counts(ctx, animals)
    realized = sample_animal_counts(ctx, animals, include_days=True)
    assert animals == original
    assert [row["count"] for row in realized] == [row["count"] for row in counts]
    assert counts[0]["animal_days"] == original[0]["animal_days"]
    assert realized[0]["animal_days"] != realized[1]["animal_days"]
    production = animal_production(ctx, realized, "A")
    assert production == animal_production(ctx, counts, "A")
    equivalent_heads = sum(row["count"] for row in annual_feedlot_exposure(realized))
    assert production["TN"] == pytest.approx(equivalent_heads * 365. * .36 * .34)
    assert production["TP"] == pytest.approx(equivalent_heads * 365. * .36 * .092)


@pytest.mark.parametrize("days", [-1., 367., float("nan")])
def test_invalid_occupancy_fails_before_exposure(days):
    """Reject invalid day counts when realizing the shared cohort inventory.

    Parameters
    ----------
    days : float
        Annual occupancy outside the finite range [0, 366].
    """
    animals = [dict(afo_id="A", species="beef", count=10., animal_days=days)]
    with pytest.raises(ValueError, match="animal_days"):
        sample_animal_counts(Ctx(), animals, include_days=True)
