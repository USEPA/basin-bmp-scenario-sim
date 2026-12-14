"""Scientific realization boundaries for fixed physical inventory evaluation."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from basin_bmp_sim.science.bmp_response.records import BMPResponseInputs
from annual_input_fixtures import fixed_inventory, science_inputs
from basin_bmp_sim.science.annual.evaluator import _physical_placement
from basin_bmp_sim.science.bmp_response.sampling import sample_bmp_response
from annual_case_fixtures import _case


@pytest.mark.parametrize("case", ["mixed_plet", "statistical_multi", "afo_recovery"])
def test_scientific_model_applies_fixed_placement_without_economic_inputs(case, tmp_path):
    """The driver and file output system are not required to apply a placement.

    Parameters
    ----------
    case : str
        Parametrized combination of inputs and expectations.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    payload, cfg, seed = _case(case)
    ctx = AnnualScientificContext(cfg, science_inputs(payload), logging.getLogger(f"p3.{case}"), np.random.default_rng(seed), scientific_seed=seed)
    scientific = AnnualModelRealization.initialize(ctx, ctx.logger)
    initial = scientific.baseline_load_rates.copy()
    np.testing.assert_array_equal(scientific.load_rates, initial)

    inventory = fixed_inventory(payload)
    afo_hosts = {op["pid"]: [op] for op in (payload.get("afo_inputs") or {}).get("operations", [])}
    choice, design = _physical_placement(ctx, inventory["placements"][0], afo_hosts)
    efficiencies, failed, scale = sample_bmp_response(ctx, choice.cps, identity=(choice.pid, choice.cps))
    plan = BMPResponseInputs(choice, design, efficiencies, failed, scale)
    record = scientific.apply_placement(plan, 1)
    assert record["cps"] == choice.cps
    assert record["pid"] == choice.pid
    assert "cost_usd" not in record
    for pollutant in ctx.inputs.pollutants:
        assert np.isfinite(record[f"baseline_mass_{pollutant}_kg"])
        assert np.isfinite(record[f"removed_mass_{pollutant}_kg"])
    assert all(np.isfinite(values) for reductions in scientific.delivered_reductions.values()
               for values in reductions.values())


def test_context_exposes_sampling_not_fixed_science_services(tmp_path):
    """Only stochastic operations remain on the context; science is called directly.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    payload, cfg, seed = _case("mixed_plet")
    ctx = AnnualScientificContext(cfg, science_inputs(payload), logging.getLogger("p3.context"), np.random.default_rng(seed), scientific_seed=seed)
    for name in (
        "_simulate_wetland", "_simulate_grassed",
        "_simulate_infield", "_apply_pathway_reduction", "_delivery_coeffs",
    ):
        assert name not in vars(ctx)
        assert not hasattr(ctx, name)
    assert callable(ctx._sample_from_stats)
    assert not hasattr(ctx, "_get_bmp_cost")
    assert not hasattr(ctx, "_sample_parcel_index")
    assert ctx.inputs.afo_inputs is None


def test_preparation_requires_parcel_identities(tmp_path):
    """Verify preparation requires parcel identities.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    payload, _, _ = _case("mixed_plet")
    del payload["parcel_ids"]
    with pytest.raises(TypeError, match="parcel_ids"):
        science_inputs(payload)


def test_unsupported_scientific_model_rejected(tmp_path):
    """Verify unsupported scientific model rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    payload, cfg, seed = _case("mixed_plet")
    payload["load_generation_mode"] = "not_a_model"
    ctx = AnnualScientificContext(cfg, science_inputs(payload), logging.getLogger("p3.invalid"), np.random.default_rng(seed), scientific_seed=seed)
    with pytest.raises(ValueError, match="Unsupported load-generation mode"):
        AnnualModelRealization.initialize(ctx, ctx.logger)
