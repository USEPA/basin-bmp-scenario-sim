"""Annual replicate independence and caller-owned random-stream boundaries."""
from copy import deepcopy
import logging
import pickle

import numpy as np
import pytest

from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from annual_case_fixtures import _case
from annual_input_fixtures import fixed_inventory, science_inputs
from test_independent_afo_evaluation import _payload, _separate_receiver
from test_plet_end_to_end_regression import _config


LOGGER = logging.getLogger(__name__)


def _scientific_case(case):
    """Prepare a stochastic fixed inventory with explicit scientific inputs.

    Parameters
    ----------
    case : str
        Formulation and physical arrangement exercised by the regression.

    Returns
    -------
    tuple
        Scientific configuration, prepared inputs and physical inventory.
    """
    if case == "statistical_receiver":
        payload, cfg = _payload("statistical"), _config()
        _separate_receiver(payload)
    else:
        payload, cfg, _ = _case(case)
    cfg.update(bmp_fail_rate=0.35, bmp_fail_reduction=0.2)
    for by_pollutant in payload["bmp_efficiency_stats"].values():
        for by_pathway in by_pollutant:
            for pathway in by_pathway:
                by_pathway[pathway] = {"min": 0.1, "max": 0.7}
    return cfg, science_inputs(payload), fixed_inventory(payload, codes=payload["bmp_cps"])


@pytest.mark.parametrize("case", [
    "mixed_plet", "statistical_multi", "afo_recovery", "statistical_receiver",
])
def test_replicates_share_prepared_inputs_without_carrying_scientific_state(case):
    """An intervening replicate cannot alter a repeated scientific realization.

    Parameters
    ----------
    case : str
        Scientific formulation and AFO receiving-field arrangement to evaluate.
    """
    cfg, prepared, inventory = _scientific_case(case)
    inventory["landscape_sha256"] = prepared.landscape_sha256
    # Prime the documented identity cache before comparing the prepared value.
    before_prepared = pickle.dumps(prepared, protocol=5)
    before_cfg, before_inventory = deepcopy(cfg), deepcopy(inventory)
    results = []
    for seed in (103, 907, 103):
        results.append(evaluate_annual_inventory(
            cfg, prepared, inventory, np.random.default_rng(seed), LOGGER,
            feedlot_practice_codes=sorted(prepared.feedlot_bmp_cps), diagnostics=True,
        ))
        assert pickle.dumps(prepared, protocol=5) == before_prepared
        assert cfg == before_cfg
        assert inventory == before_inventory
    assert results[0] == results[2]
    assert results[0] != results[1]
    for values, impacts, diagnostics in results:
        assert len(impacts) == len(diagnostics["sequence"]) == inventory["bmp_count"]
        for metric, locations in values.items():
            for location, value in locations.items():
                change = sum(row["changes"][metric][location] for row in impacts)
                assert value["scenario"] - value["baseline"] == pytest.approx(change, abs=1e-9)
                assert diagnostics["sequence"][-1]["scenario"][metric][location] == value["scenario"]


@pytest.mark.parametrize(("problem", "draw_count", "message"), [
    ("structure", 0, "bmp_count"),
    ("landscape", 0, "landscape fingerprint"),
    ("practice", 1, "not configured"),
    ("dimensions", 1, "entire host area"),
    ("feedlot_declaration", 1, "exactly match"),
])
def test_invalid_inventory_preserves_the_scientific_seed_draw_boundary(problem, draw_count, message):
    """Validation preserves the caller's stream at its established boundary.

    Parameters
    ----------
    problem : str
        Invalid inventory or evaluator declaration to exercise.
    draw_count : int
        Number of scientific seed draws made before the validation failure.
    message : str
        Distinct validation error proving the intended boundary was reached.
    """
    cfg, prepared, inventory = _scientific_case("statistical_multi")
    declared = []
    if problem == "structure":
        inventory["bmp_count"] += 1
    elif problem == "landscape":
        inventory["landscape_sha256"] = "0" * 64
    elif problem == "practice":
        inventory["placements"][0]["cps"] = 999999
    elif problem == "dimensions":
        inventory["placements"][0]["design"]["cost_quantity_ha"] *= 2
    else:
        declared = [340]
    rng = np.random.default_rng(71)
    expected = np.random.default_rng(71)
    for _ in range(draw_count):
        expected.integers(0, 2**64, dtype=np.uint64)
    with pytest.raises(ValueError, match=message):
        evaluate_annual_inventory(cfg, prepared, inventory, rng, LOGGER,
                                  feedlot_practice_codes=declared)
    assert rng.bit_generator.state == expected.bit_generator.state


@pytest.mark.parametrize("mode", ["values", "impacts", "diagnostics"])
def test_successful_evaluation_consumes_only_one_caller_seed_draw(mode):
    """Scientific process draws stay inside their named replicate streams.

    Parameters
    ----------
    mode : str
        Evaluator output capability selected for the same physical inventory.
    """
    cfg, prepared, inventory = _scientific_case("mixed_plet")
    rng = np.random.default_rng(614)
    expected = np.random.default_rng(614)
    expected.integers(0, 2**64, dtype=np.uint64)
    evaluate_annual_inventory(
        cfg, prepared, inventory, rng, LOGGER,
        attributed_impacts=mode == "impacts", diagnostics=mode == "diagnostics",
    )
    assert rng.bit_generator.state == expected.bit_generator.state
