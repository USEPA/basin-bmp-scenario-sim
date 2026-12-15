"""Regression checks for shared annual maps, coefficients and local failures."""
import logging

import numpy as np
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_payload, science_inputs
from basin_bmp_sim.config.annual.settings import validate_config, normalize_config
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.bmp_response.sampling import sample_bmp_response


@pytest.mark.parametrize("invalid", [None, -1, True, "12", 0.5, 2**64])
@pytest.mark.parametrize("key", ["landscape_seed", "response_seed"])
def test_seeds_require_exact_unsigned_integers(key, invalid):
    """Reject missing, lossy or coerced seed declarations in both APIs.

    Parameters
    ----------
    key : str
        Configured random stream.
    invalid : object
        Value outside the integer seed contract.
    """
    payload, cfg, _ = _case("statistical_multi")
    with pytest.raises(ValueError, match=key):
        validate_config(normalize_config({key: invalid}))
    with pytest.raises(ValueError, match=key):
        evaluate_payload(payload, dict(cfg, **{key: invalid}))


def test_map_keeps_load_draws_independent_of_response_seed_and_placement():
    """Replay a map across fresh realizations without freezing other processes."""
    payload, cfg, _ = _case("statistical_multi")
    payload["pollutant_load_rate_stats"] = [[{"min": 1., "max": 9.}] * 3]
    payload["bmp_efficiency_stats"][340] = [
        {path: {"min": .1, "max": .7} for path in payload["pathway_names"]} for _ in range(3)]
    cfg.update(bmp_fail_rate=0.)
    first = evaluate_payload(payload, cfg, 3)
    second = evaluate_payload(payload, cfg, 4)
    assert first[0]["TN_export"]["O1"]["baseline"] != second[0]["TN_export"]["O1"]["baseline"]
    assert "background_pathways" not in first[2]["tables"]
    cfg["landscape_seed"] = 0
    a, b = (evaluate_payload(payload, cfg, seed) for seed in (3, 4))
    assert a[2]["tables"]["background_pathways"] == b[2]["tables"]["background_pathways"]
    assert a[0] != b[0]
    cfg["response_seed"] = 2**64 - 1
    a, b = (evaluate_payload(payload, cfg, seed) for seed in (3, 4))
    assert a == b
    assert a[0]["TN_export"]["O1"]["baseline"] == evaluate_payload(payload, dict(cfg, response_seed=7), 6)[0]["TN_export"]["O1"]["baseline"]
    changed = evaluate_payload(payload, dict(cfg, landscape_seed=1), 3)
    assert changed[0]["TN_export"]["O1"]["baseline"] != a[0]["TN_export"]["O1"]["baseline"]


def test_shared_efficiency_failure_remains_per_placement():
    """A shared response coefficient does not synchronize failure or recovery."""
    payload, cfg, _ = _case("statistical_multi")
    payload["bmp_efficiency_stats"][340] = [
        {path: {"min": .1, "max": .7} for path in payload["pathway_names"]} for _ in range(3)]
    cfg.update(response_seed=44, bmp_fail_rate=.5, bmp_fail_reduction=.5)
    ctx = AnnualScientificContext(cfg, science_inputs(payload), logging.getLogger(__name__),
                                  np.random.default_rng(18), scientific_seed=94)
    draws = [sample_bmp_response(ctx, 340, identity=(str(i), 340, "parcel")) for i in range(24)]
    assert {failed for _, failed, _ in draws} == {False, True}
    assert len({tuple(v / scale for row in effects for _, v in row)
                for effects, _, scale in draws}) == 1
