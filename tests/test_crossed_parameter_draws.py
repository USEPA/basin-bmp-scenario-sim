"""Verify balanced named factor levels and exact seed handling in experiment plans."""
from copy import deepcopy

import pytest
import yaml

from basin_bmp_sim.common.random_streams import scoped_seed
from basin_bmp_sim.config.experiments import parse_experiment, draw_parameter_set
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import open_completed_stream
from test_inventory_evaluation import config, strategy


def _experiment():
    """Create two ordered levels crossed with three independent response draws.

    Returns
    -------
    dict
        Experiment definition for a model with two named integer parameters.
    """
    return dict(parameter_sets=6, replicates=2, parameter_draws={
        "landscape_seed": dict(classification="epistemic", distribution="crossed", values=[0, 2**64-1]),
        "response_seed": dict(classification="epistemic", distribution="seed"),
        "rate": dict(classification="epistemic", distribution="uniform", low=.1, high=.4),
    })


def test_crossed_seed_pairing_and_extension():
    """Adding a level preserves the earlier response draws, full precision and IDs."""
    design = _experiment()
    original = parse_experiment(design, {})
    design["parameter_sets"] += 3
    design["parameter_draws"]["landscape_seed"]["values"].append(77)
    extended = parse_experiment(design, {})
    for index in range(1, 4):
        rows = [draw_parameter_set(extended, 51, index + k * 3) for k in range(3)]
        assert [r["landscape_seed"] for r in rows] == [0, 2**64-1, 77]
        assert len({r["rate"] for r in rows}) == 1
        assert {r["response_seed"] for r in rows} == {scoped_seed(51, "parameter_set", index, "response_seed")}
        assert draw_parameter_set(original, 51, index + 3) == rows[1]
    assert len({draw_parameter_set(original, 51, i)["response_seed"] for i in (1, 2, 3)}) == 3


def test_bad_crossed_parameters():
    """Reject multiple factors, ambiguous levels, repeated rows and malformed grids."""
    design = _experiment()
    levels = design["parameter_draws"]["landscape_seed"]
    for invalid in ([1], [4, 4], [True, 2], [3.4, 3], [-1, 0], [0, 2**64], [1, 2, 3, 4], None):
        levels["values"] = invalid
        with pytest.raises(ValueError):
            parse_experiment(design, {})
    levels["values"] = [0, 1]
    design["parameter_draws"]["rate"] = deepcopy(levels)
    with pytest.raises(ValueError, match="one crossed"):
        parse_experiment(design, {})
    design["parameter_draws"] = {"x": levels}
    with pytest.raises(ValueError, match="per level"):
        parse_experiment(design, {})
    design["parameter_sets"] = 2
    assert draw_parameter_set(parse_experiment(design, {}), 17, 2) == {"x": 1}
    with pytest.raises(ValueError, match="both fixed and sampled"):
        parse_experiment(design, {"x": 2})


def test_crossed_levels_work_with_an_external_evaluator(tmp_path):
    """Run and reopen a crossed experiment without interpreting its factor as hydrology.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary study files.
    """
    cfg = config()
    del cfg["parameters"]["baseline_recharge_mm"]
    del cfg["parameters"]["increment_mm"]
    cfg["experiment"] = dict(parameter_sets=4, replicates=2, parameter_draws={
        "baseline_recharge_mm": dict(classification="epistemic", distribution="crossed", values=[95, 105]),
        "increment_mm": dict(classification="epistemic", distribution="uniform", low=2, high=10),
    })
    s, e, out = tmp_path / "s.yaml", tmp_path / "e.yaml", tmp_path / "out"
    s.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    e.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    stream_ensemble(s, e, out, retention="detailed")
    with open_completed_stream(out) as stream:
        manifest = stream.manifest
        assert manifest["requested_evaluations"] == 24
        rows = manifest["sampled_parameters"]
        assert rows["1"]["increment_mm"] == rows["3"]["increment_mm"]
        assert rows["2"]["baseline_recharge_mm"] == 95
        assert rows["4"]["baseline_recharge_mm"] == 105
