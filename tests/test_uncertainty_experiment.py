"""Controlled uncertainty experiments, independent of example datasets."""
from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from basin_bmp_sim.config.analysis import parse_targets, validate_objective
from basin_bmp_sim.analysis.experiment_analysis import (
    compare_matched_evaluations, crossed_variance, summarize_experiment,
)
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.config.experiments import draw_parameter_set
from basin_bmp_sim.common.random_streams import experiment_evaluation_seed
from basin_bmp_sim.config.experiments import parse_experiment
from basin_bmp_sim.common.random_streams import scoped_rng
from basin_bmp_sim.common.random_streams import scoped_seed
from test_inventory_evaluation import config, strategy


def design():
    """Define a crossed parameter-set and replicate experiment.

    Returns
    -------
    dict
        Fixture mapping containing ``parameter_sets``, ``replicates``,
        ``inventory_ids``, ``parameter_draws``, ``sources``.
    """
    return {"parameter_sets": 3, "replicates": 4, "inventory_ids": [3, 1],
            "parameter_draws": {"increment_mm": {"classification": "epistemic", "distribution": "uniform",
                                                "low": 5, "high": 15}},
            "sources": [{"name": "response_variation", "classification": "aleatory", "scope": "realization",
                         "description": "Toy variation conditional on a mean increment"}]}


def target():
    """Build an environmental target with an inclusive comparison operator.

    Returns
    -------
    dict
        Fixture mapping containing ``name``, ``metric``, ``location``, ``quantity``,
        ``operator``, ``threshold``.
    """
    return {"name": "positive_change", "metric": "recharge_volume", "location": "basin", "quantity": "change",
            "operator": ">=", "threshold": 0}


def test_seed_scope_and_order_independence():
    """Verify seed scope and order independence."""
    spec = parse_experiment(design(), {})
    assert spec.inventory_ids == (1, 3)
    a = draw_parameter_set(spec, 42, 2)
    assert 5 <= a["increment_mm"] <= 15
    extra = design()
    extra["parameter_draws"]["other"] = {"classification": "epistemic", "distribution": "normal", "mean": 1, "sd": 2}
    assert draw_parameter_set(parse_experiment(extra, {}), 42, 2)["increment_mm"] == a["increment_mm"]
    seeds = {experiment_evaluation_seed(42, o, i, r) for o in (1,2) for i in (1,2) for r in (1,2)}
    assert len(seeds) == 8
    assert scoped_seed(1, "parcel", "a") != scoped_seed(1, "region", "a")
    assert scoped_seed(1, "parcel", 1) != scoped_seed(1, "parcel", "1")
    assert scoped_rng(1, "bmp", "p", 1, "failure").random() == scoped_rng(1, "bmp", "p", 1, "failure").random()


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(parameter_sets=True), lambda d: d.update(replicates=0),
    lambda d: d.update(inventory_ids=[]), lambda d: d.update(inventory_ids=[1,1]),
    lambda d: d.update(parameter_draws={}),
    lambda d: d["parameter_draws"]["increment_mm"].update(classification="aleatory"),
    lambda d: d["parameter_draws"]["increment_mm"].update(high=5),
    lambda d: d["sources"][0].update(scope="unknown"),
    lambda d: d["sources"][0].update(classification="unknown"),
])
def test_bad_experiment(mutate):
    """Verify bad experiment.

    Parameters
    ----------
    mutate : object
        Mutation applied to the otherwise valid test input.
    """
    d = design()
    mutate(d)
    with pytest.raises(ValueError):
        parse_experiment(d, {})


def test_fixed_and_sampled_conflict():
    """Verify fixed and sampled conflict."""
    with pytest.raises(ValueError, match="both fixed and sampled"):
        parse_experiment(design(), {"increment_mm": 10})


def test_crossed_variance_exact_partition():
    # Orthogonal effects: outer +/-2, inventory +/-3, interaction +/-4, repeat +/-5.
    """Verify crossed variance exact partition."""
    o = np.array([-1, 1])[:, None, None]
    i = np.array([-1, 1])[None, :, None]
    r = np.array([-1, 1])[None, None, :]
    values = 100 + 2*o + 3*i + 4*o*i + 5*r
    v = crossed_variance(values)
    assert v["population_variance"] == 54
    assert v["components"] == {"between_parameter_sets": 4, "between_inventories": 9,
                               "parameter_inventory_interaction": 16, "within_combination": 25}
    assert sum(v["fractions"].values()) == pytest.approx(1)
    assert all(x is None for x in crossed_variance(np.ones((1,1,1)))["fractions"].values())
    assert crossed_variance([[[1,3]]])["components"]["within_combination"] == 1


def test_target_validation():
    """Verify target validation."""
    metrics = parse_metrics(config()["metrics"])
    for mutation in ({"metric": "unknown"}, {"location": "unknown"}, {"operator": ">"}, {"threshold": True}):
        with pytest.raises(ValueError):
            parse_targets([dict(target(), **mutation)], metrics)
    unpaired = dict(target(), metric="treated_area_proxy", location="a", quantity="scenario")
    assert parse_targets([unpaired], metrics) == [unpaired]
    objective = dict(metric="treated_area_proxy", location="a", quantity="scenario", direction="decrease")
    assert validate_objective(objective, metrics) == objective
    for quantity in ("baseline", "change"):
        with pytest.raises(ValueError, match="quantity"):
            parse_targets([dict(unpaired, quantity=quantity)], metrics)
        with pytest.raises(ValueError, match="quantity"):
            validate_objective(dict(objective, quantity=quantity), metrics)
    with pytest.raises(ValueError, match="change"):
        validate_objective(dict(objective, metric="recharge_volume", location="basin"), metrics, effectiveness=True)


def test_experiment_cli_and_matched_comparison(tmp_path):
    """Verify experiment CLI and matched comparison.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s, e, root = tmp_path / "strategy.yaml", tmp_path / "evaluation.yaml", tmp_path / "inventories"
    s.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    generate_inventories(s, root)
    cfg = config()
    del cfg["parameters"]["increment_mm"]
    cfg.update(experiment=design(), targets=[target()])
    e.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    outputs = []
    for j in (1,2):
        path = stream_ensemble(root, e, tmp_path / f"out{j}", source_kind="inventory", retention="detailed")
        manifest = json.loads(path.read_text())
        assert manifest["status"] == "complete"
        assert manifest["completed_inventories"] == 2
        assert manifest["completed_evaluations"] == 24
        assert len(manifest["sampled_parameters"]) == 3
        outputs.append(path.parent)
    records = list(iter_retained_evaluations(outputs[0]))
    assert records == list(iter_retained_evaluations(outputs[1]))
    assert len({r["evaluation_seed"] for r in records}) == 24
    assert len({r["inventory_sha256"] for r in records}) == 2
    summary = json.loads((outputs[0]/"summary.json").read_text())
    assert summary["bmp_count"]["n"] == 2 and summary["total_cost_usd"]["unknown"] == 2
    assert summary["decisions"]["targets"]["positive_change"]["fraction_lower"] == 1
    assert summarize_experiment(records, parse_metrics(cfg["metrics"]), (1, 3), 3, 4, [target()])["targets_by_parameter_set"]["1"]["positive_change"]["n"] == 8
    response = summary["metrics"]["recharge_volume"]["basin"]["change"]
    assert response["pooled"]["n"] == 24
    assert sum(response["variance"]["fractions"].values()) == pytest.approx(1)
    metrics = parse_metrics(cfg["metrics"])
    contrast = compare_matched_evaluations(records, list(reversed(records)), metrics, metrics)
    assert contrast["metrics"]["recharge_volume"]["basin"]["change"]["mean"] == 0
    changed = deepcopy(records)
    changed[0]["inventory_sha256"] = "different"
    with pytest.raises(ValueError, match="identical inventory"):
        compare_matched_evaluations(records, changed, metrics, metrics)
    with pytest.raises(ValueError, match="incomplete"):
        summarize_experiment(records[:-1], metrics, (1,3), 3, 4, [])


def test_fixed_inventory_repetitions_and_flat_targets(tmp_path):
    """Verify fixed inventory repetitions and flat targets.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s, e = tmp_path / "strategy.yaml", tmp_path / "evaluation.yaml"
    s.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    root = tmp_path / "inventory"
    generate_inventories(s, root)
    cfg = config()
    cfg["targets"] = [target()]
    e.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    p = stream_ensemble(root, e, tmp_path / "flat", source_kind="inventory", retention="detailed")
    assert json.loads((p.parent/"summary.json").read_text())["decisions"]["targets"]["positive_change"]["n"] == 3
    cfg["experiment"] = {"parameter_sets": 1, "replicates": 4, "inventory_ids": [2]}
    e.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    p = stream_ensemble(root, e, tmp_path / "fixed", source_kind="inventory", retention="detailed")
    summary = json.loads((p.parent/"summary.json").read_text())
    v = summary["metrics"]["recharge_volume"]["basin"]["change"]["variance"]
    assert v["components"]["within_combination"] > 0
    assert v["fractions"]["within_combination"] == pytest.approx(1)
    assert summary["n_inventories"] == 1 and summary["n_evaluations"] == 4
    cfg["experiment"]["inventory_ids"] = [4]
    e.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="not retained"):
        stream_ensemble(root, e, tmp_path / "invalid", source_kind="inventory", retention="detailed")
    assert not (tmp_path / "invalid").exists()
