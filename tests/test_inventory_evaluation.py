"""Independent environmental evaluation and inventory provenance checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from basin_bmp_sim.analysis.evaluation_summaries import summarize_evaluations
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations, load_streaming_summary
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.execution.evaluation import evaluate_inventory
from basin_bmp_sim.common.random_streams import evaluation_seed
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.domain.inventory import validate_inventory
from reference_backend.inventory_demo import create_evaluator


def strategy():
    """Construct a physical inventory strategy with known eligibility and costs.

    Returns
    -------
    dict
        Fixture mapping containing ``schema_version``, ``base_seed``,
        ``n_realizations``, ``max_placements``, ``practices``, ``parcels``.
    """
    return {"schema_version": 1, "base_seed": 42, "n_realizations": 3, "max_placements": 1,
            "practices": [{"cps": 340, "weight": 1}],
            "parcels": [{"pid": p, "area_ha": area, "perim_m": 400, "weight": 1, "eligible_cps": [340]}
                        for p, area in (("a", 2), ("b", 3))]}


def config():
    """Build the declared recharge evaluator configuration for the test.

    Returns
    -------
    dict
        Fixture mapping containing ``schema_version``, ``evaluation_base_seed``,
        ``factory``, ``parameters``, ``metrics``.
    """
    return {"schema_version": 1, "evaluation_base_seed": 42,
            "factory": "reference_backend.inventory_demo:create_evaluator",
            "parameters": {"parcel_area_ha": {"a": 2, "b": 3}, "baseline_recharge_mm": 100,
                           "increment_mm": 10, "increment_sd_mm": 2},
            "metrics": [{"name": "recharge_volume", "unit": "m3", "spatial_support": "study_area",
                         "location_ids": ["basin"], "temporal_support": "illustrative year", "paired_baseline": True},
                        {"name": "treated_area_proxy", "unit": "ha", "spatial_support": "parcel",
                         "location_ids": ["a", "b"], "temporal_support": "implementation snapshot"}]}


@pytest.fixture
def files(tmp_path):
    """Generate inventory files and write their evaluation configuration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.

    Returns
    -------
    tuple
        Fixture values in the order ``e``, ``root``.
    """
    s, e, root = tmp_path / "strategy.yaml", tmp_path / "evaluation.yaml", tmp_path / "inventories"
    s.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    e.write_text(yaml.safe_dump(config()), encoding="utf-8")
    generate_inventories(s, root)
    return e, root


def test_deterministic_and_stochastic_evaluators_preserve_inventory():
    """Verify deterministic and stochastic evaluators preserve inventory."""
    cfg = config()
    inventory = BMPStrategy(strategy()).generate(1, 7)
    original = deepcopy(inventory)
    metrics = parse_metrics(cfg["metrics"])
    evaluator = create_evaluator(cfg["parameters"], {})
    result = evaluate_inventory(inventory, evaluator, metrics, 42)
    assert result == evaluate_inventory(inventory, evaluator, metrics, 42)
    assert result["evaluation_seed"] == evaluation_seed(42, 1) != inventory["seed"]
    assert evaluation_seed(42, 1) != evaluation_seed(42, 2)
    assert result["values"]["recharge_volume"]["basin"]["baseline"] == 5000
    assert result["values"] != evaluate_inventory(inventory, evaluator, metrics, 43)["values"]
    cfg["parameters"]["increment_sd_mm"] = 0
    deterministic = create_evaluator(cfg["parameters"], {})
    assert evaluate_inventory(inventory, deterministic, metrics, 42)["values"] == evaluate_inventory(inventory, deterministic, metrics, 43)["values"]
    def mutating(copy, rng):
        """Alter the evaluator-owned inventory copy after calculating its response.

        Parameters
        ----------
        copy : object
            Copy supplied by the fixture or patched caller.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Constructed or selected ``values`` fixture value.
        """
        values = deterministic(copy, rng)
        copy["placements"].clear()
        return values
    mutating.metric_specs = deterministic.metric_specs
    evaluate_inventory(inventory, mutating, metrics, 42)
    assert inventory == original


def test_general_signed_metric_and_paired_change():
    """Verify general signed metric and paired change."""
    inventory = BMPStrategy(strategy()).generate(1, 7)
    metrics = parse_metrics([{"name": "carbon_flux", "unit": "kg C/day", "spatial_support": "custom region",
                              "location_ids": ["region-1"], "temporal_support": "daily mean", "paired_baseline": True}])
    def evaluate(inv, rng):
        """Evaluate the synthetic inventory response for this regression.

        Parameters
        ----------
        inv : object
            Inv supplied by the fixture or patched caller.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        dict
            Fixture mapping containing ``carbon_flux``.
        """
        return {"carbon_flux": {"region-1": {"scenario": -2, "baseline": 3}}}
    evaluate.metric_specs = metrics
    result = evaluate_inventory(inventory, evaluate, metrics, 7)
    assert result["values"]["carbon_flux"]["region-1"] == {"scenario": -2., "baseline": 3., "change": -5.}
    summary = summarize_evaluations([result], metrics)
    assert summary["metrics"]["carbon_flux"]["region-1"]["change"]["sample_sd"] is None
    assert summary["total_cost_usd"] == {"known": 0, "unknown": 1, "known_cost_statistics": None}


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.pop("recharge_volume"), "metric results"),
    (lambda r: r["treated_area_proxy"].pop("a"), "locations"),
    (lambda r: r["recharge_volume"]["basin"].pop("baseline"), "missing"),
    (lambda r: r["treated_area_proxy"]["a"].update(scenario=np.nan), "finite"),
    (lambda r: r["treated_area_proxy"]["a"].update(scenario=True), "numeric"),
    (lambda r: r["treated_area_proxy"]["a"].update(baseline=0), "unknown"),
])
def test_invalid_model_responses(mutate, match):
    """Verify invalid model responses.

    Parameters
    ----------
    mutate : object
        Mutation applied to the otherwise valid test input.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    cfg = config()
    inventory = BMPStrategy(strategy()).generate(1, 7)
    evaluator = create_evaluator(cfg["parameters"], {})
    def bad(inv, rng):
        """Mutate valid evaluator results to exercise contract rejection.

        Parameters
        ----------
        inv : object
            Inv supplied by the fixture or patched caller.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Constructed or selected ``r`` fixture value.
        """
        r = evaluator(inv, rng)
        mutate(r)
        return r
    bad.metric_specs = evaluator.metric_specs
    with pytest.raises(ValueError, match=match):
        evaluate_inventory(inventory, bad, parse_metrics(cfg["metrics"]), 42)


@pytest.mark.parametrize("mutate,match", [
    (lambda i: i.update(bmp_count=2), "bmp_count"),
    (lambda i: i["placements"][0]["design"]["treated"][0].update(fraction=1.01), "fraction"),
    (lambda i: i.update(total_cost_usd=0), "unknown total"),
    (lambda i: i["placements"][0].update(placement_id=2), "placement_id"),
])
def test_invalid_inventory(mutate, match):
    """Verify invalid inventory.

    Parameters
    ----------
    mutate : object
        Mutation applied to the otherwise valid test input.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    inventory = BMPStrategy(strategy()).generate(1, 7)
    mutate(inventory)
    with pytest.raises(ValueError, match=match):
        validate_inventory(inventory)


def test_saved_evaluation_and_summary(files, tmp_path):
    """Evaluate saved inventories reproducibly and retain their checked identity.

    Parameters
    ----------
    files : tuple
        Evaluation configuration and completed physical inventory directory.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    cfg, root = files
    first, second = (tmp_path / name for name in ("eval1", "eval2"))
    for output in (first, second):
        stream_ensemble(root, cfg, output, source_kind="inventory", retention="detailed")
    manifest, summary, _ = load_streaming_summary(first)
    assert manifest["status"] == "complete" and manifest["completed_evaluations"] == 3
    rows = list(iter_retained_evaluations(first))
    assert rows == list(iter_retained_evaluations(second))
    values = []
    for row in rows:
        source = root / f"inventory_{row['realization_id']}.json"
        assert row["inventory_sha256"] == sha256(source.read_bytes()).hexdigest()
        values.append(row["values"]["recharge_volume"]["basin"]["change"])
    assert summary["metrics"]["recharge_volume"]["basin"]["change"]["mean"] == pytest.approx(np.mean(values))
    assert summary["total_cost_usd"]["unknown"] == 3
    with pytest.raises(ValueError, match="new or empty|resume"):
        stream_ensemble(root, cfg, first, source_kind="inventory")
    with pytest.raises(ValueError, match="overlap"):
        stream_ensemble(root, cfg, root / "new", source_kind="inventory")


@pytest.mark.parametrize("change,match", [
    ("inventory", "hash mismatch"), ("strategy", "strategy hash"), ("incomplete", "complete physical"),
    ("missing_hashes", "regenerate"), ("extra", "file set"),
])
def test_bad_source_rejected_before_output(files, tmp_path, change, match):
    """Verify bad source rejected before output.

    Parameters
    ----------
    files : object
        Files supplied by the fixture or patched caller.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    change : str
        Input change or paired environmental change exercised by the test.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    cfg, root = files
    manifest = root / "run_manifest.json"
    if change == "inventory":
        with (root / "inventory_1.json").open("a") as f: f.write(" ")
    elif change == "strategy":
        with (root / "strategy.yaml").open("a") as f: f.write(" ")
    elif change == "extra":
        (root / "inventory_4.json").write_text("{}")
    else:
        data = json.loads(manifest.read_text())
        if change == "incomplete": data["status"] = "incomplete"
        else: del data["inventory_sha256"]
        manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        stream_ensemble(root, cfg, tmp_path / "eval", source_kind="inventory")
    assert not (tmp_path / "eval").exists()


def test_asset_mutation_leaves_incomplete_manifest(files, tmp_path, monkeypatch):
    """Verify asset mutation leaves incomplete manifest.

    Parameters
    ----------
    files : object
        Files supplied by the fixture or patched caller.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    cfg_path, root = files
    asset = tmp_path / "asset.txt"
    asset.write_text("original")
    # A real temporary module allows factory-file provenance to be checked.
    (tmp_path / "changing_model.py").write_text("""
def factory(parameters, input_files):
    def evaluate(inv, rng):
        input_files['asset'].write_text('changed')
        return {'metric': {'loc': {'scenario': 1}}}
    evaluate.metric_specs = [{'name': 'metric', 'unit': '1', 'spatial_support': 'site',
                              'location_ids': ['loc'], 'temporal_support': 'snapshot'}]
    return evaluate
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg = config()
    cfg.update(factory="changing_model:factory", input_files={"asset": "asset.txt"}, parameters={},
               metrics=[{"name": "metric", "unit": "1", "spatial_support": "site", "location_ids": ["loc"], "temporal_support": "snapshot"}])
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="changed during"):
            stream_ensemble(root, cfg_path, tmp_path / "eval", source_kind="inventory")
        assert not (tmp_path / "eval/run_manifest.json").exists()
    finally:
        sys.modules.pop("changing_model", None)


def test_evaluator_import_independent_of_scientific_formulation_and_generator():
    """Keep the single-inventory evaluation contract independent of science code."""
    import basin_bmp_sim
    env = dict(os.environ, PYTHONPATH=str(Path(basin_bmp_sim.__file__).resolve().parents[1]))
    code = ("import sys; from basin_bmp_sim.execution.evaluation import evaluate_inventory; "
            "assert not any(m.startswith(('basin_bmp_sim.science', 'basin_bmp_sim.bmp_generation', 'basin_bmp_sim.config.annual')) for m in sys.modules)")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize("mutate,match", [
    (lambda m: m.append(deepcopy(m[0])), "Duplicate metric"),
    (lambda m: m[0].update(location_ids=["basin", "basin"]), "Duplicate metric"),
    (lambda m: m[0].update(location_ids=[]), "nonempty"),
    (lambda m: m[0].update(paired_baseline="true"), "boolean"),
    (lambda m: m[0].update(unit=""), "nonempty string"),
])
def test_invalid_metric_declaration(mutate, match):
    """Verify invalid metric declaration.

    Parameters
    ----------
    mutate : object
        Mutation applied to the otherwise valid test input.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    metrics = config()["metrics"]
    mutate(metrics)
    with pytest.raises(ValueError, match=match):
        parse_metrics(metrics)


def test_empty_inventory_is_a_valid_zero_intervention_scenario():
    """Verify empty inventory is a valid zero intervention scenario."""
    cfg = strategy()
    cfg["max_placements"] = 0
    inv = BMPStrategy(cfg).generate(1, 7)
    settings = config()
    result = evaluate_inventory(inv, create_evaluator(settings["parameters"], {}),
                                parse_metrics(settings["metrics"]), 10)
    assert result["bmp_count"] == 0 and result["total_cost_usd"] == 0
    assert result["values"]["recharge_volume"]["basin"]["change"] == 0


def test_generation_detects_changed_export_before_completion(tmp_path, monkeypatch):
    """Verify generation detects changed export before completion.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    source = tmp_path / "strategy.yaml"
    source.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    output = tmp_path / "inventories"
    original = BMPStrategy.generate
    def mutate_previous(self, realization_id, seed):
        """Corrupt an earlier inventory while generating the next realization.

        Parameters
        ----------
        self : BMPStrategy
            Strategy instance whose generation method is temporarily patched.
        realization_id : int
            Identifier of the physical or scientific realization.
        seed : int
            Seed selecting the reproducible random sequence.

        Returns
        -------
        object
            Result of the fixture call to ``original``.
        """
        if realization_id == 2:
            (output / "inventory_1.json").write_text("{}")
        return original(self, realization_id, seed)
    monkeypatch.setattr(BMPStrategy, "generate", mutate_previous)
    with pytest.raises(ValueError, match="Exported inventory files changed"):
        generate_inventories(source, output)
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "incomplete"
