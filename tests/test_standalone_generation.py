"""Physical inventories do not need or fabricate a scientific response."""
from copy import deepcopy
import json
import subprocess
import sys

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.execution.generate_inventory import generate_inventories


def strategy():
    """Construct a physical inventory strategy with known eligibility and costs.

    Returns
    -------
    dict
        Fixture mapping containing ``schema_version``, ``base_seed``,
        ``n_realizations``, ``max_placements``, ``practices``, ``parcels``,
        ``deterministic_design``.
    """
    return {
        "schema_version": 1, "base_seed": 42, "n_realizations": 3, "max_placements": 10,
        "practices": [{"cps": 340, "weight": 1, "cost_components": [
            {"unit": "usd/ha", "statistics": {"value": 10}}]},
            {"cps": 412, "weight": 1, "cost_components": [
                {"unit": "usd/m", "statistics": {"value": 2}},
                {"unit": "usd/project", "statistics": {"value": 5}}]}],
        "parcels": [{"pid": "a", "area_ha": 2, "perim_m": 400, "weight": 1, "eligible_cps": [340, 412]},
                    {"pid": "b", "area_ha": 3, "perim_m": 500, "weight": 1, "eligible_cps": [340]},
                    {"pid": "c", "area_ha": 1, "perim_m": 200, "weight": 0, "eligible_cps": [340]}],
        "deterministic_design": True,
    }


def test_reproducible_physical_inventory_and_costs():
    """Verify reproducible physical inventory and costs."""
    prepared = BMPStrategy(strategy())
    seed = next(prepared.worker_seeds())
    result = prepared.generate(1, seed)
    assert result == prepared.generate(1, seed)
    assert result["kind"] == "bmp_inventory"
    assert result["stop_reason"] == "eligibility_exhausted"
    assert result["bmp_count"] == 3
    assert result["total_cost_usd"] == 20 + 30 + 205
    assert {(p["pid"], p["cps"]) for p in result["placements"]} == {("a", 340), ("a", 412), ("b", 340)}
    for p in result["placements"]:
        assert "efficiency" not in p and "recovery_gains" not in p
        assert p["design"]["treated"][0]["pid"] == p["pid"]
    assert len(set(prepared.worker_seeds())) == 3


def test_cost_uncertainty_is_independent_of_physical_inventory_without_budget():
    """Verify cost uncertainty is independent of physical inventory without budget."""
    cfg = strategy()
    cfg["deterministic_design"] = False
    original = BMPStrategy(cfg).generate(1, 7)
    cfg["practices"][0]["cost_components"][0]["statistics"] = {"min": 50, "max": 100}
    revised = BMPStrategy(cfg).generate(1, 7)
    assert [{k:v for k,v in p.items() if k != "cost_usd"} for p in original["placements"]] == [
        {k:v for k,v in p.items() if k != "cost_usd"} for p in revised["placements"]]
    assert original["total_cost_usd"] != revised["total_cost_usd"]


def test_hard_budget_and_missing_costs():
    """Verify hard budget and missing costs."""
    cfg = strategy()
    cfg["practices"] = cfg["practices"][:1]
    cfg["parcels"][0]["eligible_cps"] = [340]
    cfg["parcels"][1]["weight"] = 0
    cfg["budget_usd"] = 19
    result = BMPStrategy(cfg).generate(1, 3)
    assert result["stop_reason"] == "budget_limit" and result["placements"] == []
    cfg["budget_usd"] = 20
    assert BMPStrategy(cfg).generate(1, 3)["total_cost_usd"] == 20
    del cfg["practices"][0]["cost_components"]
    with pytest.raises(ValueError, match="Budget requires"):
        BMPStrategy(cfg)
    del cfg["budget_usd"]
    result = BMPStrategy(cfg).generate(1, 3)
    assert result["total_cost_usd"] is None and result["placements"][0]["cost_usd"] is None


def test_wetland_treats_noneligible_upstream_domain():
    """Verify wetland treats noneligible upstream domain."""
    cfg = strategy()
    cfg["deterministic_design"] = False
    cfg["practices"] = [{"cps": 656, "weight": 1}]
    cfg["parcels"] = [
        {"pid": "host", "area_ha": .1, "perim_m": 100, "weight": 1,
         "eligible_cps": [656], "downstream_pid": None},
        {"pid": "upstream", "area_ha": 100, "perim_m": 1000, "weight": 0,
         "eligible_cps": [], "downstream_pid": "host"},
    ]
    p = BMPStrategy(cfg).generate(1, 12)["placements"][0]
    assert p["design"]["treated"][0] == {"pid": "host", "fraction": 1.0}
    assert p["design"]["treated"][1]["pid"] == "upstream"
    assert 0 < p["design"]["treated"][1]["fraction"] <= 1


@pytest.mark.parametrize("mutate,match", [
    (lambda c: c.update(load_generation="statistical"), "unknown fields"),
    (lambda c: c["parcels"][0].update(eligible_cps=[999]), "unknown eligible"),
    (lambda c: c["parcels"][0].update(area_ha=0), "positive"),
    (lambda c: c["parcels"][0].update(downstream_pid="missing"), "unknown downstream"),
    (lambda c: c["parcels"][0].update(downstream_pid="a"), "cycle"),
    (lambda c: c["parcels"][1].update(pid="a"), "Duplicate parcel"),
    (lambda c: c["practices"][0]["cost_components"][0].update(statistics={"mean": 2}), "needs value"),
    (lambda c: c["practices"][0]["cost_components"][0].update(
        statistics={"min": 0, "max": 10, "sd": 1}), "CPS 340 cost.*sd requires mean"),
    (lambda c: c["practices"][0]["cost_components"][0].update(statistics={"value": -1}), "nonnegative"),
    (lambda c: c["practices"][0]["cost_components"][0].update(unit="usd/m"), "realized design length"),
])
def test_invalid_strategy_rejected(mutate, match):
    """Verify invalid strategy rejected.

    Parameters
    ----------
    mutate : object
        Mutation applied to the otherwise valid test input.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    cfg = strategy()
    mutate(cfg)
    with pytest.raises(ValueError, match=match):
        BMPStrategy(cfg)


def test_file_workflow_and_no_overwrite(tmp_path):
    """Verify file workflow and no overwrite.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    source = tmp_path / "strategy.yaml"
    source.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    output = tmp_path / "run"
    manifest = generate_inventories(source, output)
    info = json.loads(manifest.read_text())
    assert info["status"] == "complete" and info["completed_realizations"] == 3
    assert info["software"]["framework_files"]
    assert (output / "strategy.yaml").read_bytes() == source.read_bytes()
    for i, seed in enumerate(BMPStrategy(strategy()).worker_seeds(), 1):
        assert json.loads((output / f"inventory_{i}.json").read_text()) == BMPStrategy(strategy()).generate(i, seed)
    with pytest.raises(ValueError, match="new or empty"):
        generate_inventories(source, output)
    assert json.loads(manifest.read_text()) == info


def test_failed_export_remains_incomplete(tmp_path, monkeypatch):
    """Verify failed export remains incomplete.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    source = tmp_path / "strategy.yaml"
    source.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    def fail(*args):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        """
        raise ValueError("test failure")
    monkeypatch.setattr(BMPStrategy, "generate", fail)
    with pytest.raises(ValueError, match="test failure"):
        generate_inventories(source, tmp_path / "run")
    assert json.loads((tmp_path / "run/run_manifest.json").read_text())["status"] == "incomplete"


def test_import_does_not_load_scientific_model():
    """Verify import does not load scientific model."""
    code = ("import sys; from basin_bmp_sim.execution.generate_inventory import generate_inventories; "
            "assert not any(m.startswith(('basin_bmp_sim.science', 'basin_bmp_sim.interfaces')) for m in sys.modules)")
    from pathlib import Path
    import os
    import basin_bmp_sim
    env = dict(os.environ, PYTHONPATH=str(Path(basin_bmp_sim.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_custom_practice_can_use_existing_physical_design_family():
    """Verify custom practice can use existing physical design family."""
    cfg = strategy()
    cfg['practices'] = [{'cps': 8001, 'weight': 1, 'design_family': 'grassed',
                         'cost_components': [{'unit': 'usd/m', 'statistics': {'value': 2}}]}]
    for row in cfg['parcels']:
        row['eligible_cps'] = [8001] if row['pid'] == 'a' else []
    result = BMPStrategy(cfg).generate(1, 42)
    assert result['bmp_count'] == 1
    placement = result['placements'][0]
    assert placement['cps'] == 8001 and placement['design']['family'] == 'grassed'
    assert placement['cost_usd'] == 200
    assert placement['design']['treated'] == [{'pid': 'a', 'fraction': .25}]


def test_custom_wetland_design_requires_connectivity():
    """Verify custom wetland design requires connectivity."""
    cfg = strategy()
    cfg['practices'][0]['design_family'] = 'wetland'
    with pytest.raises(ValueError, match='downstream_pid'):
        BMPStrategy(cfg)
    for row in cfg['parcels']:
        row['downstream_pid'] = None
    cfg['parcels'][1]['downstream_pid'] = 'a'
    cfg['deterministic_design'] = False
    result = BMPStrategy(cfg).generate(1, 7)
    assert all(p['design']['family'] == 'wetland' for p in result['placements'] if p['cps'] == 340)


@pytest.mark.parametrize('family', ['custom', None, [], True])
def test_invalid_explicit_design_family(family):
    """Verify invalid explicit design family.

    Parameters
    ----------
    family : None or bool or list or str
        Family selected by the parameterized test.
    """
    cfg = strategy()
    cfg['practices'][0]['design_family'] = family
    with pytest.raises(ValueError, match='design_family'):
        BMPStrategy(cfg)


def test_default_design_family_is_numerically_unchanged_when_explicit():
    """Verify default design family is numerically unchanged when explicit."""
    cfg = strategy()
    cfg['deterministic_design'] = False
    original = BMPStrategy(cfg).generate(1, 7)
    cfg['practices'][0]['design_family'] = 'infield'
    cfg['practices'][1]['design_family'] = 'grassed'
    assert BMPStrategy(cfg).generate(1, 7) == original
