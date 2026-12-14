"""Check field eligibility, connectivity and every selected East Fork placement."""
from collections import Counter
from contextlib import closing
import math
from pathlib import Path
import sqlite3

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.strategy import resolve_strategy
from basin_bmp_sim.config.study import prepare_study


ROOT = Path(__file__).resolve().parents[1] / "examples/east_fork"


@pytest.mark.parametrize("model", ["plet_rusle", "statistical"])
@pytest.mark.parametrize("mode", ["deterministic", "stochastic"])
def test_east_fork_field_hosts_and_treated_areas(model, mode, tmp_path):
    """Retain the full source network and verify crop-only field placement.

    Parameters
    ----------
    model : str
        East Fork annual formulation directory.
    mode : str
        Fixed or stochastic input directory.
    tmp_path : pathlib.Path
        Isolated location for study preflight.
    """
    folder = ROOT / model / mode
    reference = ROOT / "plet_rusle" / mode / "parcels.gpkg"
    with closing(sqlite3.connect(reference.as_uri() + "?mode=ro", uri=True)) as db:
        land = dict(db.execute("SELECT CAST(pid AS TEXT), value FROM input_land_cover"))
        links = dict(db.execute("SELECT CAST(pid AS TEXT), CAST(pid_down AS TEXT) FROM parcel_down"))
    assert Counter(land.values()) == {"cropland": 2435, "forest": 28, "pastureland": 76, "urban": 24}
    assert len(links) == 2512
    with closing(sqlite3.connect((folder / "animal_operations.gpkg").as_uri() + "?mode=ro", uri=True)) as db:
        hosts = {row[0] for row in db.execute("SELECT CAST(pid AS TEXT) FROM afo_operations")}
    assert hosts == {"1", "3"}
    eligible = {pid for pid, value in land.items() if value == "cropland"} - hosts
    assert len(eligible) == 2433

    plan = prepare_study(folder / "study.yaml", tmp_path / "proposed")[2]
    experiment = yaml.safe_load((folder / "evaluation.yaml").read_text(encoding="utf-8"))["experiment"]
    placements = 0
    for entry in plan["strategies"]:
        source = Path(entry["strategy"])
        raw = yaml.safe_load(entry.get("inline_strategy") or source.read_text(encoding="utf-8"))
        assert "eligibility_table" in raw["parcel_source"]
        resolved = resolve_strategy(raw, source.parent)
        codes = {p["cps"] for p in resolved["practices"]}
        assert codes in ({340}, {329, 340, 590})
        parcels = {r["pid"]: r for r in resolved["parcels"]}
        assert parcels.keys() == land.keys()
        assert {pid: r["downstream_pid"] for pid, r in parcels.items() if r["downstream_pid"]} == links
        for pid, row in parcels.items():
            assert set(row["eligible_cps"]) == (codes if pid in eligible else set())
        assert math.fsum(parcels[pid]["area_ha"] for pid in eligible) == pytest.approx(48017.37, abs=.01)

        strategy = BMPStrategy(resolved)
        for rid in experiment.get("inventory_ids", range(1, strategy.n_realizations + 1)):
            inventory = strategy.generate(rid, strategy.worker_seed(rid))
            assert inventory["bmp_count"] == resolved["max_placements"]
            placements += inventory["bmp_count"]
            for placement in inventory["placements"]:
                pid, design = placement["pid"], placement["design"]
                assert pid in eligible and placement["cps"] in codes
                assert design["treated"] == [{"pid": pid, "fraction": 1.}]
                assert design["cost_quantity_ha"] == pytest.approx(parcels[pid]["area_ha"])
    assert placements == (60 if model == "plet_rusle" else 90 if mode == "deterministic" else 70000)
