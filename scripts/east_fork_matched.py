"""Run paired East Fork controls on identical crop hosts with common pricing."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
import logging
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.common.random_streams import experiment_evaluation_seed
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config
from basin_bmp_sim.config.strategy import resolve_strategy
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs

LOGGER = logging.getLogger(__name__)
CODES = (329, 340, 590)
CASES = ("statistical", "plet_rusle")
EXAMPLE = Path("examples/east_fork")
BASE_SEED = 901


def quantile_mean(row):
    """Integrate the example's piecewise linear quantile function exactly.

    Parameters
    ----------
    row : mapping
        One stochastic component with endpoints and optional pNN ordinates.

    Returns
    -------
    float
        Expected rate in the original units.
    """
    points = [(0., float(row["min"])), (1., float(row["max"]))]
    for k, v in row.items():
        if k.startswith("p") and k[1:].isdigit() and v not in (None, ""):
            points.append((int(k[1:]) / 100., float(v)))
    points.sort()
    if (not all(isfinite(v) for _, v in points)
            or any(u >= v or a > b for (u, a), (v, b) in zip(points, points[1:]))):
        raise ValueError("Expected ordered percentile inputs")
    return fsum((v - u) * (a + b) / 2 for (u, a), (v, b) in zip(points, points[1:]))


def paired_inventories(count):
    """Generate the three practice alternatives with exactly the same host draws.

    Parameters
    ----------
    count : int
        Number of independent ten-site draws per alternative.

    Returns
    -------
    list of dict
        Physical inventories, keyed by the shared realization ID and single CPS.
    """
    folder = EXAMPLE / "statistical/stochastic"
    strategy = read_config(EXAMPLE / "statistical/deterministic/strategies/cover_10.yaml")
    # Use the actual three-practice eligibility table, then restrict to one CPS.
    study = read_config(folder / "study.yaml")
    strategy["parcel_source"] = study["strategy_defaults"]["parcel_source"]
    strategy["cost_table"] = "bmp_cost.csv"
    strategy["practices"] = [{"cps": code, "weight": 1} for code in CODES]
    strategy["n_realizations"] = count
    resolved = resolve_strategy(strategy, folder)
    rows = []
    hosts = {}
    for practice in resolved["practices"]:
        price = fsum(quantile_mean(c["statistics"]) for c in practice["cost_components"]
                     if c["unit"] == "usd/ha")
        if price <= 0 or any(c["unit"] != "usd/ha" for c in practice["cost_components"]):
            raise ValueError("Expected positive area-based practice costs")
        spec = dict(practice, cost_components=[dict(unit="usd/ha", statistics={"value": price})])
        parcels = [dict(p, eligible_cps=[practice["cps"]] if p["eligible_cps"] else [])
                   for p in resolved["parcels"]]
        if any(p["eligible_cps"] and set(p["eligible_cps"]) != set(CODES) for p in resolved["parcels"]):
            raise ValueError("The matched experiment requires shared eligibility")
        generator = BMPStrategy(dict(resolved, practices=[spec], parcels=parcels))
        for index in range(1, count + 1):
            inventory = generator.generate(index, generator.worker_seed(index))
            pids = [p["pid"] for p in inventory["placements"]]
            if len(pids) != 10 or len(set(pids)) != 10 or hosts.setdefault(index, pids) != pids:
                raise ValueError("Alternative did not use the same ten unique hosts")
            rows.append(inventory)
    return rows


def _prepare(model, mode):
    """Resolve one annual input package and disable failure for both controls.

    Parameters
    ----------
    model : str
        Annual formulation name.
    mode : str
        Deterministic or stochastic example directory.

    Returns
    -------
    tuple
        Loaded configuration and scientific snapshot.
    """
    path = (EXAMPLE / model / mode / "formulation.yaml").resolve()
    cfg = normalize_config(read_config(path))
    resolve_config_paths(cfg, path)
    cfg["bmp_fail_rate"] = 0.
    validate_config(cfg)
    prepared = PreparedAnnualInputs.from_loaded(cfg, load_and_validate_all(cfg, LOGGER), LOGGER)
    return cfg, prepared


def _case_inputs(model):
    """Prepare paired cases and a separate statistical load-variation control.

    Parameters
    ----------
    model : str
        Selected annual formulation.

    Returns
    -------
    list
        Named configurations with prepared annual inputs.
    """
    fixed_cfg, fixed = _prepare(model, "deterministic")
    varied_cfg, varied = _prepare(model, "stochastic")
    cases = [("fixed", fixed_cfg, fixed), ("variable", varied_cfg, varied)]
    if model == "statistical":
        if (fixed.parcel_ids != varied.parcel_ids or fixed.pollutants != varied.pollutants
                or not varied.pollutant_load_rate_is_aggregate):
            raise ValueError("The aggregate statistical input domains must be aligned")
        rates = varied.pollutant_load_rate_stats
        means = tuple(tuple({"value": quantile_mean(row)} for row in parcel) for parcel in rates)
        cases.extend([
            ("mean_loads", fixed_cfg, replace(fixed, pollutant_load_rate_stats=means)),
            ("vary_loads_only", fixed_cfg, replace(fixed, pollutant_load_rate_stats=rates)),
        ])
    return cases


def run_model(model, inventories, output):
    """Evaluate one coupled inventory set and write scalar source and response data.

    Parameters
    ----------
    model : str
        Bundled annual formulation.
    inventories : list of dict
        Fixed designs for all single-practice alternatives.
    output : pathlib.Path
        Directory for the CSV records.
    """
    cases = _case_inputs(model)
    baselines = {}
    with (output / f"{model}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for inventory in inventories:
            rid = inventory["realization_id"]
            seed = experiment_evaluation_seed(BASE_SEED, 1, rid, 1)
            placements = inventory["placements"]
            ids = [p["pid"] for p in placements]
            area = fsum(p["design"]["cost_quantity_ha"] for p in placements)
            code = placements[0]["cps"]
            if len(set(ids)) != 10 or len(ids) != 10 or any(p["cps"] != code for p in placements):
                raise ValueError("Expected ten distinct hosts for one practice")
            digest = sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
            for name, cfg, prepared in cases:
                values = evaluate_annual_inventory(
                    cfg, prepared, inventory, np.random.default_rng(seed), LOGGER,
                    feedlot_practice_codes=[313],
                )
                row = dict(model=model, case=name, strategy=str(code), inventory_id=rid,
                           parameter_set_id=1, replicate_id=1, seed=seed, inventory_sha256=digest,
                           host_ids="|".join(ids), placements=len(ids), unique_area_ha=area,
                           placement_area_ha=area, cost_usd=inventory["total_cost_usd"])
                for pol in ("TN", "TP", "TSS"):
                    value = values[pol + "_export"]["1"]
                    reference = baselines.setdefault((rid, name, pol), value["baseline"])
                    if not isclose(reference, value["baseline"], abs_tol=1e-8, rel_tol=1e-12):
                        raise ValueError("Changing the intervention changed the paired baseline")
                    row[pol + "_baseline"] = value["baseline"]
                    row[pol + "_scenario"] = value["scenario"]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()


def main():
    """Run the matched examples from a checkout with its own annual code installed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pairs", type=int, default=24)
    source.add_argument("--replay", type=Path, help="Use saved inventories from the corrected checkout.")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    output = args.output
    inventories = (json.loads(args.replay.read_text(encoding="utf-8")) if args.replay
                   else paired_inventories(args.pairs))
    output.mkdir(parents=True, exist_ok=False)
    (output / "inventories.json").write_text(json.dumps(inventories, indent=2), encoding="utf-8")
    for model in CASES:
        run_model(model, inventories, output)


if __name__ == "__main__":
    main()
