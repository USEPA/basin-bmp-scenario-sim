"""Run the four published East Fork studies and export verified scalar records."""
from __future__ import annotations

import argparse
import csv
from math import fsum, isclose, isfinite
from pathlib import Path
import shutil
import subprocess

import yaml

from basin_bmp_sim.outputs.retained_evaluations import load_retained_stream_results

# Results directory, example directory and expected grid per strategy.
STUDIES = {
    "full": ("statistical/stochastic", (100, 5, 2), ("mixed_100", "mixed_300", "cover_300")),
    "statistical_deterministic": ("statistical/deterministic", (3, 1, 1),
                                  ("up_to_10_placements", "up_to_20_placements")),
    "plet_rusle_deterministic": ("plet_rusle/deterministic", (3, 1, 1), ("cover_20",)),
    "plet_rusle_stochastic": ("plet_rusle/stochastic", (3, 2, 2), ("cover_20",)),
}
POLLUTANTS = ("TN", "TP", "TSS")


def footprint(inventory):
    """Count a full-field host once in the spatial union and once per placement otherwise.

    Parameters
    ----------
    inventory : dict
        Physical inventory from one of the field-only examples.

    Returns
    -------
    dict
        Host identifiers, count and both area totals in hectares.
    """
    areas = {}
    placements = inventory["placements"]
    for placement in placements:
        pid = placement["pid"]
        design = placement["design"]
        area = design["cost_quantity_ha"]
        if (design["family"] != "infield" or not isfinite(area) or area <= 0
                or design["treated"] != [{"pid": pid, "fraction": 1.0}]
                or areas.setdefault(pid, area) != area):
            raise ValueError("Expected consistent whole-field treatment on the host parcel")
    return dict(host_ids="|".join(areas), placements=len(placements),
                unique_area_ha=fsum(areas.values()),
                placement_area_ha=fsum(p["design"]["cost_quantity_ha"] for p in placements))


def extract(directory, study):
    """Check the archived study decisions and flatten one detailed strategy.

    Parameters
    ----------
    directory : pathlib.Path
        A completed strategy directory.
    study : str
        Example study key in STUDIES.

    Returns
    -------
    list of dict
        One scalar row per evaluation, preserving the original accounting.
    """
    results = load_retained_stream_results(directory)
    model, case = STUDIES[study][0].split("/")
    decisions = results.summary["decisions"]
    target, budget = (42000, 600000) if study == "full" else (100, 20000)
    definition = dict(name="nitrogen_reduction", metric="TN_export", location="1",
                      quantity="change", operator="<=", threshold=-target)
    if (results.configuration["targets"] != [definition] or decisions["budget_usd"] != budget
            or not results.inventories):
        raise ValueError("Expected the East Fork targets, budgets and detailed retention")
    rows = []
    footprints = {i: footprint(inv) for i, inv in results.inventories.items()}
    hits = affordable = joint = 0
    for record in results.records:
        i = record["realization_id"]
        inventory = results.inventories[i]
        # Preserve historical sub-cent totals even when the post hoc reader books cents.
        cost = inventory["total_cost_usd"]
        row = dict(model=model, case=case, strategy=directory.name, inventory_id=i,
                   parameter_set_id=record["parameter_set_id"], replicate_id=record["replicate_id"],
                   seed=record["evaluation_seed"], inventory_sha256=record["inventory_sha256"],
                   **footprints[i], cost_usd=cost, inventory_seed=record["inventory_seed"],
                   manifest_sha256=results.manifest_sha256)
        for pol in POLLUTANTS:
            metric = pol + "_export"
            value = record["values"][metric]["1"]
            row[pol + "_baseline"] = value["baseline"]
            row[pol + "_scenario"] = value["scenario"]
            effects = fsum(x["changes"][metric]["1"] for x in record["bmp_impacts"])
            if not isclose(effects, value["scenario"] - value["baseline"], abs_tol=1e-6, rel_tol=1e-10):
                raise ValueError("Ordered BMP impacts do not reconcile with delivered export")
        success = row["TN_baseline"] - row["TN_scenario"] >= target
        hits += success
        affordable += cost <= budget
        joint += success and cost <= budget
        rows.append(row)
    for key, total in (("all_targets", hits), ("within_budget", affordable),
                       ("joint_budget_all_targets", joint)):
        event = decisions[key]
        if event["n"] != len(rows) or event["attained"] != total or event["unknown"]:
            raise ValueError(f"Decision count disagrees with the retained grid for {key}")
    return rows


def run_study(root, name, workers):
    """Stage a self-contained copy and run the published simulation and analysis.

    Parameters
    ----------
    root : pathlib.Path
        New output directory.
    name : str
        Example key in STUDIES.
    workers : int
        Worker count for the large study.
    """
    source = Path("examples/east_fork") / STUDIES[name][0]
    folder = root / ("copy_" + name)
    shutil.copytree(source, folder)
    path = folder / "study.yaml"
    study = yaml.safe_load(path.read_text(encoding="utf-8"))
    execution = study["execution"]
    execution.update(retention="detailed", workers=1)
    if name == "full":
        execution.update(workers=workers, batch_size=10)
    path.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    subprocess.run(["basin-bmp-run", str(path), str(root / name)], check=True)
    subprocess.run(["basin-bmp-report", str(root / name)], check=True)


def main():
    """Run studies in the current checkout or export already completed studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--study", choices=STUDIES, action="append")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    for name in args.study or STUDIES:
        if not args.collect_only:
            run_study(args.root, name, args.workers)
        rows = []
        for strategy in STUDIES[name][2]:
            rows.extend(extract(args.root / name / "runs" / strategy, name))
        with (args.root / (name + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
