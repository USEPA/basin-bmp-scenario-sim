"""Compare two complete East Fork revisions using paired simulation coordinates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path

import numpy as np

from basin_bmp_sim.common.random_streams import experiment_evaluation_seed
from scripts.east_fork_matched import BASE_SEED, CODES
from scripts.east_fork_studies import POLLUTANTS, STUDIES, footprint
from scripts.east_fork_uncertainty import interval

MATCHED = {"statistical": ("fixed", "variable", "mean_loads", "vary_loads_only"),
           "plet_rusle": ("fixed", "variable")}
AXES = ("inventory_id", "parameter_set_id", "replicate_id")
PHYSICAL = ("placements", "unique_area_ha", "placement_area_ha", "cost_usd")
RANKS = ("TN_reduction", "target_estimate", "joint_estimate")


def grid(rows, shape):
    """Require complete one-based axes, aligned seeds and invariant physical designs.

    Parameters
    ----------
    rows : list of dict
        CSV records from one model, case and strategy.
    shape : tuple
        Expected counts of inventories, parameter sets and conditional replicates.

    Returns
    -------
    list of dict
        Fully crossed records in canonical order.
    """
    cells = {}
    designs = {}
    for row in rows:
        key = tuple(int(row[k]) for k in AXES)
        i, j, k = key
        identity = tuple(row[x] for x in ("inventory_sha256", "host_ids", *PHYSICAL))
        if key in cells or designs.setdefault(i, identity) != identity:
            raise ValueError("Duplicate simulation coordinate or inconsistent inventory")
        if int(row["seed"]) != experiment_evaluation_seed(BASE_SEED, j, i, k):
            raise ValueError("Evaluation seeds are misaligned")
        cells[key] = row
    expected = list(product(*(range(1, count + 1) for count in shape)))
    if not expected or cells.keys() != set(expected):
        raise ValueError("Incomplete or unexpected evaluation grid")
    return [cells[key] for key in expected]


def summarize(rows, shape, target, budget):
    """Summarize an equally weighted verified grid in native annual units.

    Parameters
    ----------
    rows : list of dict
        Ordered simulation records.
    shape : tuple
        Three axis lengths in canonical order.
    target : float
        Minimum delivered TN reduction in kg per year.
    budget : float
        Inclusive comparison budget in US dollars.

    Returns
    -------
    tuple
        Descriptive measures and paired decision indicators.
    """
    metrics = {}
    for key in PHYSICAL:
        values = np.array([float(row[key]) for row in rows]).reshape(shape)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("All costs and footprints must be known and nonnegative")
        metrics[key] = values[:, 0, 0].mean()
    for pol in POLLUTANTS:
        pair = np.array([[row[pol + "_baseline"], row[pol + "_scenario"]] for row in rows],
                        dtype=float)
        if not np.isfinite(pair).all():
            raise ValueError("Missing or invalid annual export")
        reduction = pair[:, 0] - pair[:, 1]
        metrics[pol + "_baseline"] = pair[:, 0].mean()
        metrics[pol + "_scenario"] = pair[:, 1].mean()
        metrics[pol + "_reduction"] = reduction.mean()
        metrics[pol + "_reduction_sd"] = reduction.std(ddof=1) if len(pair) > 1 else None
        if pol == "TN":
            hits = (reduction >= target).reshape(shape)
    within = np.array([float(row["cost_usd"]) <= budget for row in rows]).reshape(shape)
    events = {"target": hits, "affordable": within, "joint": hits & within}
    for event, indicators in events.items():
        metrics[event + "_hits"] = int(indicators.sum())
        metrics.update({event + "_" + k: v for k, v in interval(indicators).items()})
    return metrics, events


def _read(path):
    """Group a scalar export by model, case and strategy without coercing 64-bit seeds.

    Parameters
    ----------
    path : pathlib.Path
        CSV export with simulation coordinates.

    Returns
    -------
    dict
        Groups of rows as strings.
    """
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[(row["model"], row["case"], row["strategy"])].append(row)
    return groups


def _matched(root):
    """Check all matched alternatives against their saved physical inventories.

    Parameters
    ----------
    root : pathlib.Path
        Matched experiment output directory.

    Returns
    -------
    tuple
        Ordered cases for each strategy and the shared grid dimensions.
    """
    inventories = json.loads((root / "inventories.json").read_text(encoding="utf-8"))
    shape = (len(inventories) // len(CODES), 1, 1)
    designs, hosts = {}, {}
    for inv in inventories:
        i = inv["realization_id"]
        codes = {p["cps"] for p in inv["placements"]}
        if len(codes) != 1 or not codes.issubset(CODES):
            raise ValueError("Expected one matched practice")
        code = str(codes.pop())
        fields = footprint(inv)
        common = (fields["host_ids"], fields["unique_area_ha"])
        if (fields["placements"] != 10 or len(common[0].split("|")) != 10
                or hosts.setdefault(i, common) != common or (i, code) in designs):
            raise ValueError("Unpaired host set or duplicate inventory")
        fields["cost_usd"] = inv["total_cost_usd"]
        fields["inventory_sha256"] = sha256(json.dumps(inv, sort_keys=True).encode()).hexdigest()
        designs[i, code] = {k: str(v) for k, v in fields.items()}
    expected = set(product(range(1, shape[0] + 1), map(str, CODES)))
    if not expected or designs.keys() != expected:
        raise ValueError("Incomplete set of physical alternatives")
    result = {}
    for model, cases in MATCHED.items():
        grouped = _read(root / (model + ".csv"))
        if grouped.keys() != set(product([model], cases, map(str, CODES))):
            raise ValueError("Missing or extra matched alternatives")
        baselines = {}
        for key, records in grouped.items():
            _, case, code = key
            ordered = grid(records, shape)
            for i, row in enumerate(ordered, 1):
                if any(row[k] != v for k, v in designs[i, code].items()):
                    raise ValueError("Payload differs from the replayed inventory")
                for pol in POLLUTANTS:
                    value = float(row[pol + "_baseline"])
                    reference = baselines.setdefault((case, i, pol), value)
                    if not isclose(value, reference, abs_tol=1e-8, rel_tol=1e-12):
                        raise ValueError("Intervention altered its paired no-BMP control")
            result[key] = ordered
    return result, shape


def compare(before, after, shape, *, large=False, matched=False):
    """Compute before, after and paired changes within each decision problem.

    Parameters
    ----------
    before, after : dict
        Aligned model, case and strategy keys mapped to ordered records.
    shape : tuple
        Inventory, parameter and replicate counts.
    large : bool
        Use the larger statistical study thresholds.
    matched : bool
        Require identical physical records across revisions.

    Returns
    -------
    list of dict
        Annual means, decision probabilities, precision and within-case ranks.
    """
    if not before or before.keys() != after.keys():
        raise ValueError("The revisions must cover the same alternatives")
    target, budget = (42000, 600000) if large else (100, 20000)
    output = []
    for key in sorted(before):
        model, case, strategy = key
        left, right = before[key], after[key]
        for old, new in zip(left, right, strict=True):
            aligned = (*AXES, "seed", "inventory_sha256") if matched else (*AXES, "seed", "inventory_seed")
            if any(old[k] != new[k] for k in aligned):
                raise ValueError("Cross-revision pairing failed")
        info = dict(model=model, case=case, strategy=strategy, target_kg_TN_yr=target,
                    budget_usd=budget, inventories=shape[0], parameter_sets=shape[1],
                    replicates=shape[2], evaluations=len(left))
        first, x = summarize(left, shape, target, budget)
        last, y = summarize(right, shape, target, budget)
        change = {k: last[k] - v for k, v in first.items()
                  if k in PHYSICAL or k.endswith(("_baseline", "_scenario", "_reduction", "_hits"))}
        for event in x:
            contrast = interval(y[event].astype(int) - x[event].astype(int))
            change.update({event + "_" + k: v for k, v in contrast.items()})
        for stage, values in (("before", first), ("after", last), ("change", change)):
            output.append(dict(**info, stage=stage, **values))
    groups = defaultdict(list)
    for row in output:
        groups[row["model"], row["case"], row["stage"]].append(row)
    for (model, case, stage), rows in groups.items():
        if stage == "change" or len(rows) == 1:
            continue
        for rank in RANKS:
            for row in rows:
                row[rank + "_rank"] = 1 + sum(other[rank] > row[rank] for other in rows)
    for i in range(0, len(output), 3):
        old, new, delta = output[i:i + 3]
        for rank in RANKS:
            field = rank + "_rank"
            if field in old:
                delta[field] = new[field] - old[field]
    return output


def study_records(root, name):
    """Load the expected strategies and grid of one published design.

    Parameters
    ----------
    root : pathlib.Path
        Folder containing exported records.
    name : str
        Published study identifier.

    Returns
    -------
    dict
        Ordered evaluation records by strategy.
    """
    source, shape, strategies = STUDIES[name]
    groups = _read(root / (name + ".csv"))
    if groups.keys() != {(*source.split("/"), strategy) for strategy in strategies}:
        raise ValueError("Missing or extra strategy in a published study")
    return {key: grid(values, shape) for key, values in groups.items()}


def main():
    """Create paired comparison tables from the two sets of scalar exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=("matched", "studies"))
    args = parser.parse_args()
    tables = {}
    if args.only != "matched":
        rows = []
        for name, (_, shape, _) in STUDIES.items():
            rows.extend(compare(study_records(args.before, name), study_records(args.after, name),
                                shape, large=name == "full"))
        tables["study_comparison.csv"] = rows
    if args.only != "studies":
        before, shape = _matched(args.before / "matched")
        after, other = _matched(args.after / "matched")
        if shape != other:
            raise ValueError("Mismatched numbers of inventories")
        tables["matched_comparison.csv"] = compare(before, after, shape, matched=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
