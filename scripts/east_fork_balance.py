"""Reconcile a matched East Fork inventory and a HUC-scale delivery sensitivity.

Run from the repository root with the annual dependencies installed using
`python -m scripts.east_fork_balance OUTPUT_DIRECTORY`. All inputs except the
temporary sensitivity copy come from the distributed examples.
"""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import logging
from math import fsum, isclose, prod
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from shapely import union_all

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.spatial import _load_domain
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config
from basin_bmp_sim.config.strategy import resolve_strategy
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs

ROOT = Path(__file__).resolve().parents[1] / "examples/east_fork"
LOGGER = logging.getLogger(__name__)
SEED = 1234


def huc_delivery():
    """Calculate the large-watershed PLET ratio for each workbook drainage area.

    Returns
    -------
    dict
        Workbook HUC identifiers mapped to areas and ratios.
    """
    book = ROOT / "plet_rusle/reference/EastFork_plet_inputs.xlsx"
    table = pd.read_excel(book, sheet_name="1. Watershed Land Use", engine="calamine")
    ratios = {}
    for record in table.itertuples():
        huc = str(record.WATERSHED).split()[0]
        acres = float(record.TOTAL)
        if len(huc) != 12 or not huc.isdigit() or huc in ratios or not acres > 200:
            raise ValueError("Expected distinct workbook HUC12s with more than 200 acres")
        # EPA PLET User's Guide (2024), Appendix C, Eq. 23. The branch
        # uses acres, while the area in the power law is square miles.
        mi2 = acres / 640.
        ratio = .417662 * mi2 ** (-.134958) - .127097
        if not 0 < ratio < 1:
            raise ValueError(f"Unsupported delivery ratio for {huc}")
        ratios[huc] = dict(huc_id=huc, workbook_acres=acres, drainage_mi2=mi2,
                           delivery_ratio=ratio)
    if len(ratios) != 18:
        raise ValueError("Expected the 18 East Fork workbook drainage areas")
    return ratios


def sensitivity_copy(source, destination, ratios):
    """Apply each drainage ratio only to sheet and rill erosion in a scratch copy.

    Parameters
    ----------
    source : pathlib.Path
        Unmodified PLET parcel GeoPackage with unit delivery.
    destination : pathlib.Path
        New temporary parcel GeoPackage.
    ratios : dict
        HUC-scale sensitivity records from the workbook.

    Returns
    -------
    dict
        Parcel IDs mapped to the expected internal delivery ratio.
    """
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(source, destination)
    with closing(sqlite3.connect(destination)) as db, db:
        rows = db.execute(
            "SELECT h.pid,h.huc_id,l.value FROM parcel_huc AS h "
            "JOIN input_land_cover AS l ON h.pid=l.pid"
        ).fetchall()
        if (len(rows) != 2563 or len({r[0] for r in rows}) != len(rows)
                or {r[1] for r in rows} != ratios.keys()):
            raise ValueError("East Fork parcel assignments and workbook HUCs differ")
        control = db.execute("SELECT pid,value FROM input_sediment_delivery_ratio").fetchall()
        if control != [(None, 1.)]:
            raise ValueError("Expected one unit-delivery fallback in the example")
        values = {str(pid): ratios[huc]["delivery_ratio"] for pid, huc, cover in rows
                  if cover != "urban"}
        db.executemany("INSERT INTO input_sediment_delivery_ratio (pid,value,units) "
                       "VALUES (?,?,'fraction')", values.items())
    return values


def cover_inventory():
    """Generate the first eligible inventory once for every matched evaluation.

    Returns
    -------
    dict
        Twenty cover crops with deterministic dimensions and prices.
    """
    path = ROOT / "statistical/deterministic/strategies/cover_20.yaml"
    strategy = BMPStrategy(resolve_strategy(read_config(path), path.parent))
    return strategy.generate(1, strategy.worker_seed(1))


def _check(actual, expected, label):
    """Check annual mass closure with a small allowance for summation order.

    Parameters
    ----------
    actual : float
        Reported mass in kg/yr.
    expected : float
        Independently summed or calculated mass in kg/yr.
    label : str
        Balance being checked.
    """
    if not isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-7):
        raise ValueError(f"{label} differs, got {actual} and expected {expected}")


def _sediment(parameters, areas, operations, expected_sdr):
    """Reconstruct source masses after removing occupied feedlot area.

    Parameters
    ----------
    parameters : list of dict
        Realized PLET diagnostic rows for the original parcel states.
    areas : dict
        Clipped host hectares by parcel ID.
    operations : list of dict
        Illustrative animal operations with physical footprints.
    expected_sdr : dict
        Parcel-specific HUC ratio overrides. Omitted entries use unit delivery.

    Returns
    -------
    dict
        Pairs of gross and delivered background masses in kg/yr by pollutant.
        TN and TP values here are exclusively sediment-bound.
    """
    field = areas.copy()
    for op in operations:
        field[str(op["pid"])] -= float(op["feedlot_area_ha"])
    masses = defaultdict(list)
    for row in parameters:
        pid = row["pid"]
        _check(row.get("initial_sdr", 1.), expected_sdr.get(pid, 1.), f"internal delivery on {pid}")
        if row.get("initial_r") is None:
            _check(row["initial_sediment_load_rate_kg_ha_yr"], 0., "non-RUSLE sediment")
            continue
        # Independent conversion from short tons/acre to kg/ha.
        gross = prod(row["initial_" + k] for k in ("r", "k", "ls", "c", "p"))
        gross *= 907.18474 / .40468564224 * row["initial_sediment_multiplier"]
        delivered = gross * expected_sdr.get(pid, 1.)
        _check(row["initial_sediment_load_rate_kg_ha_yr"], delivered, f"sediment on {pid}")
        for pol in ("TN", "TP", "TSS"):
            label = pol.lower()
            fraction = 1.
            if pol in ("TN", "TP"):
                soil_pct = row["initial_sediment_n_pct" if pol == "TN" else "initial_sediment_p_pct"]
                fraction = soil_pct * row["initial_enrichment_ratio"] / 100.
            scale = field[pid] * fraction * row["initial_load_multiplier_" + label]
            masses[pol].append((gross * scale, delivered * scale))
    return {pol: tuple(map(fsum, zip(*pairs))) for pol, pairs in masses.items()}


def summarize(values, tables, areas, operations, fractions, expected_sdr):
    """Verify baseline, removal and final outlet mass for the matched controls.

    Parameters
    ----------
    values : dict
        Paired model outputs at the example's single outlet.
    tables : dict
        Diagnostics from the same evaluation as the export metrics.
    areas : dict
        Clipped host hectares by string parcel ID.
    operations : list of dict
        Feedlot footprints for the PLET erosion calculation.
    fractions : dict or None
        Statistical pathway splits, or None for PLET.
    expected_sdr : dict
        Internal ratio overrides for the area sensitivity.

    Returns
    -------
    list of dict
        Baseline components, treatment and outlet exports by pollutant.
    """
    parameters = tables.get("load_parameters", [])
    sediment = _sediment(parameters, areas, operations, expected_sdr)
    parcels = tables["parcels"]
    if len(areas) != 2563 or {r["pid"] for r in parcels} != areas.keys():
        raise ValueError("Incomplete modeled parcel domain")
    rows = []
    for pol in ("TN", "TP", "TSS"):
        key = pol.lower()
        outlet = values[pol + "_export"]["1"]
        direct, manure = (fsum(r[f"baseline_{source}_surface_kg_yr"]
                               for r in tables["afo_load_components"] if r["pollutant"] == pol)
                          for source in ("direct_feedlot", "manure_field"))
        baseline, final = (fsum(areas[r["pid"]] * r[f"{stage}_load_rate_{pol}_kg_ha_yr"]
                                for r in parcels) for stage in ("baseline", "final"))
        removed = fsum(r[f"direct_bmp_removed_{pol}_kg_yr"] for r in tables["bmps"])
        _check(outlet["baseline"], baseline, pol + " baseline")
        _check(outlet["scenario"], final, pol + " final")
        _check(baseline - final, removed, pol + " treatment")
        background = baseline - direct - manure
        if parameters:
            surface, subsurface = (
                fsum(areas[r["pid"]] * r[f"initial_{path}_{key}_load_rate_kg_ha_yr"]
                     for r in parameters) for path in ("surface", "subsurface")
            )
            urban = fsum(areas[r["pid"]] * r[f"initial_surface_{key}_load_rate_kg_ha_yr"]
                         for r in parameters if r["initial_land_cover"] == "urban" and r.get("initial_r") is None)
            surface -= direct + manure
            gross, bound = sediment[pol]
            if pol == "TSS":
                _check(urban + bound, surface, "urban plus eroded sediment")
        else:
            # Aggregate statistical background excludes separate surface AFO sources.
            split = fractions.get(pol, fractions)
            surface = background * split["surface"]
            subsurface = background * fsum(v for k, v in split.items() if k != "surface")
            gross = bound = urban = None
        _check(surface + subsurface, background, pol + " background")
        rows.append(dict(pollutant=pol, background_surface_kg_yr=surface,
                         background_subsurface_kg_yr=subsurface, background_kg_yr=background,
                         direct_feedlot_kg_yr=direct, manure_field_kg_yr=manure,
                         gross_erosion_component_kg_yr=gross, delivered_erosion_component_kg_yr=bound,
                         urban_surface_kg_yr=urban, baseline_export_kg_yr=outlet["baseline"],
                         treatment_kg_yr=removed, scenario_export_kg_yr=outlet["scenario"]))
    return rows


def evaluate_case(folder, inventory, ratios=None):
    """Run one example with its normal inputs or the temporary delivery sensitivity.

    Parameters
    ----------
    folder : pathlib.Path
        Directory containing a distributed formulation.
    inventory : dict
        Same cover-crop placements for all cases.
    ratios : dict or None, optional
        HUC delivery records for PLET, or None to use the unit control.

    Returns
    -------
    list of dict
        Matched source budgets and export metrics in kg/yr.
    """
    path = folder / "formulation.yaml"
    cfg = normalize_config(read_config(path))
    resolve_config_paths(cfg, path)
    with TemporaryDirectory() as work:
        expected = {}
        if ratios is not None:
            if cfg["load_generation"]["mode"] != "plet_rusle":
                raise ValueError("The erosion sensitivity requires PLET/RUSLE")
            copy = Path(work) / "parcels.gpkg"
            expected = sensitivity_copy(folder / "parcels.gpkg", copy, ratios)
            cfg["parcels"] = str(copy)
        validate_config(cfg)
        loaded = load_and_validate_all(cfg, LOGGER)
        domain_ha = union_all(_load_domain(cfg, LOGGER).geometry).area / 10000
        union_ha = union_all(loaded["parcels"].geometry).area / 10000
        data = PreparedAnnualInputs.from_loaded(cfg, loaded, LOGGER)
        if any(v != 1. for pair in data.delivery_coeffs.values() for v in pair.values()):
            raise ValueError("Comparison requires unit field-to-stream and stream-to-outlet factors")
        values, _, diagnostics = evaluate_annual_inventory(
            cfg, data, inventory, np.random.default_rng(SEED), LOGGER,
            feedlot_practice_codes=[313], diagnostics=True,
        )
    areas = dict(zip(map(str, data.parcel_ids), map(float, data.parcel_area_ha)))
    if not isclose(fsum(areas.values()), union_ha, rel_tol=1e-9):
        raise ValueError("Overlapping parcel areas require separate coverage accounting")
    rows = summarize(values, diagnostics["tables"], areas, data.afo_inputs["operations"],
                     cfg.get("pollutant_load_rate_pathway_fractions"), expected)
    return [dict(formulation=folder.parent.name, parameterization=folder.name,
                 delivery="huc_area" if ratios is not None else "unit_control",
                 science_seed=SEED, inventory_seed=inventory["seed"], parcel_count=len(areas),
                 source_ha=union_ha, domain_ha=domain_ha, domain_coverage_pct=100 * union_ha / domain_ha,
                 placements=inventory["bmp_count"], cost_usd=inventory["total_cost_usd"], **row)
            for row in rows]


def main():
    """Write the six matched evaluations and the HUC assumptions to new CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    out = parser.parse_args().output_directory
    out.mkdir(parents=True, exist_ok=False)
    inventory = cover_inventory()
    ratios = huc_delivery()
    rows = []
    for mode in ("deterministic", "stochastic"):
        for model in ("statistical", "plet_rusle"):
            folder = ROOT / model / mode
            rows.extend(evaluate_case(folder, inventory))
            if model == "plet_rusle":
                rows.extend(evaluate_case(folder, inventory, ratios))
    for filename, records in (("source_balance.csv", rows), ("huc_delivery.csv", list(ratios.values()))):
        with (out / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
