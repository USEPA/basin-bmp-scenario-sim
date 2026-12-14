#!/usr/bin/env python3
"""Compare annual evaluator diagnostics with canonical PLET/RUSLE equations.

For each practice, generate a fixed one-BMP inventory on the selected parcel,
evaluate it with the annual scientific evaluator, and compare its initial and
final parcel loads with explicit pathway and BMP mass-accounting calculations.
The diagnostic tables come from the same scientific realization as its metric
values and are written as CSV files for inspection.

Usage
-----
python utils/compare_plet_appendix_c.py --base-config examples/east_fork/plet_rusle/deterministic/formulation.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
from basin_bmp_sim.common.logging import make_logger
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.science.formulations.plet_rusle.diagnostics import calculate_load_diagnostics
from basin_bmp_sim.science.formulations.plet_rusle.pathway_loads import calculate_plet_pathway_load_rates

INCH_OVER_HA_TO_LITERS = 254_000.0


@dataclass
class ScenarioComparison:
    cps: int
    pid: str
    pollutants: List[str]
    area_ha: float
    mass_timestep_years: float
    model_initial: Dict[str, float]
    model_final: Dict[str, float]
    raw_initial: Dict[str, float]
    raw_final: Dict[str, float]
    raw_initial_surface: Dict[str, float]
    raw_initial_subsurface: Dict[str, float]
    model_initial_surface: Dict[str, float]
    model_initial_subsurface: Dict[str, float]
    bmp_baseline_mass_kg: Dict[str, float]
    bmp_treated_baseline_mass_kg: Dict[str, float]
    bmp_removed_mass_kg: Dict[str, float]
    bmp_baseline_load_rate: Dict[str, float]
    bmp_treated_baseline_load_rate: Dict[str, float]
    bmp_removed_load_rate: Dict[str, float]
    bmp_treatment_exposure_fraction: Dict[str, float]
    bmp_realized_efficiency: Dict[str, float]
    bmp_overall_reduction_fraction: Dict[str, float]
    abs_diff_initial: Dict[str, float]
    abs_diff_final: Dict[str, float]
    pct_diff_initial: Dict[str, float]
    pct_diff_final: Dict[str, float]
    pathway_abs_diff_surface: Dict[str, float]
    pathway_abs_diff_subsurface: Dict[str, float]
    debug_inputs: Dict[str, float]
    output_dir: Path


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the PLET reference comparison.

    Returns
    -------
    argparse.Namespace
        Validated argument values for the command-line workflow.
    """
    p = argparse.ArgumentParser(
        description="Model-aligned raw Appendix C audit for plet_rusle using canonical repo pathway equations."
    )
    p.add_argument(
        "--base-config",
        required=True,
        help="Base YAML config to clone for one-BMP test scenarios.",
    )
    p.add_argument(
        "--pid",
        default=None,
        help="Parcel ID to force. Defaults to first real parcel ID.",
    )
    p.add_argument(
        "--out-dir",
        default="examples/east_fork/outputs_plet_appendix_c_model_aligned",
        help="Directory for generated outputs and audit summaries.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Print extra per-scenario diagnostic details.",
    )
    return p.parse_args()


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load the annual model configuration from YAML.

    Parameters
    ----------
    path : Path
        Annual formulation YAML whose top-level setting names are
        normalized.

    Returns
    -------
    dict
        Configuration mapping with lowercase top-level keys.
    """
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return {str(k).lower(): v for k, v in cfg.items()}


def _normalize_pid(value: Any) -> str:
    """Normalize a parcel identifier for matching scientific input rows.

    Parameters
    ----------
    value : object
        Raw parcel ID; finite integral numeric IDs are normalized to integer
        strings.

    Returns
    -------
    str
        Normalized identifier or category suitable for matching and output.
    """
    text = str(value).strip()
    if text == "":
        raise ValueError("PID cannot be empty")
    try:
        num = float(text)
    except ValueError:
        return text
    if np.isfinite(num) and num.is_integer():
        return str(int(num))
    return text


def _safe_token(value: Any) -> str:
    """Replace filename-unsafe characters in an output token.

    Parameters
    ----------
    value : object
        Identifier to embed in a filesystem component after character
        replacement.

    Returns
    -------
    str
        Text retaining alphanumeric characters, hyphens, underscores and
        periods, with other characters replaced by underscores.
    """
    return "".join(
        ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
        for ch in str(value)
    )


def _select_pid(data: Mapping[str, Any], requested_pid: Optional[str]) -> str:
    """Choose a requested or available parcel for the PLET comparison.

    Parameters
    ----------
    data : Mapping[str, Any]
        Prepared annual model inputs and parcel tables.
    requested_pid : Optional[str]
        Parcel identifier selected for the PLET comparison.

    Returns
    -------
    str
        Normalized requested ID, or the first model parcel when no ID was requested.
    """
    parcels = data["parcels"]
    parcel_ids = {_normalize_pid(pid) for pid in parcels["pid"].tolist()}
    if requested_pid is not None:
        pid = _normalize_pid(requested_pid)
        if pid == "*":
            raise ValueError("--pid may not be '*'")
        if pid not in parcel_ids:
            raise ValueError(f"Parcel pid={pid} is not present in the validated parcels input")
        return pid
    if parcels.empty:
        raise ValueError("The validated scientific domain contains no parcels")
    return _normalize_pid(parcels.iloc[0]["pid"])


def _as_float(value: Any, default: float = 0.0) -> float:
    """Convert an input to a non-NaN float or use the supplied fallback.

    Parameters
    ----------
    value : object
        Input to float conversion; None, conversion failures and NaN use the
        fallback.
    default : float
        Fallback numeric value used when the requested source value is
        absent.

    Returns
    -------
    float
        Converted non-NaN value, including infinity if supplied; default for
        absent, invalid or NaN inputs.
    """
    if value is None:
        return default
    try:
        x = float(value)
    except Exception:
        return default
    if math.isnan(x):
        return default
    return x


def _first_present_float(row: Mapping[str, Any], candidates: Sequence[str], default: float = 0.0) -> float:
    """Select the first available numeric field from a realized input row.

    Parameters
    ----------
    row : Mapping[str, Any]
        One scientific input row containing identifiers and numeric
        specifications.
    candidates : Sequence[str]
        Field names inspected in order until one converts to a non-NaN
        float.
    default : float
        Fallback numeric value used when the requested source value is
        absent.

    Returns
    -------
    float
        First successfully converted non-NaN value, or default when no
        candidate qualifies.
    """
    for c in candidates:
        if c in row:
            val = row.get(c)
            try:
                x = float(val)
            except Exception:
                continue
            if not math.isnan(x):
                return x
    return default


def _runtime_concentrations(
    row: Mapping[str, Any],
    pollutants: Sequence[str],
    column_prefix: str,
) -> Dict[str, float]:
    """Read realized pathway concentrations in pollutant order.

    Parameters
    ----------
    row : Mapping[str, Any]
        One scientific input row containing identifiers and numeric
        specifications.
    pollutants : Sequence[str]
        Pollutant identifiers in the scientific response ordering.
    column_prefix : str
        Prefix identifying scientific concentration columns in the realized
        input row.

    Returns
    -------
    dict of str to float
        Realized pathway concentrations indexed by pollutant.
    """
    concentrations: Dict[str, float] = {}
    for pollutant in pollutants:
        if pollutant == "TSS":
            continue
        column = f"{column_prefix}{pollutant.lower()}_mg_l"
        value = row.get(column)
        if value is None or pd.isna(value):
            raise ValueError(f"Missing realized runtime concentration column {column}")
        concentrations[pollutant] = float(value)
    return concentrations


def _single_cps_config(
    base_cfg: Mapping[str, Any],
    cps: int,
) -> Dict[str, Any]:
    """Copy the annual configuration for one isolated practice run.

    Parameters
    ----------
    base_cfg : Mapping[str, Any]
        Base annual model configuration copied for the individual-practice
        run.
    cps : int
        Conservation practice code evaluated in this comparison.

    Returns
    -------
    dict
        Copied scientific configuration restricted to the requested practice.
    """
    cfg = dict(base_cfg)
    cfg["cps"] = [int(cps)]
    cfg["bmp_fail_rate"] = 0.0
    return cfg


def _extract_realized_parameters(
    row: Mapping[str, Any],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Extract hydrologic and erosion coefficients from a realized parcel row.

    Parameters
    ----------
    row : Mapping[str, Any]
        One scientific input row containing identifiers and numeric
        specifications.

    Returns
    -------
    tuple of dict of str to float
        Canonical hydrologic/erosion coefficients and a separate mapping of
        realized inputs retained for diagnostics.
    """
    params: Dict[str, float] = {}

    params["annual_precip_in"] = _first_present_float(row, ["initial_annual_precip_in"], 0.0)
    params["rain_days"] = _first_present_float(row, ["initial_rain_days"], 0.0)
    params["rain_correction_fraction"] = _first_present_float(row, ["initial_rain_correction_fraction"], 1.0)
    params["runoff_day_fraction"] = _first_present_float(row, ["initial_runoff_day_fraction"], 0.0)
    params["ia_ratio"] = _first_present_float(row, ["initial_ia_ratio"], 0.0)
    params["cn"] = _first_present_float(row, ["initial_cn"], 0.0)

    # Canonical resolved infiltration_fraction may or may not be retained, but
    # annual_infiltration_in definitely appears in diagnostics/tests. Keep both.
    params["infiltration_fraction"] = _first_present_float(
        row,
        ["initial_infiltration_fraction", "initial_infiltration_frac"],
        float("nan"),
    )
    params["annual_infiltration_in"] = _first_present_float(
        row,
        ["initial_annual_infiltration_in"],
        float("nan"),
    )

    # Optional multipliers/defaulted parameters used by canonical function.
    params["runoff_multiplier"] = _first_present_float(row, ["initial_runoff_multiplier"], 1.0)
    params["groundwater_multiplier"] = _first_present_float(row, ["initial_groundwater_multiplier"], 1.0)
    params["sediment_multiplier"] = _first_present_float(row, ["initial_sediment_multiplier"], 1.0)
    params["sediment_delivery_multiplier"] = _first_present_float(row, ["initial_sediment_delivery_multiplier"], 1.0)

    params["r"] = _first_present_float(row, ["initial_r"], 0.0)
    params["k"] = _first_present_float(row, ["initial_k"], 0.0)
    params["ls"] = _first_present_float(row, ["initial_ls"], 0.0)
    params["c"] = _first_present_float(row, ["initial_c"], 0.0)
    params["p"] = _first_present_float(row, ["initial_p"], 0.0)
    params["sdr"] = _first_present_float(row, ["initial_sdr"], 1.0)
    params["sediment_n_pct"] = _first_present_float(row, ["initial_sediment_n_pct"], 0.0)
    params["sediment_p_pct"] = _first_present_float(row, ["initial_sediment_p_pct"], 0.0)
    params["enrichment_ratio"] = _first_present_float(row, ["initial_enrichment_ratio"], 1.0)

    debug_inputs = {
        "initial_annual_precip_in": params["annual_precip_in"],
        "initial_rain_days": params["rain_days"],
        "initial_rain_correction_fraction": params["rain_correction_fraction"],
        "initial_runoff_day_fraction": params["runoff_day_fraction"],
        "initial_ia_ratio": params["ia_ratio"],
        "initial_cn": params["cn"],
        "initial_infiltration_fraction": params["infiltration_fraction"],
        "initial_annual_infiltration_in": params["annual_infiltration_in"],
    }

    return params, debug_inputs


def _extract_model_initial_pathways(
    row: Mapping[str, Any],
    pollutants: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Read initial parcel loads for each pollutant and pathway.

    Parameters
    ----------
    row : Mapping[str, Any]
        One scientific input row containing identifiers and numeric
        specifications.
    pollutants : Sequence[str]
        Pollutant identifiers in the scientific response ordering.

    Returns
    -------
    tuple of dict
        Initial surface and subsurface load mappings indexed by pollutant.
    """
    surface: Dict[str, float] = {}
    subsurface: Dict[str, float] = {}

    for pol in pollutants:
        key_lower = pol.lower()
        surface[pol] = _as_float(row.get(f"initial_surface_{key_lower}_load_rate_kg_ha_yr"), 0.0)
        subsurface[pol] = _as_float(row.get(f"initial_subsurface_{key_lower}_load_rate_kg_ha_yr"), 0.0)

    return surface, subsurface


def _parcel_area_ha_from_data(data: Mapping[str, Any], pid: str) -> float:
    """Read the selected parcel area in hectares.

    Parameters
    ----------
    data : Mapping[str, Any]
        Prepared annual model inputs and parcel tables.
    pid : str
        Parcel identifier selected for the PLET comparison.

    Returns
    -------
    float
        Parcel area in hectares.
    """
    parcels_src = data.get("parcels")
    if parcels_src is None:
        raise KeyError("data does not contain 'parcels'")

    match = parcels_src[parcels_src["pid"].astype(str) == str(pid)]
    if match.empty:
        raise RuntimeError(f"Could not find parcel area for pid={pid}")

    area_ha = _as_float(match.iloc[0].get("area_ha"), 0.0)
    if area_ha <= 0.0:
        raise RuntimeError(f"Non-positive area_ha for pid={pid}: {area_ha}")
    return area_ha


def _pct_diff(a: float, b: float) -> float:
    """Calculate absolute percentage discrepancy relative to the model value.

    Parameters
    ----------
    a : float
        Model value whose absolute magnitude supplies the denominator.
    b : float
        Reconstructed reference value compared against the model value.

    Returns
    -------
    float
        Absolute percentage difference, 100 * abs(b - a) / max(abs(a),
        1e-12).
    """
    denom = max(abs(a), 1.0e-12)
    return abs(b - a) / denom * 100.0


def _canonical_raw_pathways(
    params: Mapping[str, float],
    runoff_conc: Mapping[str, float],
    groundwater_conc: Mapping[str, float],
    pollutants: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Calculate canonical pathway loads from realized PLET coefficients.

    Parameters
    ----------
    params : Mapping[str, float]
        Realized hydrologic and erosion coefficients in the canonical
        PLET/RUSLE units.
    runoff_conc : Mapping[str, float]
        Runoff pollutant concentrations in mg/L, keyed by pollutant.
    groundwater_conc : Mapping[str, float]
        Groundwater pollutant concentrations in mg/L, keyed by pollutant.
    pollutants : Sequence[str]
        Pollutant identifiers in the scientific response ordering.

    Returns
    -------
    tuple of dict of str to float
        Surface and subsurface pollutant load rates in kg/ha/year, followed
        by hydrologic and concentration diagnostics.
    """
    loads = calculate_plet_pathway_load_rates(
        params,
        runoff_conc,
        groundwater_conc,
        list(pollutants),
    )

    diagnostics = calculate_load_diagnostics(params)

    surface: Dict[str, float] = {}
    subsurface: Dict[str, float] = {}
    for idx, pol in enumerate(pollutants):
        surface[pol] = float(loads[idx, 0])
        subsurface[pol] = float(loads[idx, 1])

    debug = {
        "annual_runoff_in": diagnostics.get("annual_runoff_in", float("nan")),
        "annual_infiltration_in": diagnostics.get("annual_infiltration_in", float("nan")),
        "runoff_l_ha": diagnostics.get("annual_runoff_in", 0.0) * INCH_OVER_HA_TO_LITERS,
        "infiltration_l_ha": diagnostics.get("annual_infiltration_in", 0.0) * INCH_OVER_HA_TO_LITERS,
        "tss_kg_ha": diagnostics.get("sediment_load_rate_kg_ha_yr", float("nan")),
    }

    for pol in pollutants:
        if pol == "TSS":
            continue
        debug[f"{pol}_runoff_conc_mg_l"] = _as_float(runoff_conc.get(pol), 0.0)
        debug[f"{pol}_groundwater_conc_mg_l"] = _as_float(groundwater_conc.get(pol), 0.0)
        debug[f"{pol}_surface_kg_ha"] = surface[pol]
        debug[f"{pol}_subsurface_kg_ha"] = subsurface[pol]

    return surface, subsurface, debug


def _run_one_cps(
    base_cfg: Dict[str, Any],
    cps: int,
    pid: str,
    root_out: Path,
    debug: bool = False,
) -> ScenarioComparison:
    """Run one practice and compare realized loads with canonical PLET equations.

    Parameters
    ----------
    base_cfg : Dict[str, Any]
        Base annual model configuration copied for the individual-practice
        run.
    cps : int
        Conservation practice code evaluated in this comparison.
    pid : str
        Parcel identifier selected for the PLET comparison.
    root_out : Path
        Output directory for the isolated annual comparison run.
    debug : bool
        Whether to enable detailed model diagnostics during the comparison.

    Returns
    -------
    ScenarioComparison
        Realized model/reference loads, BMP mass accounting, discrepancy
        diagnostics and the scenario output directory.
    """
    scenario_out = root_out / f"pid_{_safe_token(pid)}" / f"cps_{int(cps)}"
    scenario_out.mkdir(parents=True, exist_ok=True)

    cfg = _single_cps_config(base_cfg, cps)

    logger, _ = make_logger(scenario_out, verbose=False, console=False)
    data = load_and_validate_all(cfg, logger)

    if (
        str(data.get("load_generation", {}).get("mode", "")).strip().lower()
        != "plet_rusle"
    ):
        raise ValueError("This comparison requires load_generation.mode = 'plet_rusle'.")

    prepared = PreparedAnnualInputs.from_loaded(cfg, data, logger)
    parcels = []
    for _, row in data["parcels"].iterrows():
        parcel_id = _normalize_pid(row["pid"])
        parcels.append({"pid": parcel_id, "area_ha": float(row["area_ha"]),
                        "perim_m": float(row["perim_m"]),
                        "downstream_pid": data["parcel_down_map"].get(parcel_id),
                        "weight": float(parcel_id == str(pid)),
                        "eligible_cps": [int(cps)] if parcel_id == str(pid) else []})
    strategy = BMPStrategy({"schema_version": 1, "base_seed": 42,
                            "n_realizations": 1, "max_placements": 1,
                            "complete_landscape": True, "deterministic_design": True,
                            "practices": [{"cps": int(cps), "weight": 1}], "parcels": parcels})
    inventory = strategy.generate(1, strategy.worker_seed(1))
    _, _, diagnostics = evaluate_annual_inventory(
        cfg, prepared, inventory, np.random.default_rng(42), logger, diagnostics=True,
    )
    tables = {name: pd.DataFrame(rows) for name, rows in diagnostics["tables"].items()}
    for name, table in tables.items():
        table.to_csv(scenario_out / f"{name}.csv", index=False)
    bmps, parcels, lp = (tables[name] for name in ("bmps", "parcels", "load_parameters"))

    if bmps.empty:
        raise RuntimeError(f"No BMP records found for cps={cps}")
    if len(bmps) != 1:
        raise RuntimeError(f"Expected exactly one BMP record for cps={cps}, found {len(bmps)}")

    bmp_row = bmps.iloc[0]
    pid_str = str(pid)

    parcel_row = parcels[parcels["pid"].astype(str) == pid_str]
    load_row = lp[lp["pid"].astype(str) == pid_str]

    if parcel_row.empty:
        raise RuntimeError(f"Parcel pid={pid_str} not found in parcels output for cps={cps}")
    if load_row.empty:
        raise RuntimeError(f"Parcel pid={pid_str} not found in load_parameters output for cps={cps}")

    parcel_row = parcel_row.iloc[0]
    load_row = load_row.iloc[0]

    pollutants = [str(p).upper() for p in data["pollutants"]]

    params, extracted_debug = _extract_realized_parameters(load_row)

    runoff_conc = _runtime_concentrations(
        load_row, pollutants, "initial_concentration_"
    )
    groundwater_conc = _runtime_concentrations(
        load_row, pollutants, "initial_groundwater_concentration_"
    )

    raw_initial_surface, raw_initial_subsurface, baseline_debug = _canonical_raw_pathways(
        params,
        runoff_conc,
        groundwater_conc,
        pollutants,
    )
    raw_initial = {
        pol: raw_initial_surface[pol] + raw_initial_subsurface[pol]
        for pol in pollutants
    }

    model_initial_surface, model_initial_subsurface = _extract_model_initial_pathways(load_row, pollutants)

    area_ha = _parcel_area_ha_from_data(data, pid_str)
    mass_timestep_years = _as_float(bmp_row.get("mass_timestep_years"), 1.0)
    denom = area_ha * mass_timestep_years
    if denom <= 0.0:
        raise RuntimeError(
            f"Non-positive normalization denominator for pid={pid_str}: "
            f"area_ha={area_ha}, mass_timestep_years={mass_timestep_years}"
        )

    bmp_baseline_mass_kg: Dict[str, float] = {}
    bmp_treated_baseline_mass_kg: Dict[str, float] = {}
    bmp_removed_mass_kg: Dict[str, float] = {}
    bmp_baseline_load_rate: Dict[str, float] = {}
    bmp_treated_baseline_load_rate: Dict[str, float] = {}
    bmp_removed_load_rate: Dict[str, float] = {}
    bmp_treatment_exposure_fraction: Dict[str, float] = {}
    bmp_realized_efficiency: Dict[str, float] = {}
    bmp_overall_reduction_fraction: Dict[str, float] = {}
    raw_final: Dict[str, float] = {}

    for pol in pollutants:
        bmp_baseline_mass_kg[pol] = _as_float(bmp_row.get(f"baseline_mass_{pol}_kg"))
        bmp_treated_baseline_mass_kg[pol] = _as_float(bmp_row.get(f"treated_baseline_mass_{pol}_kg"))
        bmp_removed_mass_kg[pol] = _as_float(bmp_row.get(f"removed_mass_{pol}_kg"))

        bmp_baseline_load_rate[pol] = bmp_baseline_mass_kg[pol] / denom
        bmp_treated_baseline_load_rate[pol] = bmp_treated_baseline_mass_kg[pol] / denom
        bmp_removed_load_rate[pol] = bmp_removed_mass_kg[pol] / denom

        bmp_treatment_exposure_fraction[pol] = _as_float(
            bmp_row.get(f"treatment_exposure_fraction_{pol}"), default=float("nan")
        )
        bmp_realized_efficiency[pol] = _as_float(
            bmp_row.get(f"realized_efficiency_{pol}"), default=float("nan")
        )
        bmp_overall_reduction_fraction[pol] = _as_float(
            bmp_row.get(f"overall_reduction_fraction_{pol}"), default=float("nan")
        )

        raw_final[pol] = raw_initial[pol] - bmp_removed_load_rate[pol]

    model_initial = {
        pol: _as_float(parcel_row.get(f"baseline_load_rate_{pol}_kg_ha_yr"))
        for pol in pollutants
    }
    model_final = {
        pol: _as_float(parcel_row.get(f"final_load_rate_{pol}_kg_ha_yr"))
        for pol in pollutants
    }

    abs_diff_initial = {pol: abs(model_initial[pol] - raw_initial[pol]) for pol in pollutants}
    abs_diff_final = {pol: abs(model_final[pol] - raw_final[pol]) for pol in pollutants}
    pct_diff_initial = {pol: _pct_diff(model_initial[pol], raw_initial[pol]) for pol in pollutants}
    pct_diff_final = {pol: _pct_diff(model_final[pol], raw_final[pol]) for pol in pollutants}

    pathway_abs_diff_surface = {
        pol: abs(model_initial_surface[pol] - raw_initial_surface[pol])
        for pol in pollutants
    }
    pathway_abs_diff_subsurface = {
        pol: abs(model_initial_subsurface[pol] - raw_initial_subsurface[pol])
        for pol in pollutants
    }

    debug_inputs = dict(extracted_debug)
    debug_inputs.update(baseline_debug)
    debug_inputs["area_ha"] = area_ha
    debug_inputs["mass_timestep_years"] = mass_timestep_years

    if debug:
        print(f"\n[DEBUG] CPS={cps} PID={pid_str}")
        for k, v in debug_inputs.items():
            print(f"[DEBUG] {k} = {v}")
        for pol in pollutants:
            print(
                f"[DEBUG] {pol}: "
                f"model_surface={model_initial_surface[pol]:.12g}, "
                f"raw_surface={raw_initial_surface[pol]:.12g}, "
                f"model_subsurface={model_initial_subsurface[pol]:.12g}, "
                f"raw_subsurface={raw_initial_subsurface[pol]:.12g}, "
                f"bmp_removed_lr={bmp_removed_load_rate[pol]:.12g}"
            )

    return ScenarioComparison(
        cps=int(cps),
        pid=pid_str,
        pollutants=pollutants,
        area_ha=area_ha,
        mass_timestep_years=mass_timestep_years,
        model_initial=model_initial,
        model_final=model_final,
        raw_initial=raw_initial,
        raw_final=raw_final,
        raw_initial_surface=raw_initial_surface,
        raw_initial_subsurface=raw_initial_subsurface,
        model_initial_surface=model_initial_surface,
        model_initial_subsurface=model_initial_subsurface,
        bmp_baseline_mass_kg=bmp_baseline_mass_kg,
        bmp_treated_baseline_mass_kg=bmp_treated_baseline_mass_kg,
        bmp_removed_mass_kg=bmp_removed_mass_kg,
        bmp_baseline_load_rate=bmp_baseline_load_rate,
        bmp_treated_baseline_load_rate=bmp_treated_baseline_load_rate,
        bmp_removed_load_rate=bmp_removed_load_rate,
        bmp_treatment_exposure_fraction=bmp_treatment_exposure_fraction,
        bmp_realized_efficiency=bmp_realized_efficiency,
        bmp_overall_reduction_fraction=bmp_overall_reduction_fraction,
        abs_diff_initial=abs_diff_initial,
        abs_diff_final=abs_diff_final,
        pct_diff_initial=pct_diff_initial,
        pct_diff_final=pct_diff_final,
        pathway_abs_diff_surface=pathway_abs_diff_surface,
        pathway_abs_diff_subsurface=pathway_abs_diff_subsurface,
        debug_inputs=debug_inputs,
        output_dir=scenario_out,
    )


def main() -> None:
    """Compare one model run with canonical PLET reference calculations."""
    args = parse_args()

    base_cfg_path = Path(args.base_config).resolve()
    if not base_cfg_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_cfg_path}")

    base_cfg = normalize_config(_load_yaml(base_cfg_path))
    resolve_config_paths(base_cfg, base_cfg_path)
    # This diagnostic compares background field equations, not AFO additions.
    feedlot_codes = set(base_cfg.pop("feedlot_bmp_cps", []) or [])
    base_cfg["cps"] = [c for c in base_cfg["cps"] if c not in feedlot_codes]
    base_cfg.pop("animal_operations", None)
    base_cfg.pop("manure_loading", None)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger, _ = make_logger(out_dir, verbose=False, console=False)
    scientific_data = load_and_validate_all(base_cfg, logger)
    if (
        str(scientific_data.get("load_generation", {}).get("mode", "")).strip().lower()
        != "plet_rusle"
    ):
        raise ValueError("This comparison requires load_generation.mode = 'plet_rusle'.")
    pid = _select_pid(scientific_data, args.pid)

    cps_values = [int(x) for x in base_cfg.get("cps", [])]
    if not cps_values:
        raise ValueError("No cps values found in base config")

    print(f"Running model-aligned raw Appendix C audit with pid={pid} across cps={cps_values}")

    all_rows: List[Dict[str, Any]] = []
    all_path_rows: List[Dict[str, Any]] = []

    for cps in cps_values:
        comp = _run_one_cps(
            base_cfg=base_cfg,
            cps=cps,
            pid=pid,
            root_out=out_dir,
            debug=args.debug,
        )

        print(f"\n=== CPS {comp.cps} | PID {comp.pid} ===")
        print(
            "pollutant | model_baseline | raw_baseline | model_final | raw_final | "
            "bmp_base_lr | bmp_treated_lr | bmp_removed_lr | exposure | realized_eff | overall_reduction"
        )
        for pol in comp.pollutants:
            print(
                f"{pol:9s} | "
                f"{comp.model_initial[pol]:13.6f} | {comp.raw_initial[pol]:12.6f} | "
                f"{comp.model_final[pol]:10.6f} | {comp.raw_final[pol]:9.6f} | "
                f"{comp.bmp_baseline_load_rate[pol]:11.6f} | {comp.bmp_treated_baseline_load_rate[pol]:14.6f} | "
                f"{comp.bmp_removed_load_rate[pol]:14.6f} | "
                f"{comp.bmp_treatment_exposure_fraction[pol]:8.6f} | "
                f"{comp.bmp_realized_efficiency[pol]:12.6f} | "
                f"{comp.bmp_overall_reduction_fraction[pol]:17.6f}"
            )
            all_rows.append(
                {
                    "cps": comp.cps,
                    "pid": comp.pid,
                    "area_ha": comp.area_ha,
                    "mass_timestep_years": comp.mass_timestep_years,
                    "pollutant": pol,
                    "model_baseline_kg_ha_yr": comp.model_initial[pol],
                    "raw_baseline_kg_ha_yr": comp.raw_initial[pol],
                    "baseline_abs_diff": comp.abs_diff_initial[pol],
                    "baseline_pct_diff": comp.pct_diff_initial[pol],
                    "model_final_kg_ha_yr": comp.model_final[pol],
                    "raw_final_kg_ha_yr": comp.raw_final[pol],
                    "final_abs_diff": comp.abs_diff_final[pol],
                    "final_pct_diff": comp.pct_diff_final[pol],
                    "raw_initial_surface_kg_ha_yr": comp.raw_initial_surface[pol],
                    "raw_initial_subsurface_kg_ha_yr": comp.raw_initial_subsurface[pol],
                    "model_initial_surface_kg_ha_yr": comp.model_initial_surface[pol],
                    "model_initial_subsurface_kg_ha_yr": comp.model_initial_subsurface[pol],
                    "surface_path_abs_diff": comp.pathway_abs_diff_surface[pol],
                    "subsurface_path_abs_diff": comp.pathway_abs_diff_subsurface[pol],
                    "bmp_baseline_mass_kg": comp.bmp_baseline_mass_kg[pol],
                    "bmp_treated_baseline_mass_kg": comp.bmp_treated_baseline_mass_kg[pol],
                    "bmp_removed_mass_kg": comp.bmp_removed_mass_kg[pol],
                    "bmp_baseline_load_rate_kg_ha_yr": comp.bmp_baseline_load_rate[pol],
                    "bmp_treated_baseline_load_rate_kg_ha_yr": comp.bmp_treated_baseline_load_rate[pol],
                    "bmp_removed_load_rate_kg_ha_yr": comp.bmp_removed_load_rate[pol],
                    "bmp_treatment_exposure_fraction": comp.bmp_treatment_exposure_fraction[pol],
                    "bmp_realized_efficiency": comp.bmp_realized_efficiency[pol],
                    "bmp_overall_reduction_fraction": comp.bmp_overall_reduction_fraction[pol],
                    "output_dir": str(comp.output_dir),
                }
            )

    summary = pd.DataFrame(all_rows)
    summary_path = out_dir / "appendix_c_model_aligned_audit_summary.csv"
    summary.to_csv(summary_path, index=False)

    path_summary = pd.DataFrame(all_path_rows)
    path_summary_path = out_dir / "appendix_c_model_aligned_pathway_diagnostics.csv"
    path_summary.to_csv(path_summary_path, index=False)

    manifest = {
        "base_config": str(base_cfg_path),
        "pid": pid,
        "cps": cps_values,
        "summary_csv": str(summary_path),
        "pathway_diagnostics_csv": str(path_summary_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote summary: {summary_path}")
    print(f"Wrote pathway diagnostics: {path_summary_path}")
    print("\nNotes:")
    print("1. Raw baseline uses the repo's canonical calculate_plet_pathway_load_rates(...) implementation.")
    print("2. Raw final is computed as raw_baseline minus normalized bmp removed load rate.")
    print("3. If remaining mismatch persists, it is likely due to parameter extraction rather than duplicated science formulas.")


if __name__ == "__main__":
    main()