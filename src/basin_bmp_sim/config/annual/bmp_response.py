"""Load scientific BMP efficiencies and complete pathway coverage for annual formulations."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from basin_bmp_sim.common.columns import COL_CPS, COL_PATHWAY, COL_POLLUTANT, COL_UNIT
from basin_bmp_sim.common.distributions import statistic_columns
from basin_bmp_sim.common.table_normalization import concat_input_rows, validate_unique_rows
from basin_bmp_sim.config.keys import CFG_BMP_EFFICIENCY, ci_get
from basin_bmp_sim.config.annual.tables import (
    _merge_csvs,
    _normalize_pathway_column,
    _normalize_pollutant_column,
)
from basin_bmp_sim.domain.practices import normalize_cps_column, validate_grassed_labels
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.science.formulations.plet_rusle.parameters import PLET_PATHWAY_VALUES


def _complete_plet_bmp_efficiency_coverage(
    df: pd.DataFrame, cps: Sequence[int], pollutants: Sequence[str], logger: Any
) -> pd.DataFrame:
    """Require PLET surface efficiencies and default missing subsurface to zero.

    Parameters
    ----------
    df : pd.DataFrame
        Input table to process.
    cps : Sequence[int]
        Conservation Practice Standard (CPS) code or codes.
    pollutants : Sequence[str]
        Pollutant names in model order.
    logger : Any
        Logger used for diagnostic and progress messages.

    Returns
    -------
    pd.DataFrame
        BMP efficiency table with required PLET pathway coverage.

    Raises
    ------
    ValueError
        If PLET/RUSLE surface-efficiency coverage is missing for a configured CPS/pollutant combination.
    """
    completed = df.reset_index(drop=True).copy()
    completed[COL_CPS] = completed[COL_CPS].astype(int)

    if COL_PATHWAY not in completed.columns:
        completed[COL_PATHWAY] = "surface"
        logger.verbose(
            "plet_rusle bmp_efficiency has no pathway column; treating supplied "
            "CPS x pollutant rows as surface efficiencies"
        )
    else:
        completed[COL_PATHWAY] = completed[COL_PATHWAY].astype(str).str.strip().str.lower()
        unexpected = sorted(
            set(completed[COL_PATHWAY].astype(str)) - set(PLET_PATHWAY_VALUES)
        )
        if unexpected:
            logger.warning(
                "plet_rusle recognizes only pathway labels 'surface' and "
                f"'subsurface'. Ignoring unexpected bmp_efficiency pathway labels: {unexpected}. "
                "If no correctly labeled subsurface efficiency remains for a CPS/pollutant, "
                "subsurface efficiency will be assumed to be 0."
            )
        completed = completed[completed[COL_PATHWAY].isin(PLET_PATHWAY_VALUES)].copy()

    validate_unique_rows(
        completed, [COL_CPS, COL_POLLUTANT, COL_PATHWAY], CFG_BMP_EFFICIENCY
    )

    numeric_cols = statistic_columns(completed.columns)
    added_rows: List[Dict[str, Any]] = []
    missing_surface: List[Tuple[int, str]] = []

    for cps_code in [int(x) for x in cps]:
        for pollutant in [str(x) for x in pollutants]:
            pair = (completed[COL_CPS] == cps_code) & (completed[COL_POLLUTANT] == pollutant)
            surf = completed[pair & (completed[COL_PATHWAY] == "surface")]
            if surf.empty:
                missing_surface.append((cps_code, pollutant))
                continue

            sub = completed[pair & (completed[COL_PATHWAY] == "subsurface")]
            if sub.empty or not sub[numeric_cols].notna().any(axis=None):
                # A missing pathway has its own fixed value, independent of
                # the surface distribution, sampling group and source units.
                default = {
                    COL_CPS: cps_code, COL_POLLUTANT: pollutant,
                    COL_PATHWAY: "subsurface", "value": 0.0,
                }
                for column in (COL_UNIT, "units"):
                    if column in completed.columns:
                        default[column] = "fraction"
                if "notes" in completed.columns:
                    default["notes"] = "Missing subsurface efficiency defaults to zero"
                if not sub.empty:
                    completed = completed.drop(index=sub.index)
                added_rows.append(default)
                logger.warning(
                    "plet_rusle: no correctly labeled subsurface BMP efficiency was "
                    f"defined for cps={cps_code}, pollutant={pollutant}; assuming efficiency=0"
                )

    if missing_surface:
        details = ", ".join(f"cps={c}, pollutant={p}" for c, p in missing_surface)
        raise ValueError(
            "plet_rusle requires a surface bmp_efficiency for every configured "
            f"CPS x pollutant combination; missing: {details}"
        )

    if added_rows:
        completed = concat_input_rows([completed, pd.DataFrame(added_rows)])

    validate_stats_rows(completed, CFG_BMP_EFFICIENCY)

    order = {"surface": 0, "subsurface": 1}
    completed["_pathway_order"] = completed[COL_PATHWAY].map(order)
    return completed.sort_values(
        [COL_CPS, COL_POLLUTANT, "_pathway_order"], kind="stable"
    ).drop(columns="_pathway_order").reset_index(drop=True)


def _load_bmp_efficiency(
    cfg: Dict[str, Any],
    cps: List[int],
    pollutants: List[str],
    logger: Any,
) -> pd.DataFrame:
    """Load and normalize BMP effectiveness inputs.

    Pathway coverage is validated by the selected scientific formulation.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Normalized model configuration mapping.
    cps : List[int]
        Conservation Practice Standard (CPS) code or codes.
    pollutants : List[str]
        Pollutant names in model order.
    logger : Any
        Logger used for diagnostic and progress messages.

    Returns
    -------
    pd.DataFrame
        Normalized BMP efficiency table.

    Raises
    ------
    ValueError
        If no BMP-efficiency records remain for the configured CPS codes and pollutants.
    """
    df = _merge_csvs(ci_get(cfg, CFG_BMP_EFFICIENCY), [COL_CPS, COL_POLLUTANT], CFG_BMP_EFFICIENCY, logger)
    df = normalize_cps_column(df, CFG_BMP_EFFICIENCY)
    df = _normalize_pollutant_column(df, COL_POLLUTANT, CFG_BMP_EFFICIENCY, logger)
    df = _normalize_pathway_column(df, CFG_BMP_EFFICIENCY, logger)
    df = df[df[COL_CPS].isin(cps) & df[COL_POLLUTANT].isin(pollutants)].copy()
    validate_grassed_labels(df, CFG_BMP_EFFICIENCY)
    if df.empty:
        raise ValueError("bmp_efficiency has no records for specified cps+pollutants")

    return df


def validate_statistical_efficiency_coverage(
    df: pd.DataFrame, cps: Sequence[int], pollutants: Sequence[str], pathways: Sequence[str]
) -> pd.DataFrame:
    """Require complete CPS x pollutant x pathway coverage in statistical mode.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        cps : Sequence[int]
            Conservation Practice Standard (CPS) code or codes.
        pollutants : Sequence[str]
            Pollutant names in model order.
        pathways : Sequence[str]
            Pollutant transport pathway names.

        Returns
        -------
        pd.DataFrame
            Validated BMP-efficiency table with complete pathway coverage.

        Raises
        ------
        ValueError
            If statistical-mode BMP efficiencies do not provide complete CPS/pollutant/pathway coverage.

    """
    out = df.copy()
    if COL_PATHWAY not in out.columns:
        if list(pathways) != ["surface"]:
            raise ValueError(
                "statistical mode with multiple pathways requires a pathway column in bmp_efficiency"
            )
        out[COL_PATHWAY] = "surface"
    supplied = set(out[COL_PATHWAY].astype(str))
    expected = set(pathways)
    if supplied != expected:
        raise ValueError(
            "statistical mode requires pollutant_load_rate and bmp_efficiency to use the same pathways; "
            f"expected {sorted(expected)}, found {sorted(supplied)} in bmp_efficiency"
        )
    validate_unique_rows(out, [COL_CPS, COL_POLLUTANT, COL_PATHWAY], CFG_BMP_EFFICIENCY)
    missing = []
    for cps_code in [int(value) for value in cps]:
        for pollutant in [str(value) for value in pollutants]:
            for pathway in pathways:
                mask = (
                    (out[COL_CPS].astype(int) == cps_code)
                    & (out[COL_POLLUTANT] == pollutant)
                    & (out[COL_PATHWAY] == pathway)
                )
                if not mask.any():
                    missing.append((cps_code, pollutant, pathway))
    if missing:
        preview = ", ".join(
            f"cps={cps_code}, pollutant={pollutant}, pathway={pathway}"
            for cps_code, pollutant, pathway in missing[:20]
        )
        raise ValueError(f"bmp_efficiency is missing required statistical-mode coverage: {preview}")
    validate_stats_rows(out, CFG_BMP_EFFICIENCY)
    return out.reset_index(drop=True)
