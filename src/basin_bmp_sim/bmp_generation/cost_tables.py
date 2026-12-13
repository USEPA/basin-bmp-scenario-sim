"""Read explicitly named additive components for physical inventory costing."""
from pathlib import Path
from typing import List
import pandas as pd
from basin_bmp_sim.common.io import read_csv_table
from basin_bmp_sim.common.table_normalization import normalize_columns, require_columns
from basin_bmp_sim.common.columns import COL_CPS, COL_UNIT, COL_COST_COMPONENT
from basin_bmp_sim.config.keys import CFG_BMP_COST
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.domain.practices import normalize_cps_column, validate_grassed_labels


def load_cost_table(path, cps, logger):
    """Read additive cost components in source order; validate shared statistics.

    Parameters
    ----------
    path : path-like or sequence of path-like
        One or more CSV component-cost tables, concatenated in the supplied
        order.
    cps : sequence of int
        Configured practice codes whose cost components are retained after
        validation.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame or None
        Validated additive cost components in source order, restricted to
        configured practice codes; ``None`` when no component applies to those
        practices.

    Raises
    ------
    ValueError
        If required columns, canonical practice codes, component uniqueness, or
        numeric cost distributions are invalid.
    """
    # BMP cost tables allow more than one row per CPS. Each row represents an
    # additive cost component (for example seed + establishment + termination).
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    frames: List[pd.DataFrame] = []
    for p in paths:
        logger.verbose(f"Reading {CFG_BMP_COST} from {p}")
        frame = normalize_columns(read_csv_table(p))
        require_columns(frame, [COL_CPS, COL_COST_COMPONENT, COL_UNIT], f"{CFG_BMP_COST} ({p})", logger)
        component = frame[COL_COST_COMPONENT].astype("string").str.strip()
        if component.isna().any() or (component == "").any():
            raise ValueError("cost_component must be explicitly named and nonblank")
        frame[COL_COST_COMPONENT] = component
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    # A practice can be written differently across CSVs and still have the same code.
    df = normalize_cps_column(df, CFG_BMP_COST).drop_duplicates(keep="first")
    logical_key = [COL_CPS, COL_COST_COMPONENT]
    dup = df.duplicated(subset=logical_key, keep=False)
    if dup.any():
        preview = df.loc[dup, logical_key].head(10).to_dict(orient="records")
        raise ValueError(
            f"{CFG_BMP_COST} contains conflicting duplicate rows for logical key "
            f"{logical_key}: {preview}"
        )
    df = df.reset_index(drop=True)
    validate_stats_rows(df, CFG_BMP_COST)
    df = df[df[COL_CPS].isin(cps)].copy()
    validate_grassed_labels(df, CFG_BMP_COST)
    if df.empty:
        logger.warning("bmp_cost has no records for specified cps; proceeding without costing")
        return None
    return df
