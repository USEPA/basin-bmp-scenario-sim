"""Statistical pollutant-load inputs and pathway fraction resolution."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from basin_bmp_sim.common.columns import COL_PID, COL_POLLUTANT, COL_PATHWAY
from basin_bmp_sim.science.pollutants import normalize_pollutant_label
from basin_bmp_sim.config.keys import (
    ci_get,
    CFG_POLLUTANT_LOAD_RATE,
    CFG_POLLUTANT_LOAD_RATE_FRAC_SURFACE,
    CFG_POLLUTANT_LOAD_RATE_FRAC_SHALLOW,
    CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS,
)
from basin_bmp_sim.config.annual.geopackage_schema import GPKG_INPUT_POLLUTANT_LOAD_RATE
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.common.table_normalization import validate_unique_rows
from basin_bmp_sim.config.annual.tables import (
    _normalize_integer_identifier_value,
    _normalize_identifier_columns,
    _validate_explicit_references,
    _validate_statistical_coverage,
    _read_model_input_table,
    _normalize_pathway_label,
    _normalize_pathway_column,
    _normalize_pollutant_column,
)


def _expand_pollutant_load_rate_defaults(
    df: pd.DataFrame,
    parcel_ids: Sequence[Any],
    pollutants: Sequence[str],
) -> pd.DataFrame:
    """Expand NULL-pid load-rate defaults while preserving exact overrides.

    External GeoPackage inputs have already been normalized to integer PIDs.
    Keeping this helper tolerant of programmatic string IDs makes isolated
    model/unit-test contexts usable without weakening the file-input contract.

    Parameters
    ----------
    df : pandas.DataFrame
        Statistical load distributions with ``pid`` and ``pollutant`` keys and
        optional ``pathway``; null PIDs are shared defaults.
    parcel_ids : Sequence[Any]
        Parcel identifiers in the order used by the corresponding arrays.
    pollutants : Sequence[str]
        Canonical pollutant names, in the order used by load arrays.

    Returns
    -------
    pandas.DataFrame
        One effective statistical load-rate row per parcel/pollutant and, when
        present, pathway. Exact PID-specific rows override matching null-PID
        defaults.
    """
    def pid_key(value: Any) -> Any:
        """Normalize an integer or programmatic textual parcel key without precision loss.

        Parameters
        ----------
        value : int, float, str or None
            Parcel-key scalar from the statistical input table; null values denote
            defaults.

        Returns
        -------
        int, str or None
            Exact integer parcel key when numeric, otherwise the original
            programmatic textual key; ``None`` denotes a shared default.
        """
        if value is None or pd.isna(value):
            return None
        if isinstance(value, (bool, np.bool_)):
            return str(value)
        text = str(value).strip()
        try:
            return _normalize_integer_identifier_value(value, "pollutant load pid")
        except ValueError:
            pass
        return text

    parcel_keys = [pid_key(pid) for pid in parcel_ids]
    normalized_pid = pd.Series([pid_key(value) for value in df[COL_PID]], index=df.index, dtype=object)
    out = df[
        (df[COL_PID].isna() | normalized_pid.isin(parcel_keys))
        & df[COL_POLLUTANT].isin(list(pollutants))
    ].copy()
    if out.empty or not out[COL_PID].isna().any():
        out = out[out[COL_PID].notna()].copy()
        out[COL_PID] = out[COL_PID].map(pid_key)
        return out.reset_index(drop=True)

    explicit = COL_PATHWAY in out.columns
    keys = [COL_PID, COL_POLLUTANT] + ([COL_PATHWAY] if explicit else [])
    validate_unique_rows(out, keys, CFG_POLLUTANT_LOAD_RATE)
    pathways: List[Optional[str]] = (
        list(dict.fromkeys(out[COL_PATHWAY].astype(str).tolist()))
        if explicit else [None]
    )

    # Select entire source rows by position, including when indices repeat.
    # Only PID changes, so validated statistics and their unit metadata stay intact.
    defaults = {}
    exact = {}
    for position, row in enumerate(out[keys].itertuples(index=False, name=None)):
        key = pid_key(row[0])
        pollutant = str(row[1])
        path = str(row[2]) if explicit else None
        if key is None:
            defaults[(pollutant, path)] = position
        else:
            exact[(key, pollutant, path)] = position

    positions = []
    expanded_pids = []
    for pid in parcel_keys:
        for pollutant in map(str, pollutants):
            for path in pathways:
                pos = exact.get((pid, pollutant, path), defaults.get((pollutant, path)))
                if pos is not None:
                    positions.append(pos)
                    expanded_pids.append(pid)
    if not positions:
        return out.iloc[0:0].copy()
    expanded = out.iloc[positions].reset_index(drop=True)
    expanded[COL_PID] = expanded_pids
    return expanded


def _load_pollutant_load_rate(
    cfg: Dict[str, Any],
    parcels: pd.DataFrame,
    pollutants: List[str],
    logger: Any,
    *, input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Load statistical parcel pollutant load rates from ``parcels.gpkg``.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    parcels : pd.DataFrame
        Parcel rows with identifiers and physical dimensions; spatial
        operations also require geometry and CRS.
    pollutants : List[str]
        Canonical pollutant names, in the order used by load arrays.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame
        Normalized statistical areal-load distributions in kg/ha/yr for all
        modeled parcels and configured pollutants.
    """
    df = _read_model_input_table(
        cfg, GPKG_INPUT_POLLUTANT_LOAD_RATE, [COL_PID, COL_POLLUTANT], logger,
        required=True, input_tables=input_tables,
    )
    df = _normalize_pollutant_column(df, COL_POLLUTANT, CFG_POLLUTANT_LOAD_RATE, logger)
    df = _normalize_pathway_column(df, CFG_POLLUTANT_LOAD_RATE, logger)
    validate_stats_rows(df, CFG_POLLUTANT_LOAD_RATE)
    df = _normalize_identifier_columns(df, [COL_PID], CFG_POLLUTANT_LOAD_RATE, allow_null_pid=True)
    parcel_ids = [int(pid) for pid in parcels[COL_PID].tolist()]
    _validate_explicit_references(
        df[COL_PID].tolist(), parcel_ids, label=CFG_POLLUTANT_LOAD_RATE, allow_default=True
    )
    df = _expand_pollutant_load_rate_defaults(df, parcel_ids, pollutants)
    if df.empty:
        raise ValueError(f"{GPKG_INPUT_POLLUTANT_LOAD_RATE} has no records for specified parcels+pollutants")
    return df


def _resolve_aggregate_pathway_fractions(
    cfg: Dict[str, Any], load_generation: Dict[str, Any], pathways: Sequence[str],
    pollutants: Sequence[str] = (),
) -> Dict[str, float] | Dict[str, Dict[str, float]]:
    """Resolve shared or pollutant-specific splits of aggregate load draws.

    Parameters
    ----------
    cfg : dict
        Normalized model configuration.
    load_generation : dict
        Load-generation settings.
    pathways : sequence of str
        Active pathway names in efficiency-table order.
    pollutants : sequence of str, optional
        Canonical pollutants required for a pollutant-specific split.

    Returns
    -------
    dict
        A shared pathway map, or one complete pathway map per pollutant.
    """
    key = CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS
    raw = ci_get(cfg, key)
    nested = ci_get(load_generation, key)
    if raw is not None and nested is not None:
        raise ValueError(f"Declare {key} only once")
    if raw is None:
        raw = nested
    by_pollutant = isinstance(raw, dict) and any(isinstance(v, dict) for v in raw.values())
    if len(pathways) == 1 and not by_pollutant:
        # Preserve the original single-pathway rule for shared splits.
        return {pathways[0]: 1.0}
    if raw is None:
        raw = {}
        surf_raw = ci_get(cfg, CFG_POLLUTANT_LOAD_RATE_FRAC_SURFACE)
        shallow_raw = ci_get(cfg, CFG_POLLUTANT_LOAD_RATE_FRAC_SHALLOW)
        if surf_raw is not None:
            raw["surface"] = float(surf_raw)
        if shallow_raw is not None:
            raw["shallow subsurface"] = float(shallow_raw)
        if shallow_raw is not None and surf_raw is None and "surface" in pathways:
            raw["surface"] = 1.0 - float(shallow_raw)
        elif surf_raw is not None and shallow_raw is not None and "deep subsurface" in pathways:
            raw["deep subsurface"] = 1.0 - float(surf_raw) - float(shallow_raw)
    if not isinstance(raw, dict):
        raise ValueError(f"{key} must be a mapping")
    if not by_pollutant:
        return _validated_pathway_split(raw, pathways)

    splits = {}
    for label, split in raw.items():
        if not isinstance(split, dict):
            raise ValueError(f"{key} cannot mix shared fractions and pollutant-specific maps")
        pollutant = normalize_pollutant_label(label)
        if pollutant in splits:
            raise ValueError(f"Duplicate pollutant {pollutant} in {key}")
        try:
            splits[pollutant] = _validated_pathway_split(split, pathways)
        except ValueError as exc:
            raise ValueError(f"{key} for {pollutant}: {exc}") from exc
    if set(splits) != set(pollutants):
        raise ValueError(f"{key} requires exactly the configured pollutants {list(pollutants)}, "
                         f"got {list(splits)}")
    return splits


def _validated_pathway_split(raw: Mapping, pathways: Sequence[str]) -> Dict[str, float]:
    """Validate one unit-sum pathway split, filling omitted pathways with zero.

    Parameters
    ----------
    raw : mapping
        User-specified pathway names and fractions.
    pathways : sequence of str
        Canonical pathway names from the efficiency table.

    Returns
    -------
    dict
        Validated fractions in the original efficiency-table order.
    """
    fractions = {}
    for label, value in raw.items():
        path = _normalize_pathway_label(label)
        if path in fractions:
            raise ValueError(f"Duplicate pathway fraction for {path}")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Pathway fractions must be numeric")
        try:
            fractions[path] = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Pathway fraction for {path} must be numeric") from exc
    unknown = set(fractions) - set(pathways)
    if unknown:
        raise ValueError(
            f"Pathway fractions refer to pathways not defined by bmp_efficiency: {sorted(unknown)}"
        )
    if not fractions:
        raise ValueError(
            "Statistical mode uses one aggregate pollutant_load_rate per parcel but multiple BMP pathways. "
            f"Define {CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS}, e.g. {{'shallow subsurface': 0.2, 'surface': 0.8}}."
        )
    for path in pathways:
        fractions.setdefault(path, 0.0)
    vals = np.asarray(list(fractions.values()), dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("pollutant load rate pathway fractions must be finite")
    if (vals < 0.0).any() or (vals > 1.0).any():
        raise ValueError("pollutant load rate pathway fractions must each be in [0,1]")
    total = float(vals.sum())
    if abs(total - 1.0) > 1.0e-9:
        raise ValueError(f"pollutant load rate pathway fractions must sum to 1.0; got {total:.12g}")
    return {path: float(fractions[path]) for path in pathways}


def validate_statistical_load_rates(
    df: pd.DataFrame,
    parcels: pd.DataFrame,
    pollutants: Sequence[str],
) -> Tuple[List[str], bool]:
    """Validate statistical parcel-load-rate coverage and return pathways/mode.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        parcels : pd.DataFrame
            Parcel table or geospatial parcel dataset.
        pollutants : Sequence[str]
            Pollutant names in model order.

        Returns
        -------
        Tuple[List[str], bool]
            Detected pathway names and whether load rates are supplied in aggregate form.

        Raises
        ------
        ValueError
            If statistical pollutant load rates do not provide complete parcel/pollutant/pathway coverage.

    """
    parcel_ids = parcels[COL_PID].tolist()
    explicit = COL_PATHWAY in df.columns
    pathways = list(dict.fromkeys(df[COL_PATHWAY].astype(str).tolist())) if explicit else []
    required = {COL_PID: parcel_ids, COL_POLLUTANT: pollutants}
    if explicit:
        required[COL_PATHWAY] = pathways
    _validate_statistical_coverage(df, required, CFG_POLLUTANT_LOAD_RATE)
    return pathways, not explicit
