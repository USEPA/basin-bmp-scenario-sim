"""PLET/RUSLE hydrology, concentration, and scoped input preparation."""

from __future__ import annotations


from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union, Tuple

import numpy as np
import pandas as pd

from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _plet_parameter_defaults,
    _parameter_row_index,
    _rows_for_pid,
    canonical_parameter_name,
    normalize_plet_hsg,
    normalize_plet_land_cover,
    PLET_PATHWAY_VALUES,
    RUSLE_PARAMETER_NAMES,
)
from basin_bmp_sim.common.columns import (
    COL_PID,
    COL_POLLUTANT,
    COL_PATHWAY,
)
from basin_bmp_sim.config.keys import (
    LOAD_PLET_INPUTS,
    LOAD_RUSLE_INPUTS,
    LOAD_CONCENTRATIONS,
    PLET_HYDROLOGY_LABEL as _PLET_HYDROLOGY_LABEL,
)
from basin_bmp_sim.config.annual.geopackage_schema import (
    PARCEL_PARAMETER_INPUT_TABLES,
    GPKG_INPUT_CURVE_NUMBER,
    GPKG_INPUT_INFILTRATION_FRACTION,
    GPKG_INPUT_SURFACE_CONCENTRATION,
    GPKG_INPUT_SUBSURFACE_CONCENTRATION,
)
from basin_bmp_sim.common.io import (
    read_csv_table,
)
from basin_bmp_sim.common.table_normalization import (
    concat_input_rows,
    normalize_columns,
    require_columns,
    validate_unique_rows,
)
from basin_bmp_sim.common.distributions import statistic_columns, stats_from_row
from basin_bmp_sim.common.statistics_validation import validate_distribution_bounds
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.config.annual.plet_rusle_validation import (
    validate_plet_input_table,
    validate_plet_runtime_inputs,
)
from basin_bmp_sim.config.annual.tables import (
    _load_table_source,
    _normalize_identifier_columns,
    _normalize_pathway_column,
    _normalize_pollutant_column,
    _read_model_input_table,
    _validate_explicit_references,
)


def load_plet_rusle_tables(
    cfg: Dict[str, Any],
    parcel_ids: Sequence[int],
    pollutants: List[str],
    logger: Any,
    *,
    input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> tuple[dict[str, Optional[pd.DataFrame]], pd.DataFrame]:
    """Prepare parcel parameters, concentrations and the hydrology lookup.

    Hydrology and scientific coverage use the complete modeled parcel domain.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    parcel_ids : Sequence[int]
        Parcel identifiers in the order used by the corresponding arrays.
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
    tuple of dict and pandas.DataFrame
        Prepared PLET/RUSLE parameter and surface/subsurface concentration
        tables, followed by the resolved hydrology lookup table.
    """
    input_kwargs = {"input_tables": input_tables} if input_tables is not None else {}
    package_parameters = _assemble_parcel_parameter_source(cfg, logger, **input_kwargs)
    if package_parameters is None:
        raise ValueError(
            "plet_rusle mode requires dedicated input_* parameter tables in parcels.gpkg"
        )
    canonical_names = package_parameters["parameter"].map(canonical_parameter_name)
    rusle_mask = canonical_names.isin(set(RUSLE_PARAMETER_NAMES))
    plet_source = package_parameters.loc[~rusle_mask].copy()
    rusle_rows = package_parameters.loc[rusle_mask].copy()
    rusle_source = None if rusle_rows.empty else rusle_rows

    plet_inputs = _load_plet_parameter_table(
        plet_source,
        parcel_ids,
        logger,
    )
    if plet_inputs is None:
        raise ValueError(
            "plet_rusle mode requires dedicated PLET input_* tables in parcels.gpkg"
        )
    # Carry the category rows into the workers. Only explicit parcel overrides
    # survive in the surface concentration table for these urban parcels.
    category_rows = (input_tables or {}).get("plet_urban_categories")
    urban_categories = {}
    if category_rows is not None:
        urban_categories = {
            str(pid): tuple(rows.to_dict("records"))
            for pid, rows in category_rows.groupby("pid", sort=False)
        }
    required_hydrology_pairs = _effective_plet_classification_pairs(
        plet_inputs, parcel_ids
    )
    hydrology_source = _assemble_plet_hydrology_source(cfg, logger, **input_kwargs)
    parcel_pairs = {}
    if COL_PID in hydrology_source:
        row_index = _parameter_row_index(plet_inputs)
        for pid in parcel_ids:
            effective = {row["parameter"]: row["value"]
                         for row in _rows_for_pid(plet_inputs, pid, row_index=row_index)}
            parcel_pairs[pid] = (effective["land_cover"], effective["hsg"])
    plet_hydrology_lookup = _load_plet_hydrology_lookup(
        hydrology_source,
        logger,
        required_pairs=required_hydrology_pairs,
        urban_categories=bool(urban_categories),
        **({"required_parcel_pairs": parcel_pairs} if parcel_pairs else {}),
    )
    rusle_inputs = _load_parameter_stats_table(
        rusle_source, LOAD_RUSLE_INPUTS, logger,
        parcel_ids=parcel_ids,
    )
    concentration_source = _assemble_plet_concentration_source(cfg, logger, **input_kwargs)
    unified_concentrations = _load_pollutant_concentrations(
        concentration_source,
        pollutants,
        logger,
        parcel_ids=parcel_ids,
    )
    pollutant_concentrations, groundwater_concentrations = _split_plet_concentrations(
        unified_concentrations
    )
    # Validate required coverage before optional defaults are appended.
    # This prevents missing required inputs from silently becoming
    # plausible-looking zero/default model values.
    validate_plet_runtime_inputs(
        plet_inputs,
        rusle_inputs,
        pollutant_concentrations,
        groundwater_concentrations,
        parcel_ids,
        pollutants,
        urban_pids=urban_categories.keys(),
    )
    plet_inputs = _append_parameter_defaults(plet_inputs, pollutants)
    return {
        "plet_inputs": plet_inputs,
        "plet_urban_categories": urban_categories,
        "rusle_inputs": rusle_inputs,
        "pollutant_concentrations": pollutant_concentrations,
        "groundwater_concentrations": groundwater_concentrations,
    }, plet_hydrology_lookup


def _assemble_parcel_parameter_source(
    cfg: Dict[str, Any],
    logger: Any,
    *, input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> Optional[pd.DataFrame]:
    """Assemble dedicated ``input_*`` parameter tables into the runtime long form.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame or None
        Long-form parcel parameter rows assembled from dedicated variable
        tables; ``None`` when no applicable parameter tables are present.
    """
    frames: List[pd.DataFrame] = []
    for parameter, table_name in PARCEL_PARAMETER_INPUT_TABLES.items():
        table = _read_model_input_table(
            cfg, table_name, [COL_PID], logger, input_tables=input_tables,
        )
        if table is None:
            continue
        table = table.copy()
        table.insert(1, "parameter", parameter)
        frames.append(table)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True, sort=False)


def _assemble_plet_hydrology_source(
    cfg: Dict[str, Any],
    logger: Any,
    *, input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Assemble CN and infiltration tables into the existing hydrology long form.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame
        Long-form curve-number and infiltration-fraction rows, retaining their
        parcel/classification keys and distribution statistics.
    """
    specs = (
        ("cn", GPKG_INPUT_CURVE_NUMBER),
        ("infiltration_fraction", GPKG_INPUT_INFILTRATION_FRACTION),
    )
    frames: List[pd.DataFrame] = []
    for parameter, table_name in specs:
        table = _read_model_input_table(
            cfg, table_name, ["land_cover", "hsg"], logger,
            required=parameter != "cn" or "plet_urban_categories" not in (input_tables or {}),
            input_tables=input_tables,
        )
        if table is None:
            continue
        table.insert(2, "parameter", parameter)
        frames.append(table)
    return pd.concat(frames, ignore_index=True, sort=False)


def _assemble_plet_concentration_source(
    cfg: Dict[str, Any],
    logger: Any,
    *, input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Assemble dedicated surface/subsurface concentration variable tables.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame
        Unified surface/subsurface concentration rows with pollutant, pathway,
        parcel keys, and mg/L-valued statistics.
    """
    frames: List[pd.DataFrame] = []
    for pathway, table_name in (
        ("surface", GPKG_INPUT_SURFACE_CONCENTRATION),
        ("subsurface", GPKG_INPUT_SUBSURFACE_CONCENTRATION),
    ):
        table = _read_model_input_table(
            cfg, table_name, [COL_PID, COL_POLLUTANT], logger, input_tables=input_tables,
        )
        if table is None:
            continue
        table = table.copy()
        table.insert(2, COL_PATHWAY, pathway)
        frames.append(table)
    if not frames:
        return pd.DataFrame(columns=[COL_PID, COL_POLLUTANT, COL_PATHWAY, "value"])
    return pd.concat(frames, ignore_index=True, sort=False)


def _append_parameter_defaults(
    table: pd.DataFrame,
    pollutants: Sequence[str],
) -> pd.DataFrame:
    """Append NULL-key PLET parameter defaults before scenario sampling.

    Parameters
    ----------
    table : pandas.DataFrame
        Long-form PLET parameter statistics whose missing package-level
        parameter defaults are to be appended.
    pollutants : Sequence[str]
        Pollutant names in model order.

    Returns
    -------
    pd.DataFrame
        Table containing explicit NULL-key default rows.
    """
    defaults = _plet_parameter_defaults(pollutants)
    out = table.copy()
    if "_default_applied" not in out.columns:
        out["_default_applied"] = False
    if "value" not in out.columns:
        out["value"] = np.nan
    existing_defaults = set(
        out.loc[out[COL_PID].isna(), "parameter"].astype(str).tolist()
    )
    rows: List[Dict[str, Any]] = []
    for parameter, value in defaults.items():
        if parameter in existing_defaults:
            continue
        row = {column: np.nan for column in out.columns}
        row[COL_PID] = pd.NA
        row["parameter"] = parameter
        row["value"] = value
        row["_default_applied"] = True
        rows.append(row)
    if rows:
        out = concat_input_rows([out, pd.DataFrame(rows, columns=out.columns)])
    return out


def _effective_plet_classification_pairs(
    table: pd.DataFrame, parcel_ids: Sequence[str]
) -> List[Tuple[str, str]]:
    """Return normalized land-cover/HSG pairs actually used by modeled parcels.

    Parameters
    ----------
    table : pandas.DataFrame
        Normalized long-form PLET parameter rows containing fixed
        ``land_cover`` and ``hsg`` classifications and optional null-PID
        defaults.
    parcel_ids : Sequence[str]
        Parcel identifiers in the order used by the corresponding arrays.

    Returns
    -------
    List[Tuple[str, str]]
        Normalized land-cover/HSG pairs actually used by modeled parcels.
    """

    pairs: set[Tuple[str, str]] = set()
    row_index = _parameter_row_index(table)
    for pid in map(str, parcel_ids):
        effective = {canonical_parameter_name(row["parameter"]): row
                     for row in _rows_for_pid(table, pid, row_index=row_index)}
        land_row = effective.get("land_cover")
        hsg_row = effective.get("hsg")
        if land_row is None or hsg_row is None:
            continue
        pairs.add((normalize_plet_land_cover(land_row["value"]), normalize_plet_hsg(hsg_row["value"])))
    return sorted(pairs)


def _load_plet_hydrology_records(
    lookup_path: Union[str, Path],
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    """Read and validate fixed PLET CN/infiltration records for deterministic helpers.

    Parameters
    ----------
    lookup_path : Union[str, Path]
        Path to the user-supplied PLET hydrology lookup table.

    Returns
    -------
    Dict[Tuple[str, str], Tuple[float, float]]
        Hydrology values keyed by normalized land-cover and HSG classes.

    Raises
    ------
    FileNotFoundError
        If the configured PLET hydrology lookup file does not exist.
    ValueError
        If the deterministic lookup is missing required columns or values,
        contains duplicate rows, or contains stochastic definitions.
    """
    from basin_bmp_sim.science.formulations.plet_rusle.parameters import PLET_DERIVED_PARAMETERS as _PLET_DERIVED_PARAMETERS
    path = Path(lookup_path)
    if not path.exists():
        raise FileNotFoundError(f"PLET hydrology lookup table not found: {path}")
    table = read_csv_table(path)
    table = normalize_columns(table)
    records: Dict[Tuple[str, str], Dict[str, float]] = {}
    if {"land_cover", "hsg", "parameter"} <= set(table.columns):
        for row_index, row in table.iterrows():
            land_cover = normalize_plet_land_cover(row["land_cover"])
            hsg = normalize_plet_hsg(row["hsg"])
            parameter = canonical_parameter_name(row["parameter"])
            if parameter not in _PLET_DERIVED_PARAMETERS:
                continue
            stats = stats_from_row(row)
            if set(stats) != {"value"}:
                raise ValueError(
                    "The deterministic PLET hydrology helper requires fixed lookup values; "
                    f"row {row_index} for {land_cover}/{hsg}/{parameter} is stochastic"
                )
            records.setdefault((land_cover, hsg), {})[parameter] = float(stats["value"])
        output: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for key, values in records.items():
            if set(values) != set(_PLET_DERIVED_PARAMETERS):
                raise ValueError(f"PLET hydrology lookup is incomplete for {key}")
            output[key] = (float(values["cn"]), float(values["infiltration_fraction"]))
        return output
    required = {"land_cover", "hsg", "cn", "infiltration_fraction"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"PLET hydrology lookup is missing required columns: {missing}")
    output = {}

    for _, row in table.iterrows():
        key = (normalize_plet_land_cover(row["land_cover"]), normalize_plet_hsg(row["hsg"]))
        if key in output:
            raise ValueError(f"Duplicate PLET hydrology lookup row for {key}")
        output[key] = (float(row["cn"]), float(row["infiltration_fraction"]))
    return output


def _load_parameter_stats_table(
    source: Any,
    label: str,
    logger: Any,
    parcel_ids: Optional[Sequence[str]] = None,
) -> Optional[pd.DataFrame]:
    """Load a parcel parameter statistics table from a frame or CSV path(s).

    Parameters
    ----------
    source : pandas.DataFrame, path-like, sequence of path-like, or None
        Input rows or CSV path(s), with logical identifiers and
        fixed/distribution columns. An absent source is accepted only by
        optional loaders.
    label : str
        Input/table label included in validation errors and diagnostics.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    parcel_ids : Optional[Sequence[str]]
        Parcel identifiers in the order used by the corresponding arrays.

    Returns
    -------
    pandas.DataFrame or None
        Normalized long-form parameter statistics with validated explicit
        parcel references; ``None`` for an absent optional source.
    """
    if source is None:
        return None
    df = _load_table_source(source, [COL_PID, "parameter"], label, logger)
    df = _normalize_identifier_columns(df, [COL_PID], label, allow_null_pid=True)
    if parcel_ids is not None:
        _validate_explicit_references(
            df[COL_PID].tolist(), parcel_ids, label=label, allow_default=True
        )
    df["parameter"] = df["parameter"].map(canonical_parameter_name)
    validate_unique_rows(df, [COL_PID, "parameter"], label)
    validate_stats_rows(df, label)
    return df


def _load_plet_parameter_table(
    source: Any,
    parcel_ids: Sequence[str],
    logger: Any,
) -> Optional[pd.DataFrame]:
    """Load PLET numeric parameters and fixed land-cover/HSG classifications.

    Parameters
    ----------
    source : pandas.DataFrame, path-like, sequence of path-like, or None
        Input rows or CSV path(s), with logical identifiers and
        fixed/distribution columns. An absent source is accepted only by
        optional loaders.
    parcel_ids : Sequence[str]
        Parcel identifiers in the order used by the corresponding arrays.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame or None
        Normalized numeric parameter rows and fixed land-cover/HSG
        classifications, with the required classification coverage checked.
    """
    if source is None:
        return None
    from basin_bmp_sim.science.formulations.plet_rusle.parameters import PLET_CLASSIFICATION_PARAMETERS
    df = _load_table_source(source, [COL_PID, "parameter"], LOAD_PLET_INPUTS, logger)
    df = _normalize_identifier_columns(df, [COL_PID], LOAD_PLET_INPUTS, allow_null_pid=True)
    _validate_explicit_references(
        df[COL_PID].tolist(), parcel_ids, label=LOAD_PLET_INPUTS, allow_default=True
    )
    df["parameter"] = df["parameter"].map(canonical_parameter_name)
    validate_unique_rows(df, [COL_PID, "parameter"], LOAD_PLET_INPUTS)

    categorical_mask = df["parameter"].isin(PLET_CLASSIFICATION_PARAMETERS)
    categorical_rows = df.loc[categorical_mask].copy()
    categorical_stat_cols = [
        col for col in statistic_columns(categorical_rows.columns)
        if str(col).strip().lower() != "value"
    ]
    if categorical_stat_cols and not categorical_rows.empty:
        bad_stats = categorical_rows[categorical_stat_cols].notna().any(axis=1)
        if bad_stats.any():
            rows = categorical_rows.index[bad_stats].tolist()
            raise ValueError(
                "PLET land_cover and hsg are classifications and must use only a fixed value; "
                f"distribution statistics were supplied at rows {rows}"
            )
    numeric_rows = df.loc[~categorical_mask].copy()
    if not numeric_rows.empty:
        validate_stats_rows(numeric_rows, LOAD_PLET_INPUTS)
    df = pd.concat([categorical_rows, numeric_rows], axis=0).sort_index()
    return validate_plet_input_table(df, parcel_ids)


def _load_plet_hydrology_lookup(
    path: Any,
    logger: Any,
    required_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    required_parcel_pairs: Optional[Mapping[int, Tuple[str, str]]] = None,
    *, urban_categories: bool = False,
) -> pd.DataFrame:
    """Load required land-cover/HSG hydrology distributions for PLET mode.

    The table is long-form with one row per ``land_cover`` x ``hsg`` x
    ``parameter``. Every pair needs ``infiltration_fraction``. Single-curve
    runoff also needs ``cn``. Each row follows the same
    fixed-value/distribution schema as other numeric model inputs.

    Parameters
    ----------
    path : Any
        Path to the required PLET hydrology lookup CSV file.
    logger : Any
        Logger used for diagnostic and progress messages.
    required_pairs : Optional[Sequence[Tuple[str, str]]]
        Identifier combinations that must have complete lookup or input
        coverage.
    required_parcel_pairs : mapping of int to tuple of str and str, optional
        Effective land-cover/HSG pair for each modeled parcel when the
        hydrology lookup is parcel-scoped.
    urban_categories : bool, optional
        Detailed urban parcels use the curve numbers from Table 6a.

    Returns
    -------
    pd.DataFrame
        Validated PLET hydrology lookup table.

    Raises
    ------
    ValueError
        If the required hydrology lookup is absent, contains unsupported parameters, or lacks required land-cover/HSG coverage.
    """
    if path is None:
        raise ValueError(
            "PLET hydrology requires input_curve_number and "
            "input_infiltration_fraction in parcels.gpkg"
        )
    from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
        PLET_HSG_VALUES,
        PLET_LAND_COVERS,
    )
    if isinstance(path, pd.DataFrame):
        table = normalize_columns(path.copy())
        require_columns(
            table, ["land_cover", "hsg", "parameter"],
            _PLET_HYDROLOGY_LABEL, logger
        )
    else:
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        frames: List[pd.DataFrame] = []
        for item in paths:
            logger.verbose(f"Reading {_PLET_HYDROLOGY_LABEL} from {item}")
            frame = read_csv_table(item)
            frame = normalize_columns(frame)
            require_columns(
                frame,
                ["land_cover", "hsg", "parameter"],
                f"{_PLET_HYDROLOGY_LABEL} ({item})",
                logger,
            )
            frames.append(frame)
        table = pd.concat(frames, ignore_index=True)
    table["land_cover"] = table["land_cover"].map(normalize_plet_land_cover)
    table["hsg"] = table["hsg"].map(normalize_plet_hsg)
    table["parameter"] = table["parameter"].map(canonical_parameter_name)

    allowed_parameters = {"cn", "infiltration_fraction"}
    unexpected_parameters = sorted(set(table["parameter"]) - allowed_parameters)
    if unexpected_parameters:
        raise ValueError(
            f"{_PLET_HYDROLOGY_LABEL} contains unsupported parameters: "
            f"{unexpected_parameters}; expected only cn and infiltration_fraction"
        )

    validate_stats_rows(table, _PLET_HYDROLOGY_LABEL)
    keys = ["land_cover", "hsg", "parameter"]
    per_parcel = COL_PID in table.columns
    if per_parcel:
        keys.insert(0, COL_PID)
        if required_parcel_pairs is None:
            raise ValueError("Parcel-keyed hydrology inputs require modeled parcel classifications")
        table = _normalize_identifier_columns(
            table, [COL_PID], _PLET_HYDROLOGY_LABEL, allow_null_pid=True
        )
        validate_unique_rows(table, keys, _PLET_HYDROLOGY_LABEL)
        _validate_explicit_references(
            table[COL_PID], list(required_parcel_pairs), label=_PLET_HYDROLOGY_LABEL,
            allow_default=True,
        )
        defaults = table[table[COL_PID].isna()].drop(columns=COL_PID)
        table = pd.concat([
            pd.DataFrame({COL_PID: list(required_parcel_pairs)}).merge(defaults, how="cross"),
            table[table[COL_PID].notna()],
        ], ignore_index=True).drop_duplicates(keys, keep="last")
    validate_unique_rows(table, keys, _PLET_HYDROLOGY_LABEL)

    if required_pairs is None:
        pairs = {(land_cover, hsg) for land_cover in PLET_LAND_COVERS for hsg in PLET_HSG_VALUES}
    else:
        pairs = {
            (normalize_plet_land_cover(land_cover), normalize_plet_hsg(hsg))
            for land_cover, hsg in required_pairs
        }
    expected = {
        (land_cover, hsg, parameter)
        for land_cover, hsg in pairs
        for parameter in ("cn", "infiltration_fraction")
        if not (urban_categories and land_cover == "urban" and parameter == "cn")
    }
    supplied = set(
        zip(table["land_cover"], table["hsg"], table["parameter"])
    )
    if per_parcel:
        expected = {
            (pid, land_cover, hsg, parameter)
            for pid, (land_cover, hsg) in required_parcel_pairs.items()
            for parameter in ("cn", "infiltration_fraction")
            if not (urban_categories and land_cover == "urban" and parameter == "cn")
        }
        supplied = set(table[keys].itertuples(index=False, name=None))
    missing = sorted(expected - supplied)
    # Extra valid rows are harmless and make a reusable hydrology table possible;
    # only the land-cover/HSG combinations used by this run must be complete.
    if missing:
        scope = "every supported land_cover x hsg pairing" if required_pairs is None else "every land_cover x hsg pairing used by modeled parcels"
        raise ValueError(
            f"{_PLET_HYDROLOGY_LABEL} must define cn and infiltration_fraction for {scope}; "
            f"missing={missing}"
        )

    validate_distribution_bounds(
        table,
        _PLET_HYDROLOGY_LABEL,
        parameter_col="parameter",
        bounds={
            "cn": (1.0e-9, 100.0),
            "infiltration_fraction": (0.0, 1.0),
        },
    )
    return table.reset_index(drop=True)


def _load_pollutant_concentrations(
    source: Any,
    pollutants: List[str],
    logger: Any,
    parcel_ids: Optional[Sequence[str]] = None,
) -> Optional[pd.DataFrame]:
    """Load the unified surface/subsurface concentration table.

    Parameters
    ----------
    source : pandas.DataFrame, path-like, sequence of path-like, or None
        Input rows or CSV path(s), with logical identifiers and
        fixed/distribution columns. An absent source is accepted only by
        optional loaders.
    pollutants : List[str]
        Canonical pollutant names, in the order used by load arrays.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    parcel_ids : Optional[Sequence[str]]
        Parcel identifiers in the order used by the corresponding arrays.

    Returns
    -------
    pandas.DataFrame or None
        Validated unified surface/subsurface concentration rows in mg/L,
        restricted to configured pollutants; ``None`` for an absent source.
    """
    if source is None:
        return None
    df = _load_table_source(
        source,
        [COL_PID, COL_POLLUTANT, COL_PATHWAY],
        LOAD_CONCENTRATIONS,
        logger,
    )
    df = _normalize_pollutant_column(df, COL_POLLUTANT, LOAD_CONCENTRATIONS, logger)
    df = _normalize_pathway_column(df, LOAD_CONCENTRATIONS, logger)
    df = _normalize_identifier_columns(df, [COL_PID], LOAD_CONCENTRATIONS, allow_null_pid=True)
    if parcel_ids is not None:
        _validate_explicit_references(
            df[COL_PID].tolist(), parcel_ids, label=LOAD_CONCENTRATIONS, allow_default=True
        )
    df = df[df[COL_POLLUTANT].isin(pollutants)].copy()
    invalid_pathways = sorted(set(df[COL_PATHWAY]) - set(PLET_PATHWAY_VALUES))
    if invalid_pathways:
        raise ValueError(
            f"{LOAD_CONCENTRATIONS} contains unsupported pathways {invalid_pathways}; "
            f"expected only {list(PLET_PATHWAY_VALUES)}"
        )
    validate_unique_rows(
        df, [COL_PID, COL_POLLUTANT, COL_PATHWAY], LOAD_CONCENTRATIONS
    )
    pathways = df[COL_PATHWAY].copy().reset_index(drop=True)
    numeric_df = df.drop(columns=[COL_PATHWAY]).reset_index(drop=True)
    validate_stats_rows(numeric_df, LOAD_CONCENTRATIONS)
    numeric_df.insert(2, COL_PATHWAY, pathways)
    return numeric_df.reset_index(drop=True)


def _split_plet_concentrations(
    table: Optional[pd.DataFrame],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Split the unified concentration table into runtime pathway tables.

    The simulation historically carries surface and groundwater/subsurface
    concentrations separately in its in-memory state.  Keeping that internal
    representation avoids changing scenario-state and output behavior while
    allowing users to maintain only one concentration input file.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Unified concentration rows with a ``pathway`` column distinguishing
        surface and subsurface values.

    Returns
    -------
    tuple of pandas.DataFrame or None
        Independent surface and subsurface tables with reset indices and
        unchanged columns. An absent source gives two ``None`` values; an
        absent pathway gives an empty frame.
    """
    if table is None:
        return None, None
    surface = table[table[COL_PATHWAY] == "surface"].copy().reset_index(drop=True)
    subsurface = table[table[COL_PATHWAY] == "subsurface"].copy().reset_index(drop=True)
    return surface, subsurface


def plet_hydrology_from_classifications(
    land_cover: Any,
    hsg: Any,
    *,
    lookup_path: Path,
) -> Dict[str, Any]:
    """Resolve fixed hydrology values from a lookup table.

        This deterministic helper requires an explicit user-supplied hydrology
        lookup path. The actual PLET/RUSLE scenario path samples the validated
        hydrology input table loaded from configuration, allowing each CN and
        infiltration fraction to be a fixed value or a distribution.

        Parameters
        ----------
        land_cover : Any
            PLET land-cover classification.
        hsg : Any
            Hydrologic soil group classification.
        lookup_path : Path
            Path to the user-supplied PLET hydrology lookup table.

        Returns
        -------
        Dict[str, Any]
            Resolved PLET hydrology values for the land-cover/HSG combination.

    """
    canonical_land_cover = normalize_plet_land_cover(land_cover)
    canonical_hsg = normalize_plet_hsg(hsg)
    records = _load_plet_hydrology_records(lookup_path)
    curve_number, infiltration_fraction = records[(canonical_land_cover, canonical_hsg)]
    return {
        "land_cover": canonical_land_cover,
        "hsg": canonical_hsg,
        "cn": curve_number,
        "infiltration_fraction": infiltration_fraction,
    }
