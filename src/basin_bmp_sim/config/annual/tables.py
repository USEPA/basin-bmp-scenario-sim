"""Read and normalize GeoPackage and CSV tables for the bundled annual models."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from itertools import islice, product
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from basin_bmp_sim.common.columns import COL_CPS, COL_OID, COL_PATHWAY, COL_PID, COL_PID_DOWN
from basin_bmp_sim.common.distributions import statistic_columns
from basin_bmp_sim.common.io import MissingInputTableError, read_csv_table, read_geopackage_table
from basin_bmp_sim.common.table_normalization import (
    normalize_columns,
    require_columns,
    validate_unique_rows,
)
from basin_bmp_sim.config.annual.geopackage_schema import (
    GPKG_INPUT_CURVE_NUMBER,
    GPKG_INPUT_INFILTRATION_FRACTION,
    INPUT_VARIABLE_SPECS,
)
from basin_bmp_sim.config.keys import CFG_PARCELS, ci_get
from basin_bmp_sim.common.parameter_bounds import validate_numeric_columns_in_domain
from basin_bmp_sim.science.pollutants import normalize_pollutant_label


def _normalize_integer_identifier_value(
    value: Any, label: str, *, allow_null: bool = False
) -> Optional[int]:
    """Normalize a parcel identifier to an integer.

    ``NULL`` is reserved for package-wide default rows in tables whose schema
    explicitly permits defaults. The legacy ``"*"`` sentinel is rejected so
    every non-null PID is always a real parcel identifier.

    Parameters
    ----------
    value : int, float or str
        Scalar parcel ID; integer text is parsed without binary floating-point
        rounding.
    label : str
        Input/table label included in validation errors and diagnostics.
    allow_null : bool
        Whether the corresponding identifier may be null to represent a default
        row.

    Returns
    -------
    int or None
        Exact integral parcel identifier, or ``None`` only when null defaults
        are explicitly permitted. Precision already lost in an incoming float
        cannot be recovered.

    Raises
    ------
    ValueError
        If the value is Boolean, blank, a legacy wildcard, fractional,
        nonfinite, or null without explicit permission.
    """
    if value is None or pd.isna(value):
        if allow_null:
            return None
        raise ValueError(f"{label} must not be null")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer parcel identifier, not a boolean")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{label} must not be blank")
        if text == "*":
            raise ValueError(
                f"{label} uses the legacy '*' parcel default; use NULL pid for a default row"
            )
        value = text
    if isinstance(value, Integral):
        return int(value)
    try:
        # Decimal preserves large integer strings and detects fractional text
        # that binary64 would round to an apparently integral parcel ID.
        numeric = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{label}={value!r} must be an integer parcel identifier") from exc
    if not numeric.is_finite() or numeric != numeric.to_integral_value():
        raise ValueError(f"{label}={value!r} must be a finite integer parcel identifier")
    return int(numeric)


def _normalize_text_identifier_value(
    value: Any, label: str, *, allow_null: bool = False
) -> Optional[str]:
    """Normalize an outlet-style identifier while optionally permitting NULL defaults.

    Parameters
    ----------
    value : str, int, float or None
        Outlet-style ID whose trimmed text is preserved; nulls are accepted
        only when ``allow_null`` is true.
    label : str
        Input/table label included in validation errors and diagnostics.
    allow_null : bool
        Whether the corresponding identifier may be null to represent a default
        row.

    Returns
    -------
    str or None
        Trimmed nonempty textual identifier, or ``None`` only when the schema
        allows a null default.
    """
    if value is None or pd.isna(value):
        if allow_null:
            return None
        raise ValueError(f"{label} must not be null")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an identifier, not a boolean")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} must not be blank")
    if text == "*":
        raise ValueError(
            f"{label} uses the legacy '*' default sentinel; use NULL in all default key columns"
        )
    return text


def _normalize_identifier_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    label: str,
    *,
    allow_null_pid: bool = False,
    allow_null_oid: bool = False,
) -> pd.DataFrame:
    """Return a copy with canonical integer PIDs and normalized outlet IDs.

    Parameters
    ----------
    df : pandas.DataFrame
        Input attribute rows copied before canonicalizing requested
        PID/downstream and outlet identifier columns.
    columns : Sequence[str]
        Identifier columns to normalize; PIDs become integers and outlet IDs
        remain text.
    label : str
        Input/table label included in validation errors and diagnostics.
    allow_null_pid : bool
        Whether the corresponding identifier may be null to represent a default
        row.
    allow_null_oid : bool
        Whether the corresponding identifier may be null to represent a default
        row.

    Returns
    -------
    pd.DataFrame
        A copy with canonical integer PIDs and normalized outlet IDs.
    """
    out = df.copy()
    for column in columns:
        if column not in out.columns:
            continue
        if column in {COL_PID, COL_PID_DOWN}:
            allow_null = allow_null_pid and column == COL_PID
            values = [
                _normalize_integer_identifier_value(
                    value, f"{label} row {index} {column}", allow_null=allow_null
                )
                for index, value in out[column].items()
            ]
            out[column] = pd.array(values, dtype="Int64" if allow_null else "int64")
        else:
            values = [
                _normalize_text_identifier_value(
                    value, f"{label} row {index} {column}", allow_null=allow_null_oid
                )
                for index, value in out[column].items()
            ]
            out[column] = values
    return out


def _validate_explicit_references(
    values: Sequence[Any],
    valid_values: Sequence[Any],
    *,
    label: str,
    allow_default: bool = False,
) -> None:
    """Reject explicit foreign-key values that do not exist in the target universe.

    Parameters
    ----------
    values : iterable
        Input identifier values whose non-null explicit references must belong
        to the complete source universe.
    valid_values : iterable
        Complete permitted source identifiers, including parcels outside a
        clipped model domain when applicable.
    label : str
        Input/table label included in validation errors and diagnostics.
    allow_default : bool
        Whether null identifiers are allowed as shared default rows.
    """
    valid = set(valid_values)
    supplied = set()
    saw_null = False
    for value in values:
        if value is None or pd.isna(value):
            saw_null = True
            continue
        supplied.add(value)
    if saw_null and not allow_default:
        raise ValueError(f"{label} contains NULL identifiers where defaults are not allowed")
    unknown = sorted(supplied - valid, key=lambda value: str(value))
    if unknown:
        raise ValueError(f"{label} references unknown identifiers: {unknown[:10]}")


def _sort_input_table(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Return deterministic row ordering without changing stored key values.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows to order by stable textual representations of the requested
        identifier keys; stored key values are not converted.
    keys : sequence of str
        Identifier columns used for deterministic row ordering; missing keys
        are ignored.

    Returns
    -------
    pd.DataFrame
        Deterministic row ordering without changing stored key values.
    """
    if df.empty or not keys:
        return df.reset_index(drop=True)
    out = df.copy()
    temp_cols: List[str] = []
    for index, key in enumerate(keys):
        if key not in out.columns:
            continue
        temp = f"__sort_key_{index}"
        out[temp] = out[key].map(lambda value: "" if pd.isna(value) else str(value).strip())
        temp_cols.append(temp)
    if temp_cols:
        out = out.sort_values(temp_cols, kind="stable").drop(columns=temp_cols)
    return out.reset_index(drop=True)


def _merge_csvs(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
    required_cols: Sequence[str],
    label: str,
    logger: Any,
) -> pd.DataFrame:
    """Read one or more CSV files and combine them into one table.

    Parameters
    ----------
    paths : str, pathlib.Path, or sequence of str or pathlib.Path
        One or more CSV file paths.
    required_cols : sequence of str
        Columns that must be present in every file.
    label : str
        Human-readable dataset name used in logs and errors.
    logger : Any
        Logger used for progress and duplicate warnings.

    Returns
    -------
    pandas.DataFrame
        Concatenated dataframe with duplicates removed on the required key
        columns.
    """
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    frames: List[pd.DataFrame] = []
    for p in paths:
        logger.verbose(f"Reading {label} from {p}")
        df = read_csv_table(p)
        df = normalize_columns(df)
        require_columns(df, required_cols, f"{label} ({p})", logger)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)

    dedup_subset = list(required_cols)
    if COL_PATHWAY in out.columns and COL_PATHWAY not in dedup_subset:
        dedup_subset.append(COL_PATHWAY)

    # Exact duplicate rows are harmless and may arise when users concatenate
    # identical source files. Conflicting rows for the same logical key are not:
    # accepting them would make file order determine model behavior.
    out = out.drop_duplicates(keep="first")
    dup = out.duplicated(subset=dedup_subset, keep=False)
    if dup.any():
        preview = out.loc[dup, dedup_subset].head(10).to_dict(orient="records")
        raise ValueError(
            f"{label} contains conflicting duplicate rows for logical key {dedup_subset}: {preview}"
        )
    return out.reset_index(drop=True)


def _read_gpkg_input_table(
    package_path: Union[str, Path],
    table_name: str,
    required_cols: Sequence[str],
    label: str,
    logger: Any,
) -> pd.DataFrame:
    """Read one named attribute table from a consolidated GeoPackage input.

    The GeoPackage is a physical container only: each logical dataset retains
    its own normalized relational table and downstream model contracts remain
    unchanged.

    Parameters
    ----------
    package_path : Union[str, Path]
        Path to the source file or GeoPackage read by this operation.
    table_name : str
        Logical GeoPackage table name.
    required_cols : Sequence[str]
        Column or mapping names required or interpreted by this operation.
    label : str
        Input/table label included in validation errors and diagnostics.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame
        Normalized required attribute table with validated key columns and
        identifier types, sorted deterministically.
    """
    package = Path(package_path)
    if not package.exists():
        raise FileNotFoundError(f"{label} GeoPackage not found: {package}")
    logger.verbose(f"Reading {label} from {package} layer={table_name}")
    try:
        frame = read_geopackage_table(package, table_name)
    except MissingInputTableError as exc:
        raise MissingInputTableError(
            f"{label} requires table/layer '{table_name}' in {package}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Failed to read {label} table/layer '{table_name}' from {package}: {exc}"
        ) from exc
    frame = normalize_columns(pd.DataFrame(frame))
    # ``id``/``fid`` are technical SQLite/QGIS row identifiers for attribute
    # tables; they are deliberately not part of the model's logical schema.
    technical_ids = [column for column in ("fid", "id", "row_id") if column in frame.columns and column not in required_cols]
    if technical_ids:
        frame = frame.drop(columns=technical_ids)
    require_columns(frame, required_cols, f"{label} ({package}:{table_name})", logger)
    identifier_cols = [column for column in (COL_PID, COL_PID_DOWN, COL_OID) if column in frame.columns]
    if identifier_cols:
        spec = INPUT_VARIABLE_SPECS.get(table_name)
        allow_default = bool(spec and spec.default_row_allowed)
        frame = _normalize_identifier_columns(
            frame,
            identifier_cols,
            label,
            allow_null_pid=allow_default or table_name in {
                GPKG_INPUT_CURVE_NUMBER, GPKG_INPUT_INFILTRATION_FRACTION,
            },
            allow_null_oid=allow_default and COL_OID in getattr(spec, "key_columns", ()),
        )
    sort_cols = list(required_cols)
    if COL_PATHWAY in frame.columns and COL_PATHWAY not in sort_cols:
        sort_cols.append(COL_PATHWAY)
    return _sort_input_table(frame, sort_cols)


def _try_read_gpkg_input_table(
    package_path: Union[str, Path],
    table_name: str,
    required_cols: Sequence[str],
    label: str,
    logger: Any,
) -> Optional[pd.DataFrame]:
    """Read an optional GeoPackage attribute table, returning ``None`` if absent.

    Parameters
    ----------
    package_path : Union[str, Path]
        Path to the source file or GeoPackage read by this operation.
    table_name : str
        Logical GeoPackage table name.
    required_cols : Sequence[str]
        Column or mapping names required or interpreted by this operation.
    label : str
        Input/table label included in validation errors and diagnostics.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame or None
        Normalized attribute table, or ``None`` only when the named optional
        table is absent; other read/validation failures propagate.
    """
    try:
        return _read_gpkg_input_table(
            package_path, table_name, required_cols, label, logger
        )
    except MissingInputTableError:
        return None


def _load_fixed_numeric_variable_table(
    cfg: Dict[str, Any],
    table_name: str,
    key_cols: Sequence[str],
    logger: Any,
    *,
    required: bool = False,
    domain: Any = None,
    input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> Optional[pd.DataFrame]:
    """Load a deterministic per-variable table using the standard input schema.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    table_name : str
        Logical GeoPackage table name.
    key_cols : Sequence[str]
        Column or mapping names required or interpreted by this operation.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    required : bool, optional
        Whether absence of the named source table is an error instead of
        returning ``None``.
    domain : ParameterBounds or None, optional
        Optional numeric physical domain for the fixed ``value`` column; this
        is unrelated to spatial clipping.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame or None
        Unique key/value rows with finite fixed values and optional physical-
        domain validation; ``None`` when an optional source table is absent.
    """
    table = _read_model_input_table(
        cfg, table_name, key_cols, logger, required=required, input_tables=input_tables,
    )
    if table is None:
        return None
    if "value" not in table.columns:
        raise ValueError(f"{table_name} requires a value column")
    other_stats = [c for c in statistic_columns(table.columns) if str(c).lower() != "value"]
    if other_stats and table[other_stats].notna().any(axis=1).any():
        raise ValueError(f"{table_name} is deterministic and only allows fixed value")
    table = table.copy()
    table["value"] = pd.to_numeric(table["value"], errors="raise")
    validate_unique_rows(table, list(key_cols), table_name)
    if domain is not None:
        validate_numeric_columns_in_domain(table, ["value"], domain, table_name)
    return table.reset_index(drop=True)


def _read_model_input_table(
    cfg: Mapping[str, Any], table_name: str, keys: Sequence[str], logger: Any,
    *, required: bool = False,
    input_tables: Optional[Mapping[str, pd.DataFrame]] = None,
) -> Optional[pd.DataFrame]:
    """Use a resolved input table or read its configured GeoPackage source.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    table_name : str
        Logical GeoPackage table name.
    keys : Sequence[str]
        Column or mapping names required or interpreted by this operation.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    required : bool, optional
        Whether absence of the named source table is an error instead of
        returning ``None``.
    input_tables : Optional[Mapping[str, pd.DataFrame]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.

    Returns
    -------
    pandas.DataFrame or None
        Independent copy of an already resolved table or a normalized table
        read from the configured parcel package; ``None`` when an optional
        table is absent.
    """
    if input_tables is not None and table_name in input_tables:
        return input_tables[table_name].copy()
    reader = _read_gpkg_input_table if required else _try_read_gpkg_input_table
    return reader(ci_get(cfg, CFG_PARCELS), table_name, keys, table_name, logger)


def _load_table_source(
    source: Any,
    required_cols: Sequence[str],
    label: str,
    logger: Any,
) -> pd.DataFrame:
    """Load a logical input table from either an in-memory frame or CSV path(s).

    Parameters
    ----------
    source : pandas.DataFrame, path-like, sequence of path-like, or None
        Input rows or CSV path(s), with logical identifiers and
        fixed/distribution columns. An absent source is accepted only by
        optional loaders.
    required_cols : Sequence[str]
        Column or mapping names required or interpreted by this operation.
    label : str
        Input/table label included in validation errors and diagnostics.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame
        Independent normalized and deterministically ordered rows from the in-
        memory frame or concatenated CSV sources.
    """
    if isinstance(source, pd.DataFrame):
        frame = normalize_columns(source.copy())
        require_columns(frame, required_cols, label, logger)
        return _sort_input_table(frame, required_cols)
    return _merge_csvs(source, required_cols, label, logger)


def _normalize_pathway_label(value: Any) -> str:
    """Return a stable, user-extensible pathway label.

    Parameters
    ----------
    value : str or object
        Scalar transport-pathway label, stringified and normalized by
        lowercasing, replacing underscores, and collapsing whitespace.

    Returns
    -------
    str
        Normalized pathway label.
    """
    label = str(value).strip().lower().replace("_", " ")
    return " ".join(label.split())


def _normalize_pathway_column(df: pd.DataFrame, label: str, logger: Any) -> pd.DataFrame:
    """Normalize pathway labels without restricting user-defined pathways.

    Statistical mode may use any non-empty pathway labels shared by the parcel
    load-rate and BMP efficiency inputs. PLET/RUSLE-specific pathway restrictions
    are applied later, after the load-generation mode is known.

    Parameters
    ----------
    df : pandas.DataFrame
        Table whose optional ``pathway`` column is normalized in place.
    label : str
        Context label used in diagnostics and validation errors.
    logger : Any
        Logger used for diagnostic and progress messages.

    Returns
    -------
    pandas.DataFrame
        The supplied frame after in-place pathway normalization; returned
        unchanged when no pathway column exists.

    Raises
    ------
    ValueError
        If any pathway label is blank after normalization.
    """
    del logger
    if COL_PATHWAY not in df.columns:
        return df
    df[COL_PATHWAY] = df[COL_PATHWAY].map(_normalize_pathway_label)
    bad = df[COL_PATHWAY].eq("")
    if bad.any():
        raise ValueError(f"{label} contains blank pathway labels")
    return df


def _normalize_pollutant_column(df: pd.DataFrame, col: str, label: str, logger: Any) -> pd.DataFrame:
    """Normalize pollutant labels in a dataframe column.

    Parameters
    ----------
    df : pandas.DataFrame
        Table whose requested pollutant column is normalized in place to the
        supported TN, TP, or TSS labels.
    col : str
        Name of the pollutant column.
    label : str
        Dataset label used in error messages.
    logger : Any
        Logger retained for interface consistency.

    Returns
    -------
    pandas.DataFrame
        The supplied frame after in-place canonicalization of the selected
        pollutant column.

    Raises
    ------
    ValueError
        If the pollutant column is missing or cannot be normalized.
    """
    if col not in df.columns:
        raise ValueError(f"{label} missing required column '{col}'")
    try:
        df[col] = [normalize_pollutant_label(x) for x in df[col]]
    except Exception as ex:
        raise ValueError(f"Failed to normalize pollutant labels in {label}: {ex}") from ex
    return df


def _validate_statistical_coverage(
    df: pd.DataFrame, required: Mapping[str, Iterable[Any]], label: str
) -> None:
    """Check each required statistical key against one index of the supplied rows.

    Parameters
    ----------
    df : pandas.DataFrame
        Effective load-rate or efficiency rows, after resolving defaults.
    required : mapping
        Key columns and their ordered values. The iteration order determines
        which missing combinations appear first in an error message.
    label : str
        Name of the input table to report in errors.

    Raises
    ------
    ValueError
        If any supplied key is duplicated or an expected combination is absent.
    """
    keys = list(required)
    validate_unique_rows(df, keys, label)
    supplied = df[keys]
    if COL_CPS in keys:
        # Compare CPS codes as integers without rewriting the input or its keys.
        supplied = supplied.astype({COL_CPS: int})
    # A null key cannot satisfy an explicit requirement, even for nullable dtypes.
    available = set(supplied.dropna().itertuples(index=False, name=None))
    absent = (key for key in product(*required.values()) if key not in available)
    missing = list(islice(absent, 20))
    if missing:
        # Preserve the load-rate diagnostic for a blank pathway on direct calls.
        preview = ", ".join(
            f"{column}={value}"
            for key in missing
            for column, value in zip(keys, key)
            if column != COL_PATHWAY or value or COL_CPS in keys
        )
        raise ValueError(f"{label} is missing required statistical-mode coverage: {preview}")
