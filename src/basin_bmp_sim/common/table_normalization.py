"""Normalize column labels, blank cells and sparse rows in input tables."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd


def is_nonblank(value: Any) -> bool:
    """Return whether a scalar input-cell value is present and nonblank.

    Parameters
    ----------
    value : scalar
        Input cell to inspect for None, pandas missing values or whitespace-only
        text.

    Returns
    -------
    bool
        True when the scalar contains a nonblank value.
    """
    return value is not None and not pd.isna(value) and str(value).strip() != ""


def normalize_columns(df: Any) -> Any:
    """Normalize DataFrame column labels to lowercase strings (in place).

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame; its columns are mutated.

    Returns
    -------
    pandas.DataFrame
        The same frame for chaining.

    Notes
    -----
    Used during CSV ingestion to ensure consistent, case-insensitive matching
    of required columns.
    """
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def concat_input_rows(frames):
    """Append sparse input tables with explicit missing-column dtypes.

    Preserve populated columns, row order and entirely missing columns. Where
    populated data have a common nullable dtype, align all-NA placeholders to
    that dtype before concatenation (rather than letting pandas infer a dtype
    from placeholder objects). Plain integral and boolean columns are left to
    pandas because their NumPy dtypes cannot represent a missing value.

    Parameters
    ----------
    frames : iterable of pandas.DataFrame
        Sparse input tables to append in iteration order.

    Returns
    -------
    pandas.DataFrame
        Concatenated copy with a fresh integer index and aligned nullable
        columns.
    """
    frames = list(frames)
    columns = list(dict.fromkeys(c for frame in frames for c in frame.columns))
    copies = [frame.copy() for frame in frames]
    for column in columns:
        populated = [f[column] for f in copies if column in f and f[column].notna().any()]
        if not populated:
            continue
        dtype = populated[0].dtype
        if any(s.dtype != dtype for s in populated):
            continue
        if not (pd.api.types.is_float_dtype(dtype) or pd.api.types.is_extension_array_dtype(dtype)):
            continue
        for f in copies:
            if column in f and f[column].isna().all():
                f[column] = pd.Series(index=f.index, dtype=dtype)
    return pd.concat(copies, ignore_index=True, sort=False)


def require_columns(df: pd.DataFrame, required: Sequence[str], label: str, logger: Any = None) -> None:
    """Require a normalized input table to contain the requested columns.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        required : Sequence[str]
            Required column names.
        label : str
            Context label used in diagnostics and validation errors.
        logger : Any
            Logger used for diagnostic and progress messages.

        Raises
        ------
        ValueError
            If one or more required columns are absent.

    """
    del logger
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {label}: {missing}")


def validate_unique_rows(df: pd.DataFrame, keys: Sequence[str], label: str) -> None:
    """Reject duplicate rows for a logical table key.

        Parameters
        ----------
        df : pd.DataFrame
            Input table to process.
        keys : Sequence[str]
            Logical key columns used to identify duplicate rows.
        label : str
            Context label used in diagnostics and validation errors.

        Raises
        ------
        ValueError
            If duplicate rows exist for the requested logical key.

    """
    duplicate = df.duplicated(list(keys), keep=False)
    if duplicate.any():
        preview = df.loc[duplicate, list(keys)].head(10).to_dict(orient="records")
        raise ValueError(f"{label} contains duplicate rows for {list(keys)}: {preview}")
