"""Strict validation primitives for model-independent exchange records."""
from __future__ import annotations

import math
from numbers import Real

import numpy as np


def fields(value, required, optional, label):
    """Require an exact mapping schema with explicitly optional fields.

    Parameters
    ----------
    value : dict
        Record whose keys must match the declared schema.
    required : iterable of str
        Keys that every record must contain.
    optional : iterable of str
        Additional allowed keys.
    label : str
        Context included in validation errors and diagnostics.

    Returns
    -------
    dict
        The original mapping after key validation.
    """
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError(f"{label}: missing or unknown fields; required={sorted(required)}, optional={sorted(optional)}")
    return value


def integer(value, label, low=0, high=None):
    """Validate a Python integer within inclusive bounds.

    Parameters
    ----------
    value : object
        Candidate integer; booleans and non-Python integer objects are rejected.
    label : str
        Context included in validation errors and diagnostics.
    low : int, optional
        Inclusive lower bound, default zero.
    high : int or None, optional
        Inclusive upper bound, or None for no upper limit.

    Returns
    -------
    int
        The original validated integer.
    """
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"{label}: invalid integer")
    return value


def text(value, label):
    """Validate nonempty text without surrounding whitespace.

    Parameters
    ----------
    value : object
        Candidate string identifier or label.
    label : str
        Context included in validation errors and diagnostics.

    Returns
    -------
    str
        Original string after whitespace and nonempty checks.
    """
    if not isinstance(value, str) or not value or value != value.strip() or not value.strip():
        raise ValueError(f"{label}: expected nonempty string without surrounding whitespace")
    return value


def finite(value, label, *, nonnegative=False):
    """Convert a real numeric value to a finite float.

    Parameters
    ----------
    value : numbers.Real
        Candidate real scalar; booleans and nonnumeric values are rejected.
    label : str
        Context included in validation errors and diagnostics.
    nonnegative : bool, optional
        Whether negative values are also rejected.

    Returns
    -------
    float
        Validated finite value, optionally constrained to be nonnegative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label}: expected finite numeric value")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label}: expected finite numeric value") from exc
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(f"{label}: expected finite {'nonnegative ' if nonnegative else ''}numeric value")
    return result


def list_value(value, label, *, nonempty=False):
    """Validate a concrete list and optionally require at least one element.

    Parameters
    ----------
    value : object
        Candidate list; other sequence types are rejected.
    label : str
        Context included in validation errors and diagnostics.
    nonempty : bool, optional
        Whether an empty list is invalid.

    Returns
    -------
    list
        The original validated list.
    """
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{label}: expected {'nonempty ' if nonempty else ''}list")
    return value
