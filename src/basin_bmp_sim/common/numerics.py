"""Shared numerical helpers used by scientific accounting and reporting."""

from __future__ import annotations

from typing import Optional
import numpy as np


def _safe_mass_ratio(numerator: float, denominator: float) -> Optional[float]:
    """Return a dimensionless mass ratio, or ``None`` when undefined.

    Parameters
    ----------
    numerator : float
        Signed mass or mass rate to express relative to the reference amount.
    denominator : float
        Positive reference amount in the same units as the numerator.

    Returns
    -------
    float or None
        Dimensionless ratio, or ``None`` when an input or the quotient is
        nonfinite, or the denominator is not positive.
    """
    numerator = float(numerator)
    denominator = float(denominator)
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return None
    ratio = numerator / denominator
    return ratio if np.isfinite(ratio) else None
