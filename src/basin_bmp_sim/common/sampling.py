"""Random sampling helpers for model inputs.

This module provides the sampling primitives used to draw values from fixed
inputs, summary statistics, and percentile-based distributions while
respecting optional bounds for loads and preserving signed BMP effects.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional

from basin_bmp_sim.common.distributions import _percentile_number, _sampling_statistics
from basin_bmp_sim.common.parameter_bounds import (
    ParameterBounds,
    physical_domain_for_sampling_kind,
    validate_scalar_in_domain,
)


def _trunc_normal(
    self: Any,
    mean: float,
    sd: float,
    low: Optional[float] = None,
    high: Optional[float] = None,
    size: Optional[int] = None,
) -> np.ndarray:
    """Draw samples from an explicitly truncated normal distribution.

    Narrow intervals use uniform proposals accepted in proportion to the
    normal density. Other intervals use normal proposals within the bounds.
    A deterministic ``sd == 0`` value must lie inside the supplied support.

    Parameters
    ----------
    self : Model
        Sampling context providing the RNG.
    mean : float
        Mean of the underlying normal distribution.
    sd : float
        Standard deviation of the underlying normal distribution.
    low : float or None, optional
        Lower truncation bound.
    high : float or None, optional
        Upper truncation bound.
    size : int or None, optional
        Number of values to sample.

    Returns
    -------
    numpy.ndarray
        Samples lying within the requested support.

    Raises
    ------
    ValueError
        If the distribution definition is non-finite, has negative spread,
        has reversed bounds, or a deterministic value is outside the support.
    RuntimeError
        If a positive-width interval has no representable interior or the
        rejection sampler cannot obtain enough samples.
    """
    mean = float(mean)
    sd = float(sd)
    if not np.isfinite(mean) or not np.isfinite(sd):
        raise ValueError("Normal mean and sd must be finite")
    if sd < 0.0:
        raise ValueError("Normal sd must be >= 0")
    if low is not None:
        low = float(low)
        if not np.isfinite(low):
            raise ValueError("Normal lower bound must be finite")
    if high is not None:
        high = float(high)
        if not np.isfinite(high):
            raise ValueError("Normal upper bound must be finite")
    if low is not None and high is not None and low > high:
        raise ValueError("Normal lower bound cannot exceed upper bound")

    n = 1 if size is None else int(size)
    if n < 1:
        raise ValueError("Normal sample size must be >= 1")

    def in_support(value: float) -> bool:
        """Check a proposal against the active normal-sampling bounds.

        Parameters
        ----------
        value : float
            Candidate sample to compare with the closed support interval.

        Returns
        -------
        bool
            True when the proposal is within every supplied bound.
        """
        return (low is None or value >= low) and (high is None or value <= high)

    if sd == 0.0:
        if not in_support(mean):
            raise ValueError(
                f"Deterministic normal value {mean:g} is outside truncation support "
                f"[{low}, {high}]"
            )
        return np.full(n, mean, dtype=float)

    narrow = False
    if low is not None and high is not None:
        if low == high:
            return np.full(n, low, dtype=float)
        if np.nextafter(low, high) >= high:
            raise RuntimeError("Truncated normal bounds have no representable interior")
        narrow = high - low < 0.25 * sd
        if narrow:
            # The maximum density on the interval is at its closest point
            # to the mean. Ratios to this maximum need no CDF subtraction.
            mode = min(max(mean, low), high)

    out = np.empty(n, dtype=float)
    filled = 0
    batch = max(4, n)
    max_tries = 20
    tries = 0
    while filled < n and tries < max_tries:
        if narrow:
            x = self.rng.uniform(low, high, size=batch)
            # Factor z(x)^2 - z(mode)^2 to avoid subtracting nearly
            # equal squared distances in a narrow interval away from zero.
            exponent = -0.5 * ((x - mode) / sd) * ((x - mean) / sd + (mode - mean) / sd)
            x = x[self.rng.random(batch) < np.exp(exponent)]
        else:
            x = self.rng.normal(mean, sd, size=batch)
            if low is not None:
                x = x[x >= low]
            if high is not None:
                x = x[x <= high]
        k = min(len(x), n - filled)
        if k > 0:
            out[filled : filled + k] = x[:k]
            filled += k
        tries += 1
        batch = min(max(batch * 2, n - filled), (n - filled) * 8 + 1024)

    if filled < n:
        raise RuntimeError(
            f"Could not draw {n} truncated-normal samples within [{low}, {high}] "
            f"for mean={mean} and sd={sd}"
        )

    return out


def _piecewise_quantile_sample(
    self: Any,
    stats: Dict[str, float],
    size: int = 1,
) -> np.ndarray:
    """Sample values from piecewise percentile statistics.

    Parameters
    ----------
    self : Model
        Sampling context providing the RNG.
    stats : dict[str, float]
        Mapping containing percentile statistics such as ``min``, ``p50``,
        and ``max``.
    size : int, optional
        Number of values to sample. Default is ``1``.

    Returns
    -------
    numpy.ndarray
        Sampled values interpolated between the supplied percentile points.

    Raises
    ------
    ValueError
        If either a minimum or maximum statistic is missing.
    """
    cols = _sampling_statistics(stats)
    if "min" not in cols:
        raise ValueError("Piecewise sampler requires min")
    if "max" not in cols:
        raise ValueError("Piecewise sampler requires max")
    pts = [(0.0, cols["min"])]
    pts.extend(sorted(
        (q / 100.0, value) for key, value in cols.items()
        if (q := _percentile_number(key)) is not None
    ))
    pts.append((1.0, cols["max"]))

    u = self.rng.uniform(0.0, 1.0, size=size)
    samples = np.empty(size, dtype=float)
    for i, ui in enumerate(u):
        for (p0, q0), (p1, q1) in zip(pts[:-1], pts[1:]):
            if p0 <= ui <= p1:
                if p1 == p0:
                    samples[i] = q0
                else:
                    t = (ui - p0) / (p1 - p0)
                    samples[i] = q0 + t * (q1 - q0)
                break
    return samples


def _sample_from_stats(
    self: Any,
    stats: Dict[str, float],
    kind: Optional[str] = None,
) -> float:
    """Sample one value from validated summary statistics.

    ``kind`` supplies a physical domain. For Normal inputs that domain becomes
    explicit truncation support. Input distributions are assumed to have been
    physically validated once during input loading; this hot-path sampler does
    not revalidate every supplied statistic on every Monte Carlo draw. The
    sampled result is still checked against the requested domain as an internal
    invariant and is never clipped into compliance. Supplied unit metadata is
    converted to canonical units before the physical-domain rules are applied.

    Parameters
    ----------
    self : Model
        Sampling context providing the RNG.
    stats : dict[str, float]
        Summary statistics for one sampled value.
    kind : str or None, optional
        Semantic domain. Supported values are ``efficiency``, ``load_rate``,
        ``nonnegative``, ``fraction``, ``cn``, ``ia_ratio``, ``percent``, and
        ``positive``. Negative efficiencies remain valid; efficiencies above
        one are rejected.

    Returns
    -------
    float
        Sampled numeric value.

    Raises
    ------
    ValueError
        If statistics are insufficient or violate the requested physical
        domain.
    """
    unit_kind = {
        "efficiency": "fraction",
        "load_rate": "load_rate",
        "fraction": "fraction",
        "cn": "dimensionless",
        "ia_ratio": "fraction",
        "percent": "percent",
    }.get(kind)
    cols = _sampling_statistics(stats, expected_kind=unit_kind)
    domain: Optional[ParameterBounds] = physical_domain_for_sampling_kind(kind)
    if kind is not None and domain is None:
        raise ValueError(f"Unknown sampling kind: {kind!r}")

    # Physical/statistical input validation is deliberately performed once in
    # the input-loading layer. Repeating those dictionary scans here would put
    # validation work inside the Monte Carlo hot path.

    # Endpoint aliases p0 and p100 are already canonical min and max.
    # Only interior percentiles select piecewise interpolation.
    bounded = "min" in cols and "max" in cols
    if "value" in cols:
        sample = cols["value"]
    elif bounded and any(_percentile_number(key) is not None for key in cols):
        sample = float(self._piecewise_quantile_sample(cols, size=1)[0])
    elif "mean" in cols and ("sd" in cols or bounded):
        low = cols.get("min", domain.low if domain is not None else None)
        high = cols.get("max", domain.high if domain is not None else None)
        sd = cols["sd"] if "sd" in cols else (high - low) / 4.0
        sample = float(self._trunc_normal(cols["mean"], sd, low=low, high=high, size=1)[0])
    elif bounded and "sd" not in cols:
        sample = float(self.rng.uniform(cols["min"], cols["max"]))
    else:
        raise ValueError("Insufficient distribution statistics to sample")

    if not np.isfinite(sample):
        raise ValueError("Sampled value must be finite")
    if domain is not None:
        validate_scalar_in_domain(sample, domain, f"sampled {kind}")
    return float(sample)

