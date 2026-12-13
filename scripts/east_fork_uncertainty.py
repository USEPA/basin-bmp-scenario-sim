"""Monte Carlo precision for a complete East Fork inventory × parameter grid."""
from math import sqrt

import numpy as np


def interval(hits, *, seed=42, draws=8192):
    """Estimate an attainment probability or paired contrast by cluster bootstrap.

    Parameters
    ----------
    hits : array-like
        Inventory × parameter set × conditional replicate. Supply complete
        binary indicators or signed differences of aligned pairs of indicators.
        A single parameter set is treated as fixed.
    seed : int, optional
        Nonnegative bootstrap seed independent of the simulation state.
    draws : int, optional
        Number of bootstrap means for the percentile limits.

    Returns
    -------
    dict
        Estimate, exact standard deviation of the empirical bootstrap means
        (mcse), approximate percentile limits (lower_95, upper_95) and status.
        Unavailable precision fields are None. See the East Fork Monte Carlo
        notes for assumptions and small-sample limitations.
    """
    grid = np.asarray(hits)
    if grid.ndim != 3 or not all(grid.shape):
        raise ValueError("Provide a nonempty inventory × parameter set × replicate grid")
    if (np.ma.is_masked(hits) or grid.dtype.kind not in "biuf"
            or not np.isin(grid, (-1, 0, 1)).all()):
        raise ValueError("Expected complete binary indicators or signed paired differences")
    for name, value, minimum in (("seed", seed, 0), ("draws", draws, 2)):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < minimum):
            raise ValueError(f"{name} must be an integer of at least {minimum}")

    n, m, r = grid.shape
    counts = grid.sum(axis=2, dtype=np.int64)
    size = n * m * r
    result = dict(estimate=int(counts.sum()) / size, mcse=None,
                  lower_95=None, upper_95=None, status="single_inventory")
    if n == 1:
        return result
    if counts.max() == counts.min():
        result["status"] = "constant_cells"
        return result

    # Exact variance under independent empirical draws of rows and columns.
    # Each double-centered interaction has zero conditional mean along either
    # axis, so only identical row/column draw pairs contribute its covariance.
    centered = counts / r - result["estimate"]
    row = centered.mean(axis=1, keepdims=True)
    col = centered.mean(axis=0, keepdims=True)
    interaction = centered - row - col
    result["mcse"] = sqrt(np.mean(row**2) / n + np.mean(col**2) / m
                          + np.mean(interaction**2) / (n * m))
    if n < 5 or 1 < m < 5:
        result["status"] = "few_levels"
        return result

    # Multiplicities reproduce every chosen inventory across the same sampled
    # parameter sets. Each cell keeps its full block of conditional replicates.
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 256):
        batch = means[start:start + 256]
        rows = rng.multinomial(n, np.full(n, 1 / n), size=len(batch))
        cols = rng.multinomial(m, np.full(m, 1 / m), size=len(batch))
        batch[:] = ((rows @ counts) * cols).sum(axis=1) / size
    lo, hi = np.percentile(means, [2.5, 97.5])
    if lo == hi:
        result["status"] = "unresolved_limits"
        return result
    result.update(lower_95=float(lo), upper_95=float(hi),
                  status="fixed_parameter" if m == 1 else "crossed")
    return result
