"""Independent checks of cluster-aware attainment and paired contrasts."""
from math import sqrt

import numpy as np
import pytest

from scripts.east_fork_uncertainty import interval


def test_shared_parameter_sets_have_five_draws():
    """All 100 inventories depend only on the same five parameter draws."""
    grid = np.broadcast_to(np.array([0, 0, 1, 1, 0])[None, :, None], (100, 5, 2))
    result = interval(grid)
    assert result["status"] == "crossed"
    assert result["estimate"] == .4
    # The bootstrap hit count is Binomial(5, .4) even with 1,000 evaluations.
    assert result["mcse"] == pytest.approx(sqrt(.4 * .6 / 5))
    assert (result["lower_95"], result["upper_95"]) == (0., .8)


def test_fixed_parameter_clusters_keep_conditional_replicates_together():
    """Preserve each inventory's two replicates and condition on one fixed set."""
    grid = np.array([[[0, 1]], [[1, 1]]] * 4)
    result = interval(grid, seed=71)
    assert result["status"] == "fixed_parameter"
    assert result["estimate"] == .75
    # Inventory means are equally split between 0.5 and 1.
    assert result["mcse"] == pytest.approx(.25 / sqrt(8))
    assert interval(np.repeat(grid, 4, axis=2), seed=71) == result
    assert interval(grid, seed=71) == result


def test_paired_interaction_and_small_grid():
    """A pure signed interaction has zero row and column effects."""
    a = np.eye(2, dtype=int)[:, :, None]
    b = 1 - a
    # Two independent draws per axis. The mean is +1 or -1 only if
    # both axes repeat one index, with probability 1/2 × 1/2.
    result = interval(a - b)
    assert result == dict(estimate=0., mcse=.5, lower_95=None,
                          upper_95=None, status="few_levels")
    assert interval(a - a)["status"] == "constant_cells"


def test_crossed_contrast_matches_exhaustive_resampling():
    """Check a nonsymmetric signed contrast against all 108 row/column draws."""
    from itertools import product

    grid = np.array([[[1, 1], [0, 0], [-1, 0]],
                     [[1, 0], [1, 1], [0, 0]]])
    means = [grid[list(rows)][:, list(cols)].mean()
             for rows in product(range(2), repeat=2)
             for cols in product(range(3), repeat=3)]
    result = interval(grid)
    assert len(means) == 108
    assert result["estimate"] == pytest.approx(np.mean(means))
    assert result["mcse"] == pytest.approx(np.std(means))


def test_constant_cells_and_one_inventory_do_not_imply_perfect_precision():
    """Withhold precision when resampling cannot resolve it."""
    for hit in (0, 1):
        result = interval(np.full((100, 5, 2), hit, dtype=bool))
        assert result == dict(estimate=float(hit), mcse=None, lower_95=None,
                              upper_95=None, status="constant_cells")
    assert interval(np.array([[[0, 1]], [[1, 0]]]))["mcse"] is None
    assert interval(np.array([[[1], [0]]]))["status"] == "single_inventory"


@pytest.mark.parametrize("grid", [
    np.zeros((2, 2)), np.empty((2, 2, 0)), np.array([[[np.nan]]]),
    np.array([[[.5]]]), np.array([[[2]]]), np.ma.array([[[1]]], mask=True),
])
def test_reject_incomplete_or_nonindicator_grids(grid):
    """Reject invalid outcomes before resampling.

    Parameters
    ----------
    grid : numpy.ndarray
        Malformed grid of simulation results.
    """
    with pytest.raises(ValueError):
        interval(grid)


@pytest.mark.parametrize("option", [{"seed": -1}, {"draws": 1}, {"draws": 2.5}])
def test_reject_invalid_resampling_options(option):
    """Validate bootstrap options even when the observed sample is constant.

    Parameters
    ----------
    option : dict
        Invalid override of the seed or draw count.
    """
    with pytest.raises(ValueError):
        interval(np.zeros((10, 1, 1)), **option)
