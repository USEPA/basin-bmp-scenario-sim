"""Explicit eligibility and conditional weights govern physical BMP selection."""
from types import SimpleNamespace

import numpy as np
import pytest

from basin_bmp_sim.bmp_generation.eligibility import BMPEligibilityPool
from basin_bmp_sim.bmp_generation.selection import PhysicalPlacementSelector, sample_parcel_index


class _Logger:
    """Accept placement diagnostics without configuring global logging."""

    def verbose(self, message):
        """Accept an informational placement message.

        Parameters
        ----------
        message : str
            Selected site identification for debugging.
        """
        pass


def _pool(*, pids=('1', '2'), cps=(313, 590), bmp_probs=(0.3, 0.7),
          parcel_probs=(0.5, 0.5), eligible=None):
    """Prepare explicit site eligibility and relative sampling weights.

    Parameters
    ----------
    pids : sequence of str, optional
        Physical selection site identifiers in input order.
    cps : sequence of int, optional
        Configured practice codes in input order.
    bmp_probs : sequence of float, optional
        Relative practice selection weights.
    parcel_probs : sequence of float, optional
        Relative site selection weights.
    eligible : mapping or None, optional
        Explicit eligible codes per site; None makes all configured codes
        eligible at each synthetic site.

    Returns
    -------
    BMPEligibilityPool
        Unused physical site/practice pairs and their active sampling support.
    """
    if eligible is None:
        eligible = {pid: cps for pid in pids}
    return BMPEligibilityPool(pids, cps, bmp_probs, parcel_probs,
                              eligible_cps_by_pid=eligible)


def _context(pool, seed=3):
    """Provide the physical arrays and random generator used by the selector.

    Parameters
    ----------
    pool : BMPEligibilityPool
        Site/practice definitions supplying the sampling arrays.
    seed : int, optional
        Reproducible physical random seed.

    Returns
    -------
    types.SimpleNamespace
        Complete synthetic physical selection state, with no scientific model.
    """
    return SimpleNamespace(parcel_selection_ids=pool.selection_pids,
                           parcel_selection_probs=pool.parcel_probabilities,
                           bmp_cps=pool.bmp_cps, bmp_selection_probs=pool.bmp_probabilities,
                           parcel_ids=pool.selection_pids,
                           selection_source_idxs=range(len(pool.selection_pids)),
                           rng=np.random.default_rng(seed), logger=_Logger())


def test_sparse_eligible_site_is_selected_without_retry_exhaustion():
    """One eligible site among a thousand remains reachable in one draw."""
    pids = tuple(str(i) for i in range(1000))
    pool = _pool(pids=pids, cps=(313,), bmp_probs=(1,), parcel_probs=(0.001,) * 1000,
                 eligible={'999': [313]})
    ctx = _context(pool)
    assert pool.active_selection_indices().tolist() == [999]
    index = sample_parcel_index(ctx, pool.active_selection_indices())
    assert index == 999
    cps = pool.select_bmp(pids[index], ctx.rng)
    assert cps == 313
    pool.record_placement(pids[index], cps)
    assert pool.active_selection_indices().size == 0


def test_explicit_eligibility_and_consumed_pairs_are_enforced():
    """A selected code must be eligible and cannot be applied twice at one site."""
    pool = _pool(eligible={'1': [313, 590], '2': [590]})
    ctx = _context(pool)
    assert pool.eligible_indices('1') == [0, 1]
    assert pool.eligible_indices('2') == [1]
    assert pool.select_bmp('2', ctx.rng) == 590
    pool.record_placement('2', 590)
    assert pool.eligible_indices('2') == []
    assert pool.active_selection_indices().tolist() == [0]
    with pytest.raises(ValueError, match='not selectable'):
        pool.record_placement('2', 590)
    with pytest.raises(ValueError, match='no selectable'):
        pool.select_bmp('2', ctx.rng)


def test_parcel_probabilities_are_conditional_on_active_pool():
    """Exhausted sites leave the draw while remaining relative weights are preserved."""
    pool = _pool(pids=('1', '2', '3'), cps=(590,), bmp_probs=(1,),
                 parcel_probs=(0.5, 0.3, 0.2))
    pool.record_placement('1', 590)
    ctx = _context(pool, seed=5)
    draws = [sample_parcel_index(ctx, pool.active_selection_indices()) for _ in range(8000)]
    assert set(draws) == {1, 2}
    assert abs(draws.count(1) / len(draws) - 0.6) < 0.03


def test_bmp_probabilities_are_conditional_on_site_eligibility():
    """Practice weights are normalized over eligible codes at the selected site."""
    pool = _pool(pids=('1',), cps=(313, 590, 340), bmp_probs=(0.6, 0.1, 0.3),
                 parcel_probs=(1,), eligible={'1': [590, 340]})
    ctx = _context(pool, seed=9)
    assert pool.eligible_indices('1') == [1, 2]
    draws = [pool.select_bmp('1', ctx.rng) for _ in range(8000)]
    assert set(draws) == {340, 590}
    assert abs(draws.count(590) / len(draws) - 0.25) < 0.03


def test_zero_weight_practice_remains_eligible_but_is_never_selected():
    """Zero-weight eligibility does not keep an otherwise exhausted site active."""
    pool = _pool(pids=('1',), cps=(590, 313), bmp_probs=(0, 1),
                 parcel_probs=(1,), eligible={'1': [590]})
    assert pool.eligible_indices('1') == [0]
    assert pool.active_selection_indices().size == 0


def test_zero_weight_site_is_excluded_from_sampling():
    """A site with zero selection weight remains outside the active draw pool."""
    pool = _pool(pids=('1', '2'), cps=(590,), bmp_probs=(1,), parcel_probs=(0, 1))
    assert pool.active_selection_indices().tolist() == [1]
    pool.record_placement('2', 590)
    assert pool.active_selection_indices().size == 0


def test_seeded_placement_order_preserves_current_weighted_selection():
    """The retained stochastic algorithm produces the same seeded eligible pairs."""
    pool = _pool(pids=('1', '2', '3'), cps=(313, 590), bmp_probs=(0.5, 0.5),
                 parcel_probs=(0.2, 0.3, 0.5),
                 eligible={'1': [313, 590], '2': [590], '3': [590]})
    ctx = _context(pool, seed=11)
    selector = PhysicalPlacementSelector(ctx, eligible_cps_by_pid=pool.eligible_cps_by_pid)
    placements = []
    while (choice := selector.next_placement(ctx)) is not None:
        placements.append((choice.pid, choice.cps))
        selector.mark_applied(choice)
    assert placements == [('1', 313), ('3', 590), ('1', 590), ('2', 590)]
    assert len(placements) == len(set(placements))


def test_empty_selection_pool_raises_before_sampling():
    """Selecting from an exhausted physical pool produces an explicit error."""
    ctx = _context(_pool())
    with pytest.raises(ValueError, match='no eligible parcels'):
        sample_parcel_index(ctx, [])
