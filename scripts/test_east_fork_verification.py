"""Analytical controls and failure cases for the East Fork comparison scripts."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from basin_bmp_sim.common.random_streams import experiment_evaluation_seed
from scripts.east_fork_matched import quantile_mean
from scripts.east_fork_studies import footprint
from scripts.east_fork_verification import compare, grid, summarize


def test_quantile_mean_integrates_uneven_segments():
    """The low and high tails contribute according to probability mass."""
    assert quantile_mean({"min": 0, "p10": 2, "p50": 4, "max": 6}) == pytest.approx(3.8)
    assert quantile_mean({"min": 35, "p05": 40, "p50": 52, "p95": 72, "max": 85}) == pytest.approx(54.4)
    for extra in ({"p50": -1}, {"p05": 11}, {"p100": 5}, {"p50": np.nan}):
        with pytest.raises(ValueError):
            quantile_mean({"min": 0, "max": 10, **extra})


def test_full_field_area_counts_overlap_once():
    """Two practices on a single field have one physical footprint."""
    parcel = dict(pid="7", design=dict(family="infield", cost_quantity_ha=2.5,
                                      treated=[dict(pid="7", fraction=1.)]))
    second = deepcopy(parcel)
    inventory = dict(placements=[parcel, second])
    assert footprint(inventory) == dict(host_ids="7", placements=2, unique_area_ha=2.5,
                                        placement_area_ha=5.)
    second["design"]["cost_quantity_ha"] = 1.
    with pytest.raises(ValueError, match="whole-field"):
        footprint(inventory)
    second["design"]["cost_quantity_ha"] = 2.5
    second["design"]["treated"][0]["fraction"] = .5
    with pytest.raises(ValueError, match="whole-field"):
        footprint(inventory)


def _cell(i, reduction, cost, replicate=1):
    """Make a fully specified synthetic simulation coordinate.

    Parameters
    ----------
    i : int
        Inventory number.
    reduction : float
        Delivered annual benefit for TN.
    cost : float
        Total inventory price.
    replicate : int
        Conditional replicate number.

    Returns
    -------
    dict
        One annual evaluation for a fixed parameter set.
    """
    return dict(inventory_id=i, parameter_set_id=1, replicate_id=replicate,
                seed=experiment_evaluation_seed(901, 1, i, replicate), inventory_seed=42 + i,
                inventory_sha256=str(i), host_ids=str(i), placements=1, cost_usd=cost,
                unique_area_ha=1., placement_area_ha=1., TN_baseline=1000., TN_scenario=1000. - reduction,
                TP_baseline=10., TP_scenario=12., TSS_baseline=200., TSS_scenario=194.)


def test_grid_reorders_rows_and_rejects_partial_or_changed_designs():
    """Misaligned seeds, missing cells and changing prices invalidate pairing."""
    a = _cell(1, 150, 10)
    b = _cell(1, 160, 10, 2)
    assert grid([b, a], (1, 1, 2)) == [a, b]
    for cells in ([a], [a, a], [a, dict(b, seed=0)], [a, dict(b, cost_usd=11)]):
        with pytest.raises(ValueError):
            grid(cells, (1, 1, 2))


def test_thresholds_are_inclusive_and_reductions_keep_their_sign():
    """One joint hit and two marginal hits out of three."""
    rows = [_cell(1, 100, 20000), _cell(2, 101, 20000.01), _cell(3, 99, 0)]
    measures, events = summarize(rows, (3, 1, 1), 100, 20000)
    assert measures["TP_reduction"] == -2
    assert measures["TSS_reduction"] == 6
    assert measures["TN_reduction"] == 100
    assert measures["target_hits"] == measures["affordable_hits"] == 2
    assert measures["joint_estimate"] == pytest.approx(1 / 3)
    assert events["joint"].ravel().tolist() == [True, False, False]
    for field in ("cost_usd", "TN_baseline", "TSS_scenario"):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], **{field: float("nan")})], (1, 1, 1), 100, 20000)


def test_paired_contrasts_preserve_ties_and_rank_within_case():
    """Paired differences keep uncertainty even when the hit counts are equal."""
    a = ("statistical", "fixed", "329")
    b = ("statistical", "fixed", "340")
    c = ("statistical", "variable", "329")
    before = {a: [_cell(1, 105, 100), _cell(2, 80, 110)],
              b: [_cell(1, 120, 100), _cell(2, 80, 110)],
              c: [_cell(1, 180, 100), _cell(2, 175, 110)]}
    after = deepcopy(before)
    after[a] = [_cell(1, 95, 100), _cell(2, 145, 110)]
    rows = compare(before, after, (2, 1, 1), matched=True)
    assert [r["TN_reduction_rank"] for r in rows[:3]] == [2, 1, -1]
    assert [r["joint_estimate_rank"] for r in rows[:3]] == [1, 1, 0]
    assert rows[2]["joint_estimate"] == 0
    assert rows[2]["joint_mcse"] == pytest.approx(1 / np.sqrt(2))
    assert "joint_estimate_rank" not in rows[-1]
    after[a][0]["inventory_sha256"] = "changed"
    with pytest.raises(ValueError, match="pairing"):
        compare(before, after, (2, 1, 1), matched=True)
    assert compare(before, after, (2, 1, 1))[2]["TN_reduction"] == 27.5
    after[a][0]["inventory_seed"] += 1
    with pytest.raises(ValueError, match="pairing"):
        compare(before, after, (2, 1, 1))
