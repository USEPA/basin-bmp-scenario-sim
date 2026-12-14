"""One monetary convention for generated and saved physical inventories."""
from copy import deepcopy
import math

import pytest

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.money import cents_usd, inventory_cost_usd, rounded_usd
from basin_bmp_sim.domain.inventory import validate_inventory


def _projects(*, budget=None, components=(("usd/project", 100.01),), area=1.):
    """Prepare three identical sites with a single fixed-price practice.

    Parameters
    ----------
    budget : float or None, optional
        Inventory spending limit in USD, if configured.
    components : tuple, optional
        Unit and price pairs to extend over each physical placement.
    area : float, optional
        Area of each field in hectares.

    Returns
    -------
    BMPStrategy
        Generation strategy for three field placements.
    """
    costs = [dict(unit=unit, statistics={"value": value}) for unit, value in components]
    cfg = dict(schema_version=1, n_realizations=1, base_seed=42, max_placements=3,
               practices=[dict(cps=340, weight=1, cost_components=costs)],
               parcels=[dict(pid=pid, weight=1, area_ha=area, perim_m=800., eligible_cps=[340])
                        for pid in ("a", "b", "c")])
    if budget is not None:
        cfg["budget_usd"] = budget
    return BMPStrategy(cfg)


@pytest.mark.parametrize("limit,count", [
    (None, 3), (300.02, 2), (300.03, 3), (300.04, 3), (300.0249, 2), (300.025, 3),
])
def test_placement_limit_and_budget_agree_at_cent_boundaries(limit, count):
    """Charge the same three $100.01 projects with or without a budget.

    Parameters
    ----------
    limit : float or None
        Configured ceiling, including half-cent boundary cases.
    count : int
        Number of affordable placements.
    """
    strategy = _projects(budget=limit)
    inventory = strategy.generate(1, 42)
    assert inventory["bmp_count"] == count
    assert inventory["stop_reason"] == ("budget_limit" if count == 2 else "placement_limit")
    assert inventory["total_cost_usd"] == (200.02 if count == 2 else 300.03)
    assert inventory_cost_usd(inventory) == inventory["total_cost_usd"]
    assert all(row["cost_usd"] == 100.01 for row in inventory["placements"])


def test_extend_components_and_round_only_the_whole_placement():
    """Keep fractional rates and round each complete project exactly once."""
    costs = (("usd/ha", .001), ("usd/project", .002))
    inv = _projects(budget=.03, components=costs, area=3.).generate(1, 42)
    assert [p["cost_usd"] for p in inv["placements"]] == [.01, .01, .01]
    assert inv["total_cost_usd"] == .03
    # Decimal 0.29 * 3.5 = 1.015, even when the binary product is below the tie.
    inv = _projects(components=(("usd/ha", .29),), area=3.5).generate(1, 42)
    assert inv["total_cost_usd"] == 3.06
    assert rounded_usd(math.nextafter(1.005, 0.)) == 1.
    assert rounded_usd(1.005) == 1.01
    assert rounded_usd(math.nextafter(1.005, 2.)) == 1.01


def test_legacy_subcent_total_remains_readable_without_mutation():
    """Check saved totals against the original sum and book each project once."""
    inv = _projects().generate(1, 42)
    for placement in inv["placements"]:
        placement["cost_usd"] = .005
    inv["total_cost_usd"] = .015
    original = deepcopy(inv)
    validate_inventory(inv)
    assert inventory_cost_usd(inv) == .03
    assert inv == original
    inv["total_cost_usd"] = .04
    with pytest.raises(ValueError, match="total cost"):
        validate_inventory(inv)


def test_large_inventory_does_not_hide_a_one_cent_discrepancy():
    """Reject corrupted totals even when the relative error is very small."""
    inv = _projects(components=(("usd/project", 1e10),)).generate(1, 42)
    inv["total_cost_usd"] += .01
    with pytest.raises(ValueError, match="total cost"):
        validate_inventory(inv)


def test_older_inventory_can_replay_sequential_subcent_additions():
    """Read prior totals even if built-in sum uses compensated addition."""
    inv = _projects().generate(1, 42)
    total = 0.
    for placement, cost in zip(inv["placements"], (10000000.001, 10000000.002, 10000000.002)):
        placement["cost_usd"] = cost
        total += cost
    inv["total_cost_usd"] = total
    validate_inventory(inv)
    assert inventory_cost_usd(inv) == 30000000.


def test_unknown_items_and_total_only_rows_stay_distinct():
    """Support summary-only records while preserving explicit unknown charges."""
    assert inventory_cost_usd({"placements": [], "total_cost_usd": 0.}) == 0.
    assert inventory_cost_usd({"total_cost_usd": 1.005}) == 1.01
    row = {"total_cost_usd": 1.005, "placements": [{"pid": "parcel"}]}
    assert inventory_cost_usd(row) == 1.01
    row["placements"][0]["cost_usd"] = None
    assert inventory_cost_usd(row) is None


def test_overflow_and_lost_cent_are_reported_before_serialization():
    """Fail clearly when an extended amount or total cannot be saved in USD."""
    for rate in (1e308, 4e307):
        with pytest.raises(ValueError, match="Nonfinite realized BMP cost"):
            _projects(components=(("usd/ha", rate),), area=2.).generate(1, 42)
    with pytest.raises(ValueError, match="cent precision"):
        cents_usd(10**18 + 1)
