"""Host constraints and separate physical and scientific identities for grassed BMPs."""
from copy import deepcopy

import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_payload, fixed_inventory
from test_input_scopes import Logger

from basin_bmp_sim.bmp_generation.cost_tables import load_cost_table
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.annual.bmp_response import _load_bmp_efficiency
from basin_bmp_sim.domain.inventory import validate_inventory
from basin_bmp_sim.outputs.inventory_sources import _validate_physical_identity


def _square(depth, *, code=412, deterministic=True, budget=100):
    """Generate a single design on a five metre square with a known cost rate.

    Parameters
    ----------
    depth : float
        Width of the grassed practice in feet.
    code : int, optional
        Practice to install.
    deterministic : bool, optional
        Use fixed length and treatment fractions.
    budget : float, optional
        Spending limit in dollars.

    Returns
    -------
    dict
        Inventory generated on the square.
    """
    return BMPStrategy({
        "schema_version": 1, "base_seed": 42, "n_realizations": 1, "max_placements": 1,
        "deterministic_design": deterministic, "buffer_depth_ft": depth, "budget_usd": budget,
        "practices": [{"cps": code, "weight": 1, "cost_components": [
            {"unit": "usd/ha", "statistics": {"value": 1000.}}]}],
        "parcels": [{"pid": "square", "area_ha": .0025, "perim_m": 20.,
                     "weight": 1, "eligible_cps": [code]}],
    }).generate(1, 42)


def test_infeasible_grass_fails_before_budget_or_pricing():
    """Reject the 53.34 square metre proposal even under a zero budget."""
    with pytest.raises(ValueError, match=r"square.*53\.34 m².*host 25 m²"):
        _square(35, budget=0)
    with pytest.raises(ValueError, match="Grassed (footprint|width)"):
        _square(35, deterministic=False)
    assert _square(5 / .3048)["total_cost_usd"] == 2.50
    with pytest.raises(ValueError, match="exceeds host area"):
        _square(5.00001 / .3048)


@pytest.mark.parametrize("code", [393, 412])
def test_cost_uses_installation_and_response_uses_contributing_area(code):
    """Keep the installation area separate from the contributing area.

    Parameters
    ----------
    code : int
        Filter strip or grassed waterway.
    """
    placement = _square(10, code=code)["placements"][0]
    assert placement["cps"] == code
    design = placement["design"]
    assert design["metadata"] == pytest.approx({
        "linear_length_m": 5., "width_m": 3.048, "buffer_area_ha": .001524,
        "portion_treated": .25, "contributing_area_ha": .000625,
    })
    assert design["cost_quantity_ha"] == pytest.approx(.001524)
    assert placement["cost_usd"] == 1.52


def test_saved_grass_design_metadata_must_agree_with_dimensions():
    """Check the product of dimensions, the priced area and the contributing area."""
    inventory = _square(10)
    design = inventory["placements"][0]["design"]
    design["metadata"]["width_m"] = 4.
    with pytest.raises(ValueError, match="length times width"):
        validate_inventory(inventory)
    design["metadata"]["width_m"] = 3.048
    design["cost_quantity_ha"] = .001
    with pytest.raises(ValueError, match="cost quantity"):
        validate_inventory(inventory)
    design["cost_quantity_ha"] = .001524
    design["metadata"]["contributing_area_ha"] = .001524
    domain = dict(index={"square": 0}, families={412: "grassed"}, eligible={"square": [412]},
                  ids=["square"], areas=[.0025], perimeters=[20.], upstream=[[]])
    with pytest.raises(ValueError, match="contributing area"):
        _validate_physical_identity(inventory, 1, "hash", domain)
    design["metadata"].pop("contributing_area_ha")
    design["metadata"].pop("width_m")
    _validate_physical_identity(inventory, 1, "hash", domain)
    design["metadata"]["buffer_area_ha"] = design["cost_quantity_ha"] = .005334
    with pytest.raises(ValueError, match="exceeds host area"):
        _validate_physical_identity(inventory, 1, "hash", domain)
    design["metadata"]["buffer_area_ha"] = design["cost_quantity_ha"] = .001524
    design["metadata"]["linear_length_m"] = 1.
    with pytest.raises(ValueError, match="width exceeds"):
        _validate_physical_identity(inventory, 1, "hash", domain)


@pytest.mark.parametrize("case", ["statistical_multi", "mixed_plet"])
def test_annual_grassed_practices_are_distinct_and_check_legacy_designs(case):
    """Read earlier schema v1 records without assigning one practice the other's rates.

    Parameters
    ----------
    case : str
        Annual scientific formulation fixture.
    """
    shared, cfg, _ = _case(case)
    shared["bmp_cps"].append(393)
    shared["bmp_efficiency_stats"][393] = deepcopy(shared["bmp_efficiency_stats"][412])
    for stats in shared["bmp_efficiency_stats"][393][0].values():
        stats["value"] = 0.
    for code, label in [(393, "Filter Strip"), (412, "Grassed Waterway")]:
        inventory = fixed_inventory(shared, codes=[code])
        before = deepcopy(inventory)
        values, _, diagnostics = evaluate_payload(shared, cfg, inventory=inventory)
        assert inventory == before
        record = diagnostics["tables"]["bmps"][0]
        assert (record["cps"], record["cps_name"]) == (code, label)
        assert record["width_m"] == pytest.approx(3.048)
        assert record["contributing_area_ha"] == pytest.approx(.25 * shared["parcel_area_ha"][0])
        assert diagnostics["tables"]["bmp_summary"][0]["linear_length_m_count"] == 1
        tn = values["TN_export"]["O1"]
        if code == 393:
            assert tn["baseline"] == pytest.approx(tn["scenario"])
        else:
            assert tn["scenario"] < tn["baseline"]
        design = inventory["placements"][0]["design"]
        design["metadata"]["buffer_area_ha"] = design["cost_quantity_ha"] = shared["parcel_area_ha"][0] * 2.
        with pytest.raises(ValueError, match="exceeds host area"):
            evaluate_payload(shared, cfg, inventory=inventory)


def test_mismatched_cost_and_efficiency_identities_are_rejected(tmp_path):
    """Require consistent names in active named cost and response records.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for two intentionally conflicting input tables.
    """
    path = tmp_path / "cost.csv"
    path.write_text("cps,bmp_name,cost_component,unit,value\n"
                    "393,Grassed Waterway,earthwork,USD/ha,1000\n"
                    "412,Grassed Waterway,earthwork,USD/ha,1000\n")
    with pytest.raises(ValueError, match="conflicts with CPS 393"):
        load_cost_table(path, [393], Logger())
    assert load_cost_table(path, [412], Logger())["cps"].tolist() == [412]
    path.write_text("cps,BMP Name,pathway,Pollutant,Value\n"
                    "412,Buffer - Grass (35ft wide),Surface,TN,0.34\n")
    with pytest.raises(ValueError, match="conflicts with CPS 412"):
        _load_bmp_efficiency({"bmp_efficiency": str(path)}, [412], ["TN"], Logger())
