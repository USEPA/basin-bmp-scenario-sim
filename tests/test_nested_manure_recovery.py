"""Manure transferred upstream of a wetland must reach the intermediate gauge."""

import numpy as np
import pytest
from shapely.geometry import box

from annual_input_fixtures import evaluate_payload, fixed_inventory
from test_plet_end_to_end_regression import _config, _single_mass_afo_payload


@pytest.mark.parametrize("wetland_first", [True, False])
def test_nested_recovery_after_complete_surface_removal(wetland_first):
    """Separate direct feedlot removal from increased manure on an upstream field.

    Parameters
    ----------
    wetland_first : bool
        Whether the wetland has already removed all field surface export at
        the lower gauge when the feedlot practice increases collection.
    """
    data = _single_mass_afo_payload(statistical=True)
    afo = data["afo_inputs"]
    afo["management"][0]["collection_fraction"] = .5
    afo["feedlot_manure_effects"] = [
        {"afo_id": "demo", "cps": 340, "additional_collection_fraction": .5}
    ]
    # P1 hosts the operation and wetland. P2 receives all the manure.
    afo["fields"][0]["pid"] = "P2"
    afo["area_ha"]["P2"] = 1.
    afo["eligible"]["P2"] = True
    afo["geometry"]["P2"] = box(100, 0, 200, 100)
    links = {"P1": ["LOWER"], "P2": ["UPPER", "LOWER"]}
    unit_delivery = data["delivery_coeffs"]["P1", "O1"]
    data.update(
        parcel_ids=list(links), pid_to_index={"P1": 0, "P2": 1},
        parcel_area_ha=np.ones(2), parcel_perim_m=np.full(2, 400.),
        parcel_up_idxs=[[1], []], parcel_out_oids=list(links.values()),
        outlet_oids=["UPPER", "LOWER"], bmp_cps=[340, 656],
        delivery_coeffs={(pid, oid): unit_delivery.copy() for pid in links for oid in links[pid]},
        pollutant_load_rate_stats=data["pollutant_load_rate_stats"] * 2,
    )
    data["bmp_efficiency_stats"][656] = [
        {"surface": {"value": 1.}, "subsurface": {"value": 0.}} for _ in data["pollutants"]
    ]
    codes = [656, 340] if wetland_first else [340, 656]
    inventory = fixed_inventory(data, codes=codes)
    inventory["placements"][codes.index(656)]["design"].update(
        cost_quantity_ha=.5,
        metadata={"wetland_area_ha": .5, "catchment_to_wetland_ratio": 3.,
                  "impacted_pids": "P1,P2"},
        treated=[{"pid": pid, "fraction": 1.} for pid in links],
    )
    values, impacts, diagnostics = evaluate_payload(data, _config(), inventory=inventory)

    # One hectare each, with 0.2 ha of P1 displaced by the feedlot.
    # Collection increases from 50% to 75%, raising field manure export by 50%.
    for metric, background, subsurface, feedlot_eff, field_fraction in (
        ("TN_export", 5., 2., .5, .2), ("TP_export", 1.5, .5, .25, .04),
    ):
        upper = values[metric]["UPPER"]["baseline"]
        lower = values[metric]["LOWER"]["baseline"]
        manure = upper - background
        feedlot = lower - upper - .8 * background
        # There is no handling or off-site loss here. Infer production
        # independently from the untreated upper gauge and the original
        # field fraction. Only 25% remains uncollected after recovery.
        produced = manure / (.5 * field_fraction)
        assert manure > 0 and feedlot > .25 * produced
        before = {"UPPER": upper, "LOWER": lower}
        for i, cps in enumerate(codes):
            if cps == 340:
                upper += .5 * manure
                feedlot = .25 * produced * (1. - feedlot_eff)
            # Complete wetland treatment leaves only groundwater and direct
            # feedlot discharge downstream, even after additional collection.
            lower = (1.8 * subsurface if 656 in codes[:i + 1] else upper + .8 * background) + feedlot
            after = {"UPPER": upper, "LOWER": lower}
            assert diagnostics["sequence"][i]["scenario"][metric] == pytest.approx(after)
            assert impacts[i]["changes"][metric] == pytest.approx(
                {gauge: after[gauge] - before[gauge] for gauge in after}
            )
            before = after
        for gauge, expected in before.items():
            assert values[metric][gauge]["scenario"] == pytest.approx(expected)
