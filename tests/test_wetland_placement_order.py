"""Field treatment before and after a wetland below a monitoring station."""

import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_payload, fixed_inventory
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy


@pytest.fixture(params=["statistical_multi", "mixed_plet"])
def nested_case(request):
    """Set both formulations to 7.62 surface and 5.08 subsurface kg TN/ha/yr.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Bundled formulation selected for this run.

    Returns
    -------
    tuple of dict
        Annual input payload and failure configuration for two one-hectare parcels.
    """
    data, cfg, _ = _case(request.param)
    cfg.update(bmp_fail_rate=0., bmp_fail_reduction=0.)
    # P2 drains through the upper gauge, P1 and then the lower gauge.
    data.update(
        parcel_ids=["P1", "P2"], pid_to_index={"P1": 0, "P2": 1},
        parcel_area_ha=[1., 1.], parcel_perim_m=[400., 400.],
        parcel_up_idxs=[[1], []], parcel_out_oids=[["lower"], ["upper", "lower"]],
        outlet_oids=["upper", "lower"], pollutants=["TN"], bmp_cps=[340, 656],
        bmp_efficiency_stats={
            340: [{"surface": {"value": .5}, "subsurface": {"value": 0.}}],
            656: [{"surface": {"value": .4}, "subsurface": {"value": .2}}],
        },
    )
    factors = data["delivery_coeffs"]["P1", "O1"]
    data["delivery_coeffs"] = {
        ("P1", "lower"): factors,
        ("P2", "upper"): dict(factors, ndr_f_to_s=.8),
        ("P2", "lower"): dict(factors, ndr_f_to_s=.8, ndr_s_to_o=.625),
    }
    if request.param == "statistical_multi":
        data["pollutant_load_rate_stats"] = [[{"value": 12.7}], [{"value": 12.7}]]
        data["pollutant_load_rate_pathway_fractions"] = {"surface": .6, "subsurface": .4}
    else:
        # CN 80 gives 2.5 inches of storage. Eight 2.5-inch storms with
        # zero abstraction yield 10 inches of runoff. Infiltration is 5 inches.
        # At 3 and 4 mg/L respectively, multiply each flux by 0.254 for kg/ha.
        plet = data["plet_inputs"]
        plet["value"] = plet.parameter.map(dict(
            avg_rain_in=2.5, annual_precip_in=20., rain_days=8.,
            rain_correction_fraction=1., runoff_day_fraction=1., ia_ratio=0.,
            land_cover="cropland", hsg="B",
        ))
        lookup = data["load_generation"]["_hydrology_lookup_table"]
        lookup["value"] = lookup.parameter.map({"cn": 80., "infiltration_fraction": .25})
        data["rusle_inputs"] = None
        for key, value in (("pollutant_concentrations", 3.), ("groundwater_concentrations", 4.)):
            table = data[key]
            data[key] = table[table.pollutant == "TN"].assign(value=value)
    return data, cfg


def _inventory(data, codes, fraction=.5):
    """Place a wetland on P1 and a field practice on P2 in the requested order.

    Parameters
    ----------
    data : dict
        Two one-hectare parcels with P2 upstream from P1.
    codes : tuple of int
        Order of physical placements.
    fraction : float, optional
        Fraction of P2 draining into the wetland.

    Returns
    -------
    dict
        Physical inventory with a three-to-one catchment-to-wetland ratio.
    """
    inventory = fixed_inventory(data, codes=codes)
    for placement in inventory["placements"]:
        design = placement["design"]
        if placement["cps"] == 340:
            placement["pid"] = design["treated"][0]["pid"] = "P2"
        else:
            area = (1. + fraction) / 4
            design["cost_quantity_ha"] = area
            design["metadata"].update(wetland_area_ha=area, catchment_to_wetland_ratio=3.,
                                      impacted_pids="P1,P2")
            design["treated"].append({"pid": "P2", "fraction": fraction})
    return inventory


@pytest.mark.parametrize("codes", [(340, 656), (656, 340)])
def test_field_and_downstream_wetland_order(nested_case, codes):
    """Check initial, intermediate, final and marginal loads at both gauges.

    Parameters
    ----------
    nested_case : tuple
        Matched inputs for a bundled formulation.
    codes : tuple of int
        Placement order for the field practice and downstream wetland.
    """
    data, cfg = nested_case
    values, impacts, diagnostics = evaluate_payload(data, cfg, inventory=_inventory(data, codes))
    # At the upper gauge only P2's surface load is halved by the field BMP.
    # At the lower gauge P1 contributes 7.62*.6 + 5.08*.8 = 8.636.
    # P2 contributes .5*(7.62*.5*.8 + 5.08*.9) = 3.810 after both BMPs.
    field_first = codes[0] == 340
    upper_after_field = (7.62 * .5 + 5.08) * .8
    for outlet, baseline, intermediate, final in [
        ("upper", 10.16, upper_after_field if field_first else 10.16, upper_after_field),
        ("lower", 19.05, 17.145 if field_first else 13.970, 12.446),
    ]:
        assert values["TN_export"][outlet] == pytest.approx({"baseline": baseline, "scenario": final})
        trajectory = [row["scenario"]["TN_export"][outlet] for row in diagnostics["sequence"]]
        assert trajectory == pytest.approx([intermediate, final])
        changes = [row["changes"]["TN_export"][outlet] for row in impacts]
        assert changes == pytest.approx([intermediate - baseline, final - intermediate])
        assert baseline + sum(changes) == pytest.approx(final)


def test_complete_downstream_removal_leaves_upstream_field_treatable(nested_case):
    """An exhausted downstream source can still respond at its upstream gauge.

    Parameters
    ----------
    nested_case : tuple
        Matched inputs for a bundled formulation.
    """
    data, cfg = nested_case
    data["bmp_efficiency_stats"][656] = [{"surface": {"value": 1.}, "subsurface": {"value": 1.}}]
    inventory = _inventory(data, (656, 340), fraction=1.)
    values, impacts, diagnostics = evaluate_payload(data, cfg, inventory=inventory)
    assert values["TN_export"]["upper"]["scenario"] == pytest.approx((7.62 * .5 + 5.08) * .8)
    assert values["TN_export"]["lower"]["scenario"] == pytest.approx(0.)
    assert diagnostics["sequence"][0]["scenario"]["TN_export"] == pytest.approx(
        {"upper": 10.16, "lower": 0.}
    )
    assert impacts[1]["changes"]["TN_export"] == pytest.approx({"upper": -3.048, "lower": 0.})


def test_failed_wetland_and_field_leave_all_gauges_unchanged(nested_case):
    """Zero residual efficiency must produce no actual or attributed change.

    Parameters
    ----------
    nested_case : tuple
        Matched inputs for a bundled formulation.
    """
    data, cfg = nested_case
    cfg["bmp_fail_rate"] = 1.
    values, impacts, diagnostics = evaluate_payload(data, cfg, inventory=_inventory(data, (656, 340)))
    assert all(row["failed"] for row in diagnostics["tables"]["bmps"])
    for outlet, baseline in (("upper", 10.16), ("lower", 19.05)):
        assert values["TN_export"][outlet]["scenario"] == pytest.approx(baseline)
        assert [row["changes"]["TN_export"][outlet] for row in impacts] == pytest.approx([0., 0.])
        assert [row["scenario"]["TN_export"][outlet] for row in diagnostics["sequence"]] == pytest.approx(
            [baseline, baseline]
        )


def test_ineligible_upstream_parcel_contributes_at_both_gauges(nested_case):
    """Keep P2's full source at the upper gauge despite its placement ineligibility.

    Parameters
    ----------
    nested_case : tuple
        Matched inputs for a bundled formulation.
    """
    data, cfg = nested_case
    strategy = BMPStrategy({
        "schema_version": 1, "base_seed": 1, "n_realizations": 1, "max_placements": 1,
        "practices": [{"cps": 656, "weight": 1}],
        "parcels": [
            {"pid": "P1", "area_ha": 1., "perim_m": 400., "weight": 1,
             "eligible_cps": [656], "downstream_pid": None},
            {"pid": "P2", "area_ha": 1., "perim_m": 400., "weight": 1,
             "eligible_cps": [], "downstream_pid": "P1"},
        ],
    })
    inventory = strategy.generate(1, 1)
    assert inventory["placements"][0]["design"]["treated"] == [
        {"pid": "P1", "fraction": 1.}, {"pid": "P2", "fraction": 1.},
    ]
    values, impacts, _ = evaluate_payload(data, cfg, inventory=inventory)
    assert values["TN_export"]["upper"] == pytest.approx({"baseline": 10.16, "scenario": 10.16})
    assert values["TN_export"]["lower"] == pytest.approx({"baseline": 19.05, "scenario": 8.636 * 1.5})
    assert impacts[0]["changes"]["TN_export"]["upper"] == pytest.approx(0.)


def test_adverse_field_response_reaches_both_gauges(nested_case):
    """An increased source load reaches the lower gauge after wetland treatment.

    Parameters
    ----------
    nested_case : tuple
        Matched inputs for a bundled formulation.
    """
    data, cfg = nested_case
    data["bmp_efficiency_stats"][340][0]["surface"]["value"] = -.25
    values, impacts, _ = evaluate_payload(data, cfg, inventory=_inventory(data, (656, 340)))
    # The extra 25% of field surface load bypasses the wetland at the
    # upper gauge. Half drains to the 40%-effective wetland below it.
    extra = 7.62 * .25
    added = {"upper": .8 * extra, "lower": .5 * (1 - .5 * .4) * extra}
    assert impacts[1]["changes"]["TN_export"] == pytest.approx(added)
    for gauge, after_wetland in (("upper", 10.16), ("lower", 13.97)):
        assert values["TN_export"][gauge]["scenario"] == pytest.approx(after_wetland + added[gauge])
