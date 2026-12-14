"""Independent outlet mass checks for fixed wetland inventories on nested networks."""
from copy import deepcopy
import logging

import numpy as np
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import fixed_inventory, science_inputs
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory


def _run(downstream, delivery, wetlands):
    """Evaluate fixed designs on one-hectare sources and reconcile every step.

    Parameters
    ----------
    downstream : dict
        Immediate downstream parcel of each source, or None at the boundary.
    delivery : dict
        Source-outlet pairs mapped to field-to-stream and stream-to-outlet
        factors, first for nutrients and then for sediment.
    wetlands : list of dict
        Ordered treatment fractions for each design, with its host first.

    Returns
    -------
    tuple
        Final metrics, signed placement impacts and actual outlet trajectories.
    """
    payload, cfg, _ = _case("statistical_multi")
    ids = list(downstream)
    payload.update(
        parcel_ids=ids, pid_to_index={pid: i for i, pid in enumerate(ids)},
        parcel_area_ha=np.ones(len(ids)), parcel_perim_m=np.full(len(ids), 400.),
        parcel_up_idxs=[[i for i, p in enumerate(ids) if downstream[p] == host] for host in ids],
        parcel_out_oids=[[oid for p, oid in delivery if p == pid] for pid in ids],
        outlet_oids=sorted({oid for _, oid in delivery}),
        delivery_coeffs={
            key: dict(ndr_f_to_s=n1, ndr_s_to_o=n2, sdr_f_to_s=s1, sdr_s_to_o=s2)
            for key, (n1, n2, s1, s2) in delivery.items()
        },
        pollutant_load_rate_stats=payload["pollutant_load_rate_stats"] * len(ids),
    )
    inventory = fixed_inventory(payload, codes=[656], cost=None)
    template, = inventory["placements"]
    inventory.update(placements=[], bmp_count=len(wetlands))
    for number, fractions in enumerate(wetlands, 1):
        placement = deepcopy(template)
        placement.update(placement_id=number, pid=next(iter(fractions)))
        placement["design"].update(
            cost_quantity_ha=.5,
            metadata=dict(wetland_area_ha=.5, catchment_to_wetland_ratio=sum(fractions.values()) / .5 - 1,
                          impacted_pids=",".join(fractions)),
            treated=[dict(pid=pid, fraction=fraction) for pid, fraction in fractions.items()],
        )
        inventory["placements"].append(placement)

    args = cfg, science_inputs(payload), inventory
    logger = logging.getLogger(__name__)
    values, impacts, diagnostics = evaluate_annual_inventory(
        *args, np.random.default_rng(3), logger, diagnostics=True,
    )
    assert values == evaluate_annual_inventory(*args, np.random.default_rng(3), logger)
    assert (values, impacts) == evaluate_annual_inventory(
        *args, np.random.default_rng(3), logger, attributed_impacts=True,
    )
    sequence = diagnostics["sequence"]
    assert len(impacts) == len(sequence) == len(wetlands)
    for metric, gauges in values.items():
        for oid, row in gauges.items():
            mass = row["baseline"]
            for i, (impact, step) in enumerate(zip(impacts, sequence), 1):
                assert impact["placement_id"] == step["placement_id"] == i
                mass += impact["changes"][metric][oid]
                assert step["scenario"][metric][oid] == pytest.approx(mass)
            assert row["scenario"] == pytest.approx(mass)
    return values, impacts, sequence


def test_wetland_preserves_upstream_gauge_and_treats_both_sources_below():
    """Reproduce the audit's 12.5 kg TN/yr source above a two-parcel wetland."""
    values, impacts, steps = _run(
        {"P1": None, "P2": "P1"},
        {("P1", "BELOW"): (1.,) * 4, ("P2", "ABOVE"): (1.,) * 4, ("P2", "BELOW"): (1.,) * 4},
        [{"P1": 1., "P2": 1.}],
    )
    tn = values["TN_export"]
    assert tn["ABOVE"] == pytest.approx({"baseline": 12.5, "scenario": 12.5})
    assert tn["BELOW"] == pytest.approx({"baseline": 25., "scenario": 17.5})
    assert impacts[0]["changes"]["TN_export"] == pytest.approx({"ABOVE": 0., "BELOW": -7.5})
    assert steps[0]["scenario"]["TN_export"] == pytest.approx({"ABOVE": 12.5, "BELOW": 17.5})


@pytest.mark.parametrize("lower_first", [False, True])
def test_serial_wetlands_on_branches_retain_source_delivery(lower_first):
    """Check upstream, intermediate, terminal and disconnected gauges at each step.

    Parameters
    ----------
    lower_first : bool
        Place the terminal wetland before the wetland at the confluence.
    """
    # A and B join at M, which drains to D. X drains to a separate gauge.
    # Only M and D host placements. The wetland at M treats half of B.
    middle = {"M": 1., "A": 1., "B": .5}
    lower = {"D": 1., "M": 1., "A": 1., "B": 1.}
    values, impacts, steps = _run(
        {"A": "M", "B": "M", "M": "D", "D": None, "X": None},
        {
            ("A", "GA"): (.8, 1., .8, 1.), ("B", "GB"): (.5, 1., .8, 1.),
            ("A", "GM"): (.8, .5, .8, .75), ("B", "GM"): (.5, 1., .8, 1.),
            ("M", "GM"): (.75, 1., 1., 1.),
            ("A", "GD"): (.8, .25, .8, .375), ("B", "GD"): (.5, .5, .8, .5),
            ("M", "GD"): (.75, .8, 1., .5), ("D", "GD"): (.75, 1., .6, 1.),
            ("X", "GX"): (.3, 1., .5, 1.),
        },
        [lower, middle] if lower_first else [middle, lower],
    )
    for metric, gauges in values.items():
        for oid in ("GA", "GB", "GX"):
            assert gauges[oid]["baseline"] > 0.
            for impact in impacts:
                assert impact["changes"][metric][oid] == pytest.approx(0.)
        assert impacts[0 if lower_first else 1]["changes"][metric]["GM"] == pytest.approx(0.)

    # TN has 60% surface flow at 50% efficiency. A and M retain
    # 0.4 + 0.6 * 0.5**2 = 0.55 at GD. B retains 0.4 + 0.6 * 0.75 * 0.5.
    # TSS has 40% surface efficiency, giving 0.616 and 0.688 respectively.
    for metric, initial, middle_only, lower_only, final in (
        ("TN_export", (20.625, 22.5), (15.375, 19.03125), (20.625, 15.75),
         (15.375, 12.5 * (.8 * .55 + .25 * .625 + .75 * .7))),
        ("TSS_export", (144., 108.), (115.2, 93.6), (144., 82.08),
         (115.2, 60 * (.8 * .616 + .4 * .688 + .6 * .76))),
    ):
        for j, oid in enumerate(("GM", "GD")):
            assert values[metric][oid]["baseline"] == pytest.approx(initial[j])
            first = lower_only if lower_first else middle_only
            assert steps[0]["scenario"][metric][oid] == pytest.approx(first[j])
            assert steps[1]["scenario"][metric][oid] == pytest.approx(final[j])
            assert values[metric][oid]["scenario"] == pytest.approx(final[j])
