"""Regression coverage for complete wetland upstream traversal and cycle validation."""

from __future__ import annotations

from basin_bmp_sim.bmp_generation.designs import sample_bmp_design
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.wetland import _simulate_wetland

import logging

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.domain.placement import OUTPUT_CATCHMENT_RATIO, OUTPUT_IMPACTED_PIDS
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED
from basin_bmp_sim.config.annual.spatial import _build_parcel_down_map
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.domain.parcel_graph import immediate_upstream_indices, iter_full_upstream_by_distance
from test_hydrologic_parcel_universe import _model_with_nonselectable_upstream_parcels
from annual_input_fixtures import physical_design_context


def _wetland_run(model, *, wet_area=1.0, catchment_ratio=2.0):
    """Simulate a wetland with controlled area and catchment draws.

    Parameters
    ----------
    model : object
        Model supplied by the fixture or patched caller.
    wet_area : float, optional
        Wet area supplied by the fixture or patched caller. Defaults to ``1.0``.
    catchment_ratio : float, optional
        Catchment ratio supplied by the fixture or patched caller. Defaults to
        ``2.0``.

    Returns
    -------
    tuple
        Fixture values in the order ``load_rates``, ``record``, ``outputs``.
    """
    ctx = AnnualScientificContext(
        {},
        model,
        logging.getLogger("wetland.graph.test"),
        rng=np.random.default_rng(123), scientific_seed=123,
    )
    draws = iter((wet_area, catchment_ratio))
    physical = physical_design_context(model, {}, ctx.logger, lambda stats, kind=None: next(draws))
    response_state = AnnualResponseState(pathway_load_rates=np.full((3, 1, 1), 10.0))
    load_rates = np.full((3, 1), 10.0)
    record = {}
    outputs = {
        OUTPUT_TREATED: np.zeros(1),
        OUTPUT_REMOVED: np.zeros(1),
    }
    design = sample_bmp_design(physical, 2, 656)
    _simulate_wetland(ctx, 2, [{"surface": .5}], load_rates, record, outputs,
                      design=design, response_state=response_state)
    return load_rates, record, outputs


def test_three_parcel_chain_reaches_indirectly_upstream_parcel():
    # A -> B -> C (wetland). A is two graph edges from C, not directly adjacent.
    """Verify three parcel chain reaches indirectly upstream parcel."""
    model = _model_with_nonselectable_upstream_parcels(downstream={"A": "B", "B": "C", "C": None})
    loads, record, outputs = _wetland_run(model)
    assert record[OUTPUT_IMPACTED_PIDS] == "C,B,A"
    np.testing.assert_allclose(loads[:, 0], [5., 5., 5.])
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(30.)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(15.)


def test_wetland_partial_last_indirect_upstream_parcel():
    """Verify wetland partial last indirect upstream parcel."""
    model = _model_with_nonselectable_upstream_parcels(downstream={"A": "B", "B": "C", "C": None})
    loads, record, outputs = _wetland_run(model, wet_area=1, catchment_ratio=1.5)
    assert record[OUTPUT_IMPACTED_PIDS] == "C,B,A"
    assert record[OUTPUT_CATCHMENT_RATIO] == pytest.approx(1.5)
    np.testing.assert_allclose(loads[:, 0], [7.5, 5., 5.])
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(25.)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(12.5)


def test_wetland_shortage_uses_all_upstream_network_and_updates_ratio():
    """Verify wetland shortage uses all upstream network and updates ratio."""
    model = _model_with_nonselectable_upstream_parcels(downstream={"A": "B", "B": "C", "C": None})
    loads, record, outputs = _wetland_run(model, wet_area=1., catchment_ratio=100.)
    assert record[OUTPUT_IMPACTED_PIDS] == "C,B,A"
    assert record[OUTPUT_CATCHMENT_RATIO] == pytest.approx(2.)
    np.testing.assert_allclose(loads[:, 0], [5., 5., 5.])
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(30.)


def test_stochastic_wetland_needs_no_upstream_when_host_area_covers_target():
    """Verify stochastic wetland needs no upstream when host area covers target."""
    model = _model_with_nonselectable_upstream_parcels(
        downstream={"A": "B", "B": "C", "C": None}, host_area=5.,
    )
    loads, record, outputs = _wetland_run(model, wet_area=1., catchment_ratio=2.)
    # Although the graph contains upstream parcels, the host alone supplies
    # 3 ha of treatment capacity, so neither B nor A may be marked impacted.
    assert record[OUTPUT_IMPACTED_PIDS] == ""
    np.testing.assert_allclose(loads[:, 0], [10., 10., 7.])
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(30.)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(15.)


def test_tied_direct_upstream_parcels_ordered_by_pid_not_input_order():
    """Verify tied direct upstream parcels ordered by PID not input order."""
    model = _model_with_nonselectable_upstream_parcels(downstream={"B": "C", "A": "C", "C": None})
    _, record, _ = _wetland_run(model)
    assert record[OUTPUT_IMPACTED_PIDS] == "C,A,B"


def test_branched_graph_nearest_first_then_numeric_pid_and_deduplicated():
    # 100 -> [20,3]; 20 -> [1,2]; 3 -> [2,1]. Both routes
    # reach 1 and 2; each ancestor may be treated only once.
    """Verify branched graph nearest first then numeric PID and deduplicated."""
    parcel_ids = ["100", "20", "3", "1", "2"]
    parents = [[1, 2], [4, 3], [3, 4], [], []]
    got = [parcel_ids[i] for i in iter_full_upstream_by_distance(0, parents, parcel_ids)]
    assert got == ["3", "20", "1", "2"]
    assert len(got) == len(set(got))


def test_shortest_path_wins_when_ancestor_reachable_by_multiple_routes():
    # 1 is immediately upstream of root, and also upstream of 2 via 3.
    """Verify shortest path wins when ancestor reachable by multiple routes."""
    ids = ["100", "3", "2", "1"]
    parents = [[1, 3], [2], [3], []]
    assert [ids[i] for i in iter_full_upstream_by_distance(0, parents, ids)] == ["1", "3", "2"]


def test_no_upstream_returns_no_impacted_ancestors():
    """Verify no upstream returns no impacted ancestors."""
    assert list(iter_full_upstream_by_distance(0, [[], [], []], ["A", "B", "C"])) == []


@pytest.mark.parametrize(
    ("edges", "expected_cycle"),
    [
        ([("1", "1")], "1 -> 1"),
        ([("1", "2"), ("2", "1")], "1 -> 2 -> 1"),
        ([("1", "2"), ("2", "3"), ("3", "1")], "1 -> 2 -> 3 -> 1"),
        # Even an isolated cycle that is unrelated to a wetland is invalid.
        ([("1", "2"), ("2", "1"), ("3", "4")], "1 -> 2 -> 1"),
    ],
)
def test_cycle_detection_prevents_simulation(edges, expected_cycle):
    """Verify cycle detection prevents simulation.

    Parameters
    ----------
    edges : list
        Edges selected by the parameterized test.
    expected_cycle : str
        Expected cycle selected by the parameterized test.
    """
    rows = pd.DataFrame(edges, columns=["pid", "pid_down"])
    modeled = sorted({pid for edge in edges for pid in edge})
    with pytest.raises(ValueError, match="parcel_down.*directed cycle") as exc:
        _build_parcel_down_map(rows, modeled)
    assert expected_cycle in str(exc.value)


def test_valid_many_upstream_one_downstream_network():
    """Verify valid many upstream one downstream network."""
    rows = pd.DataFrame([
        {'pid': '100', 'pid_down': '10'},
        {'pid': '20', 'pid_down': '10'},
        {'pid': '10', 'pid_down': '1'},
    ])
    downstream = _build_parcel_down_map(rows, ['1', '10', '20', '100'])
    assert downstream == {'1': None, '10': '1', '20': '10', '100': '10'}


def test_upstream_index_preserves_branch_order_and_omits_clipped_edges():
    """Verify upstream index preserves branch order and omits clipped edges."""
    pid_to_index = {"20": 2, "3": 1, "host": 0, "terminal": 3}
    downstream = {
        "20": "host", "clipped_headwater": "host", "3": "host",
        "host": "clipped_outlet", "terminal": None,
    }
    assert immediate_upstream_indices(downstream, pid_to_index) == ((2, 1), (), (), ())


def test_multiple_downstream_rows_are_rejected():
    """Verify multiple downstream rows are rejected."""
    rows = pd.DataFrame([
        {'pid': '100', 'pid_down': '10'},
        {'pid': '100', 'pid_down': '20'},
    ])
    with pytest.raises(ValueError, match='more than one downstream'):
        _build_parcel_down_map(rows, ['10', '20', '100'])


def test_long_chain_is_validated_iteratively_without_recursion_error():
    """Verify long chain is validated iteratively without recursion error."""
    size = 1500
    rows = pd.DataFrame({
        "pid": [str(i) for i in range(1, size)],
        "pid_down": [str(i-1) for i in range(1, size)],
    })
    upstream = _build_parcel_down_map(rows, [str(i) for i in range(size)])
    assert len(upstream) == size
    assert upstream[str(size-1)] == str(size-2)
    ids = [str(i) for i in range(size)]
    indices = [[]] + [[i-1] for i in range(1, size)]
    ordered = list(iter_full_upstream_by_distance(size-1, indices, ids))
    assert len(ordered) == size - 1
    assert ordered[:3] == [size-2, size-3, size-4]
    assert ordered[-1] == 0


def test_domain_clipping_preserves_modeled_valid_subgraph():
    """Verify domain clipping preserves modeled valid subgraph."""
    rows = pd.DataFrame([
        {"pid": "1", "pid_down": "2"},
        {"pid": "2", "pid_down": "3"},
        {"pid": "3", "pid_down": "4"},  # 4 is outside modeled domain
    ])
    result = _build_parcel_down_map(rows, ["1", "2", "3"],
                                  source_parcel_ids=["1", "2", "3", "4"])
    assert result == {"1": "2", "2": "3", "3": None}
