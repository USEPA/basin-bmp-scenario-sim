"""Dollar accounting across saved inventories, budget decisions and reports."""
from hashlib import sha256
import json

import pytest
import yaml

from basin_bmp_sim.analysis import attributed_trajectories, streaming_summary
from basin_bmp_sim.analysis.decision_support import decision_summary
from basin_bmp_sim.analysis.evaluation_summaries import summarize_inventory_attributes
from basin_bmp_sim.common.random_streams import evaluation_seed
from basin_bmp_sim.config.analysis import parse_analysis_options, parse_trajectory
from basin_bmp_sim.contracts.evaluation import EVALUATION_SCHEMA_VERSION, MetricSpec
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.retained_evaluations import validate_evaluation_record
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source
from basin_bmp_sim.outputs.retained_evaluations import load_retained_stream_results
from basin_bmp_sim.science.accounting.bmp_summaries import BMPSummaryCollector
from test_saved_inventory_sources import _configs


_METRIC = MetricSpec('TN', 'kg', 'domain', ('1',), 'annual', True)
_TARGET = dict(metric='TN', location='1', quantity='change', operator='<=', threshold=-30., name='tn')


def test_affordable_prefix_and_whole_inventory_use_the_same_cents():
    """Three $100.01 placements qualify at $300.03 in all budget reports."""
    grid = dict(metric='TN', location='1', direction='decrease', bmp_counts=[1, 2, 3],
                thresholds_percent=[30.], target_magnitude=30.)
    config = dict(response_grids=[grid], sample_size=1, budgets_usd=[300.02, 300.03], history='all')
    inventory = dict(placements=[dict(cost_usd=100.01)] * 3)
    row = dict(realization_id=1, total_cost_usd=sum([100.01] * 3),
               values={'TN': {'1': dict(baseline=100., scenario=70., change=-30.)}},
               diagnostics={'sequence': [{'scenario': {'TN': {'1': x}}} for x in (90., 80., 70.)]})
    state = {}
    attributed_trajectories.update(state, config, inventory, row, [_TARGET])
    report = attributed_trajectories.report(state, config, [_TARGET])
    assert report['sample'][0]['cost_usd'] == [0., 100.01, 200.02, 300.03]
    assert [a['attained'] for a in report['budget_attainment']['tn']] == [0, 1]
    assert [a[0]['attained'] for a in report['response_grids'][0]['budget_attainment']] == [0, 1]
    for budget, expected in zip(config['budgets_usd'], (0, 1)):
        decision = decision_summary([row], [_TARGET], budget)
        assert decision['joint_budget_all_targets']['attained'] == expected


def test_legacy_placement_rounding_preserves_unknowns_and_subcent_means():
    """Book once per placement while retaining statistical precision in both modes."""
    inventories = [
        dict(bmp_count=2, placements=[dict(cps=1, cost_usd=1.005)] * 2, total_cost_usd=2.01),
        dict(bmp_count=1, placements=[dict(cps=1, cost_usd=2.01)], total_cost_usd=2.01),
        dict(bmp_count=1, placements=[dict(cps=1, cost_usd=None)], total_cost_usd=None),
    ]
    state = streaming_summary.new_state()
    for inventory in inventories:
        row = dict(total_cost_usd=inventory['total_cost_usd'])
        streaming_summary.update(state, dict(inventory, stop_reason='placement_limit'),
                                 [row], [], [], 2.01, False, [1])
        assert row['total_cost_usd'] == inventory['total_cost_usd']
    online = streaming_summary.report(state, {}, [], [], 2.01, False, None)
    exact = summarize_inventory_attributes(inventories)
    for report in (online, exact):
        costs = report['total_cost_usd']
        assert costs['known'] == 2
        assert costs['unknown'] == 1
        assert costs['known_cost_statistics']['mean'] == 2.015
    decisions = decision_summary(inventories, [], 2.01)
    assert online['decisions'] == decisions
    assert decisions['within_budget']['attained'] == 1
    assert decisions['within_budget']['unknown'] == 1
    selector = dict(metric='TN', location='1', quantity='change', direction='decrease')
    row = dict(inventories[0], values={'TN': {'1': dict(change=-4.)}})
    ratios = decision_summary([row], [], effectiveness=selector)['cost_effectiveness']
    assert ratios['cost_per_beneficial_unit']['mean'] == 0.505


def test_annual_placement_summary_rounds_before_summing():
    """Annual reports distinguish missing costs and retain fractional mean cents."""
    records = [dict(cost_usd=1.005), dict(cost_usd=1.005), dict(cost_usd=1.00)]
    summary = {}
    BMPSummaryCollector._add_cost_summary(summary, records)
    assert summary['total_cost_usd'] == 3.02
    assert summary['cost_usd_mean'] == 302 / 300
    BMPSummaryCollector._add_cost_summary(summary, records + [dict(cost_usd=None)])
    assert summary['total_cost_usd'] is None
    assert summary['unknown_cost_count'] == 1


def test_analysis_thresholds_round_half_up_and_reject_duplicate_cent_budgets():
    """Check the reporting precision before validating trajectory budget order."""
    assert parse_analysis_options({'budget_usd': 1.005})['budget_usd'] == 1.01
    config = parse_trajectory({'budgets_usd': [1.004, 1.005]}, [_METRIC], [_TARGET])
    assert config['budgets_usd'] == [1., 1.01]
    with pytest.raises(ValueError, match='strictly increasing'):
        parse_trajectory({'budgets_usd': [1.001, 1.004]}, [_METRIC], [_TARGET])


def test_retained_legacy_totals_require_exact_original_or_booked_cost():
    """Only the source total or its per-placement conversion can pass validation."""
    inventory = dict(seed=9, bmp_count=2, placements=[dict(cost_usd=1.005)] * 2, total_cost_usd=2.01)
    row = dict(schema_version=EVALUATION_SCHEMA_VERSION, kind='bmp_inventory_evaluation',
               realization_id=1, inventory_seed=9, evaluation_seed=evaluation_seed(42, 1),
               bmp_count=2, values={}, inventory_sha256='0' * 64)
    options = dict(inventory_id=1, parameter_set_id=1, replicate_id=1, base_seed=42,
                   metrics=[], experiment=None, inventory=inventory)
    for cost in (2.01, 2.02):
        validate_evaluation_record(dict(row, total_cost_usd=cost), **options)
    with pytest.raises(ValueError, match='identity or inventory mismatch'):
        validate_evaluation_record(dict(row, total_cost_usd=2.019), **options)


def test_zero_cost_prefix_includes_free_placements_and_preserves_unknowns():
    """Sub-cent placements below half a cent are free, missing costs are unknown."""
    row = dict(realization_id=1,
               values={'TN': {'1': dict(baseline=100., scenario=60., change=-40.)}},
               diagnostics={'sequence': [{'scenario': {'TN': {'1': x}}} for x in (70., 65., 60.)]})
    config = dict(budgets_usd=[0., 0.01], sample_size=1)
    for last, expected in ((None, [[0, 1], [0, 1]]), (1., [[1, 0], [1, 0]])):
        inventory = dict(placements=[dict(cost_usd=value) for value in (0.004, 0.005, last)])
        state = {}
        attributed_trajectories.update(state, config, inventory, row, [_TARGET])
        assert state['sample'][0]['cost_usd'] == [0., 0., 0.01, None if last is None else 1.01]
        assert state['budget_counts']['tn'] == expected


def test_reevaluating_a_legacy_inventory_preserves_original_cost_evidence(tmp_path):
    """Book per-placement cents across replicates while retaining the saved payload.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for one legacy inventory and its nested evaluation.
    """
    strategy, evaluation = _configs(tmp_path, nested=True)
    config = yaml.safe_load(strategy.read_text(encoding='utf-8'))
    config.update(max_placements=2, n_realizations=1)
    config['practices'][0]['cost_components'][0]['statistics']['value'] = 1.005
    strategy.write_text(yaml.safe_dump(config), encoding='utf-8')
    source, output = tmp_path / 'source', tmp_path / 'output'
    generate_inventories(strategy, source)

    # Simulate a source written before per-placement rounding.
    path = source / 'inventory_1.json'
    inventory = json.loads(path.read_bytes())
    for placement in inventory['placements']:
        placement['cost_usd'] = 1.005
    inventory['total_cost_usd'] = 2.01
    path.write_text(json.dumps(inventory), encoding='utf-8')
    digest = sha256(path.read_bytes()).hexdigest()
    manifest_path = source / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    manifest['inventory_sha256'][path.name] = digest
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

    stream_ensemble(source, evaluation, output, source_kind='inventory',
                    retention='detailed', budget_usd=2.01)
    retained = load_retained_stream_results(output)
    assert len(retained.records) == 4
    assert all(row['total_cost_usd'] == 2.02 for row in retained.records)
    assert retained.summary['total_cost_usd']['known_cost_statistics']['mean'] == 2.02
    assert retained.summary['decisions']['within_budget']['attained'] == 0
    assert load_inventory_source(output).read_inventory(1) == (inventory, digest)
