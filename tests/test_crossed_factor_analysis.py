"""Independent checks of finite-grid factor, response and implementation effects."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from basin_bmp_sim.analysis import streaming_summary
from basin_bmp_sim.analysis.strategy_comparison import _retained_scientific_fields
from basin_bmp_sim.config.experiments import ExperimentSpec
from basin_bmp_sim.contracts.evaluation import MetricSpec


def _summaries(grid, crossed=True):
    """Compare retained and online analyses of exactly the same balanced grid.

    Parameters
    ----------
    grid : ndarray
        Observations in factor, response, inventory, replicate order.
    crossed : bool
        Whether to declare the additional factor.

    Returns
    -------
    tuple of dict
        Online and retained change statistics after a checkpoint round trip.
    """
    levels, draws, plans, reps = grid.shape
    ids = tuple(2 * i + 1 for i in range(plans))
    specs = {}
    if crossed:
        specs['landscape_seed'] = dict(distribution='crossed', classification='epistemic',
                                       values=list(range(levels)))
    if draws > 1:
        specs['response_seed'] = dict(distribution='seed', classification='epistemic')
    experiment = ExperimentSpec(levels * draws, reps, specs, ids, ())
    metrics = (MetricSpec('load', 'kg/yr', 'outlet', ('A',), 'annual', True),)
    state, results = streaming_summary.new_state(), []
    for idx, pid in enumerate(ids):
        inventory = dict(realization_id=pid, total_cost_usd=0., bmp_count=0,
                         stop_reason='placement_limit', placements=[])
        rows = []
        for pair, replicates in enumerate(grid[:, :, idx].reshape(-1, reps), 1):
            for k, value in enumerate(replicates, 1):
                item = dict(scenario=1000. + float(value), baseline=1000., change=float(value))
                rows.append(dict(realization_id=pid, parameter_set_id=pair, replicate_id=k,
                                 total_cost_usd=0., bmp_count=0, inventory_sha256=str(pid),
                                 values={'load': {'A': item}}))
        streaming_summary.update(state, inventory, rows, metrics, [], None, False, [],
                                 experiment=experiment)
        state = json.loads(json.dumps(state, allow_nan=False, sort_keys=True))
        results.extend(rows)
    online = streaming_summary.report(state, {}, metrics, [], None, False, experiment)
    retained = _retained_scientific_fields(list(reversed(results)), metrics, ids, asdict(experiment),
                                           [], None, None, [])
    return online['metrics']['load']['A']['change'], retained['uncertainty_metrics']['load']['A']['change']


def test_factor_partition_and_within_map_spread():
    """Recover known squared amplitudes for all seven effects and the residual."""
    f, p, i, r = np.ix_(*([[-1., 1.]] * 4))
    grid = 20 + f + 2*p + 3*i + 4*f*p + 5*f*i + 6*p*i + 7*f*p*i + 8*r
    for summary in _summaries(grid):
        split = summary['crossed_factor_variance']
        assert (split['factor'], split['levels'], split['response_sets']) == ('landscape_seed', 2, 2)
        assert split['components'] == pytest.approx({
            'between_factor': 1, 'between_response': 4, 'between_inventories': 9,
            'factor_response_interaction': 16, 'factor_inventory_interaction': 25,
            'response_inventory_interaction': 36, 'factor_response_inventory_interaction': 49,
            'within_combination': 64,
        })
        assert split['population_variance'] == pytest.approx(204)
        assert sum(split['fractions'].values()) == pytest.approx(1.)
        assert split['mean_within_factor_inventory_variance'] == pytest.approx(34)
        assert split['rms_within_factor_inventory_sd'] == pytest.approx(np.sqrt(34))


@pytest.mark.parametrize('shape', [(5, 3, 7, 4), (5, 1, 7, 1), (2, 3, 1, 4)])
def test_recombine_outer_variance_and_check_by_direct_conditioning(shape):
    """Compare unequal axis sizes and singleton dimensions to direct reductions.

    Parameters
    ----------
    shape : tuple
        Numbers of maps, response sets, inventories and repeats.
    """
    grid = np.random.default_rng(931).normal(size=shape)
    conditional = grid.mean(axis=(1, 3)).var(axis=1).mean()
    online, retained = _summaries(grid)
    assert online['crossed_factor_variance']['components'] == pytest.approx(
        retained['crossed_factor_variance']['components'])
    for summary in (online, retained):
        split = summary['crossed_factor_variance']
        parts = split['components']
        old = summary['variance']['components']
        assert sum(parts.values()) == pytest.approx(grid.var())
        assert parts['between_factor'] == pytest.approx(grid.mean(axis=(1, 2, 3)).var())
        assert parts['between_response'] == pytest.approx(grid.mean(axis=(0, 2, 3)).var())
        assert sum(parts[k] for k in ('between_factor', 'between_response',
                                      'factor_response_interaction')) == pytest.approx(old['between_parameter_sets'])
        assert sum(v for k, v in parts.items() if k.endswith('_inventory_interaction')) == pytest.approx(
            old['parameter_inventory_interaction'])
        assert split['mean_within_factor_inventory_variance'] == pytest.approx(conditional)


def test_constant_and_uncrossed_designs():
    """Leave constant shares undefined and ordinary experiment output unchanged."""
    for summary in _summaries(np.ones((3, 2, 4, 2))):
        split = summary['crossed_factor_variance']
        assert split['rms_within_factor_inventory_sd'] == 0.
        assert all(v is None for v in split['fractions'].values())
    for summary in _summaries(np.ones((1, 3, 4, 2)), crossed=False):
        assert 'crossed_factor_variance' not in summary


def test_crossed_report_with_generic_evaluator_and_summary_retention(tmp_path):
    """Run both analysis modes through the public workflow on a non-annual model.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary configuration, retained records, reports and figures.
    """
    import yaml
    from basin_bmp_sim.analysis.reporting.inventory_figures import plot_report
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from test_retained_result_analysis import _analyze
    from test_streaming_ensemble import _write

    strategy, evaluation, cfg = _write(tmp_path, nested=True)
    del cfg['parameters']['baseline_recharge_mm']
    cfg['experiment']['parameter_sets'] = 6
    cfg['experiment']['parameter_draws']['baseline_recharge_mm'] = {
        'distribution': 'crossed', 'values': [95, 105], 'classification': 'epistemic'}
    evaluation.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    for mode, retention, field in [('summary', 'summary', 'metrics'), ('records', 'compact', 'uncertainty_metrics')]:
        stream_ensemble(strategy, evaluation, tmp_path / retention, retention=retention)
        report = _analyze(tmp_path, dict(name='Test', results_dir=retention), mode=mode,
                          name='report_' + mode, targets=cfg['targets'], budget=None, effectiveness=False)
        metric = report['strategies'][0][field]['recharge_volume']['basin']['baseline']
        split = metric['crossed_factor_variance']
        assert split['factor'] == 'baseline_recharge_mm'
        assert split['response_sets'] == 3
        # Ten mm on 5 ha spans 500 cubic metres, with both states equally weighted.
        assert split['components']['between_factor'] == pytest.approx(250.**2)
        assert split['fractions']['between_factor'] == pytest.approx(1.)
        assert split['rms_within_factor_inventory_sd'] == pytest.approx(0.)
    index = plot_report(tmp_path / 'report_records.json', tmp_path / 'plots', kinds=['variance'],
                        metric='recharge_volume')
    figures = json.loads(index.read_text(encoding='utf-8'))['plots']
    assert figures and all(f['crossed_factor'] == 'baseline_recharge_mm' for f in figures)
