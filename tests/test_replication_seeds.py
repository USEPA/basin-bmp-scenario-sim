"""Check whole-study seed derivation, configuration validation and asset paths."""
from hashlib import sha256

import pytest
import yaml

from basin_bmp_sim.config.experiments import draw_parameter_set, parse_experiment
from basin_bmp_sim.config.replications import parse_replications, replication_configs, replication_seeds

STRATEGIES = [{'name': 'one'}, {'name': 'two'}]
PAIR = {'left': 'one', 'right': 'two'}
MAX_SEED = 2**64 - 1


@pytest.mark.parametrize('value', [
    None, {}, {'count': True}, {'count': 0}, {'count': 2.5}, {'count': 1, 'typo': 2},
    {'count': 2, 'comparisons': PAIR}, {'count': 2, 'comparisons': [PAIR, PAIR]},
    {'count': 2, 'comparisons': [{'left': 'one'}]},
    {'count': 2, 'comparisons': [dict(PAIR, right='one')]},
    {'count': 2, 'comparisons': [dict(PAIR, right='unknown')]},
    {'count': 2, 'redraw_crossed_seed': 'unknown'},
    {'count': 2, 'redraw_crossed_seed': 'response'},
])
def test_invalid_replication_options(value):
    """Reject ambiguous settings, unknown strategies and non-crossed redraws.

    Parameters
    ----------
    value : object
        Malformed whole-study replication request.
    """
    evaluation = {'experiment': {'parameter_draws': {'response': {'distribution': 'seed'}}}}
    with pytest.raises(ValueError):
        parse_replications(value, evaluation, STRATEGIES)


def test_seeds_preserve_first_study_pairing_and_crossing():
    """Regenerate only opted-in crossed levels and keep scientific draws crossed."""
    experiment = dict(parameter_sets=4, replicates=2, parameter_draws={
        'map': dict(classification='epistemic', distribution='crossed', values=[0, MAX_SEED]),
        'response': dict(classification='epistemic', distribution='seed'),
    })
    ev = dict(evaluation_base_seed=MAX_SEED, experiment=experiment)
    roots = dict(one=MAX_SEED, two=MAX_SEED, other=0)
    fixed = parse_replications(dict(count=2, comparisons=[PAIR]), ev, STRATEGIES)
    settings = parse_replications(dict(count=2, redraw_crossed_seed='map'), ev, STRATEGIES)
    first = replication_seeds(ev, roots, settings, 1)
    assert first == dict(index=1, evaluation_base_seed=MAX_SEED, strategy_base_seeds=roots,
                         crossed_values={'map': [0, MAX_SEED]})
    second = replication_seeds(ev, roots, settings, 2)
    assert second == replication_seeds(ev, dict(reversed(roots.items())), dict(settings, count=20), 2)
    physical = second['strategy_base_seeds']
    assert physical['one'] == physical['two']
    levels = second['crossed_values']['map']
    assert len({0, MAX_SEED, physical['one'], physical['other'], second['evaluation_base_seed'], *levels}) == 7
    assert replication_seeds(ev, roots, fixed, 2) == dict(second, crossed_values={'map': [0, MAX_SEED]})
    assert experiment['parameter_draws']['map']['values'] == [0, MAX_SEED]
    spec = parse_experiment(experiment, {})
    draws = [draw_parameter_set(spec, second['evaluation_base_seed'], i)['response'] for i in range(1, 5)]
    assert draws[:2] == draws[2:]
    assert draws[0] != draws[1] and draws[0] != draw_parameter_set(spec, MAX_SEED, 1)['response']


def test_replication_resolves_declared_inputs_and_preserves_saved_sources(tmp_path):
    """Rebase declared files, retain saved inventory roots and verify source hashes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory with separate physical and scientific inputs.
    """
    scientific = tmp_path / 'science'
    scientific.mkdir()
    asset = scientific / 'a.csv'
    asset.touch()
    evaluation = scientific / 'experiment.yaml'
    evaluation.write_text(yaml.safe_dump({
        'evaluation_base_seed': 3, 'input_files': {'table': 'a.csv'},
        'experiment': {'parameter_sets': 2, 'replicates': 1, 'parameter_draws': {
            'map': {'classification': 'epistemic', 'distribution': 'crossed', 'values': [7, 9]},
        }},
    }), encoding='utf-8')
    costs = tmp_path / 'costs.csv'
    costs.touch()
    physical = tmp_path / 'strategy.yaml'
    physical.write_text('base_seed: 1\ncost_table: costs.csv\n', encoding='utf-8')
    saved = dict(name='existing', inventory_source=str(tmp_path / 'saved'))
    options = dict(count=2, redraw_crossed_seed='map')
    raw = yaml.safe_dump(dict(schema_version=1, strategy_defaults={}, independent_replications=options,
                              analysis={'budget_usd': 100})).encode()
    plan = dict(evaluation=str(evaluation), strategies=[
        dict(name='one', strategy=str(physical)),
        dict(name='two', strategy=str(tmp_path / 'inline.yaml'), inline_strategy='base_seed: 1'),
        saved,
    ], configuration_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in (physical, evaluation)},
        independent_replications=parse_replications(options, yaml.safe_load(evaluation.read_bytes()), STRATEGIES))
    study, ev, strategies, record = replication_configs(raw, plan, 2)
    assert study == dict(schema_version=1, evaluation='evaluation.yaml', analysis={'budget_usd': 100},
                         strategies=[dict(name=name, strategy=f'strategies/{name}.yaml')
                                     for name in ('one', 'two')] + [saved])
    assert ev['input_files'] == {'table': str(asset)}
    levels = parse_experiment(ev['experiment'], {}).parameter_draws['map']['values']
    assert levels == record['crossed_values']['map'] and set(levels).isdisjoint({7, 9})
    assert strategies['one']['cost_table'] == str(costs)
    assert strategies['one']['base_seed'] == strategies['two']['base_seed'] != 1
    assert ev['evaluation_base_seed'] == record['evaluation_base_seed'] != 3
    assert record['strategy_base_seeds'] == {k: v['base_seed'] for k, v in strategies.items()}
    assert 'existing' not in strategies
    physical.write_text('base_seed: 2', encoding='utf-8')
    with pytest.raises(ValueError, match='hash mismatch'):
        replication_configs(raw, plan, 2)
