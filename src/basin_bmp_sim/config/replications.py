"""Prepare independently seeded copies of a study without running evaluators."""
from __future__ import annotations

from pathlib import Path

from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.provenance import read_verified_bytes
from basin_bmp_sim.common.random_streams import scoped_seed
from basin_bmp_sim.common.validation import fields, integer, list_value, text
from basin_bmp_sim.config.strategy import absolute_strategy_paths


def parse_replications(value, evaluation, strategies):
    """Validate whole-study replication settings and ordered comparisons.

    Parameters
    ----------
    value : dict
        The study's explicit independent_replications mapping.
    evaluation : dict
        Validated evaluation YAML, including any crossed parameter.
    strategies : list of dict
        Prepared strategy entries with unique names.

    Returns
    -------
    dict
        Replication count, ordered comparisons and optional crossed seed name.
    """
    fields(value, {'count'}, {'comparisons', 'redraw_crossed_seed'}, 'independent_replications')
    count = integer(value['count'], 'independent_replications.count', 1)
    names = {row['name'] for row in strategies}
    comparisons = list_value(value.get('comparisons', []), 'independent_replications.comparisons')
    seen = set()
    for pair in comparisons:
        fields(pair, {'left', 'right'}, set(), 'replication comparison')
        left, right = text(pair['left'], 'left strategy'), text(pair['right'], 'right strategy')
        if left == right or left not in names or right not in names:
            raise ValueError('Replication comparison requires two distinct declared strategies')
        if (left, right) in seen:
            raise ValueError('Duplicate replication comparison')
        seen.add((left, right))
    redraw = None
    if 'redraw_crossed_seed' in value:
        redraw = text(value['redraw_crossed_seed'], 'redraw_crossed_seed')
        draws = evaluation.get('experiment', {}).get('parameter_draws', {})
        if draws.get(redraw, {}).get('distribution') != 'crossed':
            raise ValueError('redraw_crossed_seed must name a crossed parameter')
    return dict(count=count, comparisons=comparisons, redraw_crossed_seed=redraw)


def _replication_seed(seed, domain, index):
    """Keep the first seed and derive subsequent streams by domain and index.

    Parameters
    ----------
    seed : int
        Original unsigned 64-bit root seed.
    domain : str
        Stream shared by equivalent inputs, independent of strategy order.
    index : int
        One-based independent replication index.

    Returns
    -------
    int
        Stable seed unaffected by the total number of replications.
    """
    integer(seed, 'base_seed', high=2**64 - 1)
    return seed if index == 1 else scoped_seed(seed, 'ensemble', 'independent_replication', domain, index)


def replication_seeds(evaluation, strategy_seeds, settings, index):
    """Derive reproducible roots while preserving intentional within-study pairing.

    Parameters
    ----------
    evaluation : dict
        Original evaluation configuration with validated base seed and draws.
    strategy_seeds : dict of str to int
        Original seeds for generated inventories keyed by strategy name.
    settings : dict
        Validated independent replication settings.
    index : int
        One-based independent replication index.

    Returns
    -------
    dict
        Scientific and physical seeds plus realized crossed levels for this index.
    """
    integer(index, 'replication index', 1, settings['count'])
    seed = _replication_seed(evaluation['evaluation_base_seed'], 'evaluation', index)
    # Equal inventory roots keep strategies paired regardless of their order.
    physical = {name: _replication_seed(root, 'inventory', index) for name, root in strategy_seeds.items()}
    crossed = {}
    for name, draw in evaluation.get('experiment', {}).get('parameter_draws', {}).items():
        if draw['distribution'] == 'crossed':
            levels = list(draw['values'])
            if name == settings['redraw_crossed_seed']:
                levels = [_replication_seed(level, f'crossed:{name}', index) for level in levels]
            crossed[name] = levels
    return dict(index=index, evaluation_base_seed=seed, strategy_base_seeds=physical, crossed_values=crossed)


def replication_configs(raw, plan, index):
    """Construct one standalone study from verified parent configuration inputs.

    Parameters
    ----------
    raw : bytes
        Original study YAML.
    plan : dict
        Prepared parent plan with normalized replication settings.
    index : int
        One-based independent replication index.

    Returns
    -------
    tuple
        Study and evaluation mappings, generated strategies keyed by name,
        and the realized seed and crossed-level record for this replication.
    """
    options = plan['independent_replications']
    study = decode_yaml(raw)
    study.pop('independent_replications')
    study.pop('strategy_defaults', None)
    study.update(evaluation='evaluation.yaml', strategies=[])

    hashes = plan['configuration_sha256']
    source = Path(plan['evaluation'])
    evaluation = decode_yaml(read_verified_bytes(source, hashes[str(source)]))
    if 'input_files' in evaluation:
        evaluation['input_files'] = {
            label: str((source.parent / path).resolve(strict=True))
            for label, path in evaluation['input_files'].items()
        }
    strategies = {}
    for row in plan['strategies']:
        name = row['name']
        if 'inventory_source' in row:
            study['strategies'].append(dict(name=name, inventory_source=row['inventory_source']))
            continue
        path = Path(row['strategy'])
        data = (row['inline_strategy'].encode('utf-8') if 'inline_strategy' in row
                else read_verified_bytes(path, hashes[str(path)]))
        strategies[name] = absolute_strategy_paths(decode_yaml(data), path.parent)
        study['strategies'].append(dict(name=name, strategy=f'strategies/{name}.yaml'))

    roots = {name: cfg.get('base_seed') for name, cfg in strategies.items()}
    record = replication_seeds(evaluation, roots, options, index)
    evaluation['evaluation_base_seed'] = record['evaluation_base_seed']
    for name, levels in record['crossed_values'].items():
        evaluation['experiment']['parameter_draws'][name]['values'] = levels
    for name, seed in record['strategy_base_seeds'].items():
        strategies[name]['base_seed'] = seed
    return study, evaluation, strategies, record
