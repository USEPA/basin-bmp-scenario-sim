"""Validate study configurations and resolve protected inputs before execution."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re

import yaml

from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.paths import confined_child, validate_output_paths
from basin_bmp_sim.common.provenance import (
    _file_content_sha256, external_factory_source, scientific_software_manifest,
    snapshot_assets, sqlite_companions,
)
from basin_bmp_sim.common.validation import fields, integer, list_value, text
from basin_bmp_sim.config.analysis import (
    PLOT_KINDS, parse_analysis_options, validate_analysis_criteria,
)
from basin_bmp_sim.config.evaluation import evaluation_input_paths, parse_evaluation
from basin_bmp_sim.config.replications import parse_replications, replication_seeds
from basin_bmp_sim.config.strategy import absolute_strategy_paths, strategy_sources
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source


def _boolean(value, label):
    """Require an explicit Boolean configuration value.

    Parameters
    ----------
    value : bool
        Configuration flag requiring an actual Boolean rather than a truthy
        scalar.
    label : str
        Input/table label included in validation errors and diagnostics.

    Returns
    -------
    bool
        The unchanged Boolean input.
    """
    if type(value) is not bool:
        raise ValueError(f'{label} must be boolean')
    return value


def _execution_options(cfg):
    """Validate execution and retention settings for the ensemble engine.

    Parameters
    ----------
    cfg : dict
        Study configuration containing an optional ``execution`` mapping.

    Returns
    -------
    dict
        Validated worker, batching and result-retention options.
    """
    options = cfg.get('execution', {})
    fields(options, set(), {'retention', 'workers', 'batch_size', 'quantile_sample_size',
                           'spatial', 'detail_ids', 'retain_metrics'}, 'execution options')
    for key, low in (('workers', 1), ('batch_size', 1), ('quantile_sample_size', 0)):
        if key in options:
            integer(options[key], key, low)
    if 'spatial' in options:
        _boolean(options['spatial'], 'spatial')
    if options.get('retention', 'compact') not in ('summary', 'compact', 'detailed'):
        raise ValueError('Unknown retention mode')
    if 'detail_ids' in options:
        for i in list_value(options['detail_ids'], 'detail_ids'):
            integer(i, 'detail_id', 1)
    return options


def _generated_inventory_ids(physical, experiment, name):
    """Resolve a generated strategy's selected IDs without preparing its landscape.

    Parameters
    ----------
    physical : dict
        Raw or expanded inline strategy with its required realization count.
    experiment : ExperimentSpec or None
        Scientific experiment, possibly selecting original inventory IDs.
    name : str
        Study strategy name included in actionable validation errors.

    Returns
    -------
    range or tuple of int
        Original selected IDs. An unfiltered population remains a range so
        planning does not allocate one item for every proposed realization.
    """
    if not isinstance(physical, dict):
        raise ValueError(f'Study strategy {name!r} must be a mapping')
    count = integer(physical.get('n_realizations'), f'Strategy {name!r} n_realizations', 1)
    selected = experiment.inventory_ids if experiment is not None else None
    if selected is None:
        return range(1, count + 1)
    if any(identifier > count for identifier in selected):
        raise ValueError(f'Strategy {name!r} requested inventory_id exceeds n_realizations; '
                         'change the experiment selection or strategy population')
    return selected


def _validate_analysis_retention(options, analysis, selected, metrics, required, trajectory, name):
    """Check that one strategy will retain the data its requested analysis needs.

    Parameters
    ----------
    options : dict
        Validated execution controls, including retention and optional detail IDs.
    analysis : dict
        Normalized analysis options with an explicit summary or records mode.
    selected : range or sequence of int
        Actual original inventory IDs to be evaluated for this strategy.
    metrics : sequence of MetricSpec
        Complete scientific metric declarations.
    required : set of str
        Metrics referenced by targets, objectives, effectiveness, and plot filters.
    trajectory : dict or None
        Parsed explicit analysis trajectory request, if any.
    name : str
        Strategy name included in validation errors.

    Returns
    -------
    set of str
        Metrics uniformly available to the requested analysis. Published-summary
        analysis can use every computed metric regardless of row retention.
    """
    details = set(options.get('detail_ids', []))
    membership = selected if isinstance(selected, range) else set(selected)
    invalid = sorted(identifier for identifier in details if identifier not in membership)
    if invalid:
        raise ValueError(f'Strategy {name!r} execution.detail_ids are not selected for evaluation: '
                         f'{invalid}; use original selected inventory IDs')
    declared = {metric.name for metric in metrics}
    if analysis['analysis_mode'] != 'records':
        return declared
    retention = options.get('retention', 'compact')
    complete = retention == 'detailed' or len(details) == len(selected)
    if retention == 'summary' and not complete:
        raise ValueError(f'Strategy {name!r} records analysis requires retained evaluations for every '
                         'selected inventory; choose compact or detailed retention, or retain all '
                         'selected original IDs in execution.detail_ids')
    available = declared if complete else set(options.get('retain_metrics', declared))
    missing = required - available
    if not available or missing:
        labels = ', '.join(sorted(missing)) if missing else 'at least one scientific metric'
        raise ValueError(f'Strategy {name!r} records analysis and plot metrics must be retained '
                         f'for every evaluation: {labels}; update execution.retain_metrics or '
                         'retain full details for every selected inventory')
    if trajectory is not None and not complete:
        raise ValueError(f'Strategy {name!r} analysis trajectory requires full inventories and '
                         'scientific details for every selected inventory; choose detailed retention '
                         'or retain all selected original IDs in execution.detail_ids')
    return available


def _validate_plot_options(plots, metrics):
    """Validate requested plot families and metric/location filters.

    Parameters
    ----------
    plots : dict
        Requested plot families and optional metric/location filters.
    metrics : sequence of MetricSpec
        Declared environmental metrics, including units, locations, and paired-
        baseline flags.
    """
    fields(plots, set(), {'kinds', 'metric', 'location'}, 'plot options')
    if 'kinds' in plots and not set(list_value(plots['kinds'], 'plot kinds', nonempty=True)) <= set(PLOT_KINDS):
        raise ValueError('Unknown plot kind')
    if not any(('metric' not in plots or m.name == plots['metric']) and
               ('location' not in plots or plots['location'] in m.location_ids) for m in metrics):
        raise ValueError('Plot metric/location is not declared')


def _expand_inline_strategy(row, defaults, base):
    # Explicit shallow replacement: no implicit recursive merging of
    # distributions, eligibility tables, or feature definitions.
    """Expand inline physical strategy defaults and resolve input paths.

    Parameters
    ----------
    row : dict
        One inline study strategy, including its display name and physical
        generation overrides.
    defaults : dict
        Study-level physical strategy defaults, shallowly overridden by each
        inline strategy.
    base : pathlib.Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    dict
        Standalone strategy configuration with expanded practice shorthand and
        absolute paths.
    """
    physical = deepcopy({**defaults, **{k: v for k, v in row.items() if k != 'name'}})
    practices = list_value(physical.get('practices'), 'practices', nonempty=True)
    physical['practices'] = [{'cps': integer(v, 'cps', 1), 'weight': 1}
                             if type(v) is int else v for v in practices]
    # Explicit opt-in shorthand for a uniform eligibility universe.
    # Never infer eligibility from the scientific formulation.
    parcel_source = physical.get('parcel_source', {})
    if isinstance(parcel_source, dict) and parcel_source.get('default_eligible_cps') == 'selected_practices':
        if any(not isinstance(p, dict) or 'cps' not in p for p in physical['practices']):
            raise ValueError('Inline practice requires a CPS code')
        parcel_source['default_eligible_cps'] = [p['cps'] for p in physical['practices']]
    return absolute_strategy_paths(physical, base)


def prepare_study(source, root):
    """Validate and resolve a study plan without executing or writing it.

    Parameters
    ----------
    source : pathlib.Path
        Study YAML path; relative evaluator, strategy and saved-inventory paths
        are resolved from its parent directory.
    root : pathlib.Path
        Proposed study output directory, checked for overlap with protected
        inputs.

    Returns
    -------
    tuple
        Source bytes, analysis YAML bytes, prepared plan, declared asset paths,
        and evaluator factory identifier.
    """
    raw = source.read_bytes()
    cfg = decode_yaml(raw)
    fields(cfg, {'schema_version', 'evaluation', 'strategies'},
           {'execution', 'analysis', 'plots', 'strategy_defaults', 'independent_replications'}, 'study')
    if integer(cfg['schema_version'], 'study schema') != 1:
        raise ValueError('Unsupported study schema')
    options = _execution_options(cfg)
    evaluation = (source.parent / text(cfg['evaluation'], 'evaluation')).resolve(strict=True)
    ev_raw = evaluation.read_bytes()
    ev = decode_yaml(ev_raw)
    evaluation_plan = parse_evaluation(ev)
    metrics, targets = evaluation_plan.metrics, evaluation_plan.targets
    if evaluation_plan.diagnostics and options.get('retention', 'compact') != 'detailed' and not options.get('detail_ids'):
        raise ValueError('Scientific diagnostics require detailed retention or selected detail_ids')
    if 'retain_metrics' in options:
        if options.get('retention', 'compact') != 'compact' or not set(list_value(options['retain_metrics'], 'retain_metrics')) <= {m.name for m in metrics}:
            raise ValueError('retain_metrics must select declared metrics in compact mode')
    raw_analysis = cfg.get('analysis', {})
    analysis = parse_analysis_options(raw_analysis)
    requested_trajectory = validate_analysis_criteria(analysis, metrics, targets)
    if requested_trajectory is not None:
        if evaluation_plan.trajectory is None and not evaluation_plan.diagnostics:
            raise ValueError('Analysis trajectories require evaluation attribution or diagnostics')
        if any(row.get('reference') for row in requested_trajectory.get('response_grids', [])) and not evaluation_plan.diagnostics:
            raise ValueError('An analysis reference requires scientific diagnostics')
    plots = cfg.get('plots', {})
    _validate_plot_options(plots, metrics)
    required = {target['metric'] for target in targets}
    required.update(spec['metric'] for spec in analysis['objectives'])
    if 'cost_effectiveness' in analysis:
        required.add(analysis['cost_effectiveness']['metric'])
    if 'metric' in plots:
        required.add(plots['metric'])

    inputs = {f'evaluation:{label}': path for label, path in evaluation_input_paths(ev, evaluation.parent).items()}
    protected = [source, evaluation, Path(__file__).resolve().parents[1], external_factory_source(ev['factory']), *inputs.values()]
    configs = {str(evaluation): sha256(ev_raw).hexdigest(), str(source): sha256(raw).hexdigest()}
    defaults = cfg.get('strategy_defaults', {})
    if not isinstance(defaults, dict):
        raise ValueError('strategy_defaults must be a mapping')
    entries, rows, names = [], [], set()
    inventory_ids, strategy_seeds = {}, {}
    common_analysis_metrics = None
    for row in list_value(cfg['strategies'], 'strategies', nonempty=True):
        if not isinstance(row, dict) or 'name' not in row:
            raise ValueError('study strategy requires a name')
        name = text(row['name'], 'strategy name')
        # Case-insensitive uniqueness for portability; names also serve as folders.
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) or name.casefold() in names
                or re.fullmatch(r'CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]', name, re.I)):
            raise ValueError('Invalid or duplicate study strategy name')
        names.add(name.casefold())
        rel = f'runs/{name}'
        if 'inventory_source' in row:
            fields(row, {'name', 'inventory_source'}, set(), 'saved-inventory study strategy')
            inventory_root = (source.parent / text(row['inventory_source'], 'inventory_source')).resolve(strict=True)
            saved = load_inventory_source(inventory_root)
            selected = saved.select_ids(evaluation_plan.experiment.inventory_ids
                                        if evaluation_plan.experiment is not None else None)
            entry = dict(name=name, inventory_source=str(inventory_root), directory=rel,
                         inventory_source_identity=saved.identity, inventory_ids=list(selected))
            inputs[f'inventories:{name}'] = inventory_root
            protected.append(inventory_root)
        elif 'strategy' in row:
            fields(row, {'name', 'strategy'}, set(), 'file-backed study strategy')
            strategy = (source.parent / text(row['strategy'], 'strategy')).resolve(strict=True)
            data = strategy.read_bytes()
            configs[str(strategy)] = sha256(data).hexdigest()
            physical = decode_yaml(data)
            protected.append(strategy)
            base = strategy.parent
            entry = dict(name=name, strategy=str(strategy), directory=rel)
        else:
            base = source.parent
            physical = _expand_inline_strategy(row, defaults, base)
            data = yaml.safe_dump(physical, sort_keys=False, allow_unicode=True)
            relative = f'strategy_configs/{name}.yaml'
            entry = dict(name=name, strategy=str(confined_child(root, relative)), directory=rel,
                         inline_strategy=data, inline_path=relative)
        if 'inventory_source' not in row:
            selected = _generated_inventory_ids(physical, evaluation_plan.experiment, name)
            if 'independent_replications' in cfg:
                strategy_seeds[name] = integer(physical.get('base_seed'), 'base_seed', high=2**64 - 1)
            for path in strategy_sources(physical, base):
                protected.append(path)
                inputs[f'landscape:{name}:{path}'] = path
        available = _validate_analysis_retention(
            options, analysis, selected, metrics, required, requested_trajectory, name,
        )
        if common_analysis_metrics is None:
            common_analysis_metrics = available
        elif available != common_analysis_metrics:
            raise ValueError(f'Strategy {name!r} retains a different analysis metric set from earlier '
                             'strategies; records comparison requires matching metric declarations. '
                             'Retain all declared scalar metrics or use detailed retention for every strategy')
        if not any(metric.name in available and
                   ('metric' not in plots or metric.name == plots['metric']) and
                   ('location' not in plots or plots['location'] in metric.location_ids)
                   for metric in metrics):
            raise ValueError(f'Strategy {name!r} plot metric/location must be retained for records analysis; '
                             'update execution.retain_metrics or the plot filters')
        inventory_ids[name] = selected
        entries.append(entry)
        rows.append(dict(name=name, results_dir=rel))
    if analysis.get('objectives') and (not analysis.get('scientific_comparability_confirmed') or len(rows) < 2):
        raise ValueError('Pareto comparison requires at least two scientifically comparable strategies and explicit confirmation')
    validate_output_paths([root], [*protected, *(p for x in inputs.values() for p in sqlite_companions(x))])
    analysis_cfg = dict(schema_version=1, strategies=rows, targets=targets, **raw_analysis)
    analysis_raw = yaml.safe_dump(analysis_cfg, sort_keys=False).encode('utf-8')
    plan = dict(schema_version=2, kind='bmp_study_plan', evaluation=str(evaluation),
                strategies=entries, execution=options, plots=plots,
                configuration_sha256=configs, analysis_sha256=sha256(analysis_raw).hexdigest(),
                assets=snapshot_assets(inputs), software=scientific_software_manifest(ev['factory']))
    if 'independent_replications' in cfg:
        settings = parse_replications(cfg['independent_replications'], ev, entries)
        for pair in settings['comparisons']:
            left, right = inventory_ids[pair['left']], inventory_ids[pair['right']]
            if len(left) != len(right) or (left != right and any(a != b for a, b in zip(left, right))):
                raise ValueError('Replication comparisons require matching selected inventory IDs')
        plan['independent_replications'] = settings
        plan['replication_seeds'] = _seed_schedule(ev, strategy_seeds, settings)
    return raw, analysis_raw, plan, inputs, ev['factory']


def _seed_schedule(evaluation, strategy_seeds, settings):
    """Check for reuse of random streams before starting any replications.

    Parameters
    ----------
    evaluation : dict
        Scientific configuration with the original seed and crossed levels.
    strategy_seeds : dict
        Original roots for the strategies generating physical inventories.
    settings : dict
        Validated replication count, comparisons and optional seed factor.

    Returns
    -------
    list of dict
        Ordered seed records for the study plan and Monte Carlo report.
    """
    schedule, seen = [], set()
    for index in range(1, settings['count'] + 1):
        seeds = replication_seeds(evaluation, strategy_seeds, settings, index)
        # Equal inventory roots intentionally pair strategies within a repeat.
        physical = set(seeds['strategy_base_seeds'].values())
        crossed = seeds['crossed_values'].get(settings['redraw_crossed_seed'], [])
        streams = {('evaluation', seeds['evaluation_base_seed'])}
        streams.update(('inventory', seed) for seed in physical)
        streams.update(('crossed', seed) for seed in crossed)
        if (seen.intersection(streams) or len(physical) != len(set(strategy_seeds.values()))
                or len(set(crossed)) != len(crossed)):
            raise ValueError('Repeated random seed stream in independent replications')
        seen.update(streams)
        schedule.append(seeds)
    return schedule


def check_study_inputs(plan, inputs, factory):
    """Recheck configurations, saved inventories, assets and evaluator source.

    Parameters
    ----------
    plan : dict
        Prepared study plan containing input locations, configuration hashes,
        and asset identities.
    inputs : dict of str to pathlib.Path
        Expected scientific/landscape asset paths and saved inventory roots
        captured during study preparation.
    factory : str
        Evaluator factory import path in ``module:callable`` form.
    """
    evaluation = Path(plan['evaluation'])
    ev = decode_yaml(evaluation.read_bytes())
    current_assets = {f'evaluation:{label}': path for label, path in evaluation_input_paths(ev, evaluation.parent).items()}
    for row in plan['strategies']:
        if 'inventory_source' in row:
            inventory_root = Path(row['inventory_source'])
            saved = load_inventory_source(inventory_root)
            if saved.identity != row['inventory_source_identity']:
                raise ValueError('Saved inventory source changed; use a new output directory')
            current_assets[f'inventories:{row["name"]}'] = inventory_root
            continue
        strategy = Path(row['strategy'])
        physical = decode_yaml(strategy.read_bytes())
        for path in strategy_sources(physical, strategy.parent):
            current_assets[f'landscape:{row["name"]}:{path}'] = path
    if current_assets != inputs:
        raise ValueError('Study input references changed; use a new output directory')
    if (any(_file_content_sha256(Path(p)) != digest for p, digest in plan['configuration_sha256'].items())
            or snapshot_assets(inputs) != plan['assets']
            or scientific_software_manifest(factory) != plan['software']):
        raise ValueError('Study inputs or software changed; use a new output directory')
