"""Parse model-independent analysis settings without loading numerical workflows.

Targets, objectives, trajectories and response grids bind explicitly to declared
metrics. Structural analysis options can be checked before result files or
scientific evaluator factories are opened.
"""
from basin_bmp_sim.common.money import rounded_usd
from basin_bmp_sim.common.validation import fields, finite, integer, list_value, text


PLOT_KINDS = ('trajectory', 'distribution', 'budget', 'variance', 'tradeoff', 'effectiveness', 'conditional', 'envelope', 'threshold', 'heatmap')

ANALYSIS_OPTION_FIELDS = frozenset({
    'budget_usd', 'cost_effectiveness', 'objectives',
    'scientific_comparability_confirmed', 'pareto_significant_digits',
    'analysis_mode', 'trajectory',
})


def parse_analysis_options(raw):
    """Validate shared analysis controls independently of metric declarations.

    Parameters
    ----------
    raw : dict
        Analysis options without document schema, strategy sources, or targets.
        Optional selector and trajectory definitions are bound separately to
        available metrics by ``validate_analysis_criteria``.

    Returns
    -------
    dict
        Shallow copy with explicit mode, objective-list, comparison-confirmation
        and Pareto-precision defaults. A present budget is normalized to a finite
        nonnegative amount rounded to cents. Optional selector and trajectory
        keys retain their original presence and values. The input mapping is
        unchanged.
    """
    fields(raw, set(), ANALYSIS_OPTION_FIELDS, 'analysis options')
    options = dict(raw)
    mode = options.setdefault('analysis_mode', 'summary')
    if mode not in ('summary', 'records'):
        raise ValueError('analysis_mode must be summary or records')
    if 'trajectory' in options and mode != 'records':
        raise ValueError('An analysis trajectory requires analysis_mode: records')
    if 'budget_usd' in options:
        options['budget_usd'] = rounded_usd(finite(options['budget_usd'], 'budget_usd', nonnegative=True))
    options['objectives'] = list_value(options.get('objectives', []), 'objectives')
    confirm = options.setdefault('scientific_comparability_confirmed', False)
    if type(confirm) is not bool:
        raise ValueError('scientific_comparability_confirmed must be boolean')
    options['pareto_significant_digits'] = integer(
        options.get('pareto_significant_digits', 12), 'pareto_significant_digits', 1, 17)
    return options


def validate_analysis_criteria(options, metrics, targets):
    """Bind analysis selectors and optional trajectories to available metrics.

    Parameters
    ----------
    options : dict
        Options returned by ``parse_analysis_options``. A present null cost-
        effectiveness selector remains invalid rather than disabling validation.
    metrics : sequence of MetricSpec
        Available metric declarations, including locations and paired baselines.
    targets : sequence of dict
        Validated environmental targets used by trajectory and response grids.

    Returns
    -------
    dict or None
        Normalized trajectory settings when requested, otherwise None. The
        supplied options and target definitions are not modified.
    """
    if 'cost_effectiveness' in options:
        validate_objective(options['cost_effectiveness'], metrics, effectiveness=True)
    for objective in options['objectives']:
        validate_objective(objective, metrics)
    return parse_trajectory(options['trajectory'], metrics, targets) if 'trajectory' in options else None


def _validate_selector(metrics_by_name, metric, location, quantity):
    """Validate a metric, location and response-quantity selector.

    Parameters
    ----------
    metrics_by_name : dict
        Declared metric specifications indexed by their exact names.
    metric : str
        Declared metric name used to select a scientific response.
    location : str
        Declared spatial support identifier for the selected metric.
    quantity : str
        Response quantity: scenario, baseline or signed scenario-minus-
        baseline change.
    """
    if metric not in metrics_by_name or location not in metrics_by_name[metric].location_ids:
        raise ValueError("Target metric or location is not declared")
    quantities = ("scenario", "baseline", "change") if metrics_by_name[metric].paired_baseline else ("scenario",)
    if quantity not in quantities:
        raise ValueError("Target quantity is not declared")


def parse_targets(rows, metrics):
    """Validate named inclusive thresholds against explicitly declared metrics.

    Parameters
    ----------
    rows : list of dict
        Unvalidated named target definitions with metric, location,
        quantity, operator and threshold fields.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.

    Returns
    -------
    list of dict
        Normalized target selectors and finite inclusive thresholds.
    """
    if not isinstance(rows, list):
        raise ValueError("targets must be a list")
    declared = {metric.name: metric for metric in metrics}
    seen, targets = set(), []
    for row in rows:
        fields(row, {"name", "metric", "location", "quantity", "operator", "threshold"}, set(), "target")
        name, metric, location, quantity, operator = (
            text(row[key], key) for key in ("name", "metric", "location", "quantity", "operator")
        )
        if name in seen:
            raise ValueError("Duplicate target name")
        _validate_selector(declared, metric, location, quantity)
        if operator not in ("<=", ">="):
            raise ValueError("Target operator must be <= or >=")
        seen.add(name)
        targets.append(dict(row, threshold=finite(row["threshold"], "threshold")))
    return targets


def validate_objective(spec, metrics, *, effectiveness=False):
    """Validate a metric, location, quantity and preferred direction.

    Parameters
    ----------
    spec : dict
        Candidate metric, location, quantity and preferred direction to
        validate.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    effectiveness : bool
        Require a paired change quantity when validating a cost-
        effectiveness selector.

    Returns
    -------
    dict
        Validated response selector and favorable direction.
    """
    fields(spec, {"metric", "location", "quantity", "direction"}, set(), "objective")
    if spec["direction"] not in ("increase", "decrease"):
        raise ValueError("Objective direction must be increase or decrease")
    declared = {metric.name: metric for metric in metrics}
    metric, location, quantity = (text(spec[key], key) for key in ("metric", "location", "quantity"))
    _validate_selector(declared, metric, location, quantity)
    if effectiveness and quantity != "change":
        raise ValueError("Cost effectiveness requires paired change")
    return spec


def parse_trajectory(config, metrics, targets):
    """Validate optional per-BMP trajectory and response-grid settings.

    Parameters
    ----------
    config : dict or None
        Unvalidated trajectory budget, sample-size and response-grid
        settings; None disables trajectories.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.

    Returns
    -------
    dict or None
        Validated trajectory settings, or None when attribution is not
        requested.
    """
    if config is None:
        return None
    fields(config, set(), {'budgets_usd', 'sample_size', 'response_grids', 'envelope_sample_size', 'history'}, 'trajectory configuration')
    history = config.get('history', 'sample')
    if history not in ('sample', 'all'):
        raise ValueError('Trajectory history must be sample or all')
    budgets = [rounded_usd(finite(x, 'trajectory budget', nonnegative=True))
               for x in list_value(config.get('budgets_usd', []), 'trajectory budgets')]
    if budgets != sorted(set(budgets)):
        raise ValueError('Trajectory budgets must be strictly increasing after rounding to cents')
    if not any(m.paired_baseline for m in metrics):
        raise ValueError('Trajectories require paired metrics')
    if budgets and ((not targets and not config.get('response_grids')) or any(t['quantity'] not in ('change', 'scenario') or
                    not next(m.paired_baseline for m in metrics if m.name == t['metric']) for t in targets)):
        raise ValueError('Trajectory budgets require targets on paired scenario/change metrics')
    return {'history': history, 'budgets_usd': budgets, 'sample_size': integer(config.get('sample_size', 20), 'trajectory sample size', 0, 1000),
            'response_grids': _parse_response_grids(config, metrics, targets, budgets),
            'envelope_sample_size': integer(config.get('envelope_sample_size', 1000), 'envelope sample size', 1, 10000)}


def _parse_response_grids(config, metrics, targets, budgets):
    """Validate normalized count and budget response-grid definitions.

    Parameters
    ----------
    config : dict
        Trajectory settings containing candidate response_grids definitions.
    metrics : sequence of MetricSpec
        Declared scalar metrics, including units, spatial locations and
        paired-baseline support.
    targets : sequence of dict
        Validated named environmental thresholds with metric, location,
        quantity and inclusive comparison operator.
    budgets : sequence of float
        Strictly increasing nonnegative implementation budgets in USD.

    Returns
    -------
    list of dict
        Validated response-grid specifications with resolved target
        magnitudes.
    """
    specs = []
    seen = set()
    for spec in list_value(config.get('response_grids', []), 'response grids'):
        fields(spec, {'metric', 'location', 'direction'}, {'bmp_counts', 'thresholds_percent', 'target', 'reference'}, 'response grid')
        name, loc = spec['metric'], spec['location']
        if not isinstance(name, str) or not isinstance(loc, str) or not any(m.name == name and loc in m.location_ids and m.paired_baseline for m in metrics):
            raise ValueError('Response grid requires a declared paired metric/location')
        if (name, loc) in seen or spec['direction'] not in ('increase', 'decrease'):
            raise ValueError('Duplicate response grid or invalid direction')
        seen.add((name, loc))
        counts = [integer(x, 'response grid BMP count') for x in list_value(spec.get('bmp_counts', []), 'BMP counts')]
        thresholds = [finite(x, 'response threshold percent') for x in list_value(spec.get('thresholds_percent', []), 'percent thresholds')]
        if counts != sorted(set(counts)) or thresholds != sorted(set(thresholds)) or not (counts or budgets):
            raise ValueError('Response grid counts/thresholds must be strictly increasing; at least one axis required')
        if thresholds and not budgets:
            raise ValueError('Percent thresholds require trajectory budgets')
        reference = text(spec['reference'], 'response reference') if 'reference' in spec else None
        target = None
        if 'target' in spec:
            operator = '<=' if spec['direction'] == 'decrease' else '>='
            matched = [
                t for t in targets
                if t['name'] == spec['target'] and t['metric'] == name and t['location'] == loc
                and t['quantity'] == 'change' and t['operator'] == operator
                and (t['threshold'] < 0 if spec['direction'] == 'decrease' else t['threshold'] > 0)
            ]
            if not matched:
                raise ValueError('Response grid target must be a nonzero favorable paired change target')
            target = abs(matched[0]['threshold'])
        specs.append(dict(metric=name, location=loc, direction=spec['direction'], bmp_counts=counts,
                          thresholds_percent=thresholds, target_magnitude=target, target=spec.get('target'), reference=reference))
    return specs
