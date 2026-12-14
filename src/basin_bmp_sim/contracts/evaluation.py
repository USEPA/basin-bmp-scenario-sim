"""Scientific meaning and validation of whole-inventory evaluation results.

An evaluator interprets a physical inventory for its selected model formulation.
It declares the exact metrics it returns, including units and spatial/temporal
support. No particular scientific processes, execution mechanism or time loop
are required. Factories and resource lifetimes belong to execution.evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

from basin_bmp_sim.common.validation import fields, finite, integer, list_value, text

EVALUATION_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MetricSpec:
    """One numeric response, with a fixed support across all realizations."""

    name: str
    unit: str
    spatial_support: str
    location_ids: tuple[str, ...]
    temporal_support: str
    paired_baseline: bool = False


class InventoryEvaluator(Protocol):
    """The public callable contract; inheritance is not required.

    The supplied RNG is owned by the framework. The evaluator resets mutable
    scientific state for every call and owns matched conditions for paired
    baseline/scenario calculations. Optional attribution, diagnostic and close
    methods are requested explicitly rather than required of every model.
    """

    metric_specs: Sequence[MetricSpec] | list[dict]

    def __call__(self, inventory: dict, rng: Any) -> dict:
        """Return metric/location mappings containing scenario and any baseline.

        Parameters
        ----------
        inventory : dict
            Validated physical inventory, including ordered placements, designs and
            costs.
        rng : numpy.random.Generator
            Framework-owned random generator for this scientific evaluation.

        Returns
        -------
        dict
            Metric-name/location mappings containing scenario and any required
            paired baseline.
        """
        ...


def parse_metrics(rows: list) -> tuple[MetricSpec, ...]:
    """Validate explicit configuration declarations, without predefined metrics.

    Parameters
    ----------
    rows : list of dict
        Nonempty metric declarations with exact fields and distinct
        names/location IDs.

    Returns
    -------
    tuple of MetricSpec
        Immutable validated declarations in configuration order.
    """
    specs, seen = [], set()
    for row in list_value(rows, "metrics", nonempty=True):
        fields(row, {"name", "unit", "spatial_support", "location_ids", "temporal_support"},
               {"paired_baseline"}, "metric")
        name = text(row["name"], "metric name")
        locations = tuple(text(v, "location_id") for v in list_value(row["location_ids"], "location_ids", nonempty=True))
        paired = row.get("paired_baseline", False)
        if name in seen or len(set(locations)) != len(locations):
            raise ValueError("Duplicate metric name or location ID")
        if type(paired) is not bool:
            raise ValueError("paired_baseline must be boolean")
        seen.add(name)
        specs.append(MetricSpec(name, text(row["unit"], "unit"), text(row["spatial_support"], "spatial_support"),
                                locations, text(row["temporal_support"], "temporal_support"), paired))
    return tuple(specs)


def metric_specs(values) -> tuple[MetricSpec, ...]:
    """Validate Python MetricSpec objects or the existing list of metric mappings.

    Parameters
    ----------
    values : list or tuple
        MetricSpec objects or metric declaration mappings to normalize.

    Returns
    -------
    tuple of MetricSpec
        Validated immutable metric declarations.
    """
    if not isinstance(values, (tuple, list)):
        raise ValueError("metric_specs must be a nonempty list or tuple of metric declarations")
    rows = [dict(asdict(value), location_ids=list(value.location_ids))
            if isinstance(value, MetricSpec) else value for value in values]
    return parse_metrics(rows)


def validate_evaluator_metrics(evaluator, requested) -> None:
    """Require and compare the evaluator's own declaration to requested metrics.

    A configured evaluator declares its selected outputs, not every metric the
    underlying model might support. Existing callables must add metric_specs;
    configuration labels alone cannot declare the evaluator's scientific units.

    Parameters
    ----------
    evaluator : callable
        Prepared scientific model exposing metric_specs and any requested
        optional capabilities.
    requested : sequence of MetricSpec or dict
        Configured metric declarations that the prepared evaluator must match
        exactly.
    """
    declared = getattr(evaluator, "metric_specs", None)
    if declared is None:
        raise ValueError("Evaluator must declare metric_specs (names, units, locations and support)")
    supported = {m.name: m for m in metric_specs(declared)}
    requested = metric_specs(requested)
    if set(supported) != {m.name for m in requested}:
        raise ValueError("Evaluator metric names do not match requested metrics")
    for spec in requested:
        actual = supported[spec.name]
        for field in ("unit", "spatial_support", "temporal_support", "paired_baseline"):
            if getattr(actual, field) != getattr(spec, field):
                raise ValueError(f"Evaluator metric {spec.name}: incompatible {field}; expected {getattr(actual, field)!r}")
        if set(actual.location_ids) != set(spec.location_ids):
            raise ValueError(f"Evaluator metric {spec.name}: incompatible location_ids")


def evaluator_rng_policy(evaluator) -> str | None:
    """Validate the optional, integration-specific reproducibility declaration.

    Parameters
    ----------
    evaluator : callable
        Prepared scientific model exposing metric_specs and any requested
        optional capabilities.

    Returns
    -------
    str or None
        Nonblank policy declared by the evaluator, or None when absent.
    """
    policy = getattr(evaluator, "rng_policy", None)
    if policy is not None and (not isinstance(policy, str) or not policy.strip()):
        raise ValueError("Evaluator rng_policy must be a nonempty string")
    return policy


def validate_evaluator(evaluator, metrics, *, attributed_impacts=False, diagnostics=False) -> None:
    """Check the callable and the capabilities required by this evaluation.

    Parameters
    ----------
    evaluator : callable
        Prepared scientific model exposing metric_specs and any requested
        optional capabilities.
    metrics : sequence of MetricSpec
        Declared response names, units, locations, supports and pairing
        requirements.
    attributed_impacts : bool, optional
        Whether evaluation must return signed per-placement impacts for every
        paired metric.
    diagnostics : bool, optional
        Whether the model must provide detailed scientific tables or sequences
        through its ``evaluate_with_diagnostics`` method.
    """
    if not callable(evaluator):
        raise ValueError("Evaluator factory must return a callable")
    validate_evaluator_metrics(evaluator, metrics)
    evaluator_rng_policy(evaluator)
    if diagnostics and not callable(getattr(evaluator, 'evaluate_with_diagnostics', None)):
        raise ValueError('Evaluator does not support scientific diagnostics')
    if attributed_impacts and not diagnostics and not callable(getattr(evaluator, "evaluate_with_impacts", None)):
        raise ValueError("Evaluator does not support BMP impact attribution")


def validate_metric_values(raw, metrics: tuple[MetricSpec, ...]) -> dict:
    """Validate exact returned outputs and derive signed scenario-minus-baseline.

    Parameters
    ----------
    raw : dict
        Returned metric/location values containing only the declared quantities.
    metrics : sequence of MetricSpec
        Declared response names, units, locations, supports and pairing
        requirements.

    Returns
    -------
    dict
        Finite normalized values with signed scenario-minus-baseline changes for
        paired metrics.
    """
    fields(raw, {m.name for m in metrics}, set(), "metric results")
    values = {}
    for spec in metrics:
        locations = fields(raw[spec.name], set(spec.location_ids), set(), f"metric {spec.name} locations")
        required = {"scenario", "baseline"} if spec.paired_baseline else {"scenario"}
        result = values[spec.name] = {}
        for location in spec.location_ids:
            row = fields(locations[location], required, set(), f"{spec.name}/{location}")
            entry = {key: finite(row[key], f"{spec.name}/{location}/{key}") for key in sorted(required)}
            if spec.paired_baseline:
                entry["change"] = finite(entry["scenario"] - entry["baseline"], "scenario minus baseline")
            result[location] = entry
    return values


def validate_impacts(impacts, inventory, metrics, values):
    """Signed scenario-minus-baseline contributions, in physical placement order.

    All paired metrics must reconcile; unpaired metrics have no change contract.
    Tolerance accounts for cancellation when subtracting large baseline loads.

    Parameters
    ----------
    impacts : list of dict
        Ordered per-placement signed contributions for every paired
        metric/location.
    inventory : dict
        Validated physical inventory, including ordered placements, designs and
        costs.
    metrics : sequence of MetricSpec
        Declared response names, units, locations, supports and pairing
        requirements.
    values : dict
        Validated aggregate metric values, including baseline, scenario and
        change.

    Returns
    -------
    list of dict
        Finite normalized impacts whose sum reconciles to every paired aggregate
        change.
    """
    import math
    paired = {m.name: m for m in metrics if m.paired_baseline}
    if not paired:
        raise ValueError('BMP impact attribution requires paired metrics')
    rows = list_value(impacts, 'BMP impacts')
    if len(rows) != len(inventory['placements']):
        raise ValueError('BMP impacts must cover every placement')
    clean = []
    for row, placement in zip(rows, inventory['placements']):
        fields(row, {'placement_id', 'changes'}, set(), 'BMP impact')
        if integer(row['placement_id'], 'impact placement ID', 1) != placement['placement_id']:
            raise ValueError('BMP impact placement order mismatch')
        fields(row['changes'], set(paired), set(), 'BMP impact metrics')
        changes = {name: {loc: finite(value, 'BMP impact change') for loc, value in
                          fields(row['changes'][name], set(m.location_ids), set(), 'BMP impact locations').items()}
                   for name, m in paired.items()}
        clean.append({'placement_id': placement['placement_id'], 'changes': changes})
    for name, m in paired.items():
        for loc in m.location_ids:
            entry = values[name][loc]
            summed = math.fsum(row['changes'][name][loc] for row in clean)
            tolerance = 1e-9 + 1e-12 * max(abs(entry['baseline']), abs(entry['scenario']))
            if not math.isclose(summed, entry['change'], rel_tol=1e-9, abs_tol=tolerance):
                raise ValueError(f'BMP impacts do not reconcile with paired change: {name}/{loc}')
    return clean


def _diagnostic_json(value, label):
    """Copy a scientific table value while requiring finite, portable JSON types.

    Parameters
    ----------
    value : object
        Scientific table value, row or nested structure to validate.
    label : str
        Diagnostic label used in errors.

    Returns
    -------
    object
        Independent structure containing JSON scalars, lists and string keys.
    """
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return finite(value, label)
    if isinstance(value, list):
        return [_diagnostic_json(item, label) for item in value]
    if isinstance(value, dict):
        return {text(key, 'diagnostic column'): _diagnostic_json(item, label)
                for key, item in value.items()}
    raise ValueError(f'{label} must contain only finite JSON values')


def validate_diagnostics(details, inventory, metrics, values, impacts=None):
    """Validate scientific tables, actual ordered states and reference quantities.

    Parameters
    ----------
    details : dict
        Diagnostic schema with a model label, named tables, optional original-
        order sequence and optional positive external reference values.
    inventory : dict
        Validated physical inventory defining placement IDs and order.
    metrics : sequence of MetricSpec
        Environmental response declarations with units and locations.
    values : dict
        Validated final metric values, including paired baselines where declared.
    impacts : list of dict or None, optional
        Validated signed per-placement impacts. When present, each sequence
        increment must agree with the corresponding paired impact.

    Returns
    -------
    dict
        Independent finite diagnostic payload. A sequence records actual model
        states in the original inventory order; it does not predict reordered
        or otherwise altered inventories.
    """
    import math

    fields(details, {'schema_version', 'model', 'tables'},
           {'sequence', 'reference_values'}, 'scientific diagnostics')
    if integer(details['schema_version'], 'diagnostic schema', 1) != 1:
        raise ValueError('Unsupported scientific diagnostic schema')
    clean = {'schema_version': 1, 'model': text(details['model'], 'diagnostic model'), 'tables': {}}
    if not isinstance(details['tables'], dict):
        raise ValueError('Diagnostic tables must be a mapping')
    for name, rows in details['tables'].items():
        name = text(name, 'diagnostic table')
        rows = list_value(rows, f'diagnostic table {name}')
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError('Each diagnostic table row must be a mapping')
        clean['tables'][name] = _diagnostic_json(rows, f'diagnostic table {name}')
    by_name = {metric.name: metric for metric in metrics}
    if 'reference_values' in details:
        references = details['reference_values']
        fields(references, set(), set(by_name), 'diagnostic reference metrics')
        clean['reference_values'] = {}
        for name, locations in references.items():
            fields(locations, set(), set(by_name[name].location_ids), 'diagnostic reference locations')
            target = clean['reference_values'][name] = {}
            for location, named_values in locations.items():
                if not isinstance(named_values, dict):
                    raise ValueError('Diagnostic reference values must be named')
                target[location] = {}
                for reference, value in named_values.items():
                    number = finite(value, 'diagnostic reference value')
                    if number <= 0:
                        raise ValueError('Diagnostic reference value must be positive')
                    target[location][text(reference, 'diagnostic reference name')] = number
    if 'sequence' in details:
        sequence = list_value(details['sequence'], 'diagnostic sequence')
        if len(sequence) != len(inventory['placements']):
            raise ValueError('Diagnostic sequence must cover every placement')
        clean['sequence'] = []
        previous = {name: {loc: row.get('baseline', row['scenario']) for loc, row in locations.items()}
                    for name, locations in values.items()}
        for index, (step, placement) in enumerate(zip(sequence, inventory['placements'])):
            fields(step, {'placement_id', 'scenario'}, set(), 'diagnostic sequence step')
            if integer(step['placement_id'], 'diagnostic placement ID', 1) != placement['placement_id']:
                raise ValueError('Diagnostic sequence placement order mismatch')
            fields(step['scenario'], set(by_name), set(), 'diagnostic sequence metrics')
            scenario = {}
            for name, spec in by_name.items():
                locations = fields(step['scenario'][name], set(spec.location_ids), set(), 'diagnostic sequence locations')
                scenario[name] = {loc: finite(value, 'diagnostic sequence response') for loc, value in locations.items()}
                if impacts is not None and spec.paired_baseline:
                    for loc in spec.location_ids:
                        delta = scenario[name][loc] - previous[name][loc]
                        tolerance = 1e-9 + 1e-12 * max(abs(scenario[name][loc]), abs(previous[name][loc]))
                        if not math.isclose(delta, impacts[index]['changes'][name][loc], rel_tol=1e-9, abs_tol=tolerance):
                            raise ValueError('Diagnostic sequence does not reconcile with BMP impacts')
            clean['sequence'].append({'placement_id': placement['placement_id'], 'scenario': scenario})
            previous = scenario
        for name, spec in by_name.items():
            for loc in spec.location_ids:
                endpoint = values[name][loc]['scenario']
                tolerance = 1e-9 + 1e-12 * max(abs(endpoint), abs(previous[name][loc]))
                if not math.isclose(previous[name][loc], endpoint, rel_tol=1e-9, abs_tol=tolerance):
                    raise ValueError('Diagnostic sequence endpoint differs from final evaluation')
    return clean
