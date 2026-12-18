"""Scientific diagnostic boundaries, single-call evaluation and resource cleanup."""
from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.evaluation import parse_evaluation
from basin_bmp_sim.contracts.evaluation import MetricSpec, validate_diagnostics, validate_metric_values
from basin_bmp_sim.execution.evaluation import evaluate_inventory, open_evaluator
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.execution import stream_workers
from basin_bmp_sim.outputs.retained_evaluations import load_retained_stream_results
from test_inventory_evaluation import strategy


PAIRED = (MetricSpec('response', 'kg/yr', 'outlet', ('L',), 'annual', True),)
UNPAIRED = (MetricSpec('response', 'ha', 'parcel', ('L',), 'implementation', False),)


class DiagnosticProbe:
    """Instrument a resource-owning evaluator with independent diagnostic output."""

    def __init__(self, metrics, payload, *, cleanup_error=False):
        """Prepare the declared model and mutable call counters.

        Parameters
        ----------
        metrics : tuple of MetricSpec
            Exact scientific declarations exposed by this test model.
        payload : tuple
            Raw responses, optional impacts and diagnostic details to return.
        cleanup_error : bool, optional
            Whether closing the prepared model raises an injected error.
        """
        self.metric_specs = metrics
        self.payload = payload
        self.cleanup_error = cleanup_error
        self.calls = dict(ordinary=0, impacts=0, diagnostics=0, close=0)
        self.draws = []

    def __call__(self, inventory, rng):
        """Run the ordinary capability and record its scientific random draw.

        Parameters
        ----------
        inventory : dict
            Isolated physical inventory supplied by the execution boundary.
        rng : numpy.random.Generator
            Fresh scientific stream for this evaluation.

        Returns
        -------
        dict
            Raw declared scalar responses.
        """
        self.calls['ordinary'] += 1
        self.draws.append(float(rng.random()))
        return self.payload[0]

    def evaluate_with_impacts(self, inventory, rng):
        """Run the attributed capability with the same evaluation-local stream.

        Parameters
        ----------
        inventory : dict
            Isolated physical inventory supplied by the execution boundary.
        rng : numpy.random.Generator
            Fresh scientific stream for this evaluation.

        Returns
        -------
        tuple
            Raw scientific responses and optional impact records.
        """
        self.calls['impacts'] += 1
        self.draws.append(float(rng.random()))
        return self.payload[:2]

    def evaluate_with_diagnostics(self, inventory, rng):
        """Return one scientific call's results and deliberately mutate its input copy.

        Parameters
        ----------
        inventory : dict
            Isolated physical inventory; the caller's record must be unchanged.
        rng : numpy.random.Generator
            Fresh scientific stream for this evaluation.

        Returns
        -------
        tuple
            Raw responses, optional impacts and model diagnostics.
        """
        self.calls['diagnostics'] += 1
        self.draws.append(float(rng.random()))
        inventory['seed'] += 1
        return self.payload

    def close(self):
        """Record one closure and optionally raise the injected cleanup error."""
        self.calls['close'] += 1
        if self.cleanup_error:
            raise RuntimeError('diagnostic cleanup failed')


def _inventory():
    """Generate a physical sequence containing two distinct eligible placements.

    Returns
    -------
    dict
        Validated current physical inventory in its actual generation order.
    """
    definition = strategy()
    definition['max_placements'] = 2
    return BMPStrategy(definition).generate(1, 7)


def _unpaired_payload():
    """Return table-only scientific diagnostics with no invented paired baseline.

    Returns
    -------
    tuple
        Unpaired response, absent impacts and portable nested table contents.
    """
    return ({'response': {'L': {'scenario': 3.}}}, None,
            {'schema_version': 1, 'model': 'unpaired', 'tables': {
                'areas': [{'pid': 'L', 'area': 3., 'valid': True, 'optional': None,
                           'support': {'values': [1, 2, 3]}}]}})


def create_unpaired_evaluator(parameters, input_files):
    """Prepare an importable table-only model for a real shared-engine run.

    Parameters
    ----------
    parameters : dict
        Empty scientific parameter mapping for this fixed demonstration.
    input_files : dict
        Empty declared input mapping; no external assets are required.

    Returns
    -------
    DiagnosticProbe
        Callable model declaring only an unpaired metric and table diagnostics.
    """
    assert not parameters and not input_files
    return DiagnosticProbe(UNPAIRED, _unpaired_payload())


def _paired_payload(inventory):
    """Construct an actual two-step sequence with one adverse marginal effect.

    Parameters
    ----------
    inventory : dict
        Two-placement physical inventory supplying original placement IDs.

    Returns
    -------
    tuple
        Paired responses, signed impacts and reconciled model states.
    """
    raw = {'response': {'L': {'baseline': 10., 'scenario': 7.}}}
    impacts = [{'placement_id': placement['placement_id'], 'changes': {'response': {'L': change}}}
               for placement, change in zip(inventory['placements'], [-4., 1.])]
    details = {'schema_version': 1, 'model': 'paired', 'tables': {'ledger': [{'mass': 7.}]},
               'sequence': [{'placement_id': placement['placement_id'], 'scenario': {'response': {'L': value}}}
                            for placement, value in zip(inventory['placements'], [6., 7.])],
               'reference_values': {'response': {'L': {'observed': 20.}}}}
    return raw, impacts, details


def test_unpaired_table_only_diagnostics_use_one_call_and_copy_payload():
    """Keep generic diagnostics independent of attribution or a baseline model."""
    inventory = _inventory()
    original = deepcopy(inventory)
    model = DiagnosticProbe(UNPAIRED, _unpaired_payload())
    with open_evaluator(lambda p, a: model, {}, {}, UNPAIRED, diagnostics=True) as prepared:
        result = evaluate_inventory(inventory, prepared, UNPAIRED, 42, diagnostics=True)
        assert model.calls == dict(ordinary=0, impacts=0, diagnostics=1, close=0)
        # Both capabilities receive the same evaluation-local initial stream.
        evaluate_inventory(inventory, model, UNPAIRED, 42)
        assert model.draws[0] == model.draws[1]
    assert model.calls['close'] == 1
    assert inventory == original
    assert 'bmp_impacts' not in result and 'baseline' not in result['values']['response']['L']
    result['diagnostics']['tables']['areas'][0]['support']['values'].append(4)
    assert model.payload[2]['tables']['areas'][0]['support']['values'] == [1, 2, 3]


def test_diagnostic_capability_can_supply_impacts_without_a_second_model_call():
    """Request both capabilities through the one detailed scientific operation."""
    inventory = _inventory()
    model = DiagnosticProbe(PAIRED, _paired_payload(inventory))
    model.evaluate_with_impacts = None
    with open_evaluator(lambda p, a: model, {}, {}, PAIRED, diagnostics=True, attributed_impacts=True):
        result = evaluate_inventory(inventory, model, PAIRED, 7, diagnostics=True, attributed_impacts=True)
    assert result['values']['response']['L']['change'] == -3
    assert model.calls == dict(ordinary=0, impacts=0, diagnostics=1, close=1)
    assert [step['scenario']['response']['L'] for step in result['diagnostics']['sequence']] == [6., 7.]


def test_requested_attribution_cannot_be_omitted_by_diagnostic_method():
    """Reject a triple that omits requested per-BMP scientific contributions."""
    inventory = _inventory()
    raw, _, details = _paired_payload(inventory)
    model = DiagnosticProbe(PAIRED, (raw, None, details))
    with pytest.raises(ValueError, match='requires BMP impact'):
        with open_evaluator(lambda p, a: model, {}, {}, PAIRED, diagnostics=True, attributed_impacts=True):
            evaluate_inventory(inventory, model, PAIRED, 7, diagnostics=True, attributed_impacts=True)
    assert model.calls == dict(ordinary=0, impacts=0, diagnostics=1, close=1)


@pytest.mark.parametrize('problem', ['missing_tables', 'unknown_field', 'schema_bool', 'blank_model',
                                    'table_mapping', 'non_row', 'numeric_key', 'nested_nan',
                                    'nested_infinity', 'tuple_value', 'numpy_value'])
def test_malformed_table_diagnostics_are_rejected(problem):
    """Accept only declared diagnostic structure and portable finite JSON tables.

    Parameters
    ----------
    problem : str
        Structural or numerical corruption introduced into returned diagnostics.
    """
    inventory = _inventory()
    raw, impacts, details = _unpaired_payload()
    if problem == 'missing_tables':
        del details['tables']
    elif problem == 'unknown_field':
        details['extra'] = 1
    elif problem == 'schema_bool':
        details['schema_version'] = True
    elif problem == 'blank_model':
        details['model'] = ' '
    elif problem == 'table_mapping':
        details['tables'] = []
    elif problem == 'non_row':
        details['tables']['areas'] = [1]
    elif problem == 'numeric_key':
        details['tables']['areas'][0][3] = 1
    else:
        invalid = {'nested_nan': {'x': [float('nan')]}, 'nested_infinity': [float('inf')],
                   'tuple_value': (1, 2), 'numpy_value': np.int64(3)}[problem]
        details['tables']['areas'][0]['invalid'] = invalid
    model = DiagnosticProbe(UNPAIRED, (raw, impacts, details))
    with pytest.raises(ValueError):
        with open_evaluator(lambda p, a: model, {}, {}, UNPAIRED, diagnostics=True):
            evaluate_inventory(inventory, model, UNPAIRED, 42, diagnostics=True)
    assert model.calls['diagnostics'] == model.calls['close'] == 1
    assert model.calls['ordinary'] == model.calls['impacts'] == 0


@pytest.mark.parametrize('problem', ['short', 'order', 'unknown_metric', 'unknown_location',
                                    'nonfinite', 'endpoint', 'step_increment'])
def test_sequence_contract_checks_order_endpoints_and_conditional_impacts(problem):
    """Validate model-state meaning beyond final scalar agreement.

    Parameters
    ----------
    problem : str
        Ordered-support, numerical, endpoint or per-step scientific inconsistency.
    """
    inventory = _inventory()
    raw, impacts, details = _paired_payload(inventory)
    values = validate_metric_values(raw, PAIRED)
    if problem == 'short':
        details['sequence'].pop()
    elif problem == 'order':
        details['sequence'].reverse()
    elif problem == 'unknown_metric':
        details['sequence'][0]['scenario']['unknown'] = {'L': 6.}
    elif problem == 'unknown_location':
        details['sequence'][0]['scenario']['response']['unknown'] = 6.
    elif problem == 'nonfinite':
        details['sequence'][0]['scenario']['response']['L'] = float('inf')
    elif problem == 'endpoint':
        details['sequence'][-1]['scenario']['response']['L'] = 8.
        impacts = None  # Endpoint must still be checked without attribution.
    else:
        details['sequence'][0]['scenario']['response']['L'] = 5.
    with pytest.raises(ValueError):
        validate_diagnostics(details, inventory, PAIRED, values, impacts)


@pytest.mark.parametrize('problem', ['metric', 'location', 'zero', 'negative', 'nan', 'bool', 'name'])
def test_named_reference_contract_is_explicit_and_positive(problem):
    """Do not invent support or permit invalid external normalizing references.

    Parameters
    ----------
    problem : str
        Unknown metric/location or invalid named reference value.
    """
    inventory = _inventory()
    raw, impacts, details = _paired_payload(inventory)
    if problem == 'metric':
        details['reference_values']['unknown'] = {'L': {'observed': 1.}}
    elif problem == 'location':
        details['reference_values']['response']['unknown'] = {'observed': 1.}
    elif problem == 'name':
        details['reference_values']['response']['L'][' '] = 1.
    else:
        details['reference_values']['response']['L']['observed'] = {
            'zero': 0., 'negative': -1., 'nan': float('nan'), 'bool': True,
        }[problem]
    with pytest.raises(ValueError):
        validate_diagnostics(details, inventory, PAIRED, validate_metric_values(raw, PAIRED), impacts)


def test_capability_preflight_closes_every_prepared_parameter_set(monkeypatch):
    """Close prior models and the rejected model before any scientific evaluation.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replace the trusted factory with an instrumented preparation sequence.
    """
    models = []

    def factory(parameters, input_files):
        """Return two models, with the second missing the requested capability.

        Parameters
        ----------
        parameters : dict
            Prepared parameter values, unused by this fixed scientific probe.
        input_files : dict
            Empty declared scientific asset mapping.

        Returns
        -------
        DiagnosticProbe
            Prepared resource retained for closure assertions.
        """
        model = DiagnosticProbe(UNPAIRED, _unpaired_payload())
        if models:
            model.evaluate_with_diagnostics = None
        models.append(model)
        return model

    monkeypatch.setattr(stream_workers, 'load_evaluator_factory', lambda name: factory)
    configuration = {'schema_version': 1, 'evaluation_base_seed': 42,
                     'factory': 'test_evaluation_diagnostics_contract:create_unpaired_evaluator',
                     'metrics': [dict(asdict(UNPAIRED[0]), location_ids=['L'])],
                     'diagnostics': True, 'experiment': {'parameter_sets': 2, 'replicates': 1,
                     'parameter_draws': {'coefficient': {'classification': 'epistemic',
                                                       'distribution': 'uniform', 'low': 1., 'high': 2.}}}}
    with pytest.raises(ValueError, match='does not support scientific diagnostics'):
        stream_workers.InventoryWorker(strategy(), parse_evaluation(configuration), {})
    assert len(models) == 2
    assert all(model.calls == dict(ordinary=0, impacts=0, diagnostics=0, close=1) for model in models)


def test_validation_failure_survives_diagnostic_cleanup_failure(caplog):
    """Preserve the scientifically meaningful error when cleanup also fails.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Capture the separately reported cleanup exception.
    """
    raw, impacts, details = _unpaired_payload()
    details['tables']['areas'][0]['area'] = float('nan')
    model = DiagnosticProbe(UNPAIRED, (raw, impacts, details), cleanup_error=True)
    with pytest.raises(ValueError, match='finite'):
        with open_evaluator(lambda p, a: model, {}, {}, UNPAIRED, diagnostics=True):
            evaluate_inventory(_inventory(), model, UNPAIRED, 7, diagnostics=True)
    assert model.calls['close'] == 1
    assert 'diagnostic cleanup failed' in caplog.text and 'preserving the original error' in caplog.text


def test_table_only_unpaired_model_round_trips_through_completed_results(tmp_path):
    """Retain generic diagnostic tables without requiring impacts or paired metrics.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Input definitions and new completed shared-engine result directory.
    """
    source, configuration = tmp_path/'strategy.yaml', tmp_path/'evaluation.yaml'
    source.write_text(yaml.safe_dump(strategy()), encoding='utf-8')
    configuration.write_text(yaml.safe_dump({
        'schema_version': 1, 'evaluation_base_seed': 42, 'diagnostics': True,
        'factory': 'test_evaluation_diagnostics_contract:create_unpaired_evaluator',
        'metrics': [dict(asdict(UNPAIRED[0]), location_ids=['L'])],
    }), encoding='utf-8')
    stream_ensemble(source, configuration, tmp_path/'results', retention='detailed')
    records = load_retained_stream_results(tmp_path/'results').records
    assert len(records) == 3
    assert all('bmp_impacts' not in row and 'diagnostics' in row for row in records)
    assert json.loads((tmp_path/'results/run_manifest.json').read_text())['status'] == 'complete'
    assert records[0]['diagnostics']['tables']['areas'][0]['area'] == 3.


def test_invalid_diagnostics_prevent_completed_run_publication(tmp_path, monkeypatch):
    """Fail before publishing a completed result and close the prepared model once.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Current input definitions and owned incomplete result destination.
    monkeypatch : pytest.MonkeyPatch
        Inject a model that returns malformed scientific diagnostics.
    """
    raw, impacts, details = _unpaired_payload()
    details['tables']['areas'][0]['area'] = float('nan')
    model = DiagnosticProbe(UNPAIRED, (raw, impacts, details))
    monkeypatch.setattr(stream_workers, 'load_evaluator_factory', lambda name: lambda p, a: model)
    source, configuration = tmp_path/'strategy.yaml', tmp_path/'evaluation.yaml'
    source.write_text(yaml.safe_dump(strategy()), encoding='utf-8')
    configuration.write_text(yaml.safe_dump({
        'schema_version': 1, 'evaluation_base_seed': 42, 'diagnostics': True,
        'factory': 'test_evaluation_diagnostics_contract:create_unpaired_evaluator',
        'metrics': [dict(asdict(UNPAIRED[0]), location_ids=['L'])],
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='finite'):
        stream_ensemble(source, configuration, tmp_path/'results', retention='detailed')
    assert model.calls == dict(ordinary=0, impacts=0, diagnostics=1, close=1)
    assert not (tmp_path/'results/run_manifest.json').exists()


@pytest.mark.parametrize("retention", ["compact", "summary", "detailed"])
def test_one_shot_detail_ids_preserve_requested_diagnostics(tmp_path, retention):
    """Apply the retention rule to the IDs actually present in an iterator.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the test strategy and SQLite outputs.
    retention : str
        Record retention level being exercised.
    """
    import sqlite3

    source, evaluation = tmp_path / "strategy.yaml", tmp_path / "evaluation.yaml"
    source.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    evaluation.write_text(yaml.safe_dump({
        "schema_version": 1, "evaluation_base_seed": 42, "diagnostics": True,
        "factory": "test_evaluation_diagnostics_contract:create_unpaired_evaluator",
        "metrics": [dict(asdict(UNPAIRED[0]), location_ids=["L"])],
    }), encoding="utf-8")
    target = tmp_path / "run"
    if retention != "detailed":
        for empty in ([], iter(())):
            with pytest.raises(ValueError, match="diagnostics require detailed retention"):
                stream_ensemble(source, evaluation, target, retention=retention, detail_ids=empty)
            assert not target.exists()
    with pytest.raises(ValueError, match="detail_id"):
        stream_ensemble(source, evaluation, target, retention=retention, detail_ids=iter([0]))
    assert not target.exists()

    ids = [] if retention == "detailed" else [2, 2]
    stream_ensemble(source, evaluation, target, retention=retention, detail_ids=iter(ids))
    db = sqlite3.connect(target / "stream.sqlite")
    try:
        rows = list(db.execute("SELECT inventory_id, payload FROM evaluations ORDER BY inventory_id"))
    finally:
        db.close()
    assert len(rows) == (1 if retention == "summary" else 3)
    retained = [key for key, row in rows if "diagnostics" in json.loads(row)]
    assert retained == ([1, 2, 3] if retention == "detailed" else [2])
