"""Public evaluator semantics and resource ownership through real execution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from basin_bmp_sim.contracts.evaluation import MetricSpec, parse_metrics
from basin_bmp_sim.execution.evaluation import (
    evaluate_inventory, load_evaluator_factory, open_evaluator,
)
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from test_inventory_evaluation import strategy


METRICS = (MetricSpec("response", "m3", "study_area", ("basin",), "annual", True),)


class ResourceEvaluator:
    """Test double implementing Resource Evaluator."""
    metric_specs = METRICS

    def __init__(self, closed):
        """Initialize the test double and its stored inputs.

        Parameters
        ----------
        closed : object
            Closed supplied by the fixture or patched caller.
        """
        self.closed = closed

    def __call__(self, inventory, rng):
        """Execute the configured test-double behavior.

        Parameters
        ----------
        inventory : dict
            Physical BMP inventory supplied to the evaluator under test.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        dict
            Fixture mapping containing ``response``.
        """
        return {"response": {"basin": {"baseline": 10, "scenario": -2}}}

    def close(self):
        """Record that the evaluator close hook was called."""
        self.closed.append("closed")


def test_prepared_evaluator_owns_resources_and_copies_factory_configuration():
    """Verify prepared evaluator owns resources and copies factory configuration."""
    closed = []
    parameters = {"nested": {"value": 1}}
    assets = {"input": Path("input.csv")}
    original = deepcopy(parameters)

    def factory(params, paths):
        """Create the evaluator or resource double used by this regression.

        Parameters
        ----------
        params : object
            Parameters supplied to the model or request test double.
        paths : object
            Paths supplied by the fixture or patched caller.

        Returns
        -------
        ResourceEvaluator
            Result of the fixture call to ``ResourceEvaluator``.
        """
        params["nested"]["value"] = 100
        paths.clear()
        return ResourceEvaluator(closed)

    inventory = BMPStrategy(strategy()).generate(1, 7)
    with open_evaluator(factory, parameters, assets, METRICS) as evaluator:
        first = evaluate_inventory(inventory, evaluator, METRICS, 42)
        assert first == evaluate_inventory(inventory, evaluator, METRICS, 42)
        assert first["values"]["response"]["basin"]["change"] == -12
        assert closed == []
    assert closed == ["closed"]
    assert parameters == original
    assert assets == {"input": Path("input.csv")}


@pytest.mark.parametrize("problem,match", [
    ("missing_metrics", "declare metric_specs"),
    ("wrong_units", "incompatible unit"),
    ("invalid_policy", "rng_policy"),
    ("missing_impacts", "does not support"),
    ("not_callable", "must return a callable"),
])
def test_prepared_resource_closed_when_contract_validation_fails(problem, match):
    """Verify prepared resource closed when contract validation fails.

    Parameters
    ----------
    problem : str
        Invalid-input variant exercised by the regression.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    closed = []
    evaluator = ResourceEvaluator(closed)
    if problem == "missing_metrics":
        evaluator.metric_specs = None
    elif problem == "wrong_units":
        evaluator.metric_specs = (MetricSpec("response", "kg", "study_area", ("basin",), "annual", True),)
    elif problem == "invalid_policy":
        evaluator.rng_policy = 17
    elif problem == "not_callable":
        evaluator = SimpleNamespace(close=evaluator.close, metric_specs=METRICS)
    with pytest.raises(ValueError, match=match):
        with open_evaluator(lambda p, a: evaluator, {}, {}, METRICS,
                            attributed_impacts=problem == "missing_impacts"):
            raise AssertionError("Invalid evaluator was allowed to execute")
    assert closed == ["closed"]


def test_plain_function_requires_declaration_but_no_cleanup_method():
    """Verify plain function requires declaration but no cleanup method."""
    def evaluate(inventory, rng):
        """Evaluate the synthetic inventory response for this regression.

        Parameters
        ----------
        inventory : dict
            Physical BMP inventory supplied to the evaluator under test.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        dict
            Fixture mapping containing ``response``.
        """
        return {"response": {"basin": {"baseline": 10, "scenario": 7}}}
    inventory = BMPStrategy(strategy()).generate(1, 7)
    with pytest.raises(ValueError, match="declare metric_specs"):
        evaluate_inventory(inventory, evaluate, METRICS, 42)
    evaluate.metric_specs = METRICS
    with open_evaluator(lambda p, a: evaluate, {}, {}, METRICS) as prepared:
        assert evaluate_inventory(inventory, prepared, METRICS, 42)["values"]["response"]["basin"]["change"] == -3


def test_cleanup_failure_does_not_hide_evaluation_failure(caplog):
    """Verify cleanup failure does not hide evaluation failure.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Fixture recording log messages emitted during the test.
    """
    class BadCleanup(ResourceEvaluator):
        """Test double implementing Bad Cleanup."""
        def close(self):
            """Record closure, then raise the injected cleanup failure."""
            super().close()
            raise RuntimeError("cleanup failed")
    closed = []
    with pytest.raises(ValueError, match="scientific execution failed"):
        with open_evaluator(lambda p, a: BadCleanup(closed), {}, {}, METRICS):
            raise ValueError("scientific execution failed")
    assert closed == ["closed"]
    assert "cleanup failed" in caplog.text
    assert "preserving the original error" in caplog.text


def test_factory_failure_remains_factory_owned():
    """Verify factory failure remains factory owned."""
    closed = []
    def factory(parameters, inputs):
        """Create the evaluator or resource double used by this regression.

        Parameters
        ----------
        parameters : dict
            Scientific parameter values and fault-injection options for the evaluator
            fixture.
        inputs : object
            Prepared scientific or physical input fixture used by this regression.
        """
        resource = ResourceEvaluator(closed)
        try:
            raise ValueError("could not prepare model")
        except BaseException:
            resource.close()
            raise
    with pytest.raises(ValueError, match="could not prepare model"):
        with open_evaluator(factory, {}, {}, METRICS):
            raise AssertionError("Factory did not return")
    assert closed == ["closed"]


def test_invalid_close_is_rejected_and_factory_loading_is_explicit():
    """Verify invalid close is rejected and factory loading is explicit."""
    evaluator = ResourceEvaluator([])
    evaluator.close = 7
    with pytest.raises(ValueError, match="close must be callable"):
        with open_evaluator(lambda p, a: evaluator, {}, {}, METRICS):
            pass
    assert load_evaluator_factory("reference_backend.inventory_demo:create_evaluator").__name__ == "create_evaluator"
    with pytest.raises(ValueError, match="module:callable"):
        load_evaluator_factory("not a factory")
    with pytest.raises(ValueError, match="not callable"):
        load_evaluator_factory("math:pi")


@pytest.fixture
def resource_module(tmp_path, monkeypatch):
    """Write an importable resource-owning evaluator for lifecycle tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.

    Yields
    ------
    str
        Response supplied by the fixture for this regression.
    """
    module = tmp_path / "phase58_resource_evaluator.py"
    module.write_text('''
from pathlib import Path

class Evaluator:
    metric_specs = [{"name": "response", "unit": "m3", "spatial_support": "study_area",
                     "location_ids": ["basin"], "temporal_support": "annual",
                     "paired_baseline": True}]
    def __init__(self, parameters):
        self.failure = parameters["failure"]
        self.marker = Path(parameters["marker"])
    def __call__(self, inventory, rng):
        if self.failure == "evaluation":
            raise RuntimeError("evaluation failed")
        return {"response": {"basin": {"baseline": 10, "scenario": 7}}}
    def close(self):
        self.marker.write_text("closed", encoding="utf-8")
        if self.failure == "cleanup":
            raise RuntimeError("cleanup failed")

def create_evaluator(parameters, input_files):
    return Evaluator(parameters)
''', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "phase58_resource_evaluator:create_evaluator"
    sys.modules.pop("phase58_resource_evaluator", None)


@pytest.mark.parametrize("failure", ["none", "evaluation", "cleanup"])
def test_saved_inventory_evaluation_closes_resources_before_publishing_completion(tmp_path, resource_module, failure):
    """Close saved-inventory evaluators before publishing completion.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    resource_module : object
        Resource module supplied by the fixture or patched caller.
    failure : str
        Failure selected by the parameterized test.
    """
    strategy_path = tmp_path / "strategy.yaml"
    strategy_path.write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    inventories = tmp_path / "inventories"
    generate_inventories(strategy_path, inventories)
    marker = tmp_path / "closed.txt"
    cfg = {"schema_version": 1, "evaluation_base_seed": 42, "factory": resource_module,
           "parameters": {"failure": failure, "marker": str(marker)},
           "metrics": [{"name": "response", "unit": "m3", "spatial_support": "study_area",
                        "location_ids": ["basin"], "temporal_support": "annual", "paired_baseline": True}]}
    evaluation = tmp_path / "evaluation.yaml"
    evaluation.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    output = tmp_path / "evaluation"
    if failure == "none":
        stream_ensemble(inventories, evaluation, output, source_kind="inventory")
    else:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            stream_ensemble(inventories, evaluation, output, source_kind="inventory")
    assert marker.read_text(encoding="utf-8") == "closed"
    manifest = output / "run_manifest.json"
    if failure == "none":
        assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "complete"
    else:
        assert not manifest.exists()
