"""Invalid evaluation definitions fail before study outputs or plugin startup."""
import sys

import pytest
import yaml

from basin_bmp_sim.common.provenance import external_factory_source
from basin_bmp_sim.execution.study import run_study
from test_inventory_evaluation import config, strategy


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(schema_version=99),
    lambda value: value.update(evaluation_base_seed=True),
    lambda value: value.update(parameters=[]),
    lambda value: value.update(factory="invalid factory"),
    lambda value: value["metrics"][0].update(location_ids=[]),
])
def test_invalid_evaluation_does_not_reserve_study_output(tmp_path, mutation):
    """Verify invalid evaluation does not reserve study output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    mutation : object
        Mutation applied to the otherwise valid test input.
    """
    evaluation = config()
    mutation(evaluation)
    (tmp_path / "evaluation.yaml").write_text(yaml.safe_dump(evaluation), encoding="utf-8")
    (tmp_path / "strategy.yaml").write_text(yaml.safe_dump(strategy()), encoding="utf-8")
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "schema_version": 1, "evaluation": "evaluation.yaml",
        "strategies": [{"name": "one", "strategy": "strategy.yaml"}],
    }), encoding="utf-8")
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        run_study(study, output)
    assert not output.exists()


def test_source_discovery_does_not_import_parent_packages(tmp_path, monkeypatch):
    """Verify source discovery does not import parent packages.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    package = tmp_path / "unopened_evaluator"
    nested = package / "nested"
    nested.mkdir(parents=True)
    for parent in (package, nested):
        (parent / "__init__.py").write_text("raise AssertionError('must not import')\n")
    source = nested / "factory.py"
    source.write_text("raise AssertionError('must not execute')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert external_factory_source("unopened_evaluator.nested.factory:create") == source
    assert not any(name.startswith("unopened_evaluator") for name in sys.modules)
