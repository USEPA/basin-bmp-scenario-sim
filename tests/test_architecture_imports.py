"""Exercise import spellings that must not bypass architectural boundaries."""

from graphlib import CycleError, TopologicalSorter

import pytest

from architecture_imports import import_targets


@pytest.mark.parametrize(("source", "module", "is_package", "expected"), [
    ("import basin_bmp_sim.execution as runner", "basin_bmp_sim.analysis.summary", False,
     {"basin_bmp_sim.execution"}),
    ("from basin_bmp_sim import execution as runner", "basin_bmp_sim.analysis.summary", False,
     {"basin_bmp_sim", "basin_bmp_sim.execution"}),
    ("from .. import execution", "basin_bmp_sim.analysis.summary", False,
     {"basin_bmp_sim", "basin_bmp_sim.execution"}),
    ("from ..execution import evaluation", "basin_bmp_sim.analysis.summary", False,
     {"basin_bmp_sim.execution", "basin_bmp_sim.execution.evaluation"}),
    ("from . import builder", "basin_bmp_sim.science.formulations.registry", False,
     {"basin_bmp_sim.science.formulations", "basin_bmp_sim.science.formulations.builder"}),
    ("from .builder import validate_formulation_selection",
     "basin_bmp_sim.science.formulations.registry", False,
     {"basin_bmp_sim.science.formulations.builder",
      "basin_bmp_sim.science.formulations.builder.validate_formulation_selection"}),
    ("from . import builder", "basin_bmp_sim.science.formulations", True,
     {"basin_bmp_sim.science.formulations", "basin_bmp_sim.science.formulations.builder"}),
    ("from basin_bmp_sim.execution import *", "basin_bmp_sim.analysis.summary", False,
     {"basin_bmp_sim.execution"}),
])
def test_absolute_relative_and_parent_imports_resolve_to_original_targets(
    source, module, is_package, expected,
):
    """Resolve spelling variants and aliases to the same dependency owner.

    Parameters
    ----------
    source : str
        Import statement whose target must remain visible to boundary checks.
    module : str
        Qualified source module used to resolve relative import levels.
    is_package : bool
        Whether the statement belongs to a package initializer.
    expected : set of str
        Absolute base and possible submodule targets.
    """
    actual = import_targets(source, module, is_package=is_package)
    assert {target for target, _ in actual} == expected
    assert all(line == 1 for _, line in actual)


def test_local_and_conditional_imports_retain_source_locations():
    """A lazy or type-checking import still exposes its declared dependency."""
    source = (
        "def later():\n"
        "    from .. import execution\n"
        "if TYPE_CHECKING:\n"
        "    import basin_bmp_sim.execution.evaluation\n"
    )
    assert set(import_targets(source, "basin_bmp_sim.analysis.summary")) == {
        ("basin_bmp_sim", 2),
        ("basin_bmp_sim.execution", 2),
        ("basin_bmp_sim.execution.evaluation", 4),
    }


def test_invalid_relative_import_cannot_be_mistaken_for_an_external_module():
    """Reject a relative level that cannot resolve inside the source package."""
    with pytest.raises(ValueError, match="Relative import leaves package"):
        import_targets("from ... import execution", "basin_bmp_sim.analysis")


@pytest.mark.parametrize("reverse_import", [
    "from . import builder",
    "def validate():\n    from .builder import resolve",
    "from example.formulations import builder as implementation",
])
def test_resolved_imports_expose_cycles_through_parent_aliases_and_lazy_imports(reverse_import):
    """Detect the actual reverse dependency without requiring top-level syntax.

    Parameters
    ----------
    reverse_import : str
        Registry-to-builder import spelling that closes a two-module cycle.
    """
    sources = {
        "example.formulations.registry": reverse_import,
        "example.formulations.builder": "from .registry import Formulation",
    }
    graph = {
        module: {target for target, _ in import_targets(source, module) if target in sources}
        for module, source in sources.items()
    }
    with pytest.raises(CycleError):
        tuple(TopologicalSorter(graph).static_order())


def test_declarative_registry_and_external_imports_do_not_create_false_cycles():
    """Member attributes and standard-library dependencies are not graph nodes."""
    sources = {
        "example.formulations.registry": "from dataclasses import dataclass",
        "example.formulations.builder": "from .registry import Formulation",
    }
    graph = {
        module: {target for target, _ in import_targets(source, module) if target in sources}
        for module, source in sources.items()
    }
    assert graph["example.formulations.registry"] == set()
    assert graph["example.formulations.builder"] == {"example.formulations.registry"}
    assert set(TopologicalSorter(graph).static_order()) == set(sources)
