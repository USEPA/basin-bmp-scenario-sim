"""Guard NumPy-style documentation coverage without importing project modules."""

import ast
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
CHECKER = runpy.run_path(str(ROOT / "scripts" / "check_docstrings.py"))


def test_all_modules_and_named_functions_have_numpy_docstrings():
    """Require signature-aligned documentation throughout maintained Python code."""
    issues = []
    files = CHECKER["python_files"](ROOT)
    assert files
    for path in files:
        found, _ = CHECKER["inspect_file"](path, ROOT)
        issues.extend(found)
    assert not issues, "\n".join(
        f"{issue.path}:{issue.line}: {issue.name}: {issue.message}" for issue in issues
    )


def test_missing_parameters_are_reported_without_importing_source(tmp_path):
    """Report missing module and argument docs without executing the source.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the intentionally invalid source fixture.
    """
    source = tmp_path / "broken.py"
    source.write_text(
        'raise RuntimeError("must not execute")\n'
        'def transform(value):\n'
        '    """Transform the input."""\n'
        '    return value\n', encoding="utf-8",
    )
    issues, count = CHECKER["inspect_file"](source, tmp_path)
    assert count == 1
    assert {issue.message for issue in issues} == {
        "missing module docstring", "missing NumPy parameter entry: value",
        "missing NumPy Returns section",
    }


def test_nested_return_does_not_require_outer_return_section():
    """Attribute return statements to the function that actually executes them."""
    node = ast.parse(
        'def outer():\n'
        '    """Define a local callback."""\n'
        '    def inner():\n'
        '        """Return a constant."""\n'
        '        return 1\n'
    ).body[0]
    assert CHECKER["function_issues"](node) == []
    assert CHECKER["function_issues"](node.body[1]) == ["missing NumPy Returns section"]


def test_grouped_parameters_and_generator_sections_are_accepted():
    """Accept valid grouped NumPy parameters and generator documentation."""
    node = ast.parse('''
def values(first, second, /, *extra, scale=1, **options):
    """Yield the supplied scaled values.

    Parameters
    ----------
    first, second : float
        Required input values.
    *extra : tuple of float
        Additional input values.
    scale : float, optional
        Multiplier applied before yielding values.
    **options : dict
        Additional calculation options.

    Yields
    ------
    float
        Scaled input value.
    """
    yield first * scale
''').body[0]
    assert CHECKER["function_issues"](node) == []


def test_empty_selection_cannot_report_success(tmp_path):
    """Reject a misspelled selection instead of silently checking zero files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Empty source root used to exercise the selection guard.
    """
    with pytest.raises(SystemExit) as error:
        CHECKER["main"](["--root", str(tmp_path), "missing"])
    assert error.value.code == 2


@pytest.mark.parametrize("section, statement", [("Returns", "return 1"), ("Yields", "yield 1")])
@pytest.mark.parametrize("entry", ["    arbitrary prose", "    int", "    value :\n        Description."])
def test_results_require_types_and_indented_descriptions(section, statement, entry):
    """Reject incomplete NumPy return and yield entries.

    Parameters
    ----------
    section : str
        Result section matching the function's execution behavior.
    statement : str
        Return or yield statement in the parsed source fixture.
    entry : str
        Malformed entry lacking a type or an indented description.
    """
    source = (
        'def values():\n    """Produce a scalar.\n\n'
        f'    {section}\n    {"-" * len(section)}\n{entry}\n    """\n'
        f'    {statement}\n'
    )
    node = ast.parse(source).body[0]
    assert CHECKER["function_issues"](node) == [
        f"{section} entries need a type and indented description"
    ]


def test_explicit_context_requires_documentation_but_method_self_does_not(tmp_path):
    """Distinguish standalone context arguments from implicit method arguments.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated root for the two-scope source fixture.
    """
    source = tmp_path / "contexts.py"
    source.write_text(
        '\"\"\"Demonstrate explicit and implicit context arguments.\"\"\"\n'
        'def helper(self):\n'
        '    \"\"\"Accept an explicit context.\"\"\"\n'
        '    pass\n'
        'class Example:\n'
        '    def method(self):\n'
        '        \"\"\"Accept the bound instance implicitly.\"\"\"\n'
        '        pass\n', encoding="utf-8",
    )
    issues, count = CHECKER["inspect_file"](source, tmp_path)
    assert count == 2
    assert [(issue.name, issue.message) for issue in issues] == [
        ("helper", "missing NumPy parameter entry: self")
    ]
