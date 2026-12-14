"""Check repository Python docstrings without importing project modules.

The check covers modules and every named function, including private helpers,
methods and nested functions. It validates the structural NumPy convention:
summaries, signature-aligned parameter entries and return/yield sections.
Scientific accuracy of the prose remains a code-review responsibility.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess


@dataclass(frozen=True)
class Issue:
    """Identify one documentation defect in a Python source file.

    Attributes
    ----------
    path : pathlib.Path
        Source path relative to the checked root.
    line : int
        One-based source line containing the documented object.
    name : str
        Qualified function name, or ``<module>``.
    message : str
        Structural defect requiring review.
    """

    path: Path
    line: int
    name: str
    message: str


def python_files(root: Path) -> list[Path]:
    """Find maintained Python files in a checkout or source archive.

    Parameters
    ----------
    root : pathlib.Path
        Repository root to inspect.

    Returns
    -------
    list of pathlib.Path
        Sorted source paths. In Git, tracked and unignored untracked Python
        files are included. Source archives use the maintained code directories
        and root-level Python files, excluding bytecode cache directories.
    """
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard", "--", "*.py"],
            check=True, stdout=subprocess.PIPE,
        )
        return sorted({root / path.decode("utf-8") for path in result.stdout.split(b"\0")
                       if path and (root / path.decode("utf-8")).is_file()})
    found = set(root.glob("*.py"))
    for directory in ("src", "scripts", "utils", "tests", "tests_cfg", "examples"):
        found.update(path for path in (root / directory).rglob("*.py")
                     if "__pycache__" not in path.parts)
    return sorted(found)


def own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """Traverse a function body without entering nested execution scopes.

    Parameters
    ----------
    function : ast.FunctionDef or ast.AsyncFunctionDef
        Function whose returns and yields are being examined.

    Yields
    ------
    ast.AST
        Body nodes excluding nested functions, classes and lambdas.
    """
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def sections(docstring: str) -> dict[str, str]:
    """Extract underlined NumPy-style sections from a cleaned docstring.

    Parameters
    ----------
    docstring : str
        Text returned by ``ast.get_docstring``.

    Returns
    -------
    dict of str to str
        Section names mapped to their content, with surrounding blank lines
        removed. The initial prose summary is not included.
    """
    lines = docstring.splitlines()
    headings = [i for i in range(len(lines) - 1)
                if lines[i] and not lines[i][0].isspace()
                and re.fullmatch(r"-{3,}", lines[i + 1])]
    return {lines[start]: "\n".join(lines[start + 2:end]).strip("\n")
            for start, end in zip(headings, headings[1:] + [len(lines)])}


def parameter_entries(section: str) -> dict[str, tuple[str, str]]:
    """Parse parameter names, types and descriptions from a NumPy section.

    Parameters
    ----------
    section : str
        Content of a ``Parameters`` or ``Other Parameters`` section.

    Returns
    -------
    dict of str to tuple of str
        Parameter names mapped to type and indented description. Grouped
        parameter names share an entry; leading argument stars are omitted.
    """
    lines = section.splitlines()
    starts = [i for i, line in enumerate(lines) if line and not line[0].isspace()]
    result = {}
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        names, separator, kind = lines[start].partition(" : ")
        if not separator:
            continue
        description = "\n".join(lines[start + 1:end]).strip()
        for name in names.split(","):
            result[name.strip().lstrip("*")] = (kind.strip(), description)
    return result


def function_issues(node: ast.FunctionDef | ast.AsyncFunctionDef, *, method: bool = False) -> list[str]:
    """Validate one function's signature and return documentation.

    Parameters
    ----------
    node : ast.FunctionDef or ast.AsyncFunctionDef
        Parsed function, including its decorators and body.
    method : bool, optional
        Whether the function is defined directly in a class. Only methods
        may omit documentation for their implicit ``self`` or ``cls`` argument.

    Returns
    -------
    list of str
        Missing or malformed documentation requirements. An empty list means
        the checked structural rules are satisfied.
    """
    doc = ast.get_docstring(node)
    if not doc or not doc.splitlines()[0].strip():
        return ["missing docstring summary"]
    parsed = sections(doc)
    args = [arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
    args += [arg.arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None]
    implicit = {"self", "cls"} if method else set()
    expected = set(args) - implicit
    entries = parameter_entries(parsed.get("Parameters", ""))
    entries.update(parameter_entries(parsed.get("Other Parameters", "")))
    documented = set(entries) - implicit
    problems = []
    for name in sorted(expected - documented):
        problems.append(f"missing NumPy parameter entry: {name}")
    for name in sorted(documented - expected):
        if node.args.kwarg is None:
            problems.append(f"parameter absent from signature: {name}")
    for name in sorted(expected & documented):
        kind, description = entries[name]
        if not kind or not description:
            problems.append(f"parameter needs type and description: {name}")
    nodes = list(own_nodes(node))
    generator = any(isinstance(part, (ast.Yield, ast.YieldFrom)) for part in nodes)
    returns = any(isinstance(part, ast.Return) and part.value is not None
                  and not (isinstance(part.value, ast.Constant) and part.value.value is None)
                  for part in nodes)
    section = "Yields" if generator else "Returns" if returns else None
    if section and not parsed.get(section, "").strip():
        problems.append(f"missing NumPy {section} section")
    for name in ("Returns", "Yields"):
        if parsed.get(name, "").strip() and not valid_result_entries(parsed[name]):
            problems.append(f"{name} entries need a type and indented description")
    return problems


def valid_result_entries(section: str) -> bool:
    """Check the entry structure of a NumPy Returns or Yields section.

    Parameters
    ----------
    section : str
        Section body after its underlined heading.

    Returns
    -------
    bool
        Whether every entry has a type and an indented description. A result
        name before the type is optional, following the NumPy convention.
    """
    lines = section.splitlines()
    starts = [i for i, line in enumerate(lines) if line and not line[0].isspace()]
    if not starts or any(line.strip() for line in lines[:starts[0]]):
        return False
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        header = lines[start].strip()
        parts = re.split(r"\s+:\s*", header, maxsplit=1)
        if not all(part.strip() for part in parts):
            return False
        if not any(line.strip() and line[0].isspace() for line in lines[start + 1:end]):
            return False
    return True


def inspect_file(path: Path, root: Path) -> tuple[list[Issue], int]:
    """Inspect a source module and all of its named functions.

    Parameters
    ----------
    path : pathlib.Path
        Python file to parse without executing it.
    root : pathlib.Path
        Root used to make reported paths relative.

    Returns
    -------
    issues : list of Issue
        Module or function documentation defects.
    function_count : int
        Number of named functions and methods examined.
    """
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    relative = path.relative_to(root)
    issues = []
    if not ast.get_docstring(tree):
        issues.append(Issue(relative, 1, "<module>", "missing module docstring"))
    count = 0
    pending = [(tree, "", False)]
    while pending:
        node, parent, method = pending.pop()
        name = parent
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{parent}.{node.name}" if parent else node.name
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count += 1
            issues.extend(Issue(relative, node.lineno, name, message)
                          for message in function_issues(node, method=method))
        pending.extend((child, name, isinstance(node, ast.ClassDef))
                       for child in reversed(list(ast.iter_child_nodes(node))))
    return issues, count


def main(argv: Sequence[str] | None = None) -> int:
    """Check docstrings and print actionable source locations.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command arguments. ``None`` reads the process command line.

    Returns
    -------
    int
        Zero when all selected files pass, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("paths", nargs="*", help="Optional files/directories relative to root")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    selected = python_files(root)
    if args.paths:
        scopes = [(root / value).resolve() for value in args.paths]
        selected = [path for path in selected if any(path == scope or scope in path.parents
                                                    for scope in scopes)]
    if not selected:
        parser.error("No maintained Python files match the selected root and paths")
    issues = []
    count = 0
    for path in selected:
        found, functions = inspect_file(path, root)
        issues.extend(found)
        count += functions
    for issue in issues:
        print(f"{issue.path}:{issue.line}: {issue.name}: {issue.message}")
    print(f"Checked {len(selected)} modules and {count} functions; {len(issues)} issues.")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
