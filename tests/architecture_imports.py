"""Resolve explicit Python import targets for source-only architecture checks."""

from __future__ import annotations

import ast


def import_targets(
    source: str, module: str, *, is_package: bool = False,
) -> tuple[tuple[str, int], ...]:
    """Resolve import statements without importing the inspected source.

    Parameters
    ----------
    source : str
        Python source whose explicit imports are inspected, including imports
        inside functions or conditional blocks.
    module : str
        Fully qualified module name, without an .__init__ suffix.
    is_package : bool, optional
        Whether the source is a package initializer. Relative imports use this
        package itself instead of the parent of an ordinary module.

    Returns
    -------
    tuple of tuple of str and int
        Absolute candidate target names and source line numbers. A from-import
        includes its base and each named member, since a member may itself be a
        submodule. Graph callers retain only targets that are known modules.

    Raises
    ------
    ValueError
        If a relative import attempts to leave the supplied top-level package.

    Notes
    -----
    This inspects explicit syntax, not dynamic imports or imported attributes'
    runtime values. Alias names do not change the original import target.
    """
    package_parts = module.split(".")
    if not is_package:
        package_parts = package_parts[:-1]
    targets = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(package_parts):
                    raise ValueError(f"Relative import leaves package for {module}")
                parts = package_parts[:len(package_parts) - node.level + 1]
                if node.module:
                    parts = [*parts, *node.module.split(".")]
                base = ".".join(parts)
            else:
                base = node.module or ""
            if base:
                targets.append((base, node.lineno))
            targets.extend(
                (f"{base}.{alias.name}" if base else alias.name, node.lineno)
                for alias in node.names if alias.name != "*"
            )
    return tuple(targets)
