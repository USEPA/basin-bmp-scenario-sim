"""Atomic publication of verification reports after checks have completed."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from basin_bmp_sim.common.paths import replace_with_windows_retry, validate_output_paths


def write_report(path: str | Path, report: dict[str, Any], *, protected=()) -> None:
    """Replace one report atomically without overwriting any protected input.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.
    report : dict
        Finite JSON-compatible evidence to serialize before touching an existing
        destination.
    protected : iterable of path-like or None, optional
        Input files or directory roots that report publication must not overlap.
    """
    path = Path(path).expanduser().resolve()
    validate_output_paths([path], [Path(__file__).resolve().parents[1], *protected])
    # Serialize before creating a file, so malformed data cannot touch old evidence.
    raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
        replace_with_windows_retry(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
