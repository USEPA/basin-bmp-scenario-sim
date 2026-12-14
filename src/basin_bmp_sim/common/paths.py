"""Model-independent filesystem path protection."""
from pathlib import Path
from time import sleep


def _resolved(path) -> Path:
    """Expand a user home marker and resolve an absolute filesystem path.

    Parameters
    ----------
    path : str or pathlib.Path
        Filesystem path to normalize without requiring that it already exists.

    Returns
    -------
    pathlib.Path
        Absolute path after expanding the user directory and resolving symlinks.
    """
    return Path(path).expanduser().resolve()


def _overlap(a: Path, b: Path) -> bool:
    """Check ancestry, equality and existing hard-link identity of two paths.

    Parameters
    ----------
    a : pathlib.Path
        First resolved path.
    b : pathlib.Path
        Second resolved path.

    Returns
    -------
    bool
        True when either path contains, equals or references the same file as
        the other.
    """
    if a == b or a in b.parents or b in a.parents:
        return True
    return a.exists() and b.exists() and a.samefile(b)


def validate_output_paths(outputs, inputs) -> None:
    """Reject output/output or output/input overlap, including directory roots.

    Parameters
    ----------
    outputs : iterable of path-like or None
        Destinations that must be disjoint from each other and all protected
        paths.
    inputs : iterable of path-like or None
        Input files and directory roots protected against overlap; None entries
        are ignored.
    """
    destinations = [_resolved(p) for p in outputs if p is not None]
    protected = [_resolved(p) for p in inputs if p is not None]
    for index, path in enumerate(destinations):
        for other in protected + destinations[:index]:
            if _overlap(path, other):
                raise ValueError(f"Output paths must not overwrite or overlap inputs or other outputs: {path} and {other}")


def confined_child(root: Path, relative: str | Path) -> Path:
    """Return a study-owned child without following symlink redirections.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    relative : str or pathlib.Path
        Study-owned child path that must remain strictly beneath root.

    Returns
    -------
    pathlib.Path
        Child path without traversal or symlink redirection.
    """
    path = root / relative
    if path.resolve() != path or root not in path.parents:
        raise ValueError(f"Unsafe study output path: {path}")
    return path


def replace_with_windows_retry(source: Path, destination: Path) -> None:
    """Atomically publish, retrying bounded Windows sharing/access conflicts.

    Windows may transiently deny replacement while another process scans or
    reads the destination. Never delete the old file to force replacement:
    that would sacrifice atomic publication. Other OS errors are propagated.

    Parameters
    ----------
    source : pathlib.Path
        Existing source artifact to read or atomically move.
    destination : pathlib.Path
        Final destination path for atomic publication.
    """
    for attempt in range(7):
        try:
            source.replace(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 6:
                raise
            sleep(0.05 * 2 ** attempt)
