"""Parcel drainage connectivity and upstream traversal for wetland catchments."""

from __future__ import annotations

from typing import Iterator, Mapping, Sequence


def pid_sort_key(pid: object) -> tuple[int, int | str, str]:
    """Sort integer-like parcel IDs numerically; others lexicographically.

    Parameters
    ----------
    pid : str or int
        Physical parcel identifier to compare numerically when its complete
        text is integer-like.

    Returns
    -------
    tuple
        Numeric-first sort category, parsed integer or original text, and
        original text as a stable tie-breaker.
    """
    text = str(pid)
    if text.lstrip("-").isdigit():
        return (0, int(text), text)
    return (1, text, text)


def immediate_upstream_indices(
    downstream: Mapping[str, str | None], pid_to_index: Mapping[str, int],
) -> tuple[tuple[int, ...], ...]:
    """Reverse modeled parcel_down links, retaining source order within each group.

    The index maps the full modeled parcel domain to contiguous positions.
    Terminal links and edges outside that domain contribute no upstream index.

    Parameters
    ----------
    downstream : Mapping[str, str | None]
        Immediate downstream parcel ID for each parcel, with ``None`` for a
        terminal parcel.
    pid_to_index : Mapping[str, int]
        Map from canonical parcel ID to its position in the full hydrologic
        domain.

    Returns
    -------
    tuple of tuple of int
        Immediate upstream full-domain indices for each modeled parcel,
        preserving source iteration order within each adjacency group.
    """
    upstream: list[list[int]] = [[] for _ in pid_to_index]
    for source, target in downstream.items():
        if target is not None and source in pid_to_index and target in pid_to_index:
            upstream[pid_to_index[target]].append(pid_to_index[source])
    return tuple(tuple(neighbors) for neighbors in upstream)


def iter_full_upstream_by_distance(
    parcel_idx: int,
    immediate_upstream_indices: Sequence[Sequence[int]],
    parcel_ids: Sequence[str],
) -> Iterator[int]:
    """Yield every unique upstream parcel in increasing shortest-hop distance.

    For equal distances, increasing parcel ID breaks ties (numeric ordering for
    integer-like PIDs, lexical ordering otherwise). A shared upstream parcel is
    yielded once, including when two drainage branches converge. The wetland
    host is never returned. This iterates the modeled hydrologic parcel
    universe, not the BMP-selection subset.

    Parameters
    ----------
    parcel_idx : int
        Zero-based host-parcel index in the complete hydrologic domain, rather
        than its position in a filtered selection table.
    immediate_upstream_indices : Sequence[Sequence[int]]
        Immediate upstream parcel indices for each parcel in model order.
    parcel_ids : Sequence[str]
        Parcel identifiers in the order used by the corresponding arrays.

    Yields
    ------
    int
        Unique full-domain index of an upstream parcel, ordered by shortest
        hop distance and then parcel ID; the host itself is excluded.

    Raises
    ------
    ValueError
        If domain lengths disagree or an adjacency index is outside the full
        parcel universe.
    """
    if len(immediate_upstream_indices) != len(parcel_ids):
        raise ValueError("upstream parcel indices and hydrologic parcel IDs must have equal lengths")
    if not (0 <= parcel_idx < len(parcel_ids)):
        raise IndexError(f"Wetland parcel index {parcel_idx} is outside the hydrologic universe")
    visited = {parcel_idx}
    frontier = [parcel_idx]
    while frontier:
        next_layer: set[int] = set()
        for idx in frontier:
            for upstream_idx in immediate_upstream_indices[idx]:
                if upstream_idx < 0 or upstream_idx >= len(parcel_ids):
                    raise ValueError(f"upstream parcel index {upstream_idx} is outside the hydrologic universe")
                if upstream_idx not in visited:
                    next_layer.add(upstream_idx)
        frontier = sorted(next_layer, key=lambda i: (pid_sort_key(parcel_ids[i]), i))
        visited.update(frontier)
        yield from frontier


def validate_acyclic_downstream_map(downstream: dict[str, str | None]) -> None:
    """Validate a functional source→downstream drainage graph iteratively.

    Parameters
    ----------
    downstream : dict[str, str | None]
        Immediate downstream parcel ID for each parcel, with ``None`` for a
        terminal parcel.
    """
    complete: set[str] = set()
    for source in downstream:
        if source in complete:
            continue
        path: list[str] = []
        positions: dict[str, int] = {}
        at: str | None = source
        while at is not None and at not in complete:
            if at not in downstream:
                raise ValueError(f"parcel_down references unknown downstream pid {at}")
            if at in positions:
                cycle = path[positions[at]:] + [at]
                raise ValueError('parcel_down contains a directed cycle: ' + ' -> '.join(cycle))
            positions[at] = len(path)
            path.append(at)
            at = downstream[at]
        complete.update(path)
