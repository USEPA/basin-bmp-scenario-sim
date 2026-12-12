"""Sample prepared AFO parameters and identify animal cohorts for named draws."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from basin_bmp_sim.common.distributions import sample_stats_bounded
from basin_bmp_sim.science.random_streams import scientific_stream

from .parameters import _finite


def animal_rows(rows):
    """Enumerate cohorts within each operation/species without merging their draws.

    Parameters
    ----------
    rows : iterable of mapping
        Ordered cohort rows to enumerate without collapsing separate cohorts.

    Yields
    ------
    tuple
        Stable ``(operation_id, species, cohort_ordinal)`` identity paired with
        the original cohort mapping; duplicate species rows are not collapsed.
    """
    counts = {}
    for row in rows:
        identity = (str(row["afo_id"]), str(row["species"]))
        ordinal = counts.get(identity, 0)
        counts[identity] = ordinal + 1
        yield (*identity, ordinal), row


def _draw(
    ctx: Any,
    row: Mapping[str, Any],
    key: str,
    *,
    default: float | None = None,
    fraction: bool = False,
    minimum: float = 0.,
    maximum: float | None = None,
) -> float:
    """Draw a prepared scalar or canonical statistics mapping.

    Input validation belongs to preparation; realized physical bounds still
    apply here (including scenario-dependent receiver capacity).

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    row : mapping
        Prepared AFO record with fixed scalars or canonical distribution
        mappings keyed by parameter name.
    key : str
        Prepared AFO parameter to draw, such as head count, excretion rate,
        collection fraction, or annual runoff.
    default : float | None
        Value used when the requested field is absent; ``None`` leaves the
        field required.
    fraction : bool
        Whether sampled values must lie in the unit interval.
    minimum : float
        Lower bound permitted for the validated or sampled value.
    maximum : float | None
        Upper bound permitted for the validated or sampled value; ``None``
        means no upper limit where supported.

    Returns
    -------
    float
        Realized finite scalar in the requested domain, either the fixed value
        or a draw from the prepared distribution.
    """
    supplied = row.get(key, default)
    if supplied is None:
        raise ValueError(f"Missing prepared AFO parameter {key}")
    if isinstance(supplied, Mapping):
        if maximum is not None or minimum > 0.:
            value = sample_stats_bounded(ctx, supplied, low=minimum, high=maximum)
        else:
            value = ctx._sample_from_stats(
                supplied, kind="fraction" if fraction else "nonnegative"
            )
    else:
        value = supplied
    return _finite(value, key, minimum, 1 if fraction else
                   (maximum if maximum is not None else float("inf")))


def sample_animal_counts(
    ctx: Any, animals: Iterable[Mapping[str, Any]], *, include_days: bool = False,
) -> list[dict[str, Any]]:
    """Realize cohort counts and optionally occupancy for the annual baseline.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    animals : Iterable[Mapping[str, Any]]
        Animal cohort rows, identified by operation and species, with counts
        and annual occupancy inputs.
    include_days : bool, optional
        In mass-based runs, realize days once for both excretion and feedlot
        exposure. Concentration increments use the original count alone.

    Returns
    -------
    list of dict
        Independent copies with nonnegative head counts and, when requested,
        days per head in [0, 366]. Missing occupancy defaults to 365 days.
    """
    realized = []
    for identity, animal in animal_rows(animals):
        cohort = dict(animal)
        with scientific_stream(ctx, "animal_population", *identity):
            cohort["count"] = _draw(ctx, animal, "count")
        if include_days:
            with scientific_stream(ctx, "animal_days", *identity):
                cohort["animal_days"] = _draw(ctx, animal, "animal_days", default=365., maximum=366.)
        realized.append(cohort)
    return realized
