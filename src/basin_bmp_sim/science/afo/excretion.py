"""Animal nutrient excretion and annual production inventories."""

from __future__ import annotations

from typing import Any, Mapping

from basin_bmp_sim.common.distributions import sample_group_key
from basin_bmp_sim.common.sampling_groups import SharedDraws
from basin_bmp_sim.science.random_streams import scientific_stream

from .parameters import _EXCRETION_PARAMETERS, _animal_species, _finite
from .sampling import _draw, animal_rows


ExcretionCache = dict[tuple[str, str], tuple[float, SharedDraws | None]]


def validate_excretion_groups(afo_inputs: Mapping[str, Any] | None) -> None:
    """Check the shared reference draws requested by active animal cohorts.

    Parameters
    ----------
    afo_inputs : mapping or None
        Prepared animal cohorts and species references in kg per head and
        kg per 1,000 kg live mass per day. A cohort-specific override
        supersedes the species reference for that parameter alone.

    Raises
    ------
    ValueError
        If multiple cohorts request one shared reference draw with
        incompatible canonical distributions.
    """
    if not afo_inputs or not afo_inputs.get("excretion_factors"):
        return
    groups = SharedDraws()
    factors = afo_inputs["excretion_factors"]
    for animal in afo_inputs["animals"]:
        op_id = str(animal["afo_id"])
        species = _animal_species(animal["species"])
        for field, reference in factors.get(species, {}).items():
            if animal.get(field) is not None:
                continue
            key = sample_group_key(reference, pid=repr((op_id, species)), variable=field)
            groups.check(key, reference, f"afo_animals[{op_id}/{species}]")


def animal_production(
    ctx: Any, animals: list[dict[str, Any]], op_id: str,
    *, excretion_cache: ExcretionCache | None = None,
) -> dict[str, float]:
    """Calculate as-excreted annual nutrient N/P inventories.

    Animals contain prepared scalar counts/days or canonical statistics,
    and canonical statistics for any excretion overrides.
    Availability/handling losses are applied separately; animal-days is the
    number of days each enumerated head is present in the modeled year.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    animals : list[dict[str, Any]]
        Animal cohort rows, identified by operation and species, with counts
        and annual occupancy inputs.
    op_id : str
        Operation identifier whose animal cohorts are included in the nutrient
        inventory.
    excretion_cache : ExcretionCache or None
        Per-realization draws and checks keyed by parameter and sampling
        group. Pass the same initially empty dictionary across operations.

    Returns
    -------
    dict of str to float
        As-excreted annual TN and TP masses in kg/yr for the requested
        operation, before handling, export, retention, and collection losses.
    """
    factors = ctx.inputs.afo_inputs["excretion_factors"]
    if excretion_cache is None:
        excretion_cache = {}
    totals = {"TN": 0.0, "TP": 0.0}
    for identity, animal in animal_rows(animals):
        if str(animal["afo_id"]) != op_id:
            continue
        species = _animal_species(animal["species"])
        known = factors.get(species, {})
        number = _draw(ctx, animal, "count")
        with scientific_stream(ctx, "animal_days", *identity):
            days = _draw(ctx, animal, "animal_days", default=365., maximum=366.)
        if days > 366:
            raise ValueError(f"{op_id}: animal_days cannot exceed 366")
        realized = {}
        for field in _EXCRETION_PARAMETERS:
            kind = "positive" if field == "representative_mass_kg" else "nonnegative"
            stats = animal.get(field)
            if stats is not None:
                with scientific_stream(ctx, "animal_excretion_override", *identity, field):
                    rate = float(ctx._sample_from_stats(stats, kind=kind))
            else:
                if field not in known:
                    raise ValueError(f"{op_id}/{species}: missing manure excretion parameter {field}")
                reference = known[field]
                key = sample_group_key(reference, pid=repr((op_id, species)), variable=field)
                if key not in excretion_cache:
                    with scientific_stream(ctx, "animal_excretion", *key):
                        draw = float(ctx._sample_from_stats(
                            {k: v for k, v in reference.items() if k != "sample_group"},
                            kind=kind,
                        ))
                    # A direct caller can supply operations separately, with
                    # one cache but no common input preparation step.
                    guard = SharedDraws() if key[1].startswith("group:") else None
                    excretion_cache[key] = draw, guard
                rate, guard = excretion_cache[key]
                if guard is not None:
                    guard.check(key, reference, f"afo_animals[{op_id}/{species}]")
            rate = _finite(rate, f"{op_id}/{species}.{field}")
            if field == "representative_mass_kg" and rate <= 0:
                raise ValueError(f"{op_id}/{species}.representative_mass_kg must be positive")
            realized[field] = rate
        scale = number * days * realized["representative_mass_kg"] / 1000.
        for nutrient, field in zip(("TN", "TP"), _EXCRETION_PARAMETERS[1:]):
            totals[nutrient] += scale * realized[field]
    return totals
