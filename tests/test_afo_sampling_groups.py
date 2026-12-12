"""Check shared animal factors against effective cohorts and physical units."""

import sqlite3

import pandas as pd
import pytest

from basin_bmp_sim.config.annual.afo import reference_excretion_factors
from basin_bmp_sim.science.afo.excretion import animal_production
from annual_input_fixtures import science_inputs
from test_afo_excretion import _sampling_ctx, _write_reference
from test_afo_mass import _load, _mass_package
from test_plet_end_to_end_regression import _single_mass_afo_payload


MASS = "representative_mass_kg"
TN = "tn_kg_1000kg_day"
TP = "tp_kg_1000kg_day"


def _reference():
    """Build two species with distinct masses and daily nutrient rates.

    Returns
    -------
    pandas.DataFrame
        One fixed mass and two fixed nutrient rates per species.
    """
    return pd.DataFrame([
        dict(species=species, parameter=field, value=value,
             units="kg" if field == MASS else "kg/1000kg/day")
        for species, values in (("beef", (360., .34, .092)), ("broiler", (.9, 1.1, .28)))
        for field, value in zip((MASS, TN, TP), values)
    ])


def _cohorts(tmp_path, species):
    """Populate a mass-based operation with ordered animal cohorts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory.
    species : sequence of str
        Cohort species in input order.

    Returns
    -------
    pathlib.Path
        GeoPackage containing one head of each species.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM afo_animals")
        conn.executemany("INSERT INTO afo_animals VALUES ('A1', ?, 1, 1., 1., 1.)",
                         [(name,) for name in species])
    return path


@pytest.mark.parametrize("order", [("beef", "broiler"), ("broiler", "beef")])
@pytest.mark.parametrize("field", [MASS, TN])
def test_conflicts_rejected_before_sampling_and_in_direct_calls(tmp_path, order, field):
    """Reject differing body masses and disjoint nutrient rate ranges in both orders.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory.
    order : tuple of str
        Species order in the operation.
    field : str
        Name of the conflicting fixed or distributed reference factor.
    """
    path = _cohorts(tmp_path, order)
    table = _reference()
    matched = table.parameter == field
    table.loc[matched, "sample_group"] = "pooled"
    if field == TN:
        table.loc[matched, "value"] = None
        table.loc[matched, "min"] = [.1, .9]
        table.loc[matched, "max"] = [.2, 1.]
    reference = _write_reference(tmp_path, table)
    with pytest.raises(ValueError, match="sample_group") as exc:
        _load(path, excretion_factors_path=reference)
    for label in ("A1", "pooled", "beef", "broiler", field):
        assert label in str(exc.value)

    factors = reference_excretion_factors(reference)
    animals = [dict(species=name, afo_id="A1", count=1) for name in order]
    payload = _single_mass_afo_payload(statistical=True)
    payload["afo_inputs"].update(animals=animals, excretion_factors=factors)
    with pytest.raises(ValueError, match="sample_group"):
        science_inputs(payload)

    ctx = _sampling_ctx(factors)
    with pytest.raises(ValueError, match="sample_group"):
        animal_production(ctx, animals, "A1")
    # The realization cache also spans separately evaluated operations.
    cache = {}
    animal_production(ctx, animals[:1], "A1", excretion_cache=cache)
    with pytest.raises(ValueError, match="sample_group") as exc:
        animal_production(ctx, [dict(animals[1], afo_id="A2")], "A2", excretion_cache=cache)
    assert "A1" in str(exc.value) and "A2" in str(exc.value)


def test_compatible_reference_groups_compare_after_unit_conversion(tmp_path):
    """Share equivalent values per parameter even when units differ by species.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory.
    """
    path = _cohorts(tmp_path, ("beef", "broiler"))
    table = _reference()
    table["sample_group"] = "pooled"
    mask = table.species == "broiler"
    table.loc[mask, "units"] = ["g", "g/1000kg/day", "g/1000kg/day"]
    table.loc[mask, "value"] = [360000., 340., 92.]
    data = _load(path, excretion_factors_path=_write_reference(tmp_path, table))
    produced = animal_production(_sampling_ctx(data["excretion_factors"]), data["animals"], "A1")
    assert produced == pytest.approx({"TN": 2 * 365 * .36 * .34, "TP": 2 * 365 * .36 * .092})


def test_cohort_override_excludes_superseded_reference(tmp_path):
    """Validate only references that actually supply a shared draw.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory.
    """
    path = _cohorts(tmp_path, ("beef", "broiler"))
    table = _reference()
    table.loc[table.parameter == MASS, "sample_group"] = "pooled"
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE afo_animals ADD COLUMN representative_mass_kg REAL")
        conn.execute("UPDATE afo_animals SET representative_mass_kg=0.9 WHERE species='broiler'")
    data = _load(path, excretion_factors_path=_write_reference(tmp_path, table))
    ctx = _sampling_ctx(data["excretion_factors"])
    for animals in (data["animals"], data["animals"][::-1]):
        assert animal_production(ctx, animals, "A1")["TN"] == pytest.approx(45.03735)
