"""Require a single physical distribution per effective shared annual draw."""

import pandas as pd
import pytest

from basin_bmp_sim.science.formulations.plet_rusle import sampling
from annual_case_fixtures import _case
from annual_input_fixtures import science_inputs
from test_plet_row_selection import SamplingContext


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("specs", [
    ({"value": 1.}, {"value": 10.}),
    ({"min": 10., "max": 11.}, {"min": 90., "max": 91.}),
    ({"mean": 5., "sd": 0.}, {"mean": 5., "sd": 1e-12}),
])
def test_statistical_conflict_at_preparation(reverse, specs):
    """Reject conflicting shared TN loads before parcel traversal can pick a winner.

    Parameters
    ----------
    reverse : bool
        Reverse parcel traversal with the corresponding inputs.
    specs : tuple
        Incompatible fixed values, supports or spreads.
    """
    payload, *_ = _case("statistical_multi")
    rows = list(zip(("P1", "P2"), specs))
    if reverse:
        rows.reverse()
    payload.update(parcel_ids=[pid for pid, _ in rows], pollutants=["TN"],
                   pollutant_load_rate_stats=[[dict(spec, sample_group="regional")]
                                              for _, spec in rows])
    with pytest.raises(ValueError, match="regional.*load_rate:TN") as err:
        science_inputs(payload)
    assert all(f"pid={pid}" in str(err.value) for pid in ("P1", "P2"))


def test_group_label_is_local_to_the_pollutant_and_pathway():
    """Use distinct values for each pollutant and pathway under one group label."""
    payload, *_ = _case("statistical_multi")
    entries = [{"surface": dict(value=v, sample_group="basin"),
                "subsurface": dict(value=v + 1, sample_group="basin")} for v in (1., 3.)]
    payload.update(parcel_ids=["P1", "P2"], pollutants=["TN", "TP"],
                   pollutant_load_rate_is_aggregate=False,
                   pathway_names=["surface", "subsurface"],
                   pollutant_load_rate_stats=[entries, entries])
    science_inputs(payload)
    payload["pollutant_load_rate_stats"][1] = [
        dict(entries[0], subsurface=dict(value=8., sample_group="basin")), entries[1]]
    with pytest.raises(ValueError, match="load_rate:TN:subsurface"):
        science_inputs(payload)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("source,columns", [
    ("plet_inputs", {"parameter": "rain_days"}),
    ("rusle_inputs", {"parameter": "ls"}),
    ("pollutant_concentrations", {"pollutant": "TN"}),
    ("groundwater_concentrations", {"pollutant": "TN"}),
    ("hydrology", {"parameter": "cn", "land_cover": "cropland", "hsg": "B"}),
])
def test_process_conflicts_use_effective_parcel_keys(reverse, source, columns):
    """Detect incompatible draws in each separate PLET and RUSLE sampling cache.

    Parameters
    ----------
    reverse : bool
        Reverse both parcel order and input rows.
    source : str
        Physical process whose shared specifications disagree.
    columns : dict
        Natural key for this input table.
    """
    payload, *_ = _case("mixed_plet")
    rows = [dict(columns, pid=pid, value=value, sample_group="regional")
            for pid, value in (("P1", 70.), ("P2", 80.))]
    if reverse:
        rows.reverse()
    payload["parcel_ids"] = [row["pid"] for row in rows]
    if source == "hydrology":
        payload["load_generation"]["_hydrology_lookup_table"] = pd.DataFrame(rows)
    else:
        payload[source] = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="regional") as err:
        science_inputs(payload)
    assert all(f"pid={pid}" in str(err.value) for pid in ("P1", "P2"))


def test_equivalent_units_and_aliases_respect_active_concentration_overrides():
    """Ignore a shadowed default and share the same draw in equivalent units."""
    table = pd.DataFrame([
        dict(pid=None, value=8., units="mg/L"),
        dict(pid="P1", min=1., max=3., units="mg/L"),
        dict(pid="P2", p0=1000., p100=3000., units="ug/L"),
    ]).assign(pollutant="TN", sample_group="shared")
    draws = sampling._sample_concentrations(SamplingContext(True), table, ["P1", "P2"])
    assert 1. < draws[0]["TN"] < 3.
    assert draws[0] == draws[1]
    assert sampling._sample_concentrations(SamplingContext(True), table, ["P2", "P1"]) == draws
    with pytest.raises(ValueError, match="shared.*pid=P1.*pid=P3"):
        sampling._sample_concentrations(SamplingContext(True), table, ["P1", "P3"])


def test_aliased_plet_parameters_cannot_hide_conflicting_ranges():
    """Compare bounds after canonicalizing annual precipitation names and units."""
    table = pd.DataFrame([
        dict(pid=1, parameter="AR", min=1., max=2., units="in/year"),
        dict(pid=2, parameter="annual_rainfall_in", min=25.4, max=50.8, units="mm/year"),
    ]).assign(sample_group="rain")
    values = sampling._sample_parameter_table(SamplingContext(True), table, [1, 2], cache_prefix="plet")
    assert values[0] == values[1]
    table.loc[1, ["min", "max"]] = [254., 508.]
    with pytest.raises(ValueError, match="rain.*annual_precip_in"):
        sampling._sample_parameter_table(SamplingContext(True), table, [2, 1], cache_prefix="plet")


def test_aliased_fraction_uses_canonical_units_in_either_order():
    """Resolve a percentage through the PLET parameter alias before drawing."""
    table = pd.DataFrame([
        dict(pid=1, parameter="rcor", value=75., units="%"),
        dict(pid=2, parameter="rain_correction_fraction", value=.75, units="fraction"),
    ]).assign(sample_group="rain")
    for ids in ([1, 2], [2, 1]):
        values = sampling._sample_parameter_table(SamplingContext(True), table, ids, cache_prefix="plet")
        assert values == [{"rain_correction_fraction": .75}] * 2
