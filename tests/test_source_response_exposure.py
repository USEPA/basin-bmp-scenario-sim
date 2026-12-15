"""Independent mass balances for annual BMP contact and susceptible source fractions."""
from types import SimpleNamespace
import logging

import numpy as np
import pytest

from basin_bmp_sim.domain.placement import BMPDesign
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.bmp_response.grassed_waterway import _simulate_grassed
from basin_bmp_sim.science.bmp_response.infield import _simulate_infield
from basin_bmp_sim.science.bmp_response.records import OUTPUT_REMOVED, OUTPUT_TREATED
from basin_bmp_sim.science.bmp_response.wetland import _simulate_wetland


def _source(exposure):
    """Set up two sources with 100 and 20 kg/yr in surface export.

    Parameters
    ----------
    exposure : callable or None
        Resolver injected independently of parameter parsing and sampling.

    Returns
    -------
    tuple
        Context, state, total load rates and placement accumulators.
    """
    inputs = SimpleNamespace(
        parcel_area_ha=(2., 1.), parcel_ids=("A", "B"), pathway_names=("surface", "subsurface"),
        pollutants=("TN",), parcel_out_oids=(("up", "down"), ("down",)),
    )
    ctx = SimpleNamespace(inputs=inputs, logger=logging.getLogger(__name__),
                          exposure=exposure, exposure_rows=[])
    state = AnnualResponseState(np.array([[[50., 10.]], [[20., 0.]]]))
    outputs = {OUTPUT_REMOVED: np.zeros(1), OUTPUT_TREATED: np.zeros(1)}
    return ctx, state, state.pathway_load_rates.sum(axis=2), outputs


def test_grassed_area_and_contact_are_separate_and_conserve_mass():
    """Apply a 40% response to 25% of the 60 kg/yr inside the physical design."""
    ctx, state, loads, outputs = _source(
        lambda **key: ("contact", .25) if key["pathway"] == "surface" else None,
    )
    design = BMPDesign("grassed", (("buffer_area_ha", .01), ("linear_length_m", 20.)), ((0, .6),), .01)
    effects = [{"surface": .4, "subsurface": 0.}]
    _simulate_grassed(ctx, 0, effects, loads, dict(pid="A", cps=412), outputs,
                      design=design, response_state=state)
    row, = ctx.exposure_rows
    assert row["source_pid"] == row["host_pid"] == "A"
    assert row["basis"] == "contact" and row["unaffected_kg_yr"] is None
    assert row["eligible_kg_yr"] == 100. and row["outside_design_kg_yr"] == 40.
    assert row["design_kg_yr"] == 60. and row["exposed_kg_yr"] == 15.
    assert row["bypassed_kg_yr"] == 45.
    assert row["removed_kg_yr"] == pytest.approx(6.)
    assert row["residual_kg_yr"] == pytest.approx(94.)
    assert outputs[OUTPUT_TREATED][0] == pytest.approx(72.)  # includes subsurface design mass
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(6.)
    np.testing.assert_allclose(state.pathway_load_rates[0, 0], [47., 10.])
    assert loads[0, 0] == pytest.approx(57.)
    assert effects == [{"surface": .4, "subsurface": 0.}]


def test_wetland_contact_respects_source_and_nested_gauge():
    """A connected low-load parcel can contribute more reduction than a large disconnected source."""
    ctx, state, loads, outputs = _source(
        lambda **key: ("contact", 0. if key["source_pid"] == "A" else .5),
    )
    design = BMPDesign("wetland", (), ((1, 1.), (0, 1.)), .2)
    state.upstream.preserve(ctx.inputs, state, 1, design.treated)
    _simulate_wetland(ctx, 1, [{"surface": .4, "subsurface": .5}], loads,
                      dict(pid="B", cps=656), outputs, design=design, response_state=state)
    rows = {(r["source_pid"], r["pathway"]): r for r in ctx.exposure_rows}
    assert all(r["host_pid"] == "B" and r["cps"] == 656 for r in rows.values())
    assert rows["A", "surface"]["bypassed_kg_yr"] == 100.
    assert rows["B", "subsurface"]["exposed_kg_yr"] == 0.
    assert sum(r["removed_kg_yr"] for r in rows.values()) == pytest.approx(4.)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(4.)
    np.testing.assert_allclose(loads[:, 0], [60., 16.])
    # A second treatment reaches source A downstream only.
    ctx.exposure = lambda **key: ("contact", .5)
    ctx.exposure_rows = None  # suppress diagnostics without changing scientific effects
    _simulate_wetland(ctx, 1, [{"surface": .4, "subsurface": 0.}], loads,
                      dict(pid="B", cps=657), outputs, design=design, response_state=state)
    assert state.upstream.masses(ctx.inputs, state.afo)[0, "up"][0] == 120.
    np.testing.assert_allclose(loads[:, 0], [50., 12.8])


def test_signed_stacking_uses_residual_eligible_mass_and_excludes_feedlot():
    """Keep direct feedlot mass separate while applying two successive source changes."""
    ctx, state, loads, outputs = _source(
        lambda **key: ("susceptible", .5) if key["pathway"] == "surface" else None,
    )
    state.afo.feedlot_pathway_rates = np.array([[[10., 0.]], [[0., 0.]]])
    for cps, effect in ((340, -.2), (590, .5)):
        _simulate_infield(ctx, 0, [{"surface": effect, "subsurface": 0.}], loads,
                          dict(pid="A", cps=cps), outputs, response_state=state)
    first, second = ctx.exposure_rows
    assert first["unaffected_kg_yr"] == 40. and first["bypassed_kg_yr"] is None
    assert first["removed_kg_yr"] == pytest.approx(-8.)
    assert second["eligible_kg_yr"] == first["residual_kg_yr"] == 88.
    assert second["removed_kg_yr"] == pytest.approx(22.)
    assert outputs[OUTPUT_REMOVED][0] == pytest.approx(14.)
    assert loads[0, 0] * 2 == pytest.approx(120. - 14.)
    assert state.afo.feedlot_pathway_rates[0, 0, 0] == 10.
    _simulate_infield(ctx, 0, [{"surface": .5, "subsurface": 0.}], loads,
                      dict(pid="A", cps=313), outputs, response_state=state, targets_feedlot=True)
    assert len(ctx.exposure_rows) == 2
    assert state.afo.feedlot_pathway_rates[0, 0, 0] == 5.
    assert loads[0, 0] * 2 == pytest.approx(120. - 14. - 10.)


def test_full_or_unspecified_exposure_reproduces_existing_numerics():
    """An explicit full response and an unconfigured pathway preserve existing results."""
    results = []
    for resolver in (None, lambda **key: None, lambda **key: ("susceptible", 1.)):
        ctx, state, loads, outputs = _source(resolver)
        _simulate_infield(ctx, 0, [{"surface": .35, "subsurface": -.25}], loads,
                          dict(pid="A", cps=340), outputs, response_state=state)
        results.append((loads.tolist(), state.pathway_load_rates.tolist(), outputs[OUTPUT_REMOVED].tolist()))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("fraction", [True, np.nan, np.inf, -.1, 1.1])
def test_invalid_exposure_rejected_before_source_changes(fraction):
    """Reject invalid resolver output before applying the source response.

    Parameters
    ----------
    fraction : object
        Nonphysical, nonnumeric or nonfinite exposure.
    """
    ctx, state, loads, outputs = _source(lambda **key: ("susceptible", fraction))
    with pytest.raises(ValueError, match="exposure"):
        _simulate_infield(ctx, 0, [{"surface": .1, "subsurface": .2}], loads,
                          dict(pid="A", cps=340), outputs, response_state=state)
    assert loads[0, 0] == 60. and not ctx.exposure_rows
