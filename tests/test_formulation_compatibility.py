"""Approved formulations reject arbitrary, scientifically unreviewed mixes."""
from __future__ import annotations
import pytest
from basin_bmp_sim.science.formulations.builder import validate_formulation_selection
from basin_bmp_sim.domain.practices import design_family, practice_report_name, resolve_practice


@pytest.mark.parametrize("mode,identifier", [
    ("statistical", "statistical_annual_v1"),
    ("plet_rusle", "plet_rusle_annual_v1"),
])
def test_legacy_modes_use_registered_formulations(mode, identifier):
    """Verify legacy modes use registered formulations.

    Parameters
    ----------
    mode : str
        Scientific or execution mode selected for this test case.
    identifier : str
        Identifier value whose preservation or validation is exercised.
    """
    assert validate_formulation_selection({"load_generation":{"mode":mode}}).identifier == identifier


def test_explicit_valid_selection():
    """Verify explicit valid selection."""
    form=validate_formulation_selection({
        "load_generation":{"mode":"plet_rusle"},
        "simulation":{"formulation":"plet_rusle_annual_v1",
                      "bmp_methods":{"wetland":"plet_pathway_efficiency"}},
    })
    assert form.baseline_mode == "plet_rusle"


@pytest.mark.parametrize("simulation", [
    {"formulation":"statistical_annual_v1"},
    {"formulation":"unknown"},
    {"formulation":"plet_rusle_annual_v1", "bmp_methods":{"wetland":"first_order_areal_retention"}},
    {"formulation":"plet_rusle_annual_v1", "bmp_methods":{"random":"plet_pathway_efficiency"}},
    {"formulation":"plet_rusle_annual_v1", "process_methods":{"runoff":"arbitrary"}},
])
def test_rejects_incompatible_or_unsupported_methods(simulation):
    """Verify rejects incompatible or unsupported methods.

    Parameters
    ----------
    simulation : dict
        Simulation selected by the parameterized test.
    """
    with pytest.raises(ValueError):
        validate_formulation_selection({"load_generation":{"mode":"plet_rusle"},
                                        "simulation": simulation})


def test_practice_registry_preserves_existing_response_classes():
    """Verify practice registry preserves existing response classes."""
    assert design_family(656) == design_family(657) == "wetland"
    assert design_family(412) == "grassed"
    assert all(design_family(c) == "infield" for c in (340,329,590,999))
    assert resolve_practice(656).cps == 656

    # Reports keep their published labels even when design metadata has a different name.
    assert practice_report_name(313) == "Waste Storage Facility"
    assert practice_report_name("657") == "CPS 657"
    assert resolve_practice(657).name == "Wetland restoration"
    assert practice_report_name(999) == "CPS 999"
