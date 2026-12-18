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


@pytest.mark.parametrize("invalid", [False, 0, "", [], None])
@pytest.mark.parametrize("field", ["simulation", "load_generation", "bmp_methods", "formulation"])
def test_explicit_malformed_formulation_settings(invalid, field):
    """Reject malformed options before applying any formulation defaults.

    Parameters
    ----------
    invalid : object
        Wrongly typed or empty value to supply explicitly.
    field : str
        Top-level setting or selection option inside the simulation mapping.
    """
    from basin_bmp_sim.config.annual.settings import normalize_config, validate_config
    from basin_bmp_sim.science.formulations.builder import build_method_plan
    from basin_bmp_sim.science.formulations.registry import select_formulation

    cfg = ({field: invalid} if field in {"simulation", "load_generation"}
           else {"simulation": {field: invalid}})
    with pytest.raises(ValueError, match=field):
        select_formulation(cfg)
    with pytest.raises(ValueError, match=field):
        validate_config(normalize_config(cfg))
    with pytest.raises(ValueError, match=field):
        build_method_plan(cfg, "plet_rusle")


@pytest.mark.parametrize("mode", ["statistical", "plet_rusle"])
def test_empty_formulation_mappings_preserve_mode(mode):
    """Allow omission and empty mappings while retaining the declared mode.

    Parameters
    ----------
    mode : str
        Requested baseline generation method.
    """
    cfg = {"simulation": {"bmp_methods": {}}, "load_generation": {"mode": mode}}
    assert validate_formulation_selection(cfg).baseline_mode == mode
    assert validate_formulation_selection({"simulation": {}, "load_generation": {}}).baseline_mode == "statistical"


@pytest.mark.parametrize("mode", [False, "unsupported", "plet_rusle"])
def test_preparation_rejects_invalid_or_conflicting_modes(mode):
    """Check explicit modes against a statistical bundle during direct preparation.

    Parameters
    ----------
    mode : object
        Invalid mode or a mode incompatible with the loaded data.
    """
    import logging

    from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
    from model_test_cases import make_statistical_case

    cfg, data = make_statistical_case()
    cfg["load_generation"] = {"mode": mode}
    with pytest.raises(ValueError, match="formulation|load_generation.mode"):
        PreparedAnnualInputs.from_loaded(cfg, data, logging.getLogger(__name__))
