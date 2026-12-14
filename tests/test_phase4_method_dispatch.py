"""Phase 4: approved formulation methods are genuinely used at runtime."""
from __future__ import annotations

from collections import Counter, UserDict
from dataclasses import replace
import logging

import numpy as np
import pytest

from basin_bmp_sim.science.bmp_response.registry import (
    BMPResponseMethod, RESPONSE_IMPLEMENTATIONS, resolve_response_method,
)
from basin_bmp_sim.science.formulations.builder import (
    build_method_plan, validate_formulation_selection, validate_registered_formulation,
)
from basin_bmp_sim.science.formulations.registry import FORMULATIONS
from basin_bmp_sim.science.formulations.methods import (
    PROCESS_IMPLEMENTATIONS, ProcessImplementation,
    resolve_process_method, resolve_plet_process_methods,
)
from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from annual_input_fixtures import evaluate_payload, fixed_inventory, science_inputs
from basin_bmp_sim.science.annual.evaluator import _physical_placement
from basin_bmp_sim.science.bmp_response.records import BMPResponseInputs
from basin_bmp_sim.science.bmp_response.sampling import sample_bmp_response
from annual_case_fixtures import _case


def test_approved_formulations_bind_existing_kernels():
    """Verify approved formulations bind existing kernels."""
    plet = build_method_plan({"load_generation": {"mode": "plet_rusle"}}, "plet_rusle")
    assert plet.formulation.identifier == "plet_rusle_annual_v1"
    assert plet.process_methods is not None
    assert plet.process_methods.runoff is resolve_process_method("runoff", "plet_curve_number").compute
    assert plet.process_methods.infiltration is resolve_process_method("infiltration", "plet_balance").compute
    assert plet.process_methods.sediment is resolve_process_method("sediment", "rusle").compute
    assert plet.process_methods.nutrients is resolve_process_method("nutrients", "plet_emc").compute

    statistical = build_method_plan({}, "statistical")
    assert statistical.process_methods is None
    assert callable(statistical.initialize_baseline)
    assert statistical.formulation.identifier == "statistical_annual_v1"

    # Both formulation IDs retain the published family and method identifiers,
    # including the in-field fallback for unlisted CPS codes.
    for cps, family in ((656, "wetland"), (657, "wetland"), (412, "grassed"),
                        (340, "infield"), (999, "infield")):
        method = resolve_response_method(family, "plet_pathway_efficiency")
        assert (method.family, method.identifier) == (family, "plet_pathway_efficiency")
        assert plet.bmp_response(cps) is method
        assert statistical.bmp_response(cps) is method


@pytest.mark.parametrize("identifier", ["plet_rusle_annual_v1", "statistical_annual_v1"])
def test_plan_reads_each_selected_implementation_once(identifier, monkeypatch):
    """Verify plan reads each selected implementation once.

    Parameters
    ----------
    identifier : str
        Identifier value whose preservation or validation is exercised.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    formulation = FORMULATIONS[identifier]
    reads = Counter()

    class ObservedMethods(UserDict):
        """Test double implementing Observed Methods."""
        def __init__(self, family, methods):
            """Initialize the test double and its stored inputs.

            Parameters
            ----------
            family : object
                Family supplied by the fixture or patched caller.
            methods : object
                Methods supplied by the fixture or patched caller.
            """
            super().__init__(methods)
            self.family = family

        def __getitem__(self, method):
            """Return the requested item from the test double.

            Parameters
            ----------
            method : object
                Method supplied by the fixture or patched caller.

            Returns
            -------
            object
                Result of the fixture call to ``super().__getitem__``.
            """
            reads[(self.family, method)] += 1
            return super().__getitem__(method)

    for registry in (PROCESS_IMPLEMENTATIONS, RESPONSE_IMPLEMENTATIONS):
        for family, methods in registry.items():
            monkeypatch.setitem(registry, family, ObservedMethods(family, methods))

    build_method_plan({}, formulation.baseline_mode)
    expected = {**formulation.process_methods, **formulation.bmp_response_methods}
    assert reads == {entry: 1 for entry in expected.items()}


def test_runoff_and_nutrient_registry_dispatch_actually_executed(tmp_path, monkeypatch):
    """Checks scientific equations are called via the injected approved methods.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    base, cfg, seed = _case("mixed_plet")
    calls = {"runoff": 0, "nutrients": 0}
    for family, identifier in (("runoff", "plet_curve_number"), ("nutrients", "plet_emc")):
        current = PROCESS_IMPLEMENTATIONS[family][identifier]

        def wrapper(*args, _family=family, _compute=current.compute, **kwargs):
            """Count dispatched BMP-family calls before delegating to the method.

            Parameters
            ----------
            _family : object, optional
                Family supplied by the fixture or patched caller. Defaults to ``family``.
            _compute : object, optional
                Compute supplied by the fixture or patched caller. Defaults to
                ``current.compute``.
            *args : tuple
                Positional arguments accepted by the fixture or patched callable.
            **kwargs : dict
                Keyword options used to configure the synthetic input or patched call.

            Returns
            -------
            object
                Result of the fixture call to ``_compute``.
            """
            calls[_family] += 1
            return _compute(*args, **kwargs)

        monkeypatch.setitem(
            PROCESS_IMPLEMENTATIONS[family], identifier,
            ProcessImplementation(family, identifier, wrapper),
        )
    ctx = AnnualScientificContext(cfg, science_inputs(base), logging.getLogger("phase4.process"), np.random.default_rng(seed), scientific_seed=seed)
    scientific = AnnualModelRealization.initialize(ctx, ctx.logger)
    assert scientific.method_plan.formulation.identifier == "plet_rusle_annual_v1"
    assert calls["runoff"] > 0
    assert calls["nutrients"] > 0


def test_published_plet_diagnostics_use_resolved_process_methods(tmp_path, monkeypatch):
    """Verify published PLET diagnostics use resolved process methods.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    for family, identifier, compute in (
        ("runoff", "plet_curve_number", lambda params: (1.0, 0.5, 4.0, 6.0)),
        ("infiltration", "plet_balance", lambda params: 9.0),
        ("sediment", "rusle", lambda params: 23.0),
    ):
        monkeypatch.setitem(PROCESS_IMPLEMENTATIONS[family], identifier,
                            ProcessImplementation(family, identifier, compute))

    payload, cfg, seed = _case("mixed_plet")
    _, _, output = evaluate_payload(payload, cfg, seed)
    diagnostics = output["tables"]["load_parameters"][0]
    expected = {
        "event_rainfall_in": 1.0, "event_runoff_in": 0.5,
        "annual_storm_runoff_in": 4.0, "annual_runoff_in": 6.0,
        "annual_infiltration_in": 9.0, "sediment_load_rate_kg_ha_yr": 23.0,
    }
    for stage in ("initial", "final"):
        for field, value in expected.items():
            assert diagnostics[f"{stage}_{field}"] == value
    assert diagnostics["initial_surface_tss_load_rate_kg_ha_yr"] == 23.0


def test_bmp_response_registry_dispatch_used_by_realization(tmp_path, monkeypatch):
    """Verify BMP response registry dispatch used by realization.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    base, cfg, seed = _case("mixed_plet")
    events = []
    family = "infield"
    method = RESPONSE_IMPLEMENTATIONS[family]["plet_pathway_efficiency"]

    def observing_response(*args, response_state, targets_feedlot=False):
        """Record the response-state object before applying the BMP method.

        Parameters
        ----------
        response_state : object
            Response state supplied by the fixture or patched caller.
        targets_feedlot : bool, optional
            Targets feedlot supplied by the fixture or patched caller. Defaults to
            ``False``.
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.

        Returns
        -------
        object
            Result of the fixture call to ``method.apply``.
        """
        events.append(response_state)
        return method.apply(*args, response_state=response_state, targets_feedlot=targets_feedlot)

    monkeypatch.setitem(
        RESPONSE_IMPLEMENTATIONS[family], method.identifier,
        BMPResponseMethod(family, method.identifier, observing_response),
    )
    # Limit the choices to an in-field BMP for the injected dispatch check.
    base["bmp_cps"] = [340]
    ctx = AnnualScientificContext(cfg, science_inputs(base), logging.getLogger("phase4.bmp"), np.random.default_rng(seed), scientific_seed=seed)
    scientific = AnnualModelRealization.initialize(ctx, ctx.logger)
    choice, design = _physical_placement(ctx, fixed_inventory(base)["placements"][0], {})
    efficiencies, failed, scale = sample_bmp_response(ctx, choice.cps, identity=(choice.pid, choice.cps))
    placement = BMPResponseInputs(choice, design, efficiencies, failed, scale)
    record = scientific.apply_placement(placement, 1)
    assert len(events) == 1 and events[0] is scientific.response_state
    assert record["cps"] == choice.cps


def test_incomplete_or_unregistered_formulations_rejected_preflight(monkeypatch):
    """Verify incomplete or unregistered formulations rejected preflight.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    original = FORMULATIONS["plet_rusle_annual_v1"]
    unregistered = replace(original, process_methods={**original.process_methods, "runoff": "not_registered"})
    with pytest.raises(ValueError, match="Unregistered scientific process method"):
        validate_registered_formulation(unregistered)
    with pytest.raises(ValueError, match="Unregistered BMP response method"):
        validate_registered_formulation(replace(
            original, bmp_response_methods={**original.bmp_response_methods, "wetland": "unreviewed"}
        ))
    with pytest.raises(ValueError, match="process set must contain exactly"):
        validate_registered_formulation(replace(
            original, process_methods={"runoff": "plet_curve_number"}
        ))

    monkeypatch.setitem(FORMULATIONS, original.identifier, unregistered)
    with pytest.raises(ValueError, match="Unregistered scientific process method"):
        validate_formulation_selection({"load_generation": {"mode": "plet_rusle"}})


def test_selection_rejects_an_approved_bmp_with_no_implementation(monkeypatch):
    """Verify selection rejects an approved BMP with no implementation.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    monkeypatch.delitem(RESPONSE_IMPLEMENTATIONS["wetland"], "plet_pathway_efficiency")
    with pytest.raises(ValueError, match="Unregistered BMP response method wetland"):
        validate_formulation_selection({})


def test_direct_plet_resolution_reports_runoff_first_when_multiple_ids_are_invalid():
    """Verify direct PLET resolution reports runoff first when multiple ids are invalid."""
    methods = {
        "nutrients": "unknown_nutrient", "sediment": "rusle",
        "infiltration": "plet_balance", "runoff": "unknown_runoff",
    }
    with pytest.raises(ValueError, match="runoff='unknown_runoff'"):
        resolve_plet_process_methods(methods)


def test_explicit_incompatible_model_and_unknown_methods_fail():
    """Verify explicit incompatible model and unknown methods fail."""
    with pytest.raises(ValueError, match="does not match worker baseline mode"):
        build_method_plan({"load_generation": {"mode": "statistical"}}, "plet_rusle")
    with pytest.raises(ValueError, match="Unsupported load-generation mode"):
        build_method_plan({}, "invented")
    with pytest.raises(ValueError, match="Unregistered BMP response method"):
        resolve_response_method("wetland", "first_order_areal_retention")
    with pytest.raises(ValueError, match="Unregistered scientific process method"):
        resolve_plet_process_methods({
            "runoff": "invented", "infiltration": "plet_balance",
            "sediment": "rusle", "nutrients": "plet_emc",
        })
