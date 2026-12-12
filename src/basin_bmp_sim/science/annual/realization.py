"""Scientific execution of a single annual watershed model realization.

Owns baseline state, sequential BMP response, manure-induced source changes,
mass accounting, and delivery to outlets. It has no IO, configuration parsing,
or stochastic BMP placement policy. The inventory evaluator owns this state
for one scientific evaluation of a fixed physical inventory.
"""
from __future__ import annotations
from basin_bmp_sim.domain.practices import practice_report_name

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict
import numpy as np
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.afo.feedlot_recovery import apply_afo_feedlot_manure_effect
from basin_bmp_sim.science.formulations.builder import ScientificMethodPlan, build_method_plan
from basin_bmp_sim.domain.placement import (
    OUTPUT_IMPACTED_PIDS,
    OUTPUT_LINEAR_LENGTH,
    OUTPUT_BUFFER_AREA,
    OUTPUT_PORTION_TREATED,
    OUTPUT_WETLAND_AREA,
    OUTPUT_CATCHMENT_RATIO,
)
from basin_bmp_sim.science.accounting.records import OUTPUT_BMP_FAILED
from basin_bmp_sim.science.annual.parameters import CURRENT_TIMESTEP_YEARS as _CURRENT_TIMESTEP_YEARS
from basin_bmp_sim.science.accounting.bmp_mass import (
    _bmp_impacted_parcel_indices, _baseline_mass_before_bmp_kg,
    _add_mass_metrics_to_bmp_record, _removed_mass_by_parcel_kg,
)
from basin_bmp_sim.science.routing.outlet_delivery import _accumulate_delivered_bmp_reductions
from basin_bmp_sim.science.hydrology.plet_runoff import parcel_surface_runoff_in
from basin_bmp_sim.science.bmp_response.records import BMPResponseInputs, OUTPUT_REMOVED, OUTPUT_TREATED


@dataclass
class AnnualModelRealization:
    """Mutable scientific state for one evaluation of a fixed BMP inventory.

    Scientific kernels use this isolated state and the evaluation context.
    Each placement completes treatment, mass reconciliation and outlet
    accounting before the evaluator advances to the next placement.
    """
    ctx: Any
    baseline_load_rates: np.ndarray
    load_rates: np.ndarray
    load_state: Any
    afo_assignments: list
    manure_mass_ledger: list
    method_plan: ScientificMethodPlan
    response_state: AnnualResponseState
    delivered_reductions: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))

    @classmethod
    def initialize(cls, ctx: Any, logger) -> "AnnualModelRealization":
        """Initialize the annual baseline and its mutable scientific response state.

        Parameters
        ----------
        ctx : AnnualScientificContext or object
            Annual scientific context providing the full parcel/pollutant order,
            prepared model inputs, named random streams, and scientific
            configuration; realization loads are owned separately by the response
            state.
        logger : logging.Logger
            Logger receiving validation, preparation, or realization diagnostics;
            framework loggers also support the verbose level.

        Returns
        -------
        AnnualModelRealization
            New realization owning sampled baseline loads, mutable scenario loads,
            pathway/AFO response state, and empty placement accounting.
        """
        methods = build_method_plan(ctx.cfg, ctx.inputs.load_generation_mode)
        response_state = AnnualResponseState()
        baseline, load_state, afo, ledger = methods.initialize_baseline(
            ctx, logger, response_state=response_state,
        )
        return cls(ctx, baseline, baseline.copy(), load_state, afo, ledger, methods, response_state)

    def apply_placement(self, placement_plan: BMPResponseInputs, sid: int) -> dict:
        """Apply fixed treatment and reconcile its mass and outlet impacts.

        Parameters
        ----------
        placement_plan : BMPResponseInputs
            Realized placement, design, efficiencies, failure flag, and response
            scale.
        sid : int
            One-based realization identifier used in outputs or reproducible random
            streams.

        Returns
        -------
        dict
            Completed scientific placement record with treatment, removal and
            mass-accounting fields. Scenario/pathway loads, AFO response state
            and delivered reductions are updated before the record is returned.
        """
        ctx = self.ctx
        load_rates = self.load_rates
        load_state = self.load_state
        n_pol = len(ctx.inputs.pollutants)
        parcel_idx = placement_plan.choice.parcel_index
        pid = placement_plan.choice.pid
        cps = placement_plan.choice.cps
        eff_maps = placement_plan.efficiency_maps()
        failed_flag = placement_plan.failed
        recovery_effect_scale = placement_plan.recovery_effect_scale
        # Per-BMP record
        bmp_rec: Dict[str, Any] = dict(
            scenario=sid,
            cps=cps,
            cps_name=practice_report_name(cps),
            pid=str(pid),
            **{
                OUTPUT_IMPACTED_PIDS: "",
                OUTPUT_LINEAR_LENGTH: None,
                OUTPUT_BUFFER_AREA: None,
                OUTPUT_PORTION_TREATED: None,
                OUTPUT_WETLAND_AREA: None,
                OUTPUT_CATCHMENT_RATIO: None,
            },
        )
        bmp_rec[OUTPUT_BMP_FAILED] = bool(failed_flag)
        bmp_rec["load_generation_mode"] = str(ctx.inputs.load_generation_mode)

        bmp_mass_rate_outputs = {OUTPUT_TREATED: np.zeros(n_pol, dtype=float), OUTPUT_REMOVED: np.zeros(n_pol, dtype=float)}

        # Preserve the current pre-BMP load state long enough to derive a
        # true mass denominator after the BMP routine identifies its
        # impacted parcels. This is especially important for wetlands.
        pre_bmp_load_rates = load_rates.copy()

        # Feedlot CPS treat feedlot source only; all other CPS treat
        # agricultural/background loads, not the direct feedlot source.
        targets_feedlot = bool(cps in getattr(ctx.inputs, "feedlot_bmp_cps", set()))
        if targets_feedlot and not getattr(ctx.inputs, "afo_inputs", None):
            raise ValueError("feedlot-specific CPS requires configured AFO inputs")
        if targets_feedlot and cps in (412, 656, 657):
            raise ValueError("Wetland/buffer CPS cannot be classified as feedlot-only")

        # Only a downstream wetland can split a source's outlet loads.
        # Recovery can change remote receivers even if the fully treated
        # source is zero, so include every split link for a feedlot BMP.
        upstream = self.response_state.upstream
        design = placement_plan.design
        if design.family == "wetland":
            upstream.preserve(ctx.inputs, self.response_state, parcel_idx, design.treated)
        prior = {}
        if upstream.links:
            affected = None if targets_feedlot else [idx for idx, _ in design.treated]
            prior = upstream.masses(ctx.inputs, self.response_state.afo, affected)

        # Scientific BMP-response dispatch is resolved from the reviewed
        # formulation; CPS selection and sampled design remain generator-owned.
        response_method = self.method_plan.bmp_response(cps)
        response_method.apply(
            ctx, parcel_idx, eff_maps, load_rates, bmp_rec,
            bmp_mass_rate_outputs, placement_plan.design,
            response_state=self.response_state, targets_feedlot=targets_feedlot,
        )

        # A manure-capturing feedlot BMP can increase field application
        # and therefore *increase* loading at different parcels. Count
        # those signed changes in both net BMP mass and outlet impacts.
        direct_bmp_removed = np.asarray(bmp_mass_rate_outputs[OUTPUT_REMOVED], dtype=float).copy()
        manure_changes = (
            apply_afo_feedlot_manure_effect(
                ctx, str(pid), cps, load_rates,
                response_state=self.response_state, bmp_effect_scale=recovery_effect_scale,
            ) if targets_feedlot else []
        )
        for change in manure_changes:
            bmp_mass_rate_outputs[OUTPUT_REMOVED][change["pol_idx"]] -= change["added_export_kg"]
            if load_state is not None:
                # Keep PLET's equivalent manure concentration diagnostic
                # aligned with the reallocated surface nutrient mass.
                idx = change["parcel_idx"]
                pol = str(ctx.inputs.pollutants[change["pol_idx"]]).upper()
                runoff_mm = parcel_surface_runoff_in(load_state.parameters[idx])[3] * 25.4
                if runoff_mm > 0 and pol in load_state.concentrations[idx]:
                    rate = change["added_export_kg"] / float(ctx.inputs.parcel_area_ha[idx])
                    load_state.concentrations[idx][pol] += 100 * rate / runoff_mm
        for pol_idx, pol in enumerate(ctx.inputs.pollutants):
            bmp_rec[f"induced_manure_{str(pol).lower()}_kg_yr"] = sum(
                ch["added_export_kg"] for ch in manure_changes if ch["pol_idx"] == pol_idx
            )

        # Finalize the BMP record using explicit mass fields. The current
        # one-year timestep converts annual mass rates to timestep mass.
        treated_mass_kg = np.asarray(bmp_mass_rate_outputs[OUTPUT_TREATED], dtype=float) * _CURRENT_TIMESTEP_YEARS
        removed_mass_kg = np.asarray(bmp_mass_rate_outputs[OUTPUT_REMOVED], dtype=float) * _CURRENT_TIMESTEP_YEARS
        induced_receiver_indices = tuple(sorted({
            int(ch["parcel_idx"]) for ch in manure_changes
            if float(ch["added_export_kg"]) != 0.
        }))
        accounting_indices = sorted(
            set(_bmp_impacted_parcel_indices(ctx, parcel_idx, bmp_rec))
            | set(induced_receiver_indices)
        )
        # Distinguish the physically treated parcels from the wider
        # accounting boundary used for net mass and its percentage.
        bmp_rec["mass_accounting_pids"] = ",".join(
            str(ctx.inputs.parcel_ids[idx]) for idx in accounting_indices
        )
        baseline_mass_kg = _baseline_mass_before_bmp_kg(
            ctx, pre_bmp_load_rates, parcel_idx, bmp_rec,
            extra_parcel_indices=induced_receiver_indices,
        )
        for pol_idx, pol in enumerate(ctx.inputs.pollutants):
            bmp_rec[f"direct_bmp_removed_{pol}_kg_yr"] = float(
                direct_bmp_removed[pol_idx]
            )
        _add_mass_metrics_to_bmp_record(
            bmp_rec,
            list(ctx.inputs.pollutants),
            baseline_mass_kg,
            treated_mass_kg,
            removed_mass_kg,
        )
        # Attribute actual signed load changes to the affected parcel's
        # outlets and delivery factors, not just the BMP host. Wetlands
        # may change several upstream parcels, while feedlot recovery
        # may increase manure export on separate receiving parcels.
        changes = _removed_mass_by_parcel_kg(
            ctx,
            pre_bmp_load_rates,
            load_rates,
            parcel_idx,
            bmp_rec,
            removed_mass_kg,
            extra_parcel_indices=induced_receiver_indices,
        )
        link_changes = {}
        if prior:
            current = upstream.masses(ctx.inputs, self.response_state.afo, {idx for idx, _ in prior})
            link_changes = {key: mass - current[key] for key, mass in prior.items()}
            # A fully intercepted manure increment can still reach a gauge
            # above the wetland without changing the terminal parcel mass.
            changed = {idx for (idx, _), delta in link_changes.items() if np.any(delta)}
            for idx in sorted(changed - set(accounting_indices)):
                changes.append((idx, np.zeros(n_pol)))
        _accumulate_delivered_bmp_reductions(
            ctx, changes, self.delivered_reductions, link_masses=link_changes,
        )
        return bmp_rec
