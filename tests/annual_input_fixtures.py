"""Fixed-inventory scientific fixtures for the bundled annual evaluator."""
from dataclasses import fields
import logging
from types import SimpleNamespace

import numpy as np

from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.config.annual.settings import normalize_config
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.domain.inventory import validate_inventory
from basin_bmp_sim.domain.practices import design_family


def physical_design_context(prepared, cfg, logger, sampler):
    """Build a physical design fixture with only geometry and design sampling.

    Parameters
    ----------
    prepared : PreparedAnnualInputs
        Shared landscape whose geometry also defines the physical design.
    cfg : dict
        Physical wetland or grassed-waterway design settings.
    logger : logging.Logger
        Logger receiving design messages.
    sampler : callable
        Controlled physical design sampler independent of scientific response.

    Returns
    -------
    types.SimpleNamespace
        Minimal physical design context containing no scientific load state.
    """
    return SimpleNamespace(
        cfg=cfg, logger=logger, _sample_from_stats=sampler,
        parcel_ids=prepared.parcel_ids,
        parcel_area_ha=prepared.parcel_area_ha,
        parcel_perim_m=prepared.parcel_perim_m,
        parcel_up_idxs=prepared.parcel_up_idxs,
    )


def science_inputs(payload):
    """Adapt the fixture payload into prepared annual scientific inputs.

    Parameters
    ----------
    payload : object
        Synthetic serialized or scientific payload used by the test.

    Returns
    -------
    PreparedAnnualInputs
        Result of the fixture call to ``PreparedAnnualInputs``.
    """
    values = {field.name: payload[field.name] for field in fields(PreparedAnnualInputs)
              if field.name in payload}
    for name in ("parcel_ids", "pollutants", "parcel_area_ha", "parcel_perim_m", "outlet_oids",
                 "bmp_cps", "pathway_names"):
        if name in values:
            values[name] = tuple(values[name])
    for name in ("parcel_out_oids", "parcel_up_idxs"):
        values[name] = tuple(tuple(row) for row in values[name])
    if "feedlot_bmp_cps" in values:
        values["feedlot_bmp_cps"] = frozenset(values["feedlot_bmp_cps"])
    if values.get("afo_inputs") is not None:
        values["afo_inputs"] = {key: value for key, value in values["afo_inputs"].items()
                                if key != "feedlot_cost_dimensions"}
    return PreparedAnnualInputs(**values)


def fixed_inventory(payload, *, codes=None, cost=50.0):
    """Define fixed physical designs independently of scientific sampling.

    Parameters
    ----------
    payload : dict
        Prepared scientific test domain containing parcel identities and areas.
    codes : sequence of int or None, optional
        Ordered practices placed on the first parcel; defaults to its first
        configured practice.
    cost : float or None, optional
        Explicit implementation cost per placement, or unknown cost.

    Returns
    -------
    dict
        Validated physical inventory with deterministic test designs.
    """
    pid = str(payload["parcel_ids"][0])
    area = float(payload["parcel_area_ha"][0])
    perimeter = float(payload["parcel_perim_m"][0])
    placements = []
    for cps in (payload["bmp_cps"][:1] if codes is None else codes):
        family = design_family(cps)
        metadata = {}
        fraction = 1.0
        quantity = area
        if family == "wetland":
            quantity = .2 * area
            metadata = {"wetland_area_ha": quantity, "catchment_to_wetland_ratio": 4.,
                        "impacted_pids": ""}
        elif family == "grassed":
            length = .25 * perimeter
            quantity = length * 10. * .3048 / 10000.
            fraction = .25
            metadata = {"linear_length_m": length, "buffer_area_ha": quantity,
                        "portion_treated": fraction}
        placements.append({"placement_id": len(placements) + 1, "pid": pid, "cps": int(cps),
                           "cost_usd": cost, "design": {"family": family, "metadata": metadata,
                           "cost_quantity_ha": quantity,
                           "treated": [{"pid": pid, "fraction": fraction}]}})
    inventory = {"schema_version": 1, "kind": "bmp_inventory", "realization_id": 1,
                 "seed": 7, "stop_reason": "placement_limit", "bmp_count": len(placements),
                 "total_cost_usd": None if cost is None else cost * len(placements),
                 "placements": placements}
    validate_inventory(inventory)
    return inventory


def evaluate_payload(payload, cfg, seed=1234, *, inventory=None):
    """Evaluate an explicit physical fixture and return scientific diagnostics.

    Parameters
    ----------
    payload : dict
        Hand-built scientific input values for this test.
    cfg : dict
        Scientific method and response configuration.
    seed : int, optional
        Scientific evaluation seed; independent of inventory generation.
    inventory : dict or None, optional
        Explicit fixed inventory, or the default single-placement fixture.

    Returns
    -------
    tuple of dict, list and dict
        Scientific values, signed BMP impacts and annual diagnostics.
    """
    inventory = fixed_inventory(payload) if inventory is None else inventory
    return evaluate_annual_inventory(
        cfg, science_inputs(payload), inventory, np.random.default_rng(seed),
        logging.getLogger("annual-test"),
        feedlot_practice_codes=list(payload.get("feedlot_bmp_cps", [])), diagnostics=True,
    )


def evaluate_loaded(cfg, data, seed=7, *, codes=None):
    """Run the annual evaluator from validated scientific file-loader results.

    Parameters
    ----------
    cfg : dict
        Annual scientific configuration.
    data : dict
        Validated scientific tables returned by the annual loader.
    seed : int, optional
        Scientific evaluation seed.
    codes : sequence of int or None, optional
        Ordered practices to include in the explicit physical fixture.

    Returns
    -------
    tuple of dict, list and dict
        Scientific values, signed BMP impacts and annual diagnostics.
    """
    logger = logging.getLogger("annual-loaded-test")
    cfg = normalize_config(cfg)
    prepared = PreparedAnnualInputs.from_loaded(cfg, data, logger)
    payload = {field.name: getattr(prepared, field.name) for field in fields(prepared)}
    inventory = fixed_inventory(payload, codes=codes)
    return evaluate_annual_inventory(
        cfg, prepared, inventory, np.random.default_rng(seed), logger,
        feedlot_practice_codes=list(prepared.feedlot_bmp_cps), diagnostics=True,
    )
