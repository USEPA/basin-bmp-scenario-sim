"""Optional annual water-quality evaluation of a fixed physical BMP inventory.

The core framework does not import this adapter unless selected by a user.
Only response draws are made here: no placement, design or economic sampling.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import logging
import numpy as np
from pathlib import Path

from basin_bmp_sim.common.money import rounded_usd
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.common.validation import fields, integer, list_value
from basin_bmp_sim.config.annual.inputs import _load_validated_inputs
from basin_bmp_sim.config.annual.settings import (
    normalize_config, resolve_config_paths, validate_config,
)
from basin_bmp_sim.domain.inventory import validate_inventory, validate_design_dimensions
from basin_bmp_sim.config.annual.assets import scientific_input_references
from basin_bmp_sim.domain.placement import BMPDesign, PlacementChoice
from basin_bmp_sim.science.bmp_response.sampling import sample_bmp_response
from basin_bmp_sim.science.bmp_response.records import BMPResponseInputs
from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from basin_bmp_sim.science.accounting.afo import record_operation_states
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.random_streams import scientific_stream, POLICY
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.routing.outlet_delivery import _accumulate_delivered_bmp_reductions


def _validate_feedlot_practices(configured, declared, afo_inputs):
    """Require explicit agreement on source targeting for fixed inventories.

    Parameters
    ----------
    configured : sequence of int
        Feedlot practice codes in the annual model configuration.
    declared : sequence of int
        Explicit feedlot practice codes declared by the fixed-inventory
        evaluator; must match the annual configuration without duplicates.
    afo_inputs : mapping or None
        Prepared animal-feeding-operation inputs, including operation, animal,
        and receiving-field data when configured.
    """
    codes = [integer(c, 'feedlot_practice_codes entry', low=1)
             for c in list_value(declared, 'feedlot_practice_codes')]
    if len(set(codes)) != len(codes) or set(codes) != set(configured):
        raise ValueError('feedlot_practice_codes must exactly match configured feedlot_bmp_cps')
    if codes and not afo_inputs:
        raise ValueError('Feedlot inventory evaluation requires configured AFO inputs')
    if any(design_family(c) != 'infield' for c in codes):
        raise ValueError('Feedlot inventory evaluation requires full-host infield design')


def _physical_placement(ctx, record, afo_hosts):
    """Translate IDs without resampling; enforce annual treatment semantics.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    record : dict
        One physical inventory placement with host, CPS, design, and optional
        feature identity.
    afo_hosts : mapping of str to list of dict
        Operation records grouped by their host parcel identifier.

    Returns
    -------
    tuple of PlacementChoice and BMPDesign
        Validated host choice and unresampled physical design in scientific array
        indices.
    """
    pid, cps = record['pid'], record['cps']
    if cps not in ctx.inputs.bmp_cps:
        raise ValueError(f'Inventory CPS {cps} is not configured in the annual model')
    if cps in ctx.inputs.feedlot_bmp_cps and pid not in afo_hosts:
        raise ValueError(f'Feedlot inventory placement requires an AFO host parcel: {pid}')
    d = record['design']
    family = design_family(cps)
    if d['family'] == 'feature':
        if cps not in ctx.inputs.feedlot_bmp_cps:
            raise ValueError('Annual model supports feature designs only for configured feedlot practices')
        operations = afo_hosts[pid]
        if len(operations) != 1:
            raise ValueError('Feature-specific feedlot evaluation requires exactly one AFO at its host')
        operation = operations[0]
        if record['feature_id'] != str(operation['afo_id']):
            raise ValueError('Feature ID must match configured AFO ID')
        area = d['metadata'].get('area_ha')
        if area is None or not np.isclose(area, float(operation['feedlot_area_ha']), rtol=1e-8, atol=1e-9):
            raise ValueError('Feature area must match configured feedlot area')
        idx = ctx.inputs.pid_to_index[pid]
        # Annual feedlot response targets the complete facility source, not
        # the parcel's background load. Physical quantities remain untouched.
        return PlacementChoice(idx, pid, cps), BMPDesign('infield', (), ((idx, 1.),), float(ctx.inputs.parcel_area_ha[idx]))
    if d['family'] != family:
        raise ValueError(f'Inventory design family does not match annual CPS {cps}')
    try:
        idx = ctx.inputs.pid_to_index[pid]
        treated = tuple((ctx.inputs.pid_to_index[t['pid']], float(t['fraction'])) for t in d['treated'])
    except KeyError as exc:
        raise ValueError(f'Inventory parcel ID is absent from the annual model: {exc.args[0]}') from exc
    meta = d['metadata']
    quantity = float(d['cost_quantity_ha'])
    if family == 'wetland':
        # The scientific accounting record uses comma-delimited IDs.
        ids = [str(ctx.inputs.parcel_ids[i]) for i, _ in treated]
        if any(',' in p or p.strip() != p for p in ids):
            raise ValueError('Wetland parcel IDs cannot contain commas or surrounding whitespace')
    validate_design_dimensions(family, meta, quantity, idx, treated, ctx.inputs.parcel_ids,
                               ctx.inputs.parcel_area_ha, ctx.inputs.parcel_perim_m, ctx.inputs.parcel_up_idxs)
    return PlacementChoice(idx, pid, cps), BMPDesign(family, tuple(meta.items()), treated, quantity)


def _outlet_loads(ctx, rates, *, response_state=None):
    """Compute modeled delivered annual mass (kg/yr), not observed outlet means.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    rates : numpy.ndarray
        Read-only areal load matrix shaped ``(n_parcels, n_pollutants)``, in
        kg/ha/yr. Rows follow the complete hydrologic domain.
    response_state : AnnualResponseState, optional
        For a scenario or trajectory, apply source contributions specific
        to gauges above wetlands. Baselines use unsplit parcel rates.

    Returns
    -------
    dict
        Delivered load in kg/yr for each pollutant and outlet.
    """
    delivered = defaultdict(lambda: defaultdict(float))
    link_masses = (response_state.upstream.masses(ctx.inputs, response_state.afo)
                   if response_state is not None else None)
    _accumulate_delivered_bmp_reductions(ctx, [
        (i, rates[i] * float(ctx.inputs.parcel_area_ha[i])) for i in range(len(ctx.inputs.parcel_ids))
    ], delivered, link_masses=link_masses)
    return delivered


def evaluate_annual_inventory(cfg, prepared: PreparedAnnualInputs, inventory, rng, logger, *, feedlot_practice_codes=None, attributed_impacts=False, diagnostics=False):
    """Evaluate one fixed inventory with a newly initialized scientific context.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    prepared : PreparedAnnualInputs
        Read-only prepared scientific inputs shared across independently
        initialized realizations.
    inventory : dict
        Validated version-1 physical inventory containing the ordered BMP
        placements.
    rng : numpy.random.Generator
        Random generator for the current evaluation or selection step.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    feedlot_practice_codes : sequence of int or None, optional
        Explicit feedlot targeting declaration matching configured codes;
        ``None`` is equivalent to an empty declaration.
    attributed_impacts : bool, optional
        Whether to return signed per-placement metric contributions with the
        aggregate response.
    diagnostics : bool, optional
        Whether to additionally return the scientific tables and actual outlet
        states after each placement. This implies signed impacts and evaluates
        the inventory once, using exactly the same scientific random streams.

    Returns
    -------
    dict or tuple
        Metric/location paired baseline and scenario loads in kg/yr; if
        attribution is requested, also return ordered impact records. With
        diagnostics enabled, return ``(values, impacts, diagnostics)``.

    Raises
    ------
    ValueError
        If inventory structure, landscape identity, practice targeting, or
        physical treatment dimensions are incompatible with the prepared annual
        model.
    """
    validate_inventory(inventory)
    if not isinstance(prepared, PreparedAnnualInputs):
        raise TypeError("AnnualScientificContext requires PreparedAnnualInputs")
    model_config = deepcopy(cfg)
    if "landscape_sha256" in inventory and inventory["landscape_sha256"] != prepared.landscape_sha256:
        raise ValueError("Inventory landscape fingerprint does not match the annual model")
    ctx = AnnualScientificContext(
        model_config, prepared, logger, rng,
        scientific_seed=int(rng.integers(0, 2**64, dtype=np.uint64)),
    )
    ctx.capture_background = diagnostics and (ctx.landscape_seed is not None or bool(ctx.pathway_uncertainty)
                                              or "load_group_probability" in cfg)
    if diagnostics and ctx.exposure is not None:
        ctx.exposure_rows = []
        ctx.capture_background = True
    _validate_feedlot_practices(ctx.inputs.feedlot_bmp_cps,
                                [] if feedlot_practice_codes is None else feedlot_practice_codes,
                                ctx.inputs.afo_inputs)
    afo_hosts = defaultdict(list)
    for op in (ctx.inputs.afo_inputs or {}).get('operations', []):
        afo_hosts[str(op['pid'])].append(op)
    pairs = [(r['pid'], r['cps']) for r in inventory['placements']]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Annual model supports only one placement per host and CPS')
    plans = [_physical_placement(ctx, record, afo_hosts) for record in inventory['placements']]
    model = AnnualModelRealization.initialize(ctx, logger)
    baseline = _outlet_loads(ctx, model.baseline_load_rates)
    impacts = []
    bmp_records = []
    sequence = []
    if diagnostics:
        record_operation_states(model.response_state, 0)
    for record, (choice, design) in zip(inventory["placements"], plans):
        identity = (choice.pid, choice.cps, "feature", record["feature_id"]) if "feature_id" in record else (choice.pid, choice.cps, "parcel")
        efficiencies, failed, scale = sample_bmp_response(ctx, choice.cps, identity=identity)
        placement = BMPResponseInputs(choice, design, efficiencies, failed, scale)
        if attributed_impacts or diagnostics:
            previous = {p: {oid: model.delivered_reductions[p][oid] for oid in ctx.inputs.outlet_oids}
                        for p in ctx.inputs.pollutants}
        first_row = len(ctx.exposure_rows) if ctx.exposure_rows is not None else 0
        with scientific_stream(ctx, "bmp_recovery", *identity):
            bmp_record = model.apply_placement(placement, inventory['realization_id'])
        if ctx.exposure_rows is not None:
            for entry in ctx.exposure_rows[first_row:]:
                entry.update(placement_id=record['placement_id'], realization_id=inventory['realization_id'])
        if attributed_impacts or diagnostics:
            impacts.append({'placement_id': record['placement_id'], 'changes': {
                f'{p}_export': {str(oid): previous[p][oid] - model.delivered_reductions[p][oid]
                                for oid in ctx.inputs.outlet_oids} for p in ctx.inputs.pollutants}})
        if diagnostics:
            record_operation_states(model.response_state, len(sequence) + 1, record["placement_id"])
            bmp_records.append(dict(bmp_record, placement_id=record['placement_id'],
                                    cost_usd=rounded_usd(record['cost_usd']) if record['cost_usd'] is not None else None))
            current = _outlet_loads(ctx, model.load_rates, response_state=model.response_state)
            sequence.append({'placement_id': record['placement_id'], 'scenario': {
                f'{p}_export': {str(oid): current[p][oid] for oid in ctx.inputs.outlet_oids}
                for p in ctx.inputs.pollutants}})
    scenario = _outlet_loads(ctx, model.load_rates, response_state=model.response_state)
    values = {f'{pol}_export': {str(oid): {'baseline': baseline[pol][oid],
                                         'scenario': scenario[pol][oid]}
                              for oid in ctx.inputs.outlet_oids} for pol in ctx.inputs.pollutants}
    if diagnostics:
        from basin_bmp_sim.science.annual.diagnostics import build_diagnostics
        return values, impacts, build_diagnostics(model, inventory, bmp_records, sequence)
    return (values, impacts) if attributed_impacts else values


def create_evaluator(parameters, input_files):
    """Prepare the optional annual model formulation using resolved assets.

    ``input_files.model_config`` is the formulation YAML. The file-based runners
    discover its scientific assets, fingerprint them and pass resolved paths.
    Direct API callers must pass the resolved scientific assets themselves.

    Parameters
    ----------
    parameters : mapping
        Optional ``landscape_seed`` and ``response_seed`` for shared inputs,
        ``bmp_fail_rate``, ``bmp_fail_reduction``, and explicit
        ``feedlot_practice_codes`` overrides.
    input_files : mapping of str to pathlib.Path
        Resolved declared scientific asset paths; the annual adapter requires
        ``model_config``.

    Returns
    -------
    callable
        Prepared inventory evaluator exposing metric declarations, RNG policy,
        and optional attribution.
    """
    fields(parameters, set(), {'bmp_fail_rate', 'bmp_fail_reduction', 'feedlot_practice_codes',
                               'landscape_seed', 'response_seed'}, 'annual evaluator parameters')
    if 'model_config' not in input_files:
        raise ValueError('Annual evaluator requires input_files.model_config')
    source = Path(input_files['model_config']).resolve(strict=True)
    cfg = normalize_config(read_config(source))
    assets = [Path(p).resolve(strict=True) for p in input_files.values()]
    for label, path in scientific_input_references(cfg, source.parent):
        if label == 'bundled_afo_excretion_factors':
            continue  # included in the framework software fingerprint
        if not any(path == a or (a.is_dir() and path.is_relative_to(a)) for a in assets):
            raise ValueError(f'Undeclared annual scientific input {label}: {path}')
    resolve_config_paths(cfg, source)
    feedlot_codes = parameters.get('feedlot_practice_codes', [])
    cfg.update({k: v for k, v in parameters.items() if k != 'feedlot_practice_codes'})
    validate_config(cfg)
    _validate_feedlot_practices(cfg.get('feedlot_bmp_cps') or [], feedlot_codes,
                                cfg.get('animal_operations'))
    logger = logging.getLogger('basin_bmp.inventory.annual')
    prepared = PreparedAnnualInputs.from_loaded(
        cfg, _load_validated_inputs(cfg, logger), logger,
    )

    def evaluate(inventory, rng):
        """Evaluate a fixed inventory with the prepared annual formulation.

        Parameters
        ----------
        inventory : dict
            Validated version-1 physical inventory containing the ordered BMP
            placements.
        rng : numpy.random.Generator
            Random generator for the current evaluation or selection step.

        Returns
        -------
        dict
            Paired annual outlet loads in kg/yr, indexed by metric and outlet.
        """
        return evaluate_annual_inventory(cfg, prepared, inventory, rng, logger,
                                         feedlot_practice_codes=feedlot_codes)

    def evaluate_with_impacts(inventory, rng):
        """Evaluate an inventory and retain signed per-placement metric changes.

        Parameters
        ----------
        inventory : dict
            Validated version-1 physical inventory containing the ordered BMP
            placements.
        rng : numpy.random.Generator
            Random generator for the current evaluation or selection step.

        Returns
        -------
        tuple of dict and list
            Aggregate paired metric values and signed impacts for each ordered
            placement.
        """
        return evaluate_annual_inventory(cfg, prepared, inventory, rng, logger,
                                         feedlot_practice_codes=feedlot_codes, attributed_impacts=True)

    def evaluate_with_diagnostics(inventory, rng):
        """Evaluate once and expose annual scientific tables and modeled states.

        Parameters
        ----------
        inventory : dict
            Validated fixed physical inventory with ordered placements.
        rng : numpy.random.Generator
            Generator supplied for this scientific evaluation.

        Returns
        -------
        tuple of dict, list and dict
            Paired metric values, signed placement impacts and versioned
            annual diagnostics from the same scientific realization.
        """
        return evaluate_annual_inventory(cfg, prepared, inventory, rng, logger,
                                         feedlot_practice_codes=feedlot_codes, diagnostics=True)

    evaluate.evaluate_with_impacts = evaluate_with_impacts
    evaluate.evaluate_with_diagnostics = evaluate_with_diagnostics
    evaluate.rng_policy = POLICY
    evaluate.metric_specs = [
        {"name": f"{p}_export", "unit": "kg/yr", "spatial_support": "outlet",
         "location_ids": list(prepared.outlet_oids), "temporal_support": "annual",
         "paired_baseline": True}
        for p in prepared.pollutants
    ]
    return evaluate
