"""Opt-in smoke tests using distributed East Fork scientific input files.

These intentionally use the real parcel domain and illustrative scientific
inputs, so they do not belong to the ordinary synthetic regression suite.
Run from the repository root with the annual and development extras installed:
    python -m pytest scripts/test_water_quality_integration.py
"""
from pathlib import Path
import logging
import math

import numpy as np
import pytest

from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config
from basin_bmp_sim.config.annual.spatial import _load_domain, _load_parcels
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'examples/east_fork'
LOGGER = logging.getLogger(__name__)

CASES = [(f'{formulation}/{mode}/formulation.yaml', feedlot, False)
         for formulation in ('statistical', 'plet_rusle')
         for mode in ('deterministic', 'stochastic')
         for feedlot in (False, True)] + [('plet_rusle/deterministic/formulation.yaml', True, True)]


def _config(name, concentration=False):
    """Resolve and validate the selected bundled water-quality configuration.

    Parameters
    ----------
    name : str
        Formulation YAML path relative to the East Fork example directory.
    concentration : bool, optional
        Whether to select the concentration-increment AFO input dataset and
        loading method instead of the formulation's default manure method.

    Returns
    -------
    dict
        Normalized scientific configuration with resolved input paths.
    """
    path = CONFIG / name
    cfg = normalize_config(read_config(path))
    if concentration:
        cfg["animal_operations"] = str(CONFIG / "plet_rusle/reference/afo_concentration.gpkg")
        cfg["manure_loading"] = {"method": "concentration_increment"}
    resolve_config_paths(cfg, path)
    validate_config(cfg)
    return cfg


@pytest.fixture(scope='module')
def inventories(tmp_path_factory):
    """Generate compatible physical inventories for water-quality integration.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory creating the shared temporary inventory output directory.

    Returns
    -------
    dict of bool to dict
        Physical inventory records keyed by whether they target feedlots.
        ``False`` selects 20 field placements; ``True`` selects two CPS 313
        placements on the configured AFO host parcels.
    """
    cfg = _config(CASES[0][0])
    parcels = _load_parcels(cfg, _load_domain(cfg, LOGGER), LOGGER)
    by_pid = {str(row.pid): row for row in parcels.itertuples()}
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    import json
    root = tmp_path_factory.mktemp('physical_inventories')
    generate_inventories(ROOT / 'examples/east_fork/statistical/deterministic/strategies/cover_20.yaml', root)
    result = {False: json.loads((root / 'inventory_1.json').read_text(encoding='utf-8'))}
    for afo, cps in [(True, 313)]:
        result[afo] = BMPStrategy({
            'schema_version': 1, 'base_seed': 42, 'n_realizations': 1,
            'max_placements': 2, 'deterministic_design': True,
            'practices': [{'cps': cps, 'weight': 1}],
            'parcels': [{'pid': pid, 'area_ha': float(by_pid[pid].area_ha),
                         'perim_m': float(by_pid[pid].perim_m), 'weight': 1,
                         'eligible_cps': [cps]} for pid in ('1', '3')],
        }).generate(1, 42)
    return result


@pytest.mark.parametrize('name,afo,concentration', CASES, ids=[f'{name}-{"feedlot" if afo else "field"}{"-concentration" if concentration else ""}' for name, afo, concentration in CASES])
def test_fixed_inventory_on_full_watershed(name, afo, concentration, inventories):
    """Verify fixed inventory on full watershed.

    Parameters
    ----------
    name : str
        Formulation YAML path relative to the East Fork example directory.
    afo : bool
        Whether to evaluate the feedlot-targeting rather than field inventory.
    concentration : bool
        Whether to use the concentration-increment manure-loading method.
    inventories : dict of bool to dict
        Shared physical inventory records from the module-scoped fixture.
    """
    cfg = _config(name, concentration)
    science = PreparedAnnualInputs.from_loaded(cfg, load_and_validate_all(cfg, LOGGER), LOGGER)
    assert len(science.parcel_ids) > 1000
    inventory = inventories[afo]
    assert inventory['bmp_count'] == (2 if afo else 20)
    result = evaluate_annual_inventory(
        cfg, science, inventory, np.random.default_rng(1234), LOGGER,
        feedlot_practice_codes=[313],
    )
    assert set(result) == {f'{p}_export' for p in science.pollutants}
    for locations in result.values():
        assert set(locations) == set(map(str, science.outlet_oids))
        for row in locations.values():
            assert all(math.isfinite(v) and v >= 0 for v in row.values())
    assert any(row['baseline'] > 0 for locations in result.values() for row in locations.values())


def test_end_to_end_water_quality_tutorial(tmp_path):
    """Exercise generated/saved sources, diagnostic retention and current analysis.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import json
    import sqlite3
    from contextlib import closing
    import yaml
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies

    example = ROOT / 'examples/east_fork/statistical/deterministic'
    inv, saved, stream, limited = [tmp_path / name for name in ('inv', 'saved', 'stream', 'limited')]
    generate_inventories(example / 'strategies/cover_20.yaml', inv, gis_tables=True)
    evaluation = yaml.safe_load((example / 'evaluation.yaml').read_text(encoding='utf-8'))
    evaluation['input_files']['model_config'] = str(example / 'formulation.yaml')
    evaluation['diagnostics'] = True
    evaluation_path = tmp_path / 'evaluation.yaml'
    evaluation_path.write_text(yaml.safe_dump(evaluation), encoding='utf-8')
    study = yaml.safe_load((example / 'study.yaml').read_text(encoding='utf-8'))
    analysis = dict(schema_version=1, targets=evaluation['targets'], **study['analysis'])
    options = dict(batch_size=2, budget_usd=analysis['budget_usd'],
                   cost_effectiveness=analysis['cost_effectiveness'], quantile_sample_size=32)
    stream_ensemble(inv, evaluation_path, saved, source_kind='inventory', retention='detailed', **options)
    stream_ensemble(example / 'strategies/cover_20.yaml', evaluation_path, stream,
                    retention='summary', detail_ids=[1], **options)
    limited_evaluation = tmp_path / 'limited_evaluation.yaml'
    limited_evaluation.write_text(yaml.safe_dump(dict(evaluation, diagnostics=False)), encoding='utf-8')
    stream_ensemble(example / 'strategies/cover_10.yaml', limited_evaluation, limited,
                    retention='summary', **options)
    complete = list(iter_retained_evaluations(saved))
    selected = list(iter_retained_evaluations(stream))
    assert len(complete) == 3 and len(selected) == 1
    assert selected[0] == next(row for row in complete if row['realization_id'] == 1)
    assert len(selected[0]['diagnostics']['tables']['parcels']) > 1000
    assert len(selected[0]['diagnostics']['sequence']) == 20
    with closing(sqlite3.connect(limited / 'stream.sqlite')) as db:
        for table in ('inventories', 'evaluations'):
            assert db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0

    analysis['strategies'] = [{'name': 'saved', 'results_dir': 'saved'},
                              {'name': 'generated', 'results_dir': 'stream'}]
    path = tmp_path / 'analysis.yaml'
    path.write_text(yaml.safe_dump(analysis), encoding='utf-8')
    a, b = json.loads(analyze_strategies(path, tmp_path / 'report.json').read_text())['strategies']
    assert a['evaluated_implementation']['n_inventories'] == b['evaluated_implementation']['n_inventories'] == 3
    assert a['decisions']['n_evaluations'] == 3
    assert a['trajectories'] == b['trajectories']
    assert a['trajectories']['semantics'] == 'sequential_model_states'
    assert b['distributions']['TN_export']['1']['change']['sample_size'] == 3
    assert a['decisions'] == b['decisions']
    assert a['metrics'] == b['metrics']

    config = dict(analysis, strategies=[dict(name=row['name'], results_dir=folder)
                                        for row, folder in zip(study['strategies'], ('stream', 'limited'))])
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    report = json.loads(analyze_strategies(path, tmp_path / 'comparison.json').read_text())
    assert set(report['pareto_nondominated']) == {'up_to_20_placements', 'up_to_10_placements'}
    assert any(report['pareto_nondominated'].values())
    assert report['strategies'][1]['evaluated_implementation']['bmp_count']['mean'] == 10

    exact = dict(analysis, analysis_mode='records', strategies=[{'name': 'saved', 'results_dir': 'saved'}])
    exact.pop('objectives', None)
    exact['trajectory'] = dict(evaluation['trajectory'], history='all')
    path.write_text(yaml.safe_dump(exact), encoding='utf-8')
    diagnostic_dir = tmp_path / 'diagnostics'
    exact_report = json.loads(analyze_strategies(path, tmp_path / 'exact.json',
                                               diagnostics_dir=diagnostic_dir).read_text())
    row, = exact_report['strategies']
    assert row['analysis_method'] == 'retained_records'
    assert row['trajectories']['n_retained_paths'] == 3
    index = json.loads((diagnostic_dir / 'index.json').read_text())
    tables = index['sources'][0]['tables']
    parcels = next(table for table in tables if table['name'] == 'parcels')
    assert parcels['n_rows'] > 3000
    assert {'evaluation.inventory_id', 'evaluation.parameter_set_id', 'evaluation.replicate_id'} <= set(parcels['columns'])
    assert (diagnostic_dir / parcels['file']).is_file()


def test_east_fork_workbook_nutrients_in_both_parameterizations(tmp_path):
    """Check all 18 HUCs in fresh fixed and stochastic copies of the workbook chemistry.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated working directory for scratch GeoPackages.
    """
    from utils.create_plet_model_inputs import workbook_tables
    from utils.create_plet_vary_inputs import create_vary_inputs
    from utils.download_wbd_huc12 import (
        read_existing_parameter_tables, read_initial_plet_export, write_huc12_package,
    )
    import geopandas as gpd

    folder = CONFIG / "plet_rusle"
    book = folder / "reference" / "EastFork_plet_inputs.xlsx"
    hucs = gpd.read_file(folder / "deterministic" / "huc_parameters.gpkg", layer="hucs")
    ids = set(hucs["huc_id"])
    assert len(ids) == 18 and ids == set(read_initial_plet_export(book)["huc_id"])
    tables, _ = workbook_tables(book, ids)
    fixed, varied = tmp_path / "fixed.gpkg", tmp_path / "varied.gpkg"
    write_huc12_package(fixed, hucs, tables)
    create_vary_inputs(folder / "deterministic" / "parcels.gpkg", fixed,
                       tmp_path / "parcels.gpkg", varied)

    # Hand-transcribed Table 7 non-manured values and Table 7a groundwater.
    expected = {
        "surface_concentration": {"cropland": (1.90, .30), "pastureland": (4., .30),
                                  "forest": (2.42, .21), "user_defined": (0., 0.)},
        "subsurface_concentration": {"cropland": (1.44, .063), "pastureland": (1.44, .063),
                                     "forest": (.11, .009), "user_defined": (0., 0.),
                                     "urban": (1.5, .063)},
    }
    for path in (fixed, varied):
        result = read_existing_parameter_tables(path)
        for table, covers in expected.items():
            rows = result[table].set_index(["huc_id", "land_cover", "pollutant"])
            for huc in ids:
                for cover, pair in covers.items():
                    for pol, concentration in zip(("TN", "TP"), pair):
                        row = rows.loc[(huc, cover, pol)]
                        key = "value" if path == fixed or concentration == 0 else "p50"
                        assert row[key] == pytest.approx(concentration)
                        assert row["units"] == "mg/L"


@pytest.mark.parametrize("mode", ["deterministic", "stochastic"])
def test_east_fork_workbook_urban_parcel_loads(mode):
    """Reconcile the 24 urban parcels using independent worksheet arithmetic.

    Parameters
    ----------
    mode : str
        Distributed fixed inputs or one seeded realization with variable forcing.
    """
    from basin_bmp_sim.science.annual.context import AnnualScientificContext
    from basin_bmp_sim.science.formulations.plet_rusle.baseline import initialize_plet_rusle_state

    cfg = _config(f"plet_rusle/{mode}/formulation.yaml")
    assert cfg["load_generation"]["urban_method"] == "categories"
    inputs = PreparedAnnualInputs.from_loaded(cfg, load_and_validate_all(cfg, LOGGER), LOGGER)
    ctx = AnnualScientificContext(cfg, inputs, LOGGER, np.random.default_rng(41), scientific_seed=41)
    rates, state = initialize_plet_rusle_state(ctx)

    # Hand-transcribed Table 8 shares, Table 6a HSG B and urban TN, TP,
    # TSS in worksheet order. All modeled urban parcels have HSG B.
    shares = np.array([15, 10, 10, 10, 10, 30, 5, 5, 5]) / 100
    cn = np.array([92, 88, 88, 98, 85, 72, 78, 85, 69])
    concentrations = np.array([
        [2., 2.5, 1.8, 3., 2.2, 2.2, 1.9, 1.5, 1.5],
        [.2, .4, .3, .5, .4, .4, .3, .15, .15],
        [75., 120., 67., 150., 100., 100., 150., 70., 70.],
    ])
    urban = [i for i, p in enumerate(state.parameters) if p["land_cover"] == "urban"]
    assert len(urban) == 24
    areas = np.asarray(inputs.parcel_area_ha)[urban]
    assert areas.sum() == pytest.approx(266.497289)
    assert list(state.pollutants) == ["TN", "TP", "TSS"]
    for i in urban:
        p = state.parameters[i]
        assert p["hsg"] == "B" and p["ia_ratio"] == 0.
        assert p["urban_pervious_fraction"] == pytest.approx(.4565)
        rain = p["avg_rain_in"]
        days = p["rain_days"] * p["runoff_day_fraction"]
        runoff = days * rain**2 / (rain + 1000 / cn - 10)
        expected = .254 * (concentrations @ (shares * runoff))
        np.testing.assert_allclose(state.pathway_load_rates[i, :, 0], expected, rtol=1e-10)
        if mode == "deterministic":
            # HSG B infiltration fraction and Table 7a groundwater chemistry.
            groundwater = .254 * rain * days * .24 * .4565 * np.array([1.50, .063, 0.])
            np.testing.assert_allclose(state.pathway_load_rates[i, :, 1], groundwater, rtol=1e-10)
    if mode == "deterministic":
        assert areas @ rates[urban, 2] == pytest.approx(86126.73, abs=.01)


def test_east_fork_plet_preserves_buffer_evidence_outside_active_practices():
    """Keep the 35 ft grass buffer values without assigning waterway costs."""
    import csv
    import yaml

    root = CONFIG / "plet_rusle"
    with (root / "reference/grass_buffer_efficiencies.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 and all("cps" not in row for row in rows)
    for mode in ("deterministic", "stochastic"):
        folder = root / mode
        assert 412 not in yaml.safe_load((folder / "formulation.yaml").read_text())["cps"]
        for name in ("field_practice_weights.csv", "bmp_efficiency.csv"):
            with (folder / name).open() as f:
                assert all(row["cps"] != "412" for row in csv.DictReader(f))
        means = {row["pollutant"]: float(row["value"] or row["mean"]) for row in rows
                 if row["parameterization"] == mode and row["pathway"] == "Surface"}
        assert means == {"TN": .34, "TP": .44, "TSS": .53}


def test_east_fork_effective_inputs_match_offline_rebuild():
    """Check both distributed HUC packages and the chemistry seen by each parcel."""
    from utils.rebuild_east_fork_plet import verify_packaged_inputs

    verify_packaged_inputs(CONFIG / "plet_rusle")


def test_east_fork_delivery_boundary():
    """Verify that the HUC sensitivity attenuates eroded material exactly once."""
    from scripts.east_fork_balance import cover_inventory, evaluate_case, huc_delivery

    ratios = huc_delivery()
    # Turtle Creek has 11,399.1069 acres, or 17.81110453125 square miles.
    assert ratios["050902021001"]["delivery_ratio"] == pytest.approx(.1560645152975722)
    assert len(ratios) == 18
    assert all(.124 < row["delivery_ratio"] < .164 for row in ratios.values())
    folder = CONFIG / "plet_rusle/deterministic"
    inventory = cover_inventory()
    control = evaluate_case(folder, inventory)
    sensitivity = evaluate_case(folder, inventory, ratios)
    for unit, huc in zip(control, sensitivity):
        assert unit["domain_coverage_pct"] == pytest.approx(38.03, abs=.005)
        assert unit["parcel_count"] == huc["parcel_count"] == 2563
        assert unit["placements"] == huc["placements"] == 20
        for key in ("urban_surface_kg_yr", "gross_erosion_component_kg_yr",
                    "background_subsurface_kg_yr", "manure_field_kg_yr", "direct_feedlot_kg_yr"):
            assert unit[key] == pytest.approx(huc[key])
        gross = unit["gross_erosion_component_kg_yr"]
        assert unit["delivered_erosion_component_kg_yr"] == pytest.approx(gross)
        delivered = huc["delivered_erosion_component_kg_yr"]
        assert .124 < delivered / gross < .164
        assert unit["baseline_export_kg_yr"] - huc["baseline_export_kg_yr"] == pytest.approx(gross - delivered)
        assert 0 < huc["treatment_kg_yr"] < unit["treatment_kg_yr"]
        if unit["pollutant"] == "TSS":
            assert unit["urban_surface_kg_yr"] == pytest.approx(86126.73, abs=.01)
            assert unit["background_subsurface_kg_yr"] == 0.
