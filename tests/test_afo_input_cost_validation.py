"""Early AFO input validation and operation-specific feedlot cost quantities."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.annual.afo import load_afo_inputs
from basin_bmp_sim.science.afo.excretion import animal_production
from basin_bmp_sim.common.statistics_validation import validate_named_parameter_stats
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from test_afo import _package, _parcels
from test_afo_mass import _load, _mass_package
from test_input_scopes import Logger, inputs, write_tables
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from test_input_distribution_standardization import Ctx


def _alter(path, table, column, value, *, field_type='REAL'):
    """Alter an input-table field to exercise AFO validation.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    table : str
        Table name requested by the reader or writer.
    column : str
        Column selected for the input transformation or validation.
    value : object
        Candidate value supplied to the behavior under test.
    field_type : str, optional
        Field type supplied by the fixture or patched caller. Defaults to
        ``'REAL'``.
    """
    with sqlite3.connect(path) as conn:
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
        if column not in cols:
            conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {field_type}')
        conn.execute(f'UPDATE "{table}" SET "{column}"=?', (value,))


@pytest.mark.parametrize('parameter,values,pattern', [
    ('count', {'count_mean': 20, 'count_sd': 2}, 'mixes fixed value'),
    ('count', {'count': None, 'count_value': -5}, 'physical domain'),
    ('count', {'count': None, 'count_mean': 15}, 'mean\\+sd'),
    ('count', {'count': None, 'count_min': 20}, 'both min and max'),
    ('count', {'count': None, 'count_min': 30, 'count_max': 20}, 'min > max'),
    ('count', {'count': None, 'count_mean': 10, 'count_sd': -1}, 'sd must'),
    ('animal_days', {'animal_days': 365, 'animal_days_mean': 180, 'animal_days_sd': 30}, 'mixes fixed value'),
    ('animal_days', {'animal_days_value': 400}, 'physical domain'),
    ('animal_days', {'animal_days_min': 0, 'animal_days_max': 367}, 'physical domain'),
    ('animal_days', {'animal_days_mean': 200}, 'mean\\+sd'),
])
def test_animal_parameters_reject_bad_statistics_before_simulation(tmp_path, parameter, values, pattern):
    """Verify animal parameters reject bad statistics before simulation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    parameter : str
        Scientific or configuration parameter selected for the test.
    values : dict
        Values selected by the parameterized test.
    pattern : str
        Pattern used to match the expected diagnostic.
    """
    package = _mass_package(tmp_path)
    for col, value in values.items():
        _alter(package, 'afo_animals', col, value)
    with pytest.raises(ValueError, match=pattern):
        _load(package)


def test_valid_bounded_animal_days_normal_is_sampled_within_366(tmp_path):
    """Verify valid bounded animal days normal is sampled within 366.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    _alter(package, 'afo_animals', 'animal_days_mean', 360)
    _alter(package, 'afo_animals', 'animal_days_sd', 100)
    data = _load(package)
    ctx = Ctx(seed=4)
    ctx.inputs.afo_inputs = {'excretion_factors': data['excretion_factors']}
    for _ in range(30):
        # Does not raise after validation; physical truncation is applied.
        result = animal_production(ctx, data['animals'], 'A1')
        assert np.isfinite(result['TN'])


def test_count_distribution_accepted_without_base_value(tmp_path):
    """Verify count distribution accepted without base value.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    _alter(package, 'afo_animals', 'count', None)
    _alter(package, 'afo_animals', 'count_mean', 10)
    _alter(package, 'afo_animals', 'count_sd', 2)
    assert _load(package)['animals'][0]['count']['mean'] == 10


@pytest.mark.parametrize('table,field,extra,expected', [
    ('afo_manure_management', 'collection_fraction', {'collection_fraction_mean': .5, 'collection_fraction_sd': .1}, 'mixes fixed value'),
    ('afo_manure_management', 'tn_surface_export_fraction', {'tn_surface_export_fraction_mean': .5, 'tn_surface_export_fraction_sd': .1}, 'mixes fixed value'),
    ('afo_animals', 'tn_kg_1000kg_day', {'tn_kg_1000kg_day': .5, 'tn_kg_1000kg_day_mean': .4, 'tn_kg_1000kg_day_sd': .1}, 'mixes fixed value'),
])
def test_conflict_rejected_in_manure_handling_or_override(tmp_path, table, field, extra, expected):
    """Verify conflict rejected in manure handling or override.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    table : str
        Table name requested by the reader or writer.
    field : str
        Input field whose value or validation is being exercised.
    extra : dict
        Extra selected by the parameterized test.
    expected : str
        Expected result for this parameterized case.
    """
    package = _mass_package(tmp_path)
    for col, value in extra.items():
        _alter(package, table, col, value)
    with pytest.raises(ValueError, match=expected):
        _load(package)


def test_recovery_fraction_reuses_shared_validation(tmp_path):
    """Verify recovery fraction reuses shared validation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    with sqlite3.connect(package) as con:
        pd.DataFrame([{'afo_id': 'A1', 'cps': 313,
                       'additional_collection_fraction': .2,
                       'additional_collection_fraction_mean': .3,
                       'additional_collection_fraction_sd': .1}]).to_sql(
                           'afo_feedlot_manure_effects', con, index=False)
    with pytest.raises(ValueError, match='mixes fixed value'):
        _load(package, feedlot_bmp_cps=[313])


def test_sampled_field_counts_reject_conflicts(tmp_path):
    """Verify sampled field counts reject conflicts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _package(tmp_path/'fields.gpkg', allocation='sampled')
    _alter(package, 'afo_operations', 'n_fields_mean', 2.)
    _alter(package, 'afo_operations', 'n_fields_sd', .2)
    with pytest.raises(ValueError, match='mixes fixed value'):
        load_afo_inputs(package, _parcels(), ['TN', 'TP'])


def test_statistical_hydrology_rejects_conflicting_hydrologic_values(tmp_path):
    """Verify statistical hydrology rejects conflicting hydrologic values.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    _alter(package, 'afo_hydrology', 'annual_precip_mm_mean', 900)
    _alter(package, 'afo_hydrology', 'annual_precip_mm_sd', 100)
    with pytest.raises(ValueError, match='mixes fixed value'):
        _load(package, mode='statistical')


def test_standard_model_input_and_named_parameter_use_same_validation():
    """Verify standard model input and named parameter use same validation."""
    with pytest.raises(ValueError, match='mixes fixed value'):
        validate_stats_rows(pd.DataFrame([{'parameter': 'cn', 'value': 60, 'mean': 70, 'sd': 1}]), 'plet_inputs')
    with pytest.raises(ValueError, match='mixes fixed value'):
        validate_named_parameter_stats({'count': 6, 'count_mean': 7, 'count_sd': 1}, 'count', 'AFO')


def _feature_strategy(*, area=.2, length=None, components=None, cps=313):
    """Define a facility's physical implementation independently of scientific inputs.

    Parameters
    ----------
    area : float, optional
        Facility area in hectares.
    length : float or None, optional
        Installed feature length in meters.
    components : list of dict or None, optional
        Unit costs; defaults to 1000 USD per hectare.
    cps : int, optional
        Practice code attached to the facility.

    Returns
    -------
    dict
        Physical generation configuration for one known facility.
    """
    feature = {'feature_id': 'A1', 'pid': '1', 'weight': 1, 'area_ha': area, 'eligible_cps': [cps]}
    if length is not None:
        feature['length_m'] = length
    return {'schema_version': 1, 'base_seed': 7, 'n_realizations': 1, 'max_placements': 2,
            'practices': [{'cps': cps, 'weight': 1, 'design_family': 'feature',
                          'cost_components': components or [{'unit': 'usd/ha', 'statistics': {'value': 1000}}]}],
            'parcels': [{'pid': '1', 'area_ha': .81, 'perim_m': 360., 'weight': 1, 'eligible_cps': []}],
            'features': [feature]}


def test_feedlot_cost_uses_fixed_facility_footprint():
    """The generated inventory costs the facility area, independently of host parcel size."""
    inventory = BMPStrategy(_feature_strategy()).generate(1, 7)
    assert inventory['placements'][0]['design']['cost_quantity_ha'] == .2
    assert inventory['total_cost_usd'] == pytest.approx(200.)


def test_feedlot_cost_adds_explicit_area_length_and_project_components():
    """Mixed components use physical feature dimensions without model response inputs."""
    components = [{'unit': unit, 'statistics': {'value': value}}
                  for unit, value in [('usd/ha', 100), ('usd/m', 3), ('usd/project', 200)]]
    inventory = BMPStrategy(_feature_strategy(area=.1, length=12., components=components)).generate(1, 7)
    assert inventory['total_cost_usd'] == pytest.approx(246.)
    with pytest.raises(ValueError, match='physical dimension'):
        BMPStrategy(_feature_strategy(area=.1, components=components))


def test_multiple_facilities_have_separate_dimensions_and_costs():
    """Two facilities on one parcel retain their own quantities and summed costs."""
    strategy = _feature_strategy(length=10., components=[
        {'unit': 'usd/ha', 'statistics': {'value': 100}},
        {'unit': 'usd/m', 'statistics': {'value': 3}},
    ])
    strategy['features'].append({'feature_id': 'A2', 'pid': '1', 'weight': 1,
                                'area_ha': .1, 'length_m': 6., 'eligible_cps': [313]})
    inventory = BMPStrategy(strategy).generate(1, 7)
    assert inventory['bmp_count'] == 2
    assert inventory['total_cost_usd'] == pytest.approx(78.)
    assert {row['feature_id']: row['cost_usd'] for row in inventory['placements']} == {'A1': 50., 'A2': 28.}


@pytest.mark.parametrize('area', [-1., float('nan'), float('inf')])
def test_invalid_facility_area_rejected_before_generation(area):
    """Physical facility dimensions are validated before scientific evaluation.

    Parameters
    ----------
    area : float
        Invalid configured facility area.
    """
    with pytest.raises(ValueError):
        BMPStrategy(_feature_strategy(area=area))


def test_scientific_bmp_record_preserves_physical_facility_cost(inputs, tmp_path):
    """Annual diagnostics join the fixed inventory's facility cost without resampling it.

    Parameters
    ----------
    inputs : tuple
        Scientific input files for the test landscape.
    tmp_path : pathlib.Path
        Isolated temporary test directory.
    """
    import logging
    from basin_bmp_sim.config.annual.settings import normalize_config
    from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
    from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory

    cfg, paths, _, _ = inputs
    cfg.pop('huc_parameters')
    cfg['pollutants'] = ['TN', 'TP']
    write_tables(paths['domain'], input_pollutant_load_rate=[
        {'pollutant': p, 'pathway': 'surface', 'value': 1} for p in ('TN', 'TP')])
    pd.DataFrame([{'cps': 340, 'pollutant': p, 'pathway': 'surface', 'value': .5}
                  for p in ('TN', 'TP')]).to_csv(cfg['bmp_efficiency'], index=False)
    cfg.update(animal_operations=str(_mass_package(tmp_path)), manure_loading={'method': 'mass_based'},
               feedlot_bmp_cps=[340])
    cfg = normalize_config(cfg)
    data = load_and_validate_all(cfg, Logger())
    logger = logging.getLogger(__name__)
    prepared = PreparedAnnualInputs.from_loaded(cfg, data, logger)
    inventory = BMPStrategy(_feature_strategy(cps=340, components=[
        {'unit': 'usd/ha', 'statistics': {'value': 1000}},
        {'unit': 'usd/project', 'statistics': {'value': 100}},
    ])).generate(1, 7)
    _, _, diagnostics = evaluate_annual_inventory(cfg, prepared, inventory, np.random.default_rng(7), logger,
                                                 feedlot_practice_codes=[340], diagnostics=True)
    record = diagnostics['tables']['bmps'][0]
    assert record['cps'] == 340 and record['pid'] == '1'
    assert record['cost_usd'] == pytest.approx(300.)


def test_legacy_concentration_mode_samples_prefixed_animal_count(tmp_path):
    """Legacy PLET load calculation uses the sampled count, not a NULL base.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    from test_afo import _ctx, _state
    from basin_bmp_sim.science.afo.concentration_increment import initialize_concentration_increment_baseline

    package = _package(tmp_path/'legacy.gpkg')
    _alter(package, 'afo_animals', 'count', None)
    _alter(package, 'afo_animals', 'count_value', 10)
    data = load_afo_inputs(package, _parcels(), ['TN', 'TP'])
    ctx = _ctx(data)
    state = _state()
    response = AnnualResponseState(state.pathway_load_rates)
    initialize_concentration_increment_baseline(ctx, state, response_state=response)
    assert response.afo.feedlot_pathway_rates[0, 0, 0] > 0


@pytest.mark.parametrize('table,base,extra', [
    ('afo_operations', 'feedlot_area_ha', 'feedlot_area_ha_mean'),
    ('afo_operations', 'paved_pct', 'paved_pct_mean'),
    ('afo_animals', 'factor_tn', 'factor_tn_mean'),
])
def test_fixed_only_afo_fields_reject_ignored_stat_columns(tmp_path, table, base, extra):
    """Verify fixed only AFO fields reject ignored stat columns.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    table : str
        Table name requested by the reader or writer.
    base : str
        Base selected by the parameterized test.
    extra : str
        Extra selected by the parameterized test.
    """
    package = _mass_package(tmp_path)
    _alter(package, table, extra, 3)
    with pytest.raises(ValueError, match='mixes fixed value'):
        _load(package)


def test_facility_dimensions_reject_distribution_columns():
    """Physical facility dimensions must be realized values, not scientific distributions."""
    strategy = _feature_strategy(length=5.)
    strategy['features'][0].update(area_ha_mean=.2, area_ha_sd=.1)
    with pytest.raises(ValueError, match='unknown'):
        BMPStrategy(strategy)
