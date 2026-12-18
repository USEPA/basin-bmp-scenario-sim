"""Fixed inventories evaluated by both bundled annual scientific formulations."""
import copy
import logging
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from basin_bmp_sim.science.annual import evaluator as adapter
from basin_bmp_sim.config.annual import inputs as annual_inputs
from basin_bmp_sim.contracts.evaluation import MetricSpec
from basin_bmp_sim.execution.evaluation import evaluate_inventory
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from annual_input_fixtures import science_inputs
from annual_case_fixtures import _case
from test_input_scopes import inputs, write_tables, plet_domain_tables


def _inventory(codes=(340, 412, 656)):
    """Generate the fixed physical inventory used by the scientific test.

    Parameters
    ----------
    codes : object, optional
        Conservation practice codes included in the fixture. Defaults to ``(340,
        412, 656)``.

    Returns
    -------
    object
        Result of the fixture call to ``strategy.generate``.
    """
    strategy = BMPStrategy({
        'schema_version': 1, 'base_seed': 33, 'n_realizations': 1,
        'max_placements': len(codes), 'deterministic_design': True,
        'practices': [{'cps': cps, 'weight': 1} for cps in codes],
        'parcels': [{'pid': 'P1', 'area_ha': 1., 'perim_m': 100., 'weight': 1,
                     'eligible_cps': list(codes), 'downstream_pid': None}],
    })
    return strategy.generate(1, 33)


@pytest.mark.parametrize('case', ['mixed_plet', 'statistical_multi'])
def test_fixed_inventory_repeated_evaluation(case, tmp_path, monkeypatch):
    """Verify fixed inventory repeated evaluation.

    Parameters
    ----------
    case : str
        Parametrized combination of inputs and expectations.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    shared, cfg, _ = _case(case)
    inventory = _inventory()
    original = copy.deepcopy(inventory)
    logger = logging.getLogger('annual-inventory-test')
    cfg.update(bmp_limit_n=0, bmp_limit_usd=0., bmp_fail_rate=0.)
    def forbidden(*args, **kwargs):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        raise AssertionError('Physical implementation or cost was resampled')
    monkeypatch.setattr('basin_bmp_sim.bmp_generation.designs.sample_bmp_design', forbidden)
    monkeypatch.setattr(BMPStrategy, 'generate', forbidden)
    metrics = tuple(MetricSpec(f'{p}_export', 'kg/yr', 'outlet', ('O1',), 'annual', True)
                    for p in shared['pollutants'])
    prepared = science_inputs(shared)
    def evaluate(value, rng):
        """Evaluate the synthetic inventory response for this regression.

        Parameters
        ----------
        value : object
            Candidate value supplied to the behavior under test.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        object
            Result of the fixture call to ``adapter.evaluate_annual_inventory``.
        """
        return adapter.evaluate_annual_inventory(cfg, prepared, value, rng, logger)
    evaluate.metric_specs = metrics
    result = evaluate_inventory(inventory, evaluate, metrics, 99)
    assert result == evaluate_inventory(inventory, evaluate, metrics, 99)
    assert result['total_cost_usd'] is None
    assert inventory == original
    for p in shared['pollutants']:
        row = result['values'][f'{p}_export']['O1']
        assert 0 <= row['scenario'] < row['baseline']
    cfg.update(bmp_fail_rate=1., bmp_fail_reduction=0.)
    failed = evaluate_inventory(inventory, evaluate, metrics, 99)
    for p in shared['pollutants']:
        row = failed['values'][f'{p}_export']['O1']
        assert row['scenario'] == pytest.approx(row['baseline'])
        assert row['baseline'] == result['values'][f'{p}_export']['O1']['baseline']


def test_statistical_baseline_and_sequential_effect(tmp_path):
    """Verify statistical baseline and sequential effect.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared, cfg, _ = _case('statistical_multi')
    inventory = _inventory((340,))
    logger = logging.getLogger('annual-inventory-test')
    result = adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(1), logger)
    tn = result['TN_export']['O1']
    assert tn['baseline'] == pytest.approx(12.5)
    assert tn['scenario'] == pytest.approx(12.5 * (1 - 0.6 * 0.5))
    shared['outlet_mean_map'] = {('O1', 'TN'): 1000.}
    assert result == adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(1), logger)


@pytest.mark.parametrize('problem', ['unknown_pid', 'wrong_family', 'wrong_area', 'empty_treatment', 'unknown_cps', 'undeclared_feedlot'])
def test_reject_incompatible_inventory(problem, tmp_path):
    """Verify reject incompatible inventory.

    Parameters
    ----------
    problem : str
        Invalid-input variant exercised by the regression.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared, cfg, _ = _case('statistical_multi')
    inventory = _inventory((340,))
    placement = inventory['placements'][0]
    if problem == 'unknown_pid':
        placement['pid'] = 'missing'
    elif problem == 'wrong_family':
        placement['design']['family'] = 'grassed'
    elif problem == 'wrong_area':
        placement['design']['cost_quantity_ha'] = 2.
    elif problem == 'empty_treatment':
        placement['design']['treated'] = []
    elif problem == 'unknown_cps':
        placement['cps'] = 8001
    else:
        shared['feedlot_bmp_cps'] = {340}
    with pytest.raises(ValueError):
        adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(1), logging.getLogger('annual-test'))


def test_factory_rejects_undeclared_nested_scientific_input(tmp_path):
    """Verify factory rejects undeclared nested scientific input.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    model = tmp_path / 'model.yaml'
    model.write_text('parcels: parcels.gpkg\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Undeclared annual scientific input'):
        adapter.create_evaluator({}, {'model_config': model})


def test_annual_configuration_checked_once_per_entry_point(tmp_path, monkeypatch):
    """Check factory overrides and direct caller settings before opening tables.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the annual configuration file.
    monkeypatch : pytest.MonkeyPatch
        Record both entry points and stop at the first dataset read.
    """
    config = tmp_path / 'model.yaml'
    config.write_text('BMP_FAIL_RATE: 0.1\n', encoding='utf-8')
    files = {'model_config': config}
    normalize = Mock(wraps=adapter.normalize_config)
    validate = Mock(wraps=adapter.validate_config)
    for module in (adapter, annual_inputs):
        monkeypatch.setattr(module, 'normalize_config', normalize)
        monkeypatch.setattr(module, 'validate_config', validate)
    domain = Mock(side_effect=FileNotFoundError('domain read'))
    monkeypatch.setattr(annual_inputs.spatial, '_load_domain', domain)
    with pytest.raises(FileNotFoundError, match='domain read'):
        adapter.create_evaluator({'bmp_fail_rate': 0.7}, files)
    normalize.assert_called_once()
    validate.assert_called_once()
    assert validate.call_args.args[0]['bmp_fail_rate'] == 0.7
    with pytest.raises(ValueError, match='bmp_fail_rate'):
        adapter.create_evaluator({'bmp_fail_rate': 1.1}, files)
    with pytest.raises(ValueError, match='feedlot_practice_codes'):
        adapter.create_evaluator({'feedlot_practice_codes': [340]}, files)
    with pytest.raises(ValueError, match='bmp_fail_rate'):
        annual_inputs.load_and_validate_all({'BMP_FAIL_RATE': -0.1}, logging.getLogger(__name__))
    assert normalize.call_count == validate.call_count == 4
    domain.assert_called_once()


def test_both_annual_formulations_through_ensemble_runner(inputs, tmp_path):
    """Verify both annual formulations through ensemble runner.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import json
    import yaml
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations

    cfg, paths, _, _ = inputs
    cfg.pop('huc_parameters')
    write_tables(paths['domain'], input_pollutant_load_rate=[{'pollutant': 'TN', 'value': 15.}],
                 **plet_domain_tables())
    cfg = adapter.normalize_config(cfg)
    strategy = tmp_path / 'strategy.yaml'
    strategy.write_text(yaml.safe_dump({
        'schema_version': 1, 'base_seed': 33, 'n_realizations': 2, 'max_placements': 1,
        'practices': [{'cps': 340, 'weight': 1}],
        'parcel_source': {'path': str(paths['parcels']), 'domain_path': str(paths['domain']),
                          'downstream_table': 'parcel_down', 'default_eligible_cps': [340]},
    }), encoding='utf-8')
    inventory_dir = tmp_path / 'inventories'
    generated = json.loads(generate_inventories(strategy, inventory_dir).read_text())
    assert json.loads((inventory_dir / 'inventory_1.json').read_text())['landscape_sha256'] == generated['landscape_sha256']
    for mode in ('statistical', 'plet_rusle'):
        model_path = tmp_path / f'{mode}.yaml'
        model_path.write_text(yaml.safe_dump({**cfg, 'load_generation': {'mode': mode}}), encoding='utf-8')
        evaluation = tmp_path / f'evaluation_{mode}.yaml'
        evaluation.write_text(yaml.safe_dump({
            'schema_version': 1, 'evaluation_base_seed': 123, 'diagnostics': True,
            'factory': 'basin_bmp_sim.science.annual.evaluator:create_evaluator',
            'input_files': {'model_config': str(model_path)},
            'metrics': [{'name': 'TN_export', 'unit': 'kg/yr', 'spatial_support': 'outlet',
                         'location_ids': ['A'], 'temporal_support': 'annual', 'paired_baseline': True}],
        }), encoding='utf-8')
        out = tmp_path / f'out_{mode}'
        manifest = stream_ensemble(inventory_dir, evaluation, out, source_kind='inventory', retention='detailed', workers=2)
        metadata = json.loads(manifest.read_text())
        assert metadata['status'] == 'complete'
        assert set(metadata['provenance']['assets']) == {'model_config', 'domain', 'parcels', 'outlets', 'bmp_efficiency'}
        result = list(iter_retained_evaluations(out))[0]
        tn = result['values']['TN_export']['A']
        assert 0 < tn['scenario'] < tn['baseline']
        assert tn['change'] < 0
        assert result['total_cost_usd'] is None
        assert result['diagnostics']['model'] == 'annual'
        assert len(result['diagnostics']['tables']['parcels']) == 5
        # The factory declares its actual annual mass semantics independently.
        bad = yaml.safe_load(evaluation.read_text())
        bad['metrics'][0]['unit'] = 'tonnes/day'
        evaluation.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match='incompatible unit'):
            stream_ensemble(inventory_dir, evaluation, tmp_path / f'bad_{mode}', source_kind='inventory', retention='detailed')
    assert not (tmp_path / 'outputs').exists()


def test_wetland_upstream_treatment_and_delivery(tmp_path):
    """Verify wetland upstream treatment and delivery.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared, cfg, _ = _case('statistical_multi')
    shared.update(parcel_ids=['P1', 'P2'], pid_to_index={'P1': 0, 'P2': 1},
                  parcel_area_ha=np.array([1., 2.]), parcel_perim_m=np.array([100., 120.]),
                  parcel_up_idxs=[[1], []], parcel_out_oids=[['O1'], ['O1']],
                  pollutant_load_rate_stats=shared['pollutant_load_rate_stats'] * 2)
    shared['delivery_coeffs'][('P2', 'O1')] = {
        'sdr_f_to_s': .5, 'sdr_s_to_o': 1., 'ndr_f_to_s': .5, 'ndr_s_to_o': 1.,
    }
    inventory = _inventory((656,))
    d = inventory['placements'][0]['design']
    d.update(cost_quantity_ha=.5, metadata={'wetland_area_ha': .5,
             'catchment_to_wetland_ratio': 3., 'impacted_pids': 'P1,P2'},
             treated=[{'pid': 'P1', 'fraction': 1.}, {'pid': 'P2', 'fraction': .5}])
    logger = logging.getLogger('annual-test')
    result = adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(3), logger)
    tn = result['TN_export']['O1']
    # 12.5 kg/ha * (1 ha + 2 ha * 0.5 delivery); remove 30% of
    # host loads and 15% of upstream loads, with the same delivery factors.
    assert tn['baseline'] == pytest.approx(25.)
    assert tn['scenario'] == pytest.approx(12.5 * .7 + 12.5 * .85)
    shared['parcel_up_idxs'] = [[], []]
    with pytest.raises(ValueError, match='upstream treatment'):
        adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(3), logger)


def test_afo_factory_through_ensemble_runner(inputs, tmp_path):
    """Load file-backed AFO parameters and explicitly declare source targeting.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import json
    import pandas as pd
    import yaml
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
    from test_afo_mass import _mass_package
    from test_afo_manure_bmp_coupling import _with_recovery

    cfg, paths, _, _ = inputs
    cfg.pop('huc_parameters')
    afo = _with_recovery(_mass_package(tmp_path), collection=.5, cps=340)
    cfg.update(animal_operations=str(afo), manure_loading={'method': 'mass_based'},
               feedlot_bmp_cps=[340], pollutants=['TN', 'TP'],
               pollutant_load_rate_pathway_fractions={'surface': .5, 'subsurface': .5})
    write_tables(paths['domain'], input_pollutant_load_rate=[
        {'pollutant': pol, 'value': 15.} for pol in cfg['pollutants']])
    pd.DataFrame([{'cps': 340, 'pollutant': pol, 'pathway': 'surface', 'value': .5}
                  for pol in cfg['pollutants']]).to_csv(cfg['bmp_efficiency'], index=False)
    # Unrelated physical cost tables do not enter scientific recovery calculations.
    write_tables(afo, afo_feedlot_bmp_cost_dimensions=[{'invalid_column': 'ignored'}])
    model = tmp_path / 'afo_model.yaml'
    model.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    assets = {'model_config': str(model), **{key: cfg[key] for key in (
        'domain', 'parcels', 'outlets', 'bmp_efficiency', 'animal_operations')}}
    with pytest.raises(ValueError, match='feedlot_practice_codes'):
        adapter.create_evaluator({}, assets)
    with pytest.raises(ValueError, match='Undeclared annual scientific input animal_operations'):
        adapter.create_evaluator({'feedlot_practice_codes': [340]},
                                 {k: v for k, v in assets.items() if k != 'animal_operations'})
    strategy = tmp_path / 'strategy.yaml'
    strategy.write_text(yaml.safe_dump({
        'schema_version': 1, 'base_seed': 33, 'n_realizations': 1, 'max_placements': 1,
        'practices': [{'cps': 340, 'weight': 1,
                       'cost_components': [{'unit': 'usd/project', 'statistics': {'value': 123}}]}],
        'parcels': [{'pid': '1', 'area_ha': .81, 'perim_m': 360., 'weight': 1, 'eligible_cps': [340]}],
    }), encoding='utf-8')
    inventory_dir = tmp_path / 'inventories'
    generate_inventories(strategy, inventory_dir)
    evaluation = tmp_path / 'evaluation.yaml'
    evaluation.write_text(yaml.safe_dump({
        'schema_version': 1, 'evaluation_base_seed': 123, 'diagnostics': True,
        'factory': 'basin_bmp_sim.science.annual.evaluator:create_evaluator',
        'input_files': {'model_config': str(model)}, 'parameters': {'feedlot_practice_codes': [340]},
        'metrics': [{'name': f'{p}_export', 'unit': 'kg/yr', 'spatial_support': 'outlet',
                     'location_ids': ['A'], 'temporal_support': 'annual', 'paired_baseline': True}
                    for p in cfg['pollutants']],
    }), encoding='utf-8')
    out = tmp_path / 'evaluated'
    manifest = stream_ensemble(inventory_dir, evaluation, out, source_kind='inventory', retention='detailed', workers=2)
    assert json.loads(manifest.read_text())['status'] == 'complete'
    result = list(iter_retained_evaluations(out))[0]
    assert result['total_cost_usd'] == 123.
    assert 'animal_operations' in json.loads(manifest.read_text())['provenance']['assets']
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
    stream = tmp_path / 'stream'
    stream_ensemble(strategy, evaluation, stream, retention='detailed')
    assert list(iter_retained_evaluations(stream)) == [result]
    with pytest.raises(ValueError, match='overlap'):
        stream_ensemble(strategy, evaluation, cfg['bmp_efficiency'], retention='detailed')
    efficiency = Path(cfg['bmp_efficiency'])
    efficiency.write_bytes(efficiency.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='differ'):
        stream_ensemble(strategy, evaluation, stream, retention='detailed', resume=True)

    assert result['values']['TN_export']['A']['baseline'] > 0
