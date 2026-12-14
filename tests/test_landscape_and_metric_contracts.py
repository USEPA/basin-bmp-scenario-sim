"""Scientific and physical boundary validation using temporary fixtures."""
import logging

import numpy as np
import pytest
import yaml

from basin_bmp_sim.common.io import read_config, _UniqueConfigLoader
from basin_bmp_sim.config.annual.settings import normalize_config
from basin_bmp_sim.domain.inventory import validate_inventory
from basin_bmp_sim.domain.landscape import landscape_fingerprint
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.execution.evaluation import evaluate_inventory
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from annual_input_fixtures import science_inputs
from annual_case_fixtures import _case
from test_annual_inventory_evaluator import _inventory


@pytest.mark.parametrize('key,value', [('unit','tonnes/day'), ('spatial_support','parcel'),
                                      ('temporal_support','daily'), ('paired_baseline',False),
                                      ('location_ids',['other'])])
def test_evaluator_declared_semantics_checked_before_science(key, value):
    """Verify evaluator declared semantics checked before science.

    Parameters
    ----------
    key : str
        Mapping key or field selected by the test case.
    value : bool or list or str
        Candidate value supplied to the behavior under test.
    """
    declared = [{'name':'TN_export', 'unit':'kg/yr', 'spatial_support':'outlet',
                 'location_ids':['O1'], 'temporal_support':'annual', 'paired_baseline':True}]
    def evaluate(inv, rng):
        """Evaluate the synthetic inventory response for this regression.

        Parameters
        ----------
        inv : object
            Inv supplied by the fixture or patched caller.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.
        """
        raise AssertionError('Scientific model must not run with incompatible semantics')
    evaluate.metric_specs = declared
    requested = [dict(declared[0], **{key:value})]
    with pytest.raises(ValueError, match=f'incompatible {key}'):
        evaluate_inventory(_inventory((340,)), evaluate, parse_metrics(requested), 1)


@pytest.mark.parametrize('field', ['linear_length_m', 'buffer_area_ha', 'cost_quantity_ha'])
def test_zero_dimension_grassed_design_rejected(field):
    """Verify zero dimension grassed design rejected.

    Parameters
    ----------
    field : str
        Input field whose value or validation is being exercised.
    """
    inventory = _inventory((412,))
    design = inventory['placements'][0]['design']
    if field == 'cost_quantity_ha':
        design[field] = 0
    else:
        design['metadata'][field] = 0
        if field == 'buffer_area_ha':
            design['cost_quantity_ha'] = 0
    with pytest.raises(ValueError, match='positive length and area'):
        validate_inventory(inventory)


def test_complete_landscape_hash_prevents_hidden_geometry_change(tmp_path, monkeypatch):
    """Verify complete landscape hash prevents hidden geometry change.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    from unittest.mock import Mock
    from basin_bmp_sim.science.annual import inputs as annual_inputs

    shared, cfg, _ = _case('statistical_multi')
    ids = ['P1']
    strategy = BMPStrategy({'schema_version':1, 'base_seed':1, 'n_realizations':1,
        'max_placements':1, 'complete_landscape':True, 'practices':[{'cps':340,'weight':1}],
        'parcels':[{'pid':'P1','area_ha':1.,'perim_m':100.,'weight':1,
                    'eligible_cps':[340],'downstream_pid':None}]})
    inventory = strategy.generate(1, 1)
    logger = logging.getLogger(__name__)
    fingerprint = Mock(wraps=annual_inputs.fingerprint_upstream)
    monkeypatch.setattr(annual_inputs, 'fingerprint_upstream', fingerprint)
    prepared = science_inputs(shared)
    for seed in (1, 2):
        evaluate_annual_inventory(cfg, prepared, inventory, np.random.default_rng(seed), logger)
    assert fingerprint.call_count == 1
    shared['parcel_perim_m'] = np.array([101.])
    with pytest.raises(ValueError, match='landscape fingerprint'):
        evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(1), logger)
    assert fingerprint.call_count == 2
    assert strategy.landscape_sha256 == landscape_fingerprint(ids, [1], [100], {'P1':None})


def test_generic_yaml_preserves_case_distinct_keys_and_rejects_exact_duplicates(tmp_path):
    """Verify generic YAML preserves case distinct keys and rejects exact duplicates.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    raw = 'parameters:\n  parcel_area_ha:\n    A: 1\n    a: 2\n'
    path = tmp_path / 'config.yaml'
    path.write_text(raw)
    assert read_config(path)['parameters']['parcel_area_ha'] == {'A':1,'a':2}
    with pytest.raises(ValueError, match='Duplicate YAML'):
        yaml.load(raw + '    A: 3\n', Loader=_UniqueConfigLoader)
    for source in ('bmp_fail_rate: 0.1\nBMP_FAIL_RATE: 0.2\n',
                   'load_generation: {mode: statistical, MODE: plet_rusle}',
                   'manure_loading: {method: a, METHOD: b}'):
        with pytest.raises(ValueError, match='Duplicate configuration key'):
            normalize_config(yaml.load(source, Loader=_UniqueConfigLoader))


def test_fingerprint_includes_full_graph_and_is_order_independent():
    """Verify fingerprint includes full graph and is order independent."""
    graph = {'A':'B', 'B':None}
    digest = landscape_fingerprint(['A','B'], [1,2], [100,200], graph)
    assert digest == landscape_fingerprint(['B','A'], [2,1], [200,100], graph)
    assert digest != landscape_fingerprint(['A','B'], [1,2], [100,200], {'A':None,'B':None})
