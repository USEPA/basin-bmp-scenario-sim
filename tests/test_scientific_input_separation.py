"""Fixed physical inventories require scientific inputs, not strategy data."""
import copy
import logging

import numpy as np
import pandas as pd
import pytest
import yaml

from basin_bmp_sim.common.table_normalization import concat_input_rows
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config
from basin_bmp_sim.science.annual.evaluator import create_evaluator
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from test_input_scopes import inputs, write_tables, plet_domain_tables, Logger


@pytest.mark.parametrize('mode', ['statistical', 'plet_rusle'])
def test_science_ignores_unrelated_tables_and_rejects_physical_settings(inputs, tmp_path, mode):
    """Scientific assets may contain unrelated tables; physical settings are not scientific configuration.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    mode : str
        Scientific or execution mode selected for this test case.
    """
    cfg, paths, _, _ = inputs
    cfg.pop('huc_parameters')
    cfg['load_generation'] = {'mode': mode}
    write_tables(paths['domain'], input_pollutant_load_rate=[{'pollutant': 'TN', 'value': 15.}],
                 **plet_domain_tables())
    clean = tmp_path / 'clean.yaml'
    clean.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    assets = {key: cfg[key] for key in ('domain', 'parcels', 'outlets', 'bmp_efficiency')}
    evaluator = create_evaluator({}, {**assets, 'model_config': str(clean)})
    inv = BMPStrategy({
        'schema_version': 1, 'base_seed': 33, 'n_realizations': 1,
        'max_placements': 1, 'practices': [{'cps': 340, 'weight': 1}],
        'parcels': [{'pid': '1', 'area_ha': .81, 'perim_m': 360., 'weight': 1,
                     'eligible_cps': [340]}],
    }).generate(1, 33)
    expected = evaluator(inv, np.random.default_rng(42))
    # Both parcel and scoped strategy tables are invalid, but the scientific
    # tables and physical landscape remain valid.
    write_tables(paths['parcels'], input_selection_weight=[{'pid': 9999, 'value': -1}])
    write_tables(paths['domain'], input_selection_weight=[{'value': -2}])
    result = create_evaluator({}, {**assets, 'model_config': str(clean)})(inv, np.random.default_rng(42))
    assert result == expected
    data = load_and_validate_all(copy.deepcopy(cfg), Logger())
    prepared = PreparedAnnualInputs.from_loaded(normalize_config(cfg), data, logging.getLogger(__name__))
    assert len(prepared.parcel_ids) == 5
    assert not hasattr(prepared, 'parcel_selection_ids')
    assert not hasattr(prepared, 'bmp_selection_probs')
    assert 'bmp_cost' not in data and 'bmp_selection_table' not in data
    cfg['bmp_cost'] = 'missing_cost.csv'
    dirty = tmp_path / 'dirty.yaml'
    dirty.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='bmp_cost'):
        create_evaluator({}, {**assets, 'model_config': str(dirty)})


def test_sparse_input_concat_preserves_nullable_columns_and_rows():
    """Verify sparse input concat preserves nullable columns and rows."""
    a = pd.DataFrame({'pid': pd.array([1], dtype='Int64'), 'value': [1.5],
                      'mean': [np.nan], 'parameter': ['x']})
    b = pd.DataFrame({'pid': [pd.NA], 'value': [pd.NA], 'mean': [2.], 'parameter': ['y']})
    with __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('error', FutureWarning)
        joined = concat_input_rows([a, b])
    assert list(joined.columns) == list(a.columns)
    assert str(joined.pid.dtype) == 'Int64'
    assert joined.value.dtype == np.dtype('float64')
    assert joined['mean'].dtype == np.dtype('float64')
    assert joined.parameter.tolist() == ['x', 'y']
    assert pd.isna(joined.iloc[1].pid) and pd.isna(joined.iloc[1].value)
    assert joined.iloc[1]['mean'] == 2.
