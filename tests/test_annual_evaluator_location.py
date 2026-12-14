"""Canonical annual evaluator discovery stays separate from scientific execution."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

import basin_bmp_sim
from basin_bmp_sim.config.evaluation import ANNUAL_EVALUATOR
from basin_bmp_sim.config.evaluation import evaluation_input_paths
from test_input_scopes import inputs, plet_domain_tables, write_tables


def test_annual_discovery_keeps_explicit_asset_labels(tmp_path):
    """Verify annual discovery keeps explicit asset labels.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    domain = tmp_path / 'domain.gpkg'
    domain.touch()
    afo = tmp_path / 'afo.gpkg'
    afo.touch()
    factors = tmp_path / 'excretion.csv'
    factors.touch()
    form = tmp_path / 'formulation.yaml'
    form.write_text(yaml.safe_dump({
        'domain': domain.name,
        'animal_operations': afo.name,
        'manure_loading': {'method': 'mass_based', 'excretion_factors': factors.name},
        'bmp_cost': 'absent_physical_cost.csv',
        'bmp_sel': 'absent_physical_selection.csv',
    }), encoding='utf-8')
    expected = {'model_config': form, 'explicit_domain': domain,
                'animal_operations': afo, 'manure_loading.excretion_factors': factors}
    config = {'factory': ANNUAL_EVALUATOR,
              'input_files': {'model_config': form.name, 'explicit_domain': domain.name}}
    assert evaluation_input_paths(config, tmp_path) == expected
    factors.unlink()
    with pytest.raises(FileNotFoundError):
        evaluation_input_paths(config, tmp_path)


def test_discovery_does_not_load_science_or_execute_unknown_factory(tmp_path):
    """Input discovery reads configuration without preparing scientific models.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    code = '''
import importlib.abc
from pathlib import Path
import sys
import yaml

class BlockScientificExecution(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('basin_bmp_sim.science', 'basin_bmp_sim.execution.annual')):
            raise AssertionError('Discovery imported scientific execution: ' + fullname)
        if fullname == 'untrusted_discovery_probe':
            raise AssertionError('Discovery imported an arbitrary evaluator')

sys.meta_path.insert(0, BlockScientificExecution())
from basin_bmp_sim.config.evaluation import ANNUAL_EVALUATOR, evaluation_input_paths
from basin_bmp_sim.config.annual.assets import scientific_input_references
root = Path(sys.argv[1])
domain = root / 'domain.gpkg'; domain.touch()
afo = root / 'afo.gpkg'; afo.touch()
form = root / 'formulation.yaml'
cfg = {'domain': domain.name, 'animal_operations': afo.name,
       'manure_loading': {'method': 'mass_based'}}
form.write_text(yaml.safe_dump(cfg), encoding='utf-8')
assert set(evaluation_input_paths(
    {'factory': ANNUAL_EVALUATOR, 'input_files': {'model_config': form.name}}, root
).values()) == {form, domain, afo}
references = dict(scientific_input_references(cfg, root))
assert references['bundled_afo_excretion_factors'].is_file()
assert evaluation_input_paths(
    {'factory': 'untrusted_discovery_probe:create_evaluator',
     'input_files': {'model_config': form.name}}, root
) == {'model_config': form}
'''
    env = dict(os.environ, PYTHONPATH=str(Path(basin_bmp_sim.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], env=env, check=True)


@pytest.mark.parametrize('mode', ['statistical', 'plet_rusle'])
def test_canonical_factory_repeats_evaluations(inputs, tmp_path, mode):
    """The same prepared inventories and seed reproduce the annual science.

    Parameters
    ----------
    inputs : object
        Prepared scientific or physical input fixture used by this regression.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    mode : str
        Scientific or execution mode selected for this test case.
    """
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
    from basin_bmp_sim.execution.generate_inventory import generate_inventories

    cfg, paths, _, _ = inputs
    cfg.pop('huc_parameters')
    write_tables(paths['domain'],
                 input_pollutant_load_rate=[{'pollutant': 'TN', 'mean': 15., 'sd': 2.}],
                 **plet_domain_tables())
    cfg['load_generation'] = {'mode': mode}
    formulation = tmp_path / 'formulation.yaml'
    formulation.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    strategy = tmp_path / 'strategy.yaml'
    strategy.write_text(yaml.safe_dump({
        'schema_version': 1, 'base_seed': 33, 'n_realizations': 2, 'max_placements': 1,
        'practices': [{'cps': 340, 'weight': 1}],
        'parcel_source': {'path': str(paths['parcels']), 'domain_path': str(paths['domain']),
                          'downstream_table': 'parcel_down', 'default_eligible_cps': [340]},
    }), encoding='utf-8')
    inventory_dir = tmp_path / 'inventories'
    generate_inventories(strategy, inventory_dir)
    spec = {
        'schema_version': 1, 'evaluation_base_seed': 123,
        'input_files': {'model_config': str(formulation)},
        'metrics': [{'name': 'TN_export', 'unit': 'kg/yr', 'spatial_support': 'outlet',
                     'location_ids': ['A'], 'temporal_support': 'annual', 'paired_baseline': True}],
    }
    outputs = []
    for index in range(2):
        evaluation = tmp_path / f'evaluation_{index}.yaml'
        evaluation.write_text(yaml.safe_dump({**spec, 'factory': ANNUAL_EVALUATOR}), encoding='utf-8')
        out = tmp_path / f'evaluated_{index}'
        manifest_path = stream_ensemble(inventory_dir, evaluation, out,
                                        source_kind='inventory', retention='detailed')
        manifest = json.loads(manifest_path.read_text())
        assert manifest['status'] == 'complete'
        rows = list(iter_retained_evaluations(out))
        assert [row['realization_id'] for row in rows] == [1, 2]
        outputs.append((manifest['provenance']['assets'], rows,
                        json.loads((out / 'summary.json').read_text())['metrics']))
    assert outputs[0] == outputs[1]
