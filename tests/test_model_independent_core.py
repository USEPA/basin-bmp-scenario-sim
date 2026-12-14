"""The independent workflows run without the bundled scientific stack."""
import os
from pathlib import Path
import subprocess
import sys

import basin_bmp_sim


def test_generate_and_evaluate_without_native_dependencies(tmp_path):
    """Verify generate and evaluate without native dependencies.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    code = '''
import importlib.abc
import json
from pathlib import Path
import sys

blocked = {'geopandas', 'shapely', 'pyproj', 'joblib', 'matplotlib', 'pyarrow',
           'python_calamine', 'xlsxwriter', 'requests', 'rasterio', 'pyogrio',
           'fiona', 'bmipy'}
# Some Python site hooks preload optional packages. Purge them before the
# finder blocks imports, without affecting the parent pytest process.
# Keep absent modules out of sys.modules: compiled dependency checks can
# mistake None placeholders for imported modules.
for name in list(sys.modules):
    if name.split('.')[0] in blocked:
        del sys.modules[name]
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            # pandas may probe optional packages and catch ImportError.
            raise ModuleNotFoundError(fullname, name=fullname)
        if fullname.startswith(('basin_bmp_sim.science', 'basin_bmp_sim.config.annual',
                                'basin_bmp_sim.execution.annual')):
            raise AssertionError('Unexpected native import: ' + fullname)
sys.meta_path.insert(0, BlockNative())
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.execution.study import run_study
from basin_bmp_sim.domain.inventory import validate_inventory
import yaml
root = Path(sys.argv[1])
s = root / 'strategy.yaml'
s.write_text(yaml.safe_dump({'schema_version': 1, 'base_seed': 9, 'n_realizations': 2,
    'max_placements': 1, 'practices': [{'cps': 8001, 'weight': 1, 'design_family': 'infield'}],
    'parcels': [{'pid': 'a', 'area_ha': 2, 'perim_m': 100, 'weight': 1, 'eligible_cps': [8001]}]}))
e = root / 'evaluation.yaml'
e.write_text(yaml.safe_dump({'schema_version': 1, 'evaluation_base_seed': 99,
    'factory': 'reference_backend.inventory_demo:create_evaluator',
    'parameters': {'parcel_area_ha': {'a': 2}, 'baseline_recharge_mm': 100, 'increment_mm': 10},
    'metrics': [{'name': 'recharge_volume', 'unit': 'm3', 'spatial_support': 'study_area',
                 'location_ids': ['basin'], 'temporal_support': 'illustrative year', 'paired_baseline': True},
                {'name': 'treated_area_proxy', 'unit': 'ha', 'spatial_support': 'parcel',
                 'location_ids': ['a'], 'temporal_support': 'implementation snapshot'}]}))
import sqlite3
from contextlib import closing
cfg = yaml.safe_load(s.read_text())
with closing(sqlite3.connect(root / 'landscape.gpkg')) as db:
    db.executescript("CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT);"
                     "CREATE TABLE parcels(pid TEXT, area_ha REAL, perim_m REAL);"
                     "INSERT INTO parcels VALUES ('a', 2, 100);")
    db.commit()
cfg.pop('parcels')
(root / 'cost.csv').write_text('cps,cost_component,unit,value\\n8001,installation,USD/project,5\\n')
cfg['cost_table'] = 'cost.csv'
cfg['parcel_source'] = {'path': 'landscape.gpkg', 'default_eligible_cps': [8001]}
s.write_text(yaml.safe_dump(cfg))
generate_inventories(s, root / 'inventories', gis_tables=True)
validate_inventory(json.loads((root / 'inventories/inventory_1.json').read_text()))
manifest = stream_ensemble(root / 'inventories', e, root / 'evaluations', source_kind='inventory', retention='detailed')
assert json.loads(manifest.read_text())['status'] == 'complete'
a = root / 'analysis.yaml'
a.write_text(yaml.safe_dump({'schema_version': 1, 'strategies': [{'name': 'one', 'results_dir': 'evaluations'}]}))
report = analyze_strategies(a, root / 'report.json')
assert json.loads(report.read_text())['strategies'][0]['evaluated_implementation']['n_inventories'] == 2
streamed = stream_ensemble(s, e, root / 'streamed', retention='summary')
assert json.loads(streamed.read_text())['completed_evaluations'] == 2
study = root / 'study.yaml'
study.write_text(yaml.safe_dump({'schema_version': 1, 'evaluation': 'evaluation.yaml',
    'strategies': [{'name': 'one', 'strategy': 'strategy.yaml'}], 'execution': {'retention': 'summary'}}))
assert json.loads(run_study(study, root / 'study_output').read_text())['status'] == 'complete'
assert all(sys.modules.get(name) is None for name in blocked)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(basin_bmp_sim.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], env=env, check=True)
