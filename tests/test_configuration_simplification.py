"""Shared cost inputs, inline alternatives and discovered-asset safeguards."""
import json
from pathlib import Path

import pytest
import yaml

from basin_bmp_sim.execution import study, stream_inventory
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.config.evaluation import evaluation_input_paths
from basin_bmp_sim.config.evaluation import ANNUAL_EVALUATOR
from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.outputs.inventories import inventory_source
from basin_bmp_sim.config.strategy import resolve_strategy
from test_inventory_evaluation import strategy, config


def dump(path, obj):
    """Write a YAML fixture and return its path.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    obj : object
        Obj supplied by the fixture or patched caller.

    Returns
    -------
    pathlib.Path
        Constructed or selected ``path`` fixture value.
    """
    path.write_text(yaml.safe_dump(obj), encoding='utf-8')
    return path


def costs(tmp):
    """Write a cost CSV containing fixed and quantile-based components.

    Parameters
    ----------
    tmp : pathlib.Path
        Path used for the tmp fixture or test output.

    Returns
    -------
    pathlib.Path
        Constructed or selected ``path`` fixture value.
    """
    path = tmp / 'cost.csv'
    path.write_text('cps,cost_component,unit,value,min,p05,p50,p95,max\n'
                    '340,seed,USD/ha,,35,40,52,72,85\n'
                    '340,establishment,USD/project,25,,,,,\n', encoding='utf-8')
    return path


def test_csv_components_equivalent_and_provenance(tmp_path):
    """Verify CSV components equivalent and provenance.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    cost = costs(tmp_path)
    source = strategy()
    source['cost_table'] = cost.name
    resolved = resolve_strategy(source, tmp_path)
    assert resolved['practices'][0]['cost_components'] == [
        {'unit': 'usd/ha', 'statistics': dict(min=35., p5=40., p50=52., p95=72., max=85.)},
        {'unit': 'usd/project', 'statistics': {'value': 25.}}]
    a = tmp_path / 'a'; b = tmp_path / 'b'
    generate_inventories(dump(tmp_path / 'csv.yaml', source), a)
    generate_inventories(dump(tmp_path / 'inline.yaml', resolved), b)
    assert inventory_source(a)[1] == inventory_source(b)[1]
    manifest = json.loads((a / 'run_manifest.json').read_text())
    assert manifest['cost_source']['path'] == str(cost.resolve())
    assert yaml.safe_load((a / 'resolved_strategy.yaml').read_text()) == resolved
    with pytest.raises(ValueError, match='overlap'):
        generate_inventories(tmp_path / 'csv.yaml', cost)
    source['practices'][0]['cost_components'] = []
    with pytest.raises(ValueError, match='not both'):
        resolve_strategy(source, tmp_path)


def test_missing_csv_cost_is_unknown(tmp_path):
    """Verify missing CSV cost is unknown.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / 'cost.csv'
    path.write_text('cps,cost_component,unit,value\n329,installation,USD/project,10\n')
    cfg = dict(strategy(), cost_table=path.name)
    out = tmp_path / 'out'
    generate_inventories(dump(tmp_path / 'strategy.yaml', cfg), out)
    assert json.loads((out / 'inventory_1.json').read_text())['total_cost_usd'] is None
    cfg['budget_usd'] = 100
    with pytest.raises(ValueError, match='Budget requires'):
        generate_inventories(dump(tmp_path / 'budget.yaml', cfg), tmp_path / 'budget')


def test_inline_study_and_cost_source(tmp_path):
    """Verify inline study and cost source.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    cost = costs(tmp_path)
    defaults = strategy()
    defaults.pop('max_placements'); defaults.pop('practices')
    defaults['cost_table'] = cost.name
    ev = dump(tmp_path / 'evaluation.yaml', config())
    spec = dict(schema_version=1, evaluation=ev.name, strategy_defaults=defaults,
                strategies=[dict(name='one', max_placements=1, practices=[340]),
                            dict(name='two', max_placements=2, practices=[{'cps': 340, 'weight': 1}])])
    path = dump(tmp_path / 'study.yaml', spec)
    out = tmp_path / 'out'
    study.run_study(path, out)
    p = out / 'strategy_configs/one.yaml'
    expanded = yaml.safe_load(p.read_text())
    assert expanded['cost_table'] == str(cost.resolve())
    assert expanded['practices'] == [{'cps': 340, 'weight': 1}]
    assert expanded['max_placements'] == 1
    study.run_study(path, out, resume=True)
    cost.write_text(cost.read_text().replace('85','95'))
    with pytest.raises(ValueError, match='differ'):
        study.run_study(path, out, resume=True)
    p.write_text(p.read_text() + '\n# changed')
    with pytest.raises(ValueError, match='snapshot differs'):
        study.report_study(out)


def test_scientific_asset_discovery_is_explicit_and_protected(tmp_path):
    """Verify scientific asset discovery is explicit and protected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    domain = tmp_path / 'domain.gpkg'; domain.touch()
    excretion = tmp_path / 'excretion.csv'; excretion.touch()
    afo = tmp_path / 'afo.gpkg'; afo.touch()
    form = dump(tmp_path / 'formulation.yaml', {'domain': domain.name, 'animal_operations': afo.name,
                'manure_loading': {'method': 'mass_based', 'excretion_factors': excretion.name}})
    ev = {'factory': ANNUAL_EVALUATOR, 'input_files': {'model_config': form.name}}
    assets = evaluation_input_paths(ev, tmp_path)
    assert set(assets.values()) == {form, domain, excretion, afo}
    excretion.unlink()
    with pytest.raises(FileNotFoundError):
        evaluation_input_paths(ev, tmp_path)
    ev['factory'] = 'reference_backend.inventory_demo:create_evaluator'
    assert evaluation_input_paths(ev, tmp_path) == {'model_config': form}


def test_inline_gis_uniform_eligibility_expands_per_strategy(tmp_path):
    """Verify inline GIS uniform eligibility expands per strategy.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(tmp_path / 'parcels.gpkg')) as conn:
        conn.executescript('CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT);'
                           'CREATE TABLE parcels(pid TEXT, area_ha REAL, perim_m REAL);'
                           "INSERT INTO parcels VALUES ('a',2,100),('b',3,100);")
        conn.commit()
    ev = dump(tmp_path / 'evaluation.yaml', config())
    defaults = {'schema_version':1, 'base_seed':42, 'n_realizations':1,
                'parcel_source':{'path':'parcels.gpkg', 'default_eligible_cps':'selected_practices'}}
    cfg = {'schema_version':1, 'evaluation':ev.name, 'strategy_defaults':defaults,
           'strategies':[{'name':'cover', 'max_placements':1, 'practices':[340]},
                         {'name':'mixed', 'max_placements':1, 'practices':[340,329]}]}
    path = dump(tmp_path / 'study.yaml', cfg)
    _, _, plan, _, _ = prepare_study(path, tmp_path / 'out')
    for row, expected in zip(plan['strategies'], ([340], [340,329])):
        physical = yaml.safe_load(row['inline_strategy'])
        assert all(p['eligible_cps']==expected for p in resolve_strategy(physical, tmp_path)['parcels'])
