"""Verify saved physical sources without regeneration or identity reassignment."""
from contextlib import closing
from hashlib import sha256
import json
import pickle
import shutil
import sqlite3

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
from test_inventory_evaluation import config, strategy


def _configs(tmp_path, *, nested=False):
    """Write a small physical ensemble and its independent scientific definition.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory containing configurations and output roots.
    nested : bool, optional
        Whether to configure two parameter sets and two scientific replicates.

    Returns
    -------
    tuple of pathlib.Path and pathlib.Path
        Physical strategy and scientific evaluation YAML paths.
    """
    physical = strategy()
    physical['n_realizations'] = 5
    physical['practices'][0]['cost_components'] = [
        {'unit': 'usd/project', 'statistics': {'value': 123.5}},
    ]
    scientific = config()
    if nested:
        del scientific['parameters']['increment_mm']
        scientific['experiment'] = {
            'parameter_sets': 2, 'replicates': 2,
            'parameter_draws': {'increment_mm': {
                'classification': 'epistemic', 'distribution': 'uniform', 'low': 5, 'high': 15,
            }},
        }
    source, evaluation = tmp_path / 'strategy.yaml', tmp_path / 'evaluation.yaml'
    source.write_text(yaml.safe_dump(physical), encoding='utf-8')
    evaluation.write_text(yaml.safe_dump(scientific), encoding='utf-8')
    return source, evaluation


def _forbid_generation(*args, **kwargs):
    """Fail if a saved-source reader attempts to create a physical inventory.

    Parameters
    ----------
    *args : tuple
        Positional arguments supplied by an unexpected generator call.
    **kwargs : dict
        Keyword arguments supplied by an unexpected generator call.
    """
    raise AssertionError('Saved inventories must never be regenerated')


def _update_database_hash(root):
    """Rebind a fixture manifest after intentional edits to retained database rows.

    Parameters
    ----------
    root : pathlib.Path
        Completed streaming fixture whose checkpoint identity remains unchanged.
    """
    path = root / 'run_manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['database_sha256'] = sha256((root / 'stream.sqlite').read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest), encoding='utf-8')


def test_standalone_source_preserves_records_and_is_spawn_safe(tmp_path, monkeypatch):
    """Read exact saved identities after original configurations disappear.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated source and output directory supplied by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the generator with a failure sentinel after generation.
    """
    strategy_path, evaluation = _configs(tmp_path)
    output = tmp_path / 'inventories'
    generate_inventories(strategy_path, output, gis_tables=True)
    expected = json.loads((output / 'inventory_3.json').read_bytes())
    digest = sha256((output / 'inventory_3.json').read_bytes()).hexdigest()
    strategy_path.unlink()
    evaluation.unlink()
    monkeypatch.setattr(BMPStrategy, 'generate', _forbid_generation)
    source = pickle.loads(pickle.dumps(load_inventory_source(output)))
    assert source.ids == (1, 2, 3, 4, 5)
    assert source.select_ids([5, 3]) == (3, 5)
    assert source.read_inventory(3) == (expected, digest)
    assert expected['total_cost_usd'] == 123.5
    assert source.check_unchanged()
    returned, _ = source.read_inventory(3)
    returned['placements'].clear()
    assert source.read_inventory(3) == (expected, digest)
    (output / 'placements.csv').write_text('changed', encoding='utf-8')
    assert not source.check_unchanged()
    with pytest.raises(ValueError, match='changed during verification'):
        load_inventory_source(output)


@pytest.mark.parametrize('requested', [[], [1, 1], [False], [6], [1.0]])
def test_saved_source_rejects_invalid_or_missing_selected_ids(tmp_path, requested):
    """Reject selections that could silently repeat, renumber or omit records.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory supplied by pytest.
    requested : list
        Empty, duplicate, invalid or unavailable inventory selection.
    """
    strategy_path, _ = _configs(tmp_path)
    output = tmp_path / 'inventories'
    generate_inventories(strategy_path, output)
    with pytest.raises(ValueError):
        load_inventory_source(output).select_ids(requested)


@pytest.mark.parametrize('retention', ['compact', 'summary', 'detailed'])
def test_streaming_source_preserves_sparse_original_ids_and_digests(tmp_path, monkeypatch, retention):
    """Reuse retained records in original ID space across all detail-capable modes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated configuration and completed streaming directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture forbidding regeneration while reopening retained inventories.
    retention : str
        Retention policy with either selected details or a sparse detailed grid.
    """
    strategy_path, evaluation = _configs(tmp_path, nested=True)
    if retention == 'detailed':
        scientific = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
        scientific['experiment']['inventory_ids'] = [2, 5]
        evaluation.write_text(yaml.safe_dump(scientific), encoding='utf-8')
    output = tmp_path / 'stream'
    stream_ensemble(strategy_path, evaluation, output, retention=retention, detail_ids=[2, 5])
    expected = {row['realization_id']: row for row in iter_retained_evaluations(output)}
    strategy_path.unlink()
    evaluation.unlink()
    monkeypatch.setattr(BMPStrategy, 'generate', _forbid_generation)
    source = pickle.loads(pickle.dumps(load_inventory_source(output)))
    assert source.ids == (2, 5)
    for identifier in source.ids:
        inventory, digest = source.read_inventory(identifier)
        assert inventory['realization_id'] == identifier
        assert inventory['seed'] == expected[identifier]['inventory_seed']
        assert inventory['total_cost_usd'] == expected[identifier]['total_cost_usd']
        assert digest == expected[identifier]['inventory_sha256']
    assert source.check_unchanged()
    with pytest.raises(ValueError, match='not retained'):
        source.select_ids([1])


def test_streaming_source_preserves_recorded_cross_platform_digest(tmp_path):
    """Use the original CRLF inventory digest despite canonical SQLite serialization.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated source and streaming fixture directory.
    """
    strategy_path, evaluation = _configs(tmp_path)
    standalone, output = tmp_path / 'inventories', tmp_path / 'stream'
    generate_inventories(strategy_path, standalone)
    stream_ensemble(strategy_path, evaluation, output, retention='detailed')
    original = json.loads((standalone / 'inventory_2.json').read_bytes())
    crlf = (json.dumps(original, indent=2, allow_nan=False) + '\n').replace('\n', '\r\n').encode('utf-8')
    expected = sha256(crlf).hexdigest()
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        row = json.loads(database.execute('SELECT payload FROM evaluations WHERE inventory_id=2').fetchone()[0])
        row['inventory_sha256'] = expected
        database.execute('UPDATE evaluations SET payload=? WHERE inventory_id=2', (json.dumps(row),))
        database.commit()
    _update_database_hash(output)
    inventory, digest = load_inventory_source(output).read_inventory(2)
    assert inventory == original
    assert digest == expected
    assert digest != sha256((json.dumps(inventory, indent=2) + '\n').encode('utf-8')).hexdigest()


@pytest.mark.parametrize('damage', ['missing_digest', 'different_digest', 'wrong_seed', 'missing_replicate'])
def test_streaming_source_rejects_inconsistent_evaluation_identity(tmp_path, damage):
    """Validate physical identity and complete replicate coverage beyond file hashes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed streaming fixture directory.
    damage : str
        Retained-envelope defect introduced while updating the enclosing DB hash.
    """
    strategy_path, evaluation = _configs(tmp_path, nested=True)
    output = tmp_path / 'stream'
    stream_ensemble(strategy_path, evaluation, output, retention='detailed')
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        if damage == 'missing_replicate':
            database.execute('DELETE FROM evaluations WHERE inventory_id=2 AND parameter_set_id=1 AND replicate_id=1')
        else:
            row = json.loads(database.execute(
                'SELECT payload FROM evaluations WHERE inventory_id=2 AND parameter_set_id=1 AND replicate_id=1',
            ).fetchone()[0])
            if damage == 'missing_digest':
                del row['inventory_sha256']
            elif damage == 'different_digest':
                row['inventory_sha256'] = '0' * 64
            else:
                row['inventory_seed'] += 1
            database.execute(
                'UPDATE evaluations SET payload=? WHERE inventory_id=2 AND parameter_set_id=1 AND replicate_id=1',
                (json.dumps(row),),
            )
        database.commit()
    _update_database_hash(output)
    with pytest.raises(ValueError, match='digest|identity|inventory_sha256|coverage'):
        load_inventory_source(output)


def test_streaming_source_rejects_no_physical_records_and_detects_later_changes(tmp_path):
    """Reject summary-only input and guard payload bytes throughout reuse.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated source directories for summary and detailed streaming runs.
    """
    strategy_path, evaluation = _configs(tmp_path)
    summary, output = tmp_path / 'summary', tmp_path / 'detailed'
    stream_ensemble(strategy_path, evaluation, summary, retention='summary')
    with pytest.raises(ValueError, match='no physical inventories'):
        load_inventory_source(summary)
    stream_ensemble(strategy_path, evaluation, output, retention='detailed')
    source = load_inventory_source(output)
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        database.execute("UPDATE inventories SET payload=payload || ' ' WHERE inventory_id=1")
        database.commit()
    assert not source.check_unchanged()
    with pytest.raises(ValueError, match='payload changed'):
        source.read_inventory(1)


def test_standalone_source_uses_resolved_snapshot_after_external_costs_removed(tmp_path):
    """Reopen relocated inventories without their historical physical cost inputs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated configuration, external cost table and copied ensemble directory.
    """
    strategy_path, _ = _configs(tmp_path)
    physical = yaml.safe_load(strategy_path.read_text(encoding='utf-8'))
    del physical['practices'][0]['cost_components']
    physical['cost_table'] = 'costs.csv'
    costs = tmp_path / 'costs.csv'
    costs.write_text('cps,cost_component,unit,value\n340,installation,usd/project,321\n', encoding='utf-8')
    strategy_path.write_text(yaml.safe_dump(physical), encoding='utf-8')
    output, relocated = tmp_path / 'original', tmp_path / 'relocated'
    generate_inventories(strategy_path, output)
    shutil.copytree(output, relocated)
    shutil.rmtree(output)
    costs.unlink()
    strategy_path.unlink()
    source = load_inventory_source(relocated)
    assert 'cost_table' not in source.resolved_strategy
    assert source.read_inventory(1)[0]['total_cost_usd'] == 321.0
    assert source.check_unchanged()


@pytest.mark.parametrize('damage', ['unknown_host', 'unknown_cps', 'wrong_area', 'incomplete'])
def test_standalone_source_rejects_invalid_physical_payloads(tmp_path, damage):
    """Check completed physical records against their immutable domain snapshot.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated standalone inventory source directory.
    damage : str
        Invalid identity or design introduced with a correspondingly updated hash.
    """
    strategy_path, _ = _configs(tmp_path)
    output = tmp_path / 'inventories'
    generate_inventories(strategy_path, output)
    manifest_path, record_path = output / 'run_manifest.json', output / 'inventory_1.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if damage == 'incomplete':
        manifest['status'] = 'incomplete'
    else:
        inventory = json.loads(record_path.read_text(encoding='utf-8'))
        placement = inventory['placements'][0]
        if damage == 'unknown_host':
            placement['pid'] = placement['design']['treated'][0]['pid'] = 'absent'
        elif damage == 'unknown_cps':
            placement['cps'] = 9999
        else:
            placement['design']['cost_quantity_ha'] *= 2
        record_path.write_text(json.dumps(inventory), encoding='utf-8')
        manifest['inventory_sha256'][record_path.name] = sha256(record_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='unknown|host area|complete'):
        load_inventory_source(output)


@pytest.mark.parametrize('family', ['grassed', 'wetland', 'feature'])
def test_saved_sources_preserve_non_infield_physical_designs(tmp_path, family):
    """Validate existing waterway, wetland and feature records without redesigning them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated strategy and saved inventory directory supplied by pytest.
    family : str
        Physical design family whose dimensions and treatment scope are retained.
    """
    physical = strategy()
    physical['n_realizations'] = 2
    physical['complete_landscape'] = True
    cps = {'grassed': 412, 'wetland': 656, 'feature': 313}[family]
    physical['practices'] = [{'cps': cps, 'weight': 1, 'design_family': family}]
    physical['parcels'] = [
        {'pid': 'host', 'area_ha': .1, 'perim_m': 100, 'weight': 1,
         'eligible_cps': [] if family == 'feature' else [cps], 'downstream_pid': None},
        {'pid': 'upstream', 'area_ha': 100, 'perim_m': 1000, 'weight': 0,
         'eligible_cps': [], 'downstream_pid': 'host'},
    ]
    if family == 'feature':
        physical['features'] = [
            {'feature_id': 'facility', 'pid': 'host', 'weight': 1,
             'area_ha': .05, 'length_m': 12, 'eligible_cps': [cps]},
        ]
    strategy_path = tmp_path / 'strategy.yaml'
    strategy_path.write_text(yaml.safe_dump(physical), encoding='utf-8')
    output = tmp_path / 'inventories'
    generate_inventories(strategy_path, output)
    source = load_inventory_source(output)
    for identifier in source.ids:
        inventory, digest = source.read_inventory(identifier)
        original = (output / f'inventory_{identifier}.json').read_bytes()
        assert inventory == json.loads(original)
        assert digest == sha256(original).hexdigest()
        assert inventory['placements'][0]['design']['family'] == family
