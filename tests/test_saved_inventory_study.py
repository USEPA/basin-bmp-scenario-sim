"""Study and verification operations preserve saved physical inventory sources."""
from contextlib import closing
import json
import shutil
import sqlite3

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.config.study import check_study_inputs, prepare_study
from basin_bmp_sim.execution import stream_inventory, study
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.outputs.inventory_sources import load_inventory_source
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations, iter_retained_inventories
from basin_bmp_sim.verification.acceptance import accept_study
from basin_bmp_sim.verification.portability import verify_portability
from basin_bmp_sim.verification.release_evidence import source_identity
from basin_bmp_sim.verification.study_inputs import prepare_verification_study
from test_streaming_ensemble import _write


def _saved_study(root, *, source_kind='standalone', external=False):
    """Create a relative-path study over standalone or partly retained inventories.

    Parameters
    ----------
    root : pathlib.Path
        New directory containing generation inputs, saved source and study YAML.
    source_kind : {'standalone', 'streaming'}, optional
        Source layout; streaming retains only original inventory IDs 2 and 5.
    external : bool, optional
        Whether generation uses a parcel database and cost CSV that are removed
        before the saved-source study is prepared.

    Returns
    -------
    tuple of pathlib.Path
        Study YAML, saved inventory directory and evaluation YAML, respectively.
    """
    generation = root / 'generation'
    generation.mkdir(parents=True)
    strategy_path, evaluation_path, _ = _write(generation)
    if external:
        physical = yaml.safe_load(strategy_path.read_text(encoding='utf-8'))
        del physical['parcels']
        del physical['practices'][0]['cost_components']
        physical['parcel_source'] = {'path': 'landscape.gpkg', 'default_eligible_cps': [340]}
        physical['cost_table'] = 'costs.csv'
        with closing(sqlite3.connect(generation / 'landscape.gpkg')) as database:
            database.executescript('''
                CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT);
                CREATE TABLE parcels(pid TEXT, area_ha REAL, perim_m REAL);
                INSERT INTO parcels VALUES ('a', 2, 400), ('b', 3, 400);
            ''')
            database.commit()
        (generation / 'costs.csv').write_text('cps,cost_component,unit,value\n340,installation,USD/project,100\n', encoding='utf-8')
        strategy_path.write_text(yaml.safe_dump(physical), encoding='utf-8')
    saved = root / 'saved'
    if source_kind == 'standalone':
        generate_inventories(strategy_path, saved)
    else:
        stream_inventory.stream_ensemble(strategy_path, evaluation_path, saved,
                                         retention='compact', detail_ids=[2, 5], batch_size=2)
    if external:
        (generation / 'landscape.gpkg').unlink()
        (generation / 'costs.csv').unlink()
        strategy_path.unlink()
    folder = root / 'study'
    folder.mkdir()
    configuration = {
        'schema_version': 1, 'evaluation': '../generation/evaluation.yaml',
        'strategies': [{'name': 'saved', 'inventory_source': '../saved'}],
        'execution': {'retention': 'detailed', 'batch_size': 2, 'quantile_sample_size': 20},
        'plots': {'kinds': ['distribution'], 'metric': 'recharge_volume', 'location': 'basin'},
    }
    path = folder / 'study.yaml'
    path.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    return path, saved, evaluation_path


@pytest.mark.parametrize('source_kind', ['standalone', 'streaming'])
def test_saved_study_relative_paths_resume_and_reporting_without_generation_inputs(tmp_path, source_kind):
    """Reuse exact saved records, then report without either original source tree.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    source_kind : str
        Completed source layout under test.
    """
    pytest.importorskip('matplotlib')
    configuration, saved, evaluation = _saved_study(tmp_path / 'inputs', source_kind=source_kind, external=True)
    source = load_inventory_source(saved)
    original = [source.read_inventory(i)[0] for i in source.ids]
    assert source.ids == (tuple(range(1, 8)) if source_kind == 'standalone' else (2, 5))
    out = tmp_path / 'output'
    _, _, plan, _, _ = prepare_study(configuration, out)
    assert plan['strategies'][0]['inventory_source'] == str(saved.resolve())
    assert plan['strategies'][0]['inventory_ids'] == list(source.ids)
    manifest_path = study.run_study(configuration, out)
    run = out / 'runs' / 'saved'
    assert list(iter_retained_inventories(run)) == original
    rows = list(iter_retained_evaluations(run))
    assert [row['realization_id'] for row in rows] == list(source.ids)
    assert [row['inventory_sha256'] for row in rows] == [source.inventory_digests[i] for i in source.ids]
    assert json.loads((run / 'summary.json').read_bytes())['n_inventories'] == len(source.ids)
    assert study.run_study(configuration, out, resume=True) == manifest_path
    shutil.rmtree(saved)
    evaluation.unlink()
    configuration.unlink()
    report_path = study.report_study(out)
    assert json.loads(report_path.read_bytes())['status'] == 'complete'
    report = json.loads((report_path.parent / 'decision_report.json').read_bytes())
    assert report['strategies'][0]['decisions']['n_evaluations'] == len(source.ids)
    assert json.loads((report_path.parent / 'figures' / 'plot_index.json').read_bytes())['plots']


@pytest.mark.parametrize('output_suffix', ['', 'new_study'])
def test_saved_study_protects_source_directory(tmp_path, output_suffix):
    """Reject outputs equal to or beneath the saved inventory source.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    output_suffix : str
        Empty suffix for the source itself or a prospective child directory.
    """
    configuration, saved, _ = _saved_study(tmp_path / 'inputs')
    before = load_inventory_source(saved).identity
    with pytest.raises(ValueError, match='overlap|input|protected'):
        study.run_study(configuration, saved / output_suffix)
    assert load_inventory_source(saved).identity == before
    assert not (saved / 'study_manifest.json').exists()
    assert not (saved / 'new_study').exists()


def test_study_rechecks_saved_source_before_publishing_completion(tmp_path, monkeypatch):
    """Detect a changed saved record after its child run finishes successfully.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the child runner with a source-mutating wrapper.
    """
    configuration, saved, _ = _saved_study(tmp_path / 'inputs')
    original = stream_inventory.stream_ensemble

    def run_then_change_source(*args, **kwargs):
        """Complete the child evaluation and alter an input record afterward.

        Parameters
        ----------
        *args : object
            Positional arguments forwarded unchanged to the streaming runner.
        **kwargs : object
            Keyword options forwarded unchanged to the streaming runner.

        Returns
        -------
        pathlib.Path
            Completed child-run manifest returned by the streaming runner.
        """
        result = original(*args, **kwargs)
        inventory = next(saved.glob('inventory_*.json'))
        inventory.write_bytes(inventory.read_bytes() + b'\n')
        return result

    monkeypatch.setattr(stream_inventory, 'stream_ensemble', run_then_change_source)
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='hash|changed|mismatch'):
        study.run_study(configuration, output)
    assert (output / 'runs' / 'saved' / 'run_manifest.json').exists()
    assert not (output / 'study_manifest.json').exists()


def test_saved_study_guard_detects_source_manifest_change(tmp_path):
    """Bind the study checkpoint to the source manifest as well as its records.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    configuration, saved, _ = _saved_study(tmp_path / 'inputs')
    _, _, plan, inputs, factory = prepare_study(configuration, tmp_path / 'output')
    manifest = saved / 'run_manifest.json'
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='source changed'):
        check_study_inputs(plan, inputs, factory)


@pytest.mark.parametrize('extra', [{'strategy': '../generation/strategy.yaml'}, {'max_placements': 2}])
def test_saved_study_rejects_generation_overrides(tmp_path, extra):
    """Require an unambiguous saved source instead of mixed generation settings.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    extra : dict
        Forbidden generation fields added to the saved-source strategy entry.
    """
    configuration, _, _ = _saved_study(tmp_path / 'inputs')
    data = yaml.safe_load(configuration.read_text(encoding='utf-8'))
    data['strategies'][0].update(extra)
    configuration.write_text(yaml.safe_dump(data), encoding='utf-8')
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='unknown|fields'):
        study.run_study(configuration, output)
    assert not output.exists()


def test_saved_study_rejects_decoupled_workflow(tmp_path):
    """Reject an obsolete workflow selector before reserving study outputs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    configuration, _, _ = _saved_study(tmp_path / 'inputs')
    data = yaml.safe_load(configuration.read_text(encoding='utf-8'))
    data['workflow'] = 'decoupled'
    del data['execution']
    configuration.write_text(yaml.safe_dump(data), encoding='utf-8')
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='study: missing or unknown fields'):
        study.run_study(configuration, output)
    assert not output.exists()


def test_saved_study_rejects_absent_selected_inventory_before_output(tmp_path):
    """Validate requested IDs against retained records rather than original count.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    configuration, _, evaluation = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    data = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    data['experiment'] = {'parameter_sets': 1, 'replicates': 1, 'inventory_ids': [2, 3]}
    evaluation.write_text(yaml.safe_dump(data), encoding='utf-8')
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='not retained'):
        study.run_study(configuration, output)
    assert not output.exists()


def test_study_can_mix_generated_and_saved_sources(tmp_path):
    """Keep saved placements fixed while a separate entry uses changed generation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    configuration, saved, _ = _saved_study(tmp_path / 'inputs')
    physical_path = saved.parent / 'generation' / 'strategy.yaml'
    physical = yaml.safe_load(physical_path.read_text(encoding='utf-8'))
    physical['max_placements'] = 0
    physical_path.write_text(yaml.safe_dump(physical), encoding='utf-8')
    data = yaml.safe_load(configuration.read_text(encoding='utf-8'))
    data['strategies'].append({'name': 'generated', 'strategy': '../generation/strategy.yaml'})
    configuration.write_text(yaml.safe_dump(data), encoding='utf-8')
    output = tmp_path / 'output'
    study.run_study(configuration, output)
    saved_records = list(iter_retained_inventories(output / 'runs' / 'saved'))
    generated_records = list(iter_retained_inventories(output / 'runs' / 'generated'))
    assert all(row['bmp_count'] == 1 for row in saved_records)
    assert all(row['bmp_count'] == 0 for row in generated_records)
    assert len(saved_records) == len(generated_records) == 7


def test_saved_verification_uses_original_records_and_portable_source_identity(tmp_path, monkeypatch):
    """Probe retained IDs without regeneration or missing generation assets.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture preventing any generator call after the source is complete.
    """
    inputs = tmp_path / 'inputs'
    configuration, saved, _ = _saved_study(inputs, source_kind='streaming', external=True)

    def unexpected_generation(self, realization_id, seed):
        """Fail if verification attempts to replace a saved physical inventory.

        Parameters
        ----------
        self : BMPStrategy
            Strategy instance bound when the patched generator is called.
        realization_id : int
            Inventory ID that an incorrect verification implementation would
            attempt to regenerate.
        seed : int
            Physical seed supplied to an unexpected generator call.
        """
        raise AssertionError('Saved inventory verification must not regenerate physical records')

    monkeypatch.setattr(BMPStrategy, 'generate', unexpected_generation)
    prepared = prepare_verification_study(configuration, require_parallel_batches=True)
    assert prepared.strategies[0][2] == (2, 5)
    assert saved in prepared.protected
    result = accept_study(configuration)
    assert result['cases'][0]['inventory_ids'] == [2, 5]
    assert all(result['checks'].values())
    identity = source_identity(configuration)
    copied = tmp_path / 'copied'
    shutil.copytree(inputs, copied)
    assert source_identity(copied / 'study' / 'study.yaml') == identity


def test_saved_study_portability_probes_cover_spawn_resume_and_reporting(tmp_path):
    """Exercise existing release checks on a saved source with original ID gaps.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    pytest.importorskip('matplotlib')
    configuration, _, _ = _saved_study(tmp_path / 'inputs', source_kind='streaming', external=True)
    evidence = verify_portability(configuration, workers=2)
    assert evidence['inventory_count'] == evidence['evaluation_count'] == 2
    assert all(evidence['checks'].values())
    assert evidence['plot_count'] > 0


def test_saved_verification_requires_two_selected_records(tmp_path):
    """Keep the two-inventory acceptance requirement for saved-source studies.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory supplied by pytest.
    """
    configuration, _, evaluation = _saved_study(tmp_path / 'inputs', source_kind='streaming')
    data = yaml.safe_load(evaluation.read_text(encoding='utf-8'))
    data['experiment'] = {'parameter_sets': 1, 'replicates': 1, 'inventory_ids': [5]}
    evaluation.write_text(yaml.safe_dump(data), encoding='utf-8')
    with pytest.raises(ValueError, match='at least two'):
        prepare_verification_study(configuration)
