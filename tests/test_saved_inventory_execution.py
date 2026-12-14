"""Verify fixed-inventory streaming, sparse identities and recovery across sources."""
from contextlib import closing
import json
import sqlite3

import pytest
import yaml

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import main, stream_ensemble
from basin_bmp_sim.execution.stream_workers import InventoryWorker
from basin_bmp_sim.outputs.streaming import (
    iter_retained_evaluations, iter_retained_inventories, load_streaming_summary,
)
from test_streaming_ensemble import _write


def _rows(directory):
    """Index complete streaming results by original experiment coordinates.

    Parameters
    ----------
    directory : pathlib.Path
        Completed streaming output directory.

    Returns
    -------
    dict
        Evaluation records keyed by inventory, parameter-set and replicate IDs.
    """
    return {_key(row): row for row in iter_retained_evaluations(directory)}


def _key(row):
    """Return the scientific coordinates of one retained evaluation.

    Parameters
    ----------
    row : dict
        Evaluation with an original physical ID and optional experiment IDs.

    Returns
    -------
    tuple of int
        Inventory, parameter-set and replicate IDs, with implicit dimensions one.
    """
    return row['realization_id'], row.get('parameter_set_id', 1), row.get('replicate_id', 1)


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('workers', [1, 2])
def test_saved_ensemble_matches_generated_scientific_records(tmp_path, nested, workers):
    """Preserve exact seeds, physical hashes and scientific rows through either schedule.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary strategy, inventory and result directories.
    nested : bool
        Whether to evaluate the explicit outer-parameter/replicate experiment.
    workers : int
        Parent-only or spawned evaluation process count.
    """
    strategy, evaluation, _ = _write(tmp_path, nested)
    inventories, generated, streamed = (tmp_path / name for name in ('inventories', 'generated', 'streamed'))
    generate_inventories(strategy, inventories)
    stream_ensemble(strategy, evaluation, generated, retention='detailed')
    before = {path.name: path.read_bytes() for path in inventories.iterdir() if path.is_file()}
    stream_ensemble(inventories, evaluation, streamed, source_kind='inventory',
                    workers=workers, batch_size=2, retention='detailed')
    expected = _rows(generated)
    assert _rows(streamed) == expected
    assert before == {path.name: path.read_bytes() for path in inventories.iterdir() if path.is_file()}
    for inventory in iter_retained_inventories(streamed):
        original = json.loads((inventories / f"inventory_{inventory['realization_id']}.json").read_text(encoding='utf-8'))
        assert inventory == original


def test_saved_execution_never_regenerates_placements(tmp_path, monkeypatch):
    """A retained inventory source must bypass stochastic physical generation entirely.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary inputs and completed inventory ensemble.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing generation with an observable failure.
    """
    strategy, evaluation, _ = _write(tmp_path)
    inventories = tmp_path / 'inventories'
    generate_inventories(strategy, inventories)

    def forbidden(*args, **kwargs):
        """Fail if saved-inventory execution attempts physical generation.

        Parameters
        ----------
        *args : tuple
            Unexpected physical generation arguments.
        **kwargs : dict
            Unexpected physical generation options.
        """
        raise AssertionError('Saved inventories must not be regenerated')

    monkeypatch.setattr(BMPStrategy, 'generate', forbidden)
    stream_ensemble(inventories, evaluation, tmp_path / 'evaluated', source_kind='inventory')


@pytest.mark.parametrize('workers', [1, 2])
def test_sparse_stream_source_preserves_ids_hashes_and_population(tmp_path, workers):
    """Reuse only retained physical IDs without renumbering or duplicating the population.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary generated stream and reevaluation directories.
    workers : int
        Parent-only or spawned evaluation process count.
    """
    strategy, evaluation, config = _write(tmp_path, nested=True)
    original, repeated = tmp_path / 'original', tmp_path / 'repeated'
    stream_ensemble(strategy, evaluation, original, retention='compact', detail_ids=[3, 7])
    del config['experiment']['inventory_ids']
    selected = tmp_path / 'selected.yaml'
    selected.write_text(yaml.safe_dump(config), encoding='utf-8')
    stream_ensemble(original, selected, repeated, source_kind='inventory', retention='detailed',
                    workers=workers, batch_size=1)
    expected = {key: row for key, row in _rows(original).items() if key[0] in (3, 7)}
    assert _rows(repeated) == expected
    assert [row['realization_id'] for row in iter_retained_inventories(repeated)] == [3, 7]
    manifest, summary, _ = load_streaming_summary(repeated)
    assert manifest['inventory_ids'] == [3, 7]
    assert summary['n_inventories'] == summary['bmp_count']['n'] == 2
    assert summary['n_evaluations'] == 24


def test_sparse_implicit_stream_source_can_be_reused_again(tmp_path):
    """Persist original sparse IDs even without an explicit experiment definition.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary streaming source and chained reevaluation outputs.
    """
    strategy, evaluation, _ = _write(tmp_path)
    original, first, second = (tmp_path / name for name in ('original', 'first', 'second'))
    stream_ensemble(strategy, evaluation, original, retention='summary', detail_ids=[2, 6])
    for source, output in ((original, first), (first, second)):
        stream_ensemble(source, evaluation, output, source_kind='inventory', retention='detailed')
    assert _rows(original) == _rows(first) == _rows(second)
    assert [row['realization_id'] for row in iter_retained_inventories(second)] == [2, 6]


def test_unretained_inventory_selection_fails_before_output_reservation(tmp_path):
    """Reject requested IDs absent from a saved subset rather than regenerate them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary sparse source and invalid evaluation definition.
    """
    strategy, evaluation, config = _write(tmp_path, nested=True)
    original, output = tmp_path / 'original', tmp_path / 'output'
    stream_ensemble(strategy, evaluation, original, detail_ids=[3, 7])
    config['experiment']['inventory_ids'] = [3, 5]
    selected = tmp_path / 'selected.yaml'
    selected.write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(ValueError, match='[Ii]nventory|[Rr]etained|[Ss]ource'):
        stream_ensemble(original, selected, output, source_kind='inventory')
    assert not output.exists()


def test_saved_execution_resumes_committed_batches_with_new_worker_count(tmp_path, monkeypatch):
    """Resume saved inventory evaluation without changing records or completed progress.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary standalone source and interrupted/complete output directories.
    monkeypatch : pytest.MonkeyPatch
        Fixture injecting one worker-side evaluation failure.
    """
    strategy, evaluation, _ = _write(tmp_path)
    inventories, partial, complete = (tmp_path / name for name in ('inventories', 'partial', 'complete'))
    generate_inventories(strategy, inventories)
    original = InventoryWorker.evaluate

    def fail(self, inventory_id):
        """Interrupt the second saved-inventory batch.

        Parameters
        ----------
        self : InventoryWorker
            Prepared worker whose normal evaluation is delegated below.
        inventory_id : int
            Original retained inventory identity selected for evaluation.

        Returns
        -------
        tuple
            Unmodified worker response for inventories preceding the failure.
        """
        if inventory_id == 3:
            raise RuntimeError('injected saved-source failure')
        return original(self, inventory_id)

    monkeypatch.setattr(InventoryWorker, 'evaluate', fail)
    with pytest.raises(RuntimeError, match='injected saved-source failure'):
        stream_ensemble(inventories, evaluation, partial, source_kind='inventory',
                        batch_size=2, retention='detailed')
    assert not (partial / 'run_manifest.json').exists()
    with closing(sqlite3.connect(partial / 'stream.sqlite')) as database:
        assert database.execute('SELECT next_index FROM checkpoint').fetchone() == (2,)
    monkeypatch.setattr(InventoryWorker, 'evaluate', original)
    stream_ensemble(inventories, evaluation, partial, source_kind='inventory', workers=2,
                    batch_size=3, retention='detailed', resume=True)
    stream_ensemble(inventories, evaluation, complete, source_kind='inventory', retention='detailed')
    assert _rows(partial) == _rows(complete)
    assert load_streaming_summary(partial)[1] == load_streaming_summary(complete)[1]


def test_mutated_saved_source_rolls_back_uncommitted_batch(tmp_path, monkeypatch):
    """Source changes during a batch must prevent both progress and completion publication.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary source ensemble and destination checkpoint.
    monkeypatch : pytest.MonkeyPatch
        Fixture injecting persistent source mutation after evaluation.
    """
    strategy, evaluation, _ = _write(tmp_path)
    inventories, output = tmp_path / 'inventories', tmp_path / 'output'
    generate_inventories(strategy, inventories)
    original = InventoryWorker.evaluate

    def mutate(self, inventory_id):
        """Change a saved record after it has been evaluated but before batch commit.

        Parameters
        ----------
        self : InventoryWorker
            Prepared worker whose result is returned after source mutation.
        inventory_id : int
            Original retained inventory identity selected for evaluation.

        Returns
        -------
        tuple
            Completed scientific result before source validation rejects the batch.
        """
        result = original(self, inventory_id)
        if inventory_id == 1:
            path = inventories / 'inventory_1.json'
            path.write_bytes(path.read_bytes() + b' ')
        return result

    monkeypatch.setattr(InventoryWorker, 'evaluate', mutate)
    with pytest.raises(ValueError, match='[Cc]hanged|[Hh]ash|[Ss]ource'):
        stream_ensemble(inventories, evaluation, output, source_kind='inventory', batch_size=2)
    assert not (output / 'run_manifest.json').exists()
    with closing(sqlite3.connect(output / 'stream.sqlite')) as database:
        assert database.execute('SELECT next_index FROM checkpoint').fetchone() == (0,)
        assert database.execute('SELECT COUNT(*) FROM evaluations').fetchone() == (0,)


def test_saved_source_cli_and_output_protection(tmp_path):
    """Expose saved sources through the existing command while protecting their files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary standalone source and CLI output directory.
    """
    strategy, evaluation, _ = _write(tmp_path)
    inventories = tmp_path / 'inventories'
    generate_inventories(strategy, inventories)
    nested = inventories / 'unsafe-output'
    with pytest.raises(ValueError):
        stream_ensemble(inventories, evaluation, nested, source_kind='inventory')
    assert not nested.exists()
    output = tmp_path / 'cli-output'
    assert main([str(inventories), str(evaluation), str(output), '--source-kind', 'inventory',
                 '--retention', 'detailed', '--batch-size', '2']) == 0
    assert len(_rows(output)) == 7
