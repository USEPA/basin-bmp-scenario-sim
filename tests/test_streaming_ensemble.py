"""Streaming equivalence, retention, bounded state and transactional recovery."""
from copy import deepcopy
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from basin_bmp_sim.outputs.streaming import (iter_retained_evaluations, iter_retained_inventories, load_streaming_summary)
import yaml

from basin_bmp_sim.execution import stream_inventory as runner
from basin_bmp_sim.execution.stream_workers import InventoryWorker
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.analysis.decision_support import decision_summary
from test_inventory_evaluation import strategy, config


def _write(tmp, nested=False):
    """Write the configuration or result artifact required by the test.

    Parameters
    ----------
    tmp : pathlib.Path
        Path used for the tmp fixture or test output.
    nested : bool, optional
        Nested supplied by the fixture or patched caller. Defaults to ``False``.

    Returns
    -------
    tuple
        Fixture values in the order ``s``, ``e``, ``cfg``.
    """
    s, e = tmp / 'strategy.yaml', tmp / 'evaluation.yaml'
    strategy_cfg = strategy()
    strategy_cfg['n_realizations'] = 7
    strategy_cfg['practices'][0]['cost_components'] = [{'unit': 'usd/project', 'statistics': {'value': 100}}]
    cfg = config()
    cfg['targets'] = [{'name': 'benefit', 'metric': 'recharge_volume', 'location': 'basin',
                       'quantity': 'change', 'operator': '>=', 'threshold': 250}]
    if nested:
        del cfg['parameters']['increment_mm']
        cfg['experiment'] = {'parameter_sets': 3, 'replicates': 4,
                             'parameter_draws': {'increment_mm': {'classification': 'epistemic',
                                                                 'distribution': 'uniform', 'low': 5, 'high': 15}},
                             'inventory_ids': [1, 3, 5, 7]}
    s.write_text(yaml.safe_dump(strategy_cfg), encoding='utf-8')
    e.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    return s,e,cfg


def _summary(out):
    """Read the published streaming summary from the output directory.

    Parameters
    ----------
    out : pathlib.Path
        Path used for the out fixture or test output.

    Returns
    -------
    object
        Result of the fixture call to ``json.loads``.
    """
    return json.loads((out/'summary.json').read_text())


def _counts(out):
    """Count retained inventories and evaluations in the streaming database.

    Parameters
    ----------
    out : pathlib.Path
        Path used for the out fixture or test output.

    Returns
    -------
    tuple
        Result of the fixture call to ``tuple``.
    """
    with closing(sqlite3.connect(out/'stream.sqlite')) as db:
        return tuple(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                     for table in ('inventories','evaluations'))


def test_seed_access_matches_spawn():
    """Verify seed access matches spawn."""
    prepared = BMPStrategy(strategy())
    expected = [int(x.generate_state(1, dtype=np.uint64)[0])
                for x in np.random.SeedSequence(prepared.base_seed).spawn(prepared.n_realizations)]
    assert list(prepared.worker_seeds()) == expected
    assert prepared.worker_seed(3) == expected[2]


@pytest.mark.parametrize('nested', [False, True])
def test_generated_and_saved_inventories_have_identical_evaluations(tmp_path, nested):
    """Evaluate generated and saved inventories through one engine reproducibly.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    nested : bool
        Nested selected by the parameterized test.
    """
    s,e,cfg = _write(tmp_path, nested)
    inv, ev, out = [tmp_path/p for p in ('inv','ev','stream')]
    generate_inventories(s, inv)
    runner.stream_ensemble(inv, e, ev, source_kind="inventory", retention="detailed",
                           batch_size=2, budget_usd=100, quantile_sample_size=100)
    runner.stream_ensemble(s,e,out,retention='detailed',batch_size=2,budget_usd=100,quantile_sample_size=100)
    rows = list(iter_retained_evaluations(out))
    saved = list(iter_retained_evaluations(ev))
    def index(records):
        """Map fixture coordinates to raster row and column indices.

        Parameters
        ----------
        records : object
            Recorded rows or lifecycle events inspected by the helper.

        Returns
        -------
        dict
            Response supplied by the fixture for this regression.
        """
        return {(r['realization_id'],r.get('parameter_set_id',1),r.get('replicate_id',1)):
                r for r in records}
    assert index(rows) == index(saved)
    summary = _summary(out)
    assert summary['decisions'] == decision_summary(saved,cfg['targets'],100)
    original = _summary(ev)
    for metric, locations in summary['metrics'].items():
        for loc, quantities in locations.items():
            for q, st in quantities.items():
                ref = original['metrics'][metric][loc][q]
                if nested:
                    assert st['variance']['components'] == pytest.approx(ref['variance']['components'], abs=1e-8)
                    st,ref = st['pooled'],ref['pooled']
                assert st['mean'] == pytest.approx(ref['mean'])
                assert st['sample_sd'] == pytest.approx(ref['sample_sd'], abs=1e-8)
                assert st['quantiles']['method'] == 'exact'
                for p in ('p05','p50','p95'):
                    assert st['quantiles'][p] == pytest.approx(ref['quantiles'][p])
    assert summary['bmp_count']['n'] == (4 if nested else 7)
    assert _counts(out) == ((4,48) if nested else (7,7))
    with closing(sqlite3.connect(out/'stream.sqlite')) as db:
        for i,payload in db.execute('SELECT inventory_id,payload FROM inventories'):
            assert json.loads(payload) == json.loads((inv/f'inventory_{i}.json').read_text())


def test_parallel_and_reservoir_match_serial(tmp_path):
    """Verify parallel and reservoir match serial.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s,e,_ = _write(tmp_path, True)
    left,right = tmp_path/'left',tmp_path/'right'
    for out,workers,batch in ((left,1,1),(right,2,3)):
        runner.stream_ensemble(s,e,out,retention='summary',workers=workers,batch_size=batch,
                               quantile_sample_size=5,detail_ids=[3])
    assert _summary(left) == _summary(right)
    assert _counts(right) == (1,12)
    assert list(iter_retained_evaluations(left)) == list(iter_retained_evaluations(right))
    q = _summary(right)['metrics']['recharge_volume']['basin']['scenario']['pooled']['quantiles']
    assert q['method'] == 'uniform_reservoir_v1' and q['sample_size'] == 5


def test_compact_selection_and_summary_only(tmp_path):
    """Verify compact selection and summary only.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s,e,_ = _write(tmp_path)
    out = tmp_path/'summary'
    runner.stream_ensemble(s,e,out,retention='summary',spatial=False)
    assert _counts(out) == (0,0)
    assert list(iter_retained_evaluations(out)) == []
    assert 'parcels' not in _summary(out)
    compact = tmp_path/'compact'
    runner.stream_ensemble(s,e,compact,retain_metrics=['recharge_volume'],detail_ids=[2])
    assert _counts(compact) == (1,7)
    for row in iter_retained_evaluations(compact):
        assert set(row['values']) == ({'recharge_volume','treated_area_proxy'} if row['realization_id']==2 else {'recharge_volume'})


@pytest.mark.parametrize('failure', ['worker', 'retained_record'])
def test_resume_after_failed_batch(tmp_path, monkeypatch, failure):
    """Verify resume after failed batch.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    failure : str
        Failure selected by the parameterized test.
    """
    source, evaluation, _ = _write(tmp_path, nested=True)
    out = tmp_path / 'interrupted'
    original = InventoryWorker.evaluate

    def fail(self, inventory_id):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : InventoryWorker
            Worker instance whose evaluation method is temporarily patched.
        inventory_id : object
            Inventory id supplied by the fixture or patched caller.

        Returns
        -------
        tuple
            Fixture values in the order ``inventory``, ``rows``, ``policy``.
        """
        if inventory_id == 7 and failure == 'worker':
            raise RuntimeError('worker failed')
        inventory, rows, policy = original(self, inventory_id)
        if inventory_id == 7:
            # Fail the final INSERT after earlier evaluations and inventory 5 were written.
            rows[-1] = rows[0]
        return inventory, rows, policy

    error, message = ((RuntimeError, 'worker failed') if failure == 'worker'
                      else (sqlite3.IntegrityError, 'UNIQUE constraint'))
    with monkeypatch.context() as patch:
        patch.setattr(InventoryWorker, 'evaluate', fail)
        with pytest.raises(error, match=message):
            runner.stream_ensemble(source, evaluation, out, batch_size=2, retention='detailed')
    assert not (out / 'run_manifest.json').exists()
    assert not (out / 'summary.json').exists()
    with closing(sqlite3.connect(out / 'stream.sqlite')) as db:
        progress, status, state, policy = db.execute(
            'SELECT next_index,status,state,rng_policy FROM checkpoint'
        ).fetchone()
        assert (progress, status) == (2, 'running')
        accumulator = json.loads(state)
        assert accumulator['n'] == 2
        assert accumulator['decisions']['n'] == 24
        assert json.loads(policy) is None  # The reference evaluator declares no RNG policy.
        assert db.execute('SELECT inventory_id FROM inventories ORDER BY inventory_id').fetchall() == [(1,), (3,)]
        assert db.execute('SELECT inventory_id, COUNT(*) FROM evaluations '
                          'GROUP BY inventory_id ORDER BY inventory_id').fetchall() == [(1, 12), (3, 12)]
    runner.stream_ensemble(source, evaluation, out, batch_size=1, resume=True, retention='detailed')
    fresh = tmp_path / 'fresh'
    runner.stream_ensemble(source, evaluation, fresh, batch_size=3, retention='detailed')
    assert _summary(fresh) == _summary(out)
    assert list(iter_retained_inventories(fresh)) == list(iter_retained_inventories(out))
    assert list(iter_retained_evaluations(fresh)) == list(iter_retained_evaluations(out))
    runner.stream_ensemble(source, evaluation, out, resume=True, retention='detailed')
    with pytest.raises(ValueError, match='differ'):
        runner.stream_ensemble(source, evaluation, out, resume=True, retention='compact')


def test_resume_publishes_manifest_after_completed_checkpoint(tmp_path, monkeypatch):
    """Verify resume publishes manifest after completed checkpoint.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    from basin_bmp_sim.outputs import stream_store

    source, evaluation, _ = _write(tmp_path)
    out = tmp_path / 'stream'
    publish = stream_store.publish_json

    def fail_manifest(path, payload):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        path : pathlib.Path
            Filesystem location read or written by the helper.
        payload : object
            Synthetic serialized or scientific payload used by the test.
        """
        if path.name == 'run_manifest.json':
            raise OSError('interrupted before manifest publication')
        publish(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(stream_store, 'publish_json', fail_manifest)
        with pytest.raises(OSError, match='interrupted before manifest publication'):
            runner.stream_ensemble(source, evaluation, out, retention='detailed')
    assert not (out / 'run_manifest.json').exists()
    with closing(sqlite3.connect(out / 'stream.sqlite')) as db:
        assert db.execute('SELECT next_index,status FROM checkpoint').fetchone() == (7, 'complete')
    summary = out / 'summary.json'
    summary_before = (summary.read_bytes(), summary.stat().st_mtime_ns)
    monkeypatch.setattr(InventoryWorker, '__init__', lambda *args: pytest.fail('unneeded worker preparation'))
    manifest = runner.stream_ensemble(source, evaluation, out, resume=True, retention='detailed')
    assert manifest == out / 'run_manifest.json'
    assert (summary.read_bytes(), summary.stat().st_mtime_ns) == summary_before
    record, restored, _ = load_streaming_summary(out)
    assert record['completed_inventories'] == restored['n_inventories'] == 7
    assert record['completed_evaluations'] == restored['n_evaluations'] == 7
    assert len(list(iter_retained_inventories(out))) == len(list(iter_retained_evaluations(out))) == 7


def test_changed_input_invalidates_checkpoint(tmp_path,monkeypatch):
    """Verify changed input invalidates checkpoint.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    s,e,_ = _write(tmp_path)
    raw = s.read_bytes()
    out = tmp_path/'changed'
    original = InventoryWorker.evaluate
    def changed(self,i):
        """Change a source asset during execution to exercise integrity checks.

        Parameters
        ----------
        self : InventoryWorker
            Worker instance whose evaluation method is temporarily patched.
        i : int
            Index selecting the fixture item or realization.
        """
        s.write_bytes(raw+b'\n# changed\n')
        raise RuntimeError('worker failed')
    monkeypatch.setattr(InventoryWorker,'evaluate',changed)
    with pytest.raises(RuntimeError):
        runner.stream_ensemble(s,e,out,batch_size=1)
    s.write_bytes(raw)
    monkeypatch.setattr(InventoryWorker,'evaluate',original)
    with pytest.raises(ValueError,match='invalidated'):
        runner.stream_ensemble(s,e,out,resume=True)


def test_modified_completed_database_rejected(tmp_path):
    """Verify modified completed database rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s,e,_ = _write(tmp_path)
    out = tmp_path/'tamper'
    runner.stream_ensemble(s,e,out)
    with closing(sqlite3.connect(out/'stream.sqlite')) as db, db:
        db.execute('DELETE FROM evaluations WHERE inventory_id=1')
    with pytest.raises(ValueError,match='verified'):
        list(iter_retained_evaluations(out))
    with pytest.raises(ValueError,match='differ'):
        runner.stream_ensemble(s,e,out,resume=True)


def test_cost_effectiveness_and_unknown_budget(tmp_path):
    """Verify cost effectiveness and unknown budget.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    s,e,cfg = _write(tmp_path, True)
    strategy_cfg = yaml.safe_load(s.read_text())
    del strategy_cfg['practices'][0]['cost_components']
    s.write_text(yaml.safe_dump(strategy_cfg))
    out = tmp_path/'unknown'
    objective = dict(metric='recharge_volume', location='basin', direction='increase', quantity='change')
    runner.stream_ensemble(s,e,out,budget_usd=100,cost_effectiveness=objective)
    rows = list(iter_retained_evaluations(out))
    assert _summary(out)['decisions'] == decision_summary(rows,cfg['targets'],100,objective)
    assert _summary(out)['decisions']['within_budget']['unknown'] == len(rows)
    assert not list(iter_retained_inventories(out))


def test_analyze_streaming_summary_without_retained_records(tmp_path):
    """Verify analyze streaming summary without retained records.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies

    s, e, cfg = _write(tmp_path, True)
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    runner.stream_ensemble(s, e, first, retention='summary', budget_usd=100)
    runner.stream_ensemble(s, e, second, retention='summary', budget_usd=100)
    assert _counts(first) == (0, 0)
    analysis = {'schema_version': 1, 'strategies': [{'name': 'a', 'results_dir': 'first'},
                {'name': 'b', 'results_dir': 'second'}], 'targets': cfg['targets'], 'budget_usd': 100,
                'objectives': [{'metric': 'recharge_volume', 'location': 'basin',
                                'quantity': 'scenario', 'direction': 'increase'}],
                'scientific_comparability_confirmed': True}
    path = tmp_path / 'analysis.yaml'
    path.write_text(yaml.safe_dump(analysis))
    report = json.loads(analyze_strategies(path, tmp_path / 'report.json').read_text())
    assert report['pareto_nondominated'] == {'a': True, 'b': True}
    for row in report['strategies']:
        assert row['evaluated_implementation']['n_inventories'] == 4
        assert row['decisions'] == _summary(first)['decisions']
        assert row['decisions_by_parameter_set'] == _summary(first)['decisions_by_parameter_set']
        assert 'implementation' not in row  # no claim about unselected inventories
    analysis['budget_usd'] = 101
    path.write_text(yaml.safe_dump(analysis))
    with pytest.raises(ValueError, match='must match'):
        analyze_strategies(path, tmp_path / 'bad.json')
    assert not (tmp_path / 'bad.json').exists()


def test_analyze_generated_and_saved_results(tmp_path):
    """Compare summaries for generated and saved physical inventories.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies

    s, e, cfg = _write(tmp_path, True)
    inv, ev, out = [tmp_path / p for p in ('inv', 'ev', 'stream')]
    generate_inventories(s, inv)
    runner.stream_ensemble(inv, e, ev, source_kind="inventory", retention="detailed",
                           batch_size=2, budget_usd=100, quantile_sample_size=100)
    runner.stream_ensemble(s, e, out, retention='summary', budget_usd=100)
    path = tmp_path / 'analysis.yaml'
    path.write_text(yaml.safe_dump({'schema_version': 1, 'strategies': [
        {'name': 'saved', 'results_dir': 'ev'},
        {'name': 'generated', 'results_dir': 'stream'}], 'targets': cfg['targets'], 'budget_usd': 100,
        'objectives': [{'metric': 'recharge_volume', 'location': 'basin',
                        'quantity': 'scenario', 'direction': 'increase'}],
        'scientific_comparability_confirmed': True}))
    report = json.loads(analyze_strategies(path, tmp_path / 'report.json').read_text())
    a, b = report['strategies']
    assert a['evaluated_implementation']['n_inventories'] == b['evaluated_implementation']['n_inventories'] == 4
    assert a['decisions'] == b['decisions']
    assert report['pareto_significant_digits'] == 12
    assert report['pareto_nondominated'] == {'saved': True, 'generated': True}


def test_summary_reader_and_completed_resume_reject_changed_manifest_and_config(tmp_path, monkeypatch):
    """Verify summary reader and completed resume reject changed manifest and config.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    s, e, _ = _write(tmp_path)
    out = tmp_path / 'stream'
    runner.stream_ensemble(s, e, out, retention='summary')
    monkeypatch.setattr(InventoryWorker, '__init__', lambda *args: pytest.fail('invalid run opened a worker'))
    p = out / 'run_manifest.json'
    original = p.read_bytes()
    # Reject both changed identity fields and retired or noninteger schemas.
    for field, value, error in [
        ('budget_usd', 100, 'identity differ'),
        ('schema_version', True, 'Expected verified complete'),
        ('schema_version', 1, 'Expected verified complete'),
    ]:
        manifest = json.loads(original)
        manifest[field] = value
        altered = json.dumps(manifest).encode('utf-8')
        p.write_bytes(altered)
        with pytest.raises(ValueError, match=error):
            load_streaming_summary(out)
        with pytest.raises(ValueError, match='differ'):
            runner.stream_ensemble(s, e, out, retention='summary', resume=True)
        assert p.read_bytes() == altered
    p.write_bytes(original)
    (out / 'evaluation.yaml').write_text('changed')
    with pytest.raises(ValueError, match='snapshot differs'):
        load_streaming_summary(out)
    with pytest.raises(ValueError, match='snapshot differs'):
        runner.stream_ensemble(s, e, out, retention='summary', resume=True)


def test_summary_reader_rejects_transient_change_to_consumed_bytes(tmp_path, monkeypatch):
    """Verify summary reader rejects transient change to consumed bytes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    strategy_path, evaluation_path, _ = _write(tmp_path)
    out = tmp_path / 'stream'
    runner.stream_ensemble(strategy_path, evaluation_path, out, retention='summary')
    summary_path = out / 'summary.json'
    original = summary_path.read_bytes()
    altered = json.loads(original)
    altered['metrics']['recharge_volume']['basin']['scenario']['mean'] += 1
    replacement = json.dumps(altered).encode()
    read_bytes = Path.read_bytes

    def read_during_replacement(path):
        """Read during replacement for this regression.

        Parameters
        ----------
        path : pathlib.Path
            Filesystem location read or written by the helper.

        Returns
        -------
        bytes
            Result of the fixture call to ``read_bytes``.
        """
        if path != summary_path:
            return read_bytes(path)
        path.write_bytes(replacement)
        try:
            return read_bytes(path)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(Path, 'read_bytes', read_during_replacement)
    with pytest.raises(ValueError, match='hash mismatch'):
        load_streaming_summary(out)
    assert read_bytes(summary_path) == original
