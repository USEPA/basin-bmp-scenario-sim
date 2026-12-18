"""Shared completed-result verification, bounded reads and scientific identities."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sqlite3
from unittest.mock import Mock, call

import pytest
import yaml

from basin_bmp_sim.common import provenance
from basin_bmp_sim.common.json_io import canonical_json
from basin_bmp_sim.config import experiments
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs import inventory_sources, retained_evaluations, streaming
from test_streaming_ensemble import _write


def _completed(tmp_path, retention='detailed', draw=None):
    """Write a completed sparse 4-by-3-by-4 scientific fixture.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated configuration and result directory.
    retention : str, optional
        Current result retention policy.
    draw : dict or None, optional
        Alternative configured distribution for the fixture's sampled parameter.

    Returns
    -------
    tuple of pathlib.Path and dict
        Completed run directory and its scientific configuration.
    """
    strategy, evaluation, configuration = _write(tmp_path, True)
    if draw is not None:
        configuration['experiment']['parameter_draws']['increment_mm'] = draw
        evaluation.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    root = tmp_path/'results'
    stream_ensemble(strategy, evaluation, root, retention=retention)
    return root, configuration


def _reading_counts(monkeypatch):
    """Observe whole-database hashes, connection opens and evaluation decoding.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture wrapping existing I/O without replacing their behavior.

    Returns
    -------
    collections.Counter
        Mutable observation counts for the result read that follows.
    """
    counts = Counter()
    hash_file, connect, decode = provenance._file_content_sha256, sqlite3.connect, streaming.decode_json

    def counted_hash(path):
        """Count full database hashing while retaining ordinary byte verification.

        Parameters
        ----------
        path : pathlib.Path
            Artifact passed to the original hashing helper.

        Returns
        -------
        str
            Actual file-content digest.
        """
        if path.name == 'stream.sqlite':
            counts['database_hashes'] += 1
        return hash_file(path)

    def counted_connect(database, *args, **kwargs):
        """Count result connections while opening the requested real database.

        Parameters
        ----------
        database : object
            SQLite filename or read-only URI.
        *args : object
            Additional positional connection options.
        **kwargs : object
            Keyword connection options, including URI handling.

        Returns
        -------
        sqlite3.Connection
            Actual SQLite connection used by the reader.
        """
        if 'stream.sqlite' in str(database):
            counts['connections'] += 1
        return connect(database, *args, **kwargs)

    def counted_decode(raw):
        """Count scientific payload materializations after normal strict decoding.

        Parameters
        ----------
        raw : str or bytes
            JSON bytes or text passed to the original decoder.

        Returns
        -------
        object
            Strictly decoded JSON value.
        """
        value = decode(raw)
        if isinstance(value, dict) and value.get('kind') == 'bmp_inventory_evaluation':
            counts['evaluation_decodes'] += 1
        return value

    monkeypatch.setattr(provenance, '_file_content_sha256', counted_hash)
    monkeypatch.setattr(sqlite3, 'connect', counted_connect)
    for module in (streaming, inventory_sources, retained_evaluations):
        monkeypatch.setattr(module, 'decode_json', counted_decode)
    return counts


@pytest.mark.parametrize('retention, mode, decoded', [
    ('detailed', 'summary', 0), ('compact', 'records', 48), ('detailed', 'records', 48),
])
def test_analysis_uses_one_snapshot_and_no_repeated_record_materialization(tmp_path, monkeypatch, retention, mode, decoded):
    """Keep entry/final verification while avoiding repeated complete database work.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed results and analysis destinations.
    monkeypatch : pytest.MonkeyPatch
        Fixture counting real reader I/O after execution finishes.
    retention : str
        Detailed or compact stored records.
    mode : str
        Bounded summary or exact retained-record analysis.
    decoded : int
        Expected scientific payloads needed by the requested analysis.
    """
    root, configuration = _completed(tmp_path, retention)
    analysis = tmp_path/'analysis.yaml'
    analysis.write_text(yaml.safe_dump(dict(
        schema_version=1, analysis_mode=mode,
        strategies=[dict(name='test', results_dir=root.name)], targets=configuration['targets'],
    )), encoding='utf-8')
    counts = _reading_counts(monkeypatch)
    decode = Mock(wraps=retained_evaluations.decode_yaml)
    for module in (inventory_sources, retained_evaluations):
        monkeypatch.setattr(module, 'decode_yaml', decode)
    report = analyze_strategies(analysis, tmp_path/'report.json')
    assert json.loads(report.read_text(encoding='utf-8'))['analysis_mode'] == mode
    assert counts['database_hashes'] == 2
    assert counts['connections'] == 1
    assert counts['evaluation_decodes'] == decoded
    strategy_call = call((root / 'resolved_strategy.yaml').read_bytes())
    assert decode.call_args_list.count(strategy_call) == (1 if mode == 'records' else 0)


def test_saved_source_construction_reuses_the_completed_read_session(tmp_path, monkeypatch):
    """Keep the source descriptor spawn-safe without nesting database readers.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed physical/scientific source.
    monkeypatch : pytest.MonkeyPatch
        Fixture observing connection and hashing work.
    """
    root, _ = _completed(tmp_path)
    counts = _reading_counts(monkeypatch)
    with streaming.open_completed_stream(root) as completed:
        source = inventory_sources.load_inventory_source(completed)
        assert source.ids == (1, 3, 5, 7)
    assert counts == {'database_hashes': 2, 'connections': 1, 'evaluation_decodes': 48}
    restored = pickle.loads(pickle.dumps(source))
    inventory, digest = restored.read_inventory(3)
    assert inventory['realization_id'] == 3
    assert digest == source.inventory_digests[3]


def _rebind_sampled_parameter(root):
    """Make metadata internally hashed but outside its configured uniform support.

    Parameters
    ----------
    root : pathlib.Path
        Completed fixture whose checkpoint and manifest are deliberately altered.
    """
    manifest_path = root/'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    with closing(sqlite3.connect(root/'stream.sqlite')) as database, database:
        metadata, policy = database.execute('SELECT metadata,rng_policy FROM checkpoint WHERE id=1').fetchone()
        identity = json.loads(metadata)
        identity['sampled_parameters']['1']['increment_mm'] = 9999
        database.execute('UPDATE checkpoint SET metadata=?,fingerprint=? WHERE id=1',
                         (canonical_json(identity), streaming.stream_fingerprint(identity)))
    changed = streaming.completed_stream_manifest(
        identity, json.loads(policy), manifest['summary_sha256'],
        sha256((root/'stream.sqlite').read_bytes()).hexdigest(),
    )
    manifest_path.write_text(json.dumps(changed), encoding='utf-8')


@pytest.mark.parametrize('reader', [
    streaming.load_streaming_summary,
    streaming.iter_retained_evaluations,
    streaming.iter_retained_inventories,
    retained_evaluations.load_retained_stream_results,
    inventory_sources.load_inventory_source,
])
def test_all_completed_readers_reject_a_rebound_unsupported_parameter(tmp_path, reader):
    """Reject a recorded parameter outside its declared distribution support.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed result whose metadata is deliberately rebound.
    reader : callable
        Current summary, record-inspection, exact-analysis or source reader.
    """
    root, _ = _completed(tmp_path)
    _rebind_sampled_parameter(root)
    with pytest.raises(ValueError, match='sampled parameter lies outside configured support'):
        result = reader(root)
        if reader in (streaming.iter_retained_evaluations, streaming.iter_retained_inventories):
            list(result)


def test_completed_reader_verifies_the_configuration_bytes_it_consumed(tmp_path, monkeypatch):
    """Reject a transient altered YAML read even when the on-disk file is unchanged.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed run and its configuration snapshots.
    monkeypatch : pytest.MonkeyPatch
        Fixture altering the bytes returned by one snapshot read.
    """
    root, _ = _completed(tmp_path)
    path = root/'evaluation.yaml'
    original = path.read_bytes()
    read = Path.read_bytes

    def transient_read(current):
        """Return altered configuration bytes only to the consuming reader.

        Parameters
        ----------
        current : pathlib.Path
            Artifact being read by the completed-result session.

        Returns
        -------
        bytes
            Actual artifact bytes, except for the targeted temporary alteration.
        """
        return original + b'\n# transient alteration\n' if current == path else read(current)

    monkeypatch.setattr(Path, 'read_bytes', transient_read)
    with pytest.raises(ValueError, match='configuration snapshot differs'):
        streaming.load_streaming_summary(root)
    assert read(path) == original


@pytest.mark.parametrize('problem', [
    'missing_sets', 'sets_type', 'missing_set', 'extra_set', 'parameter_mapping',
    'missing_parameter', 'extra_parameter', 'boolean', 'string', 'nan', 'infinity',
    'uniform_below', 'uniform_above', 'discrete_outside',
])
def test_recorded_parameter_shapes_values_and_support_are_strict(tmp_path, problem):
    """Reject malformed stored parameter coordinates or impossible numeric values.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated valid run used to obtain current completed definitions.
    problem : str
        Shape, numeric-type or distribution-support violation to introduce.
    """
    draw = ({'classification': 'epistemic', 'distribution': 'discrete', 'values': [5, 10, 15]}
            if problem == 'discrete_outside' else None)
    root, _ = _completed(tmp_path, draw=draw)
    manifest = json.loads((root/'run_manifest.json').read_text(encoding='utf-8'))
    sampled = manifest['sampled_parameters']
    if problem == 'missing_sets':
        del manifest['sampled_parameters']
    elif problem == 'sets_type':
        manifest['sampled_parameters'] = []
    elif problem == 'missing_set':
        del sampled['1']
    elif problem == 'extra_set':
        sampled['4'] = dict(sampled['1'])
    elif problem == 'parameter_mapping':
        sampled['1'] = []
    elif problem == 'missing_parameter':
        del sampled['1']['increment_mm']
    elif problem == 'extra_parameter':
        sampled['1']['unknown_parameter'] = 10
    else:
        sampled['1']['increment_mm'] = {
            'boolean': True, 'string': '10', 'nan': float('nan'), 'infinity': float('inf'),
            'uniform_below': 4.9, 'uniform_above': 15.1, 'discrete_outside': 7,
        }[problem]
    with pytest.raises(ValueError, match='sampled parameter'):
        streaming._completed_definition(manifest, (root/'evaluation.yaml').read_bytes())


@pytest.mark.parametrize('draw, recorded', [
    ({'classification': 'epistemic', 'distribution': 'uniform', 'low': 5, 'high': 15}, 15.),
    ({'classification': 'epistemic', 'distribution': 'discrete', 'values': [5, 10, 15]}, 10.),
    ({'classification': 'epistemic', 'distribution': 'normal', 'mean': 10, 'sd': 1}, 1e100),
])
def test_supported_recorded_values_are_not_replaced_by_local_draws(tmp_path, draw, recorded):
    """Accept uniform rounding endpoints, discrete support and finite normal tails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed definitions for the selected distribution.
    draw : dict
        Supported parameter distribution and its scientific classification.
    recorded : float
        Valid stored value whose identity must not depend on a fresh local draw.
    """
    root, _ = _completed(tmp_path, draw=draw)
    manifest = json.loads((root/'run_manifest.json').read_text(encoding='utf-8'))
    manifest['sampled_parameters']['1']['increment_mm'] = recorded
    streaming._completed_definition(manifest, (root/'evaluation.yaml').read_bytes())
    assert manifest['sampled_parameters']['1']['increment_mm'] == recorded


@pytest.mark.parametrize('explicit_experiment', [False, True])
def test_unsampled_completed_designs_preserve_their_explicit_shape(tmp_path, explicit_experiment):
    """Distinguish ordinary runs from explicit single-set experiments without draws.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated ordinary or explicitly crossed scientific run.
    explicit_experiment : bool
        Whether to declare one parameter set and replicate with no outer draws.
    """
    strategy, evaluation, configuration = _write(tmp_path)
    if explicit_experiment:
        configuration['experiment'] = {'parameter_sets': 1, 'replicates': 1}
        evaluation.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    root = tmp_path/'results'
    stream_ensemble(strategy, evaluation, root)
    manifest, _, _ = streaming.load_streaming_summary(root)
    assert manifest['sampled_parameters'] == ({'1': {}} if explicit_experiment else {})


def test_completed_reads_never_invoke_parameter_sampling(tmp_path, monkeypatch):
    """Read stored evidence faithfully after making fresh sampling unavailable.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated completed scientific run.
    monkeypatch : pytest.MonkeyPatch
        Fixture forbidding the current sampler only after execution finishes.
    """
    root, _ = _completed(tmp_path)
    expected = json.loads((root/'run_manifest.json').read_text(encoding='utf-8'))['sampled_parameters']

    def forbidden(*args, **kwargs):
        """Fail if completed-result inspection attempts to produce fresh draws.

        Parameters
        ----------
        *args : object
            Unexpected sampler arguments.
        **kwargs : object
            Unexpected sampler options.
        """
        raise AssertionError('Completed-result reading must not sample parameters')

    monkeypatch.setattr(experiments, 'draw_parameter_set', forbidden)
    # Also catch a future direct import cached under the former reader symbol.
    monkeypatch.setattr(streaming, 'draw_parameter_set', forbidden, raising=False)
    manifest, _, _ = streaming.load_streaming_summary(root)
    assert manifest['sampled_parameters'] == expected
    assert retained_evaluations.load_retained_stream_results(root).manifest['sampled_parameters'] == expected
    assert len(list(streaming.iter_retained_evaluations(root))) == 48
    assert len(list(streaming.iter_retained_inventories(root))) == 4
    assert inventory_sources.load_inventory_source(root).ids == (1, 3, 5, 7)
