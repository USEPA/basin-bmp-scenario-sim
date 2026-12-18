"""Evidence must describe the callable/study architecture and actual checks."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
from unittest.mock import patch

import pytest
import yaml

from basin_bmp_sim.verification import acceptance, local_verification, portability, release_gate, study_inputs
from basin_bmp_sim.verification.release_evidence import (
    content_digest, evaluation_contract_sha256, evaluator_source_sha256, framework_source_sha256,
    runtime_identity, source_identity,
)
from basin_bmp_sim.verification.report_contract import (
    ACCEPTANCE_CHECKS, ACCEPTANCE_SCOPE, PORTABILITY_CHECKS, PORTABILITY_SCOPE, write_report,
)


def _study(root, *, retention='detailed', fixture=False, options=None):
    """Write the strategy, evaluation and study definitions for this test.

    Parameters
    ----------
    root : pathlib.Path
        Path used for the root fixture or test output.
    retention : str, optional
        Retention supplied by the fixture or patched caller. Defaults to
        ``'detailed'``.
    fixture : bool, optional
        Prepared fixture supplying the inputs for this case. Defaults to ``False``.
    options : object, optional
        Options supplied by the fixture or patched caller. Defaults to ``None``.

    Returns
    -------
    pathlib.Path
        Path to the prepared fixture or requested output.
    """
    root.mkdir(parents=True, exist_ok=True)
    strategy = {'schema_version': 1, 'base_seed': 17, 'n_realizations': 3, 'max_placements': 2,
                'practices': [{'cps': 340, 'weight': 1, 'design_family': 'infield',
                               'cost_components': [{'unit': 'usd/ha', 'statistics': {'value': 20}}]}],
                'parcels': [{'pid': pid, 'area_ha': area, 'perim_m': 200, 'weight': 1, 'eligible_cps': [340]}
                            for pid, area in [('A', 1), ('B', 2)]]}
    evaluation = {
        'schema_version': 1, 'evaluation_base_seed': 23,
        'factory': ('verification_evaluator_fixture:create_evaluator' if fixture
                    else 'reference_backend.inventory_demo:create_evaluator'),
        'parameters': {'parcel_area_ha': {'A': 1, 'B': 2}, 'baseline_recharge_mm': 100,
                       'increment_mm': 5, 'increment_sd_mm': 0.4, **(options or {})},
        'metrics': [
            {'name': 'recharge_volume', 'unit': 'm3', 'spatial_support': 'study_area',
             'location_ids': ['basin'], 'temporal_support': 'illustrative year', 'paired_baseline': True},
            {'name': 'treated_area_proxy', 'unit': 'ha', 'spatial_support': 'parcel',
             'location_ids': ['A', 'B'], 'temporal_support': 'implementation snapshot'}],
    }
    study = {'schema_version': 1, 'evaluation': 'evaluation.yaml',
             'strategies': [{'name': 'first', 'strategy': 'strategy.yaml'}],
             'execution': {'retention': retention, 'batch_size': 2, 'quantile_sample_size': 10},
             'plots': {'kinds': ['distribution'], 'metric': 'recharge_volume', 'location': 'basin'}}
    # Use LF fixtures so the portability test can make a genuine CRLF copy on any OS.
    for name, data in [('study', study), ('strategy', strategy), ('evaluation', evaluation)]:
        (root / f'{name}.yaml').write_text(yaml.safe_dump(data), encoding='utf-8', newline='\n')
    return root / 'study.yaml'


def _identity():
    """Build consistent source-identity fields for release-evidence tests.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    return dict(configuration_sha256='a'*64, scientific_inputs_sha256='b'*64,
                evaluation_contract_sha256=evaluation_contract_sha256(),
                framework_source_sha256=framework_source_sha256(),
                evaluator_source_sha256=evaluator_source_sha256('reference_backend.inventory_demo:create_evaluator'))


def _acceptance():
    """Build a complete evaluator acceptance report for release-gate tests.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    checks = dict.fromkeys(ACCEPTANCE_CHECKS, True)
    cases = [{'strategy': 'first', 'parameter_set_id': 1, 'inventory_ids': [1, 2], 'replicate_id': 1,
              'validated_evaluations': 5, 'checks': checks.copy(), 'closed_lifetimes': 3,
              'optional_close_hooks_called': 0, 'result_sha256': 'd'*64}]
    return dict(acceptance_schema_version=5, scope=ACCEPTANCE_SCOPE,
                factory='reference_backend.inventory_demo:create_evaluator', operating_system=platform.system(),
                runtime=runtime_identity(), checks=checks, cases=cases, probe_case_count=1,
                result_sha256=content_digest(cases), **_identity())


def _portability(system):
    """Build a completed platform-portability report for gate validation.

    Parameters
    ----------
    system : object
        System supplied by the fixture or patched caller.

    Returns
    -------
    dict
        Mapping of the configured fields returned to the caller.
    """
    rows = [{'strategy': 'first', 'inventories': 3, 'evaluations': 3, 'summary_sha256': 'e'*64,
             'retained_inventories': {'count': 3, 'sha256': 'f'*64},
             'retained_evaluations': {'count': 3, 'sha256': '1'*64}}]
    return dict(portability_schema_version=5, scope=PORTABILITY_SCOPE,
                factory='reference_backend.inventory_demo:create_evaluator', operating_system=system,
                runtime=runtime_identity(), process_start_method='spawn', workers=2,
                strategy_count=1, inventory_count=3, evaluation_count=3, plot_count=1,
                checks=dict.fromkeys(PORTABILITY_CHECKS, True), strategies=rows,
                result_sha256=content_digest(rows), report_sha256='2'*64, **_identity())


def _write(root, name, data):
    """Write the configuration or result artifact required by the test.

    Parameters
    ----------
    root : pathlib.Path
        Path used for the root fixture or test output.
    name : str
        Name used to identify the fixture, table or output in this test.
    data : object
        Synthetic data consumed or modified by the test helper.

    Returns
    -------
    pathlib.Path
        Constructed or selected ``target`` fixture value.
    """
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    target.write_text(json.dumps(data), encoding='utf-8')
    return target


def test_real_acceptance_checks_repeatability_and_optional_cleanup(tmp_path):
    """Verify real acceptance checks repeatability and optional cleanup.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    marker = tmp_path / 'closed.jsonl'
    study = _study(tmp_path / 'inputs', fixture=True, options={'marker_file': str(marker)})
    result = acceptance.accept_study(study)
    assert result['acceptance_schema_version'] == 5
    assert result['scope'] == ACCEPTANCE_SCOPE
    assert all(result['checks'].values())
    assert result['cases'][0]['validated_evaluations'] == 5
    assert result['cases'][0]['optional_close_hooks_called'] == 3
    assert [json.loads(row)['closed_after_calls'] for row in marker.read_text().splitlines()] == [3, 1, 1]
    assert result['configuration_sha256'] == source_identity(study)['configuration_sha256']


def test_acceptance_rejects_state_carried_between_inventory_calls(tmp_path):
    """Verify acceptance rejects state carried between inventory calls.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    study = _study(tmp_path / 'inputs', fixture=True, options={'leak_state': True})
    with pytest.raises(ValueError, match='same_instance_repeat'):
        acceptance.accept_study(study)


def test_failed_acceptance_keeps_previous_evidence(tmp_path):
    """Verify failed acceptance keeps previous evidence.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    study = _study(tmp_path / 'inputs', fixture=True, options={'fail_close': True})
    target = tmp_path / 'acceptance.json'
    target.write_bytes(b'previous evidence')
    with pytest.raises(RuntimeError, match='injected evaluator close failure'):
        acceptance.main([str(study), str(target)])
    assert target.read_bytes() == b'previous evidence'
    assert not list(tmp_path.glob('*.tmp'))


def test_input_output_overlap_is_rejected_before_evaluator_runs(tmp_path, monkeypatch):
    """Verify input output overlap is rejected before evaluator runs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    study = _study(tmp_path / 'inputs')
    before = study.read_bytes()
    monkeypatch.setattr(acceptance, 'accept_study', lambda *a, **k: pytest.fail('must protect inputs before execution'))
    with pytest.raises(ValueError, match='overlap'):
        acceptance.main([str(study), str(study)])
    assert study.read_bytes() == before


def test_framework_source_target_is_rejected_before_evaluator_runs(tmp_path, monkeypatch):
    """Verify framework source target is rejected before evaluator runs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    study = _study(tmp_path / 'inputs')
    source = Path(acceptance.__file__).resolve()
    original = source.read_bytes()
    monkeypatch.setattr(acceptance, 'accept_study', lambda *a, **k: pytest.fail('must protect source before execution'))
    with pytest.raises(ValueError, match='overlap'):
        acceptance.main([str(study), str(source)])
    assert source.read_bytes() == original


def test_identity_is_path_independent_and_tracks_scientific_assets(tmp_path):
    """Verify identity is path independent and tracks scientific assets.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    study = _study(tmp_path / 'first')
    asset = study.parent / 'assets'
    asset.mkdir()
    (asset / 'data.csv').write_bytes(b'id,value\nA,1\n')
    evaluation = study.parent / 'evaluation.yaml'
    data = yaml.safe_load(evaluation.read_text())
    data['input_files'] = {'reference': 'assets'}
    evaluation.write_text(yaml.safe_dump(data), encoding='utf-8', newline='\n')
    initial = source_identity(study)
    copied = tmp_path / 'second'
    shutil.copytree(study.parent, copied)
    for config in copied.glob('*.yaml'):
        config.write_bytes(config.read_bytes().replace(b'\n', b'\r\n'))
    assert source_identity(copied / 'study.yaml') == initial
    (copied / 'assets/data.csv').write_bytes(b'id,value\nA,2\n')
    changed = source_identity(copied / 'study.yaml')
    assert changed['scientific_inputs_sha256'] != initial['scientific_inputs_sha256']
    assert changed['configuration_sha256'] == initial['configuration_sha256']


@pytest.mark.parametrize('retention', ['summary', 'detailed'])
def test_real_spawn_resume_and_reporting_evidence(tmp_path, retention):
    """Verify real spawn resume and reporting evidence.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    retention : str
        Retention selected by the parameterized test.
    """
    pytest.importorskip('matplotlib')
    study = _study(tmp_path / 'inputs', retention=retention)
    report = portability.verify_portability(study, workers=2)
    assert report['operating_system'] == platform.system()
    assert report['process_start_method'] == 'spawn'
    assert report['workers'] == 2 and report['inventory_count'] == 3
    assert report['evaluation_count'] == 3 and all(report['checks'].values())
    assert report['strategies'][0]['retained_evaluations']['count'] == (0 if retention == 'summary' else 3)
    assert report['plot_count'] == 2  # Scenario and paired-change distributions.
    path = _write(tmp_path, 'local.json', report)
    result = release_gate.evaluate_release_gate(**{platform.system().lower(): path})
    assert not result['ready']


def test_replicated_study_spawn_resume_and_precision_report(tmp_path):
    """Count both studies while preserving one verified row per strategy.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study and release evidence directory supplied by pytest.
    """
    study = _study(tmp_path / 'inputs')
    config = yaml.safe_load(study.read_bytes())
    strategy = yaml.safe_load((study.parent / 'strategy.yaml').read_bytes())
    config['strategies'].append(dict(strategy, name='second', max_placements=0))
    config['independent_replications'] = {'count': 2, 'comparisons': [{'left': 'first', 'right': 'second'}]}
    study.write_text(yaml.safe_dump(config), encoding='utf-8')
    evaluation = study.parent / 'evaluation.yaml'
    settings = yaml.safe_load(evaluation.read_bytes())
    settings['experiment'] = {'parameter_sets': 1, 'replicates': 2}
    evaluation.write_text(yaml.safe_dump(settings), encoding='utf-8')

    report = portability.verify_portability(study, workers=2)
    assert all(report['checks'].values())
    assert report['process_start_method'] == 'spawn' and report['plot_count'] == 0
    assert report['inventory_count'] == 12 and report['evaluation_count'] == 24
    assert [row['strategy'] for row in report['strategies']] == ['first', 'second']
    for row in report['strategies']:
        assert row['retained_inventories']['count'] == row['inventories'] == 6
        assert row['retained_evaluations']['count'] == row['evaluations'] == 12
    path = _write(tmp_path, 'replicated.json', report)
    assert not release_gate.evaluate_release_gate(**{platform.system().lower(): path})['ready']


def test_verification_requires_meaningful_parallel_workload(tmp_path):
    """Verify verification requires meaningful parallel workload.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    study = _study(tmp_path / 'inputs')
    source = study.parent / 'strategy.yaml'
    config = yaml.safe_load(source.read_text())
    config['n_realizations'] = 1
    source.write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(ValueError, match='at least two'):
        portability.verify_portability(study)


def test_single_inventory_batches_cannot_claim_multiple_worker_execution(tmp_path):
    """Verify single inventory batches cannot claim multiple worker execution.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    study = _study(tmp_path / 'inputs')
    data = yaml.safe_load(study.read_text())
    data['execution']['batch_size'] = 1
    study.write_text(yaml.safe_dump(data), encoding='utf-8')
    with pytest.raises(ValueError, match='multiple worker sessions'):
        portability.verify_portability(study)


def test_local_verification_prepares_once_and_rechecks_each_stage(tmp_path):
    """Count one initial plan and one live recheck for each of three stages.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary study and evidence directories.
    """
    study = _study(tmp_path / 'inputs')
    with patch.object(study_inputs, 'prepare_study', wraps=study_inputs.prepare_study) as prepare:
        result = local_verification.run_local_verification(study, tmp_path / 'evidence')
    assert prepare.call_count == 6
    assert result['release_gate_status'] == 'pending_evidence'
    expected = source_identity(study)
    for key in ('acceptance_report', 'portability_report'):
        report = json.loads(Path(result[key]).read_bytes())
        assert {name: report[name] for name in expected} == expected


@pytest.mark.parametrize('name', ['study.yaml', 'strategy.yaml', 'evaluation.yaml'])
def test_changed_configuration_cannot_be_bound_to_prepared_inputs(tmp_path, monkeypatch, name):
    """Reject stale prepared records before constructing an evaluator.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the study inputs.
    monkeypatch : pytest.MonkeyPatch
        Fixture returning a plan captured before a file edit.
    name : str
        Name of the configuration edited after preparation.
    """
    study = _study(tmp_path / 'inputs')
    prepared = study_inputs.prepare_verification_study(study)
    path = study.parent / name
    path.write_bytes(path.read_bytes() + b'# changed after preparation\n')
    monkeypatch.setattr(acceptance, 'prepare_verification_study', lambda _: prepared)
    monkeypatch.setattr(acceptance, 'load_evaluator_factory', lambda _: pytest.fail('stale plan'))
    with pytest.raises(ValueError, match='Artifact hash mismatch'):
        acceptance.accept_study(study)


def test_acceptance_rejects_inputs_changed_during_probe(tmp_path, monkeypatch):
    """Verify acceptance rejects inputs changed during probe.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    study = _study(tmp_path / 'inputs')
    asset = study.parent / 'inputs.csv'
    asset.write_bytes(b'id,value\nA,1\n')
    evaluation = study.parent / 'evaluation.yaml'
    settings = yaml.safe_load(evaluation.read_bytes())
    settings['input_files'] = {'reference': asset.name}
    evaluation.write_text(yaml.safe_dump(settings), encoding='utf-8')
    load = acceptance.load_evaluator_factory

    def mutate_input(factory):
        """Edit a declared asset after the initial identity is known.

        Parameters
        ----------
        factory : str
            Configured evaluator factory name.

        Returns
        -------
        callable
            Adapter for the example evaluator, which accepts inline parameters only.
        """
        asset.write_bytes(b'id,value\nA,2\n')
        create = load(factory)
        return lambda parameters, assets: create(parameters, {})

    monkeypatch.setattr(acceptance, 'load_evaluator_factory', mutate_input)
    with pytest.raises(ValueError, match='changed during acceptance'):
        acceptance.accept_study(study)


@pytest.mark.parametrize('kind', ['acceptance', 'portability'])
@pytest.mark.parametrize('version', [1, 2, 3, 4, 5.0, True, None])
def test_historical_or_noninteger_schema_cannot_be_relabelled(tmp_path, kind, version):
    """Verify historical or noninteger schema cannot be relabelled.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    kind : str
        Variant of the synthetic input or operation to exercise.
    version : None or bool or float or int
        Version selected by the parameterized test.
    """
    report = _acceptance() if kind == 'acceptance' else _portability('Linux')
    report[f'{kind}_schema_version'] = version
    path = _write(tmp_path, 'old.json', report)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Regenerate verification evidence'):
        release_gate.evaluate_release_gate(**{kind if kind == 'acceptance' else 'linux': path})
    assert path.read_bytes() == before


def test_new_schema_with_old_scope_is_rejected(tmp_path):
    """Verify new schema with old scope is rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    report = _acceptance()
    report['scope'] = 'project_annual_bmi_black_box_verification'
    with pytest.raises(ValueError, match='schema or scope'):
        release_gate.evaluate_release_gate(acceptance=_write(tmp_path, 'old.json', report))


def test_root_success_flags_cannot_hide_failed_individual_probe(tmp_path):
    """Verify root success flags cannot hide failed individual probe.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    report = _acceptance()
    report['cases'][0]['checks']['same_instance_repeat'] = False
    report['result_sha256'] = content_digest(report['cases'])
    with pytest.raises(ValueError, match='completed repeatability'):
        release_gate.evaluate_release_gate(acceptance=_write(tmp_path, 'a.json', report))


def test_gate_rejects_stale_evaluator_entrypoint(tmp_path):
    """Verify gate rejects stale evaluator entrypoint.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    report = _acceptance()
    report['evaluator_source_sha256'] = '0'*64
    with pytest.raises(ValueError, match='different evaluator entrypoint source'):
        release_gate.evaluate_release_gate(acceptance=_write(tmp_path, 'a.json', report))


def test_gate_requires_two_platforms_and_matching_source_input_evidence(tmp_path):
    """Verify gate requires two platforms and matching source input evidence.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    paths = {k: _write(tmp_path, f'{k}.json', v) for k,v in {
        'acceptance': _acceptance(), 'windows': _portability('Windows'), 'linux': _portability('Linux')}.items()}
    assert not release_gate.evaluate_release_gate(acceptance=paths['acceptance'], linux=paths['linux'])['ready']
    assert release_gate.evaluate_release_gate(**paths)['ready']
    other = _portability('Linux')
    other['scientific_inputs_sha256'] = '9'*64
    paths['linux'] = _write(tmp_path, 'other.json', other)
    with pytest.raises(ValueError, match='different study configurations'):
        release_gate.evaluate_release_gate(**paths)


@pytest.mark.parametrize('field,value', [('process_start_method', 'fork'), ('workers', 1),
                                        ('inventory_count', 1), ('result_sha256', '0'*64),
                                        ('operating_system', 'Linux')])
def test_gate_rejects_incomplete_or_inconsistent_portability(tmp_path, field, value):
    """Verify gate rejects incomplete or inconsistent portability.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    field : str
        Input field whose value or validation is being exercised.
    value : object
        Candidate value supplied to the behavior under test.
    """
    report = _portability('Windows')
    report[field] = value
    with pytest.raises(ValueError):
        release_gate.evaluate_release_gate(windows=_write(tmp_path, 'p.json', report))


@pytest.mark.parametrize('field', ['configuration_sha256', 'evaluation_contract_sha256', 'framework_source_sha256', 'evaluator_source_sha256'])
def test_gate_rejects_invalid_identity(tmp_path, field):
    """Verify gate rejects invalid identity.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    field : str
        Input field whose value or validation is being exercised.
    """
    report = _acceptance()
    report[field] = 'invalid'
    with pytest.raises(ValueError, match='valid source and configuration'):
        release_gate.evaluate_release_gate(acceptance=_write(tmp_path, 'a.json', report))


def test_stale_other_platform_report_cannot_replace_local_evidence(tmp_path, monkeypatch):
    """Verify stale other platform report cannot replace local evidence.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    study = _study(tmp_path / 'inputs')
    directory = tmp_path / 'evidence'
    directory.mkdir()
    system = platform.system().lower()
    other = 'windows' if system == 'linux' else 'linux'
    historical = _portability(other.title())
    historical['portability_schema_version'] = 4
    _write(directory, f'{other}.json', historical)
    (directory / 'acceptance.json').write_bytes(b'old acceptance')
    (directory / f'{system}.json').write_bytes(b'old local')
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    monkeypatch.setattr(local_verification, 'accept_study', lambda *a, **k: pytest.fail('must reject historical evidence first'))
    with pytest.raises(ValueError, match='Regenerate verification evidence'):
        local_verification.run_local_verification(study, directory)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before


def test_failed_gate_does_not_replace_prior_report(tmp_path):
    """Verify failed gate does not replace prior report.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    broken = tmp_path / 'broken.json'
    broken.write_bytes(b'not json')
    target = tmp_path / 'review.json'
    target.write_bytes(b'previous review')
    with pytest.raises(ValueError, match='Malformed release evidence'):
        release_gate.main(['--linux', str(broken), '--report', str(target)])
    assert target.read_bytes() == b'previous review'


@pytest.mark.parametrize('fragment', [
    b'"duplicate": false, "duplicate": true',
    b'"nested": {"k": 1, "k": 2}',
    b'"value": NaN', b'"value": Infinity', b'"value": -Infinity', b'"value": 1e999',
])
def test_gate_rejects_invalid_json_even_in_supplemental_fields(tmp_path, fragment):
    """Reject ambiguous or nonfinite values before trusting any report fields.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the modified acceptance report.
    fragment : bytes
        Extra JSON object members that a permissive reader would accept.
    """
    path = tmp_path / 'acceptance.json'
    path.write_bytes(b'{' + fragment + b',' + json.dumps(_acceptance()).encode()[1:])
    with pytest.raises(ValueError, match='Malformed release evidence JSON'):
        release_gate.evaluate_release_gate(acceptance=path)


def test_gate_hashes_exact_input_bytes_and_still_requires_an_object(tmp_path):
    """Keep whitespace and CRLF in evidence digests and reject array roots.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the acceptance report.
    """
    path = tmp_path / 'acceptance.json'
    raw = json.dumps(_acceptance(), indent=2).replace('\n', '\r\n').encode() + b'\r\n'
    path.write_bytes(raw)
    review = release_gate.evaluate_release_gate(acceptance=path)
    assert review['evidence']['evaluator_acceptance']['sha256'] == sha256(raw).hexdigest()
    path.write_bytes(b'[' + raw + b']')
    with pytest.raises(ValueError, match='must contain a JSON object'):
        release_gate.evaluate_release_gate(acceptance=path)


def test_strict_gate_publishes_pending_status_and_exits_nonzero(tmp_path):
    """Verify strict gate publishes pending status and exits nonzero.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    target = tmp_path / 'pending.json'
    with pytest.raises(SystemExit) as exc:
        release_gate.main(['--report', str(target), '--require-ready'])
    assert exc.value.code == 1
    assert json.loads(target.read_text())['status'] == 'pending_evidence'


def test_reference_audit_accepts_public_contract_and_rejects_native_internals():
    """Verify reference audit accepts public contract and rejects native internals."""
    assert release_gate.audit_reference_evaluator()['passed']
    assert release_gate.audit_reference_evaluator('from basin_bmp_sim.contracts.evaluation import MetricSpec')['passed']
    with pytest.raises(ValueError, match='private framework'):
        release_gate.audit_reference_evaluator('from basin_bmp_sim.science.annual import evaluator')


def test_atomic_evidence_writer_rejects_nonfinite_without_touching_existing_file(tmp_path):
    """Verify atomic evidence writer rejects nonfinite without touching existing file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / 'report.json'
    path.write_bytes(b'valid previous evidence')
    with pytest.raises(ValueError):
        write_report(path, {'invalid': float('nan')})
    assert path.read_bytes() == b'valid previous evidence'
