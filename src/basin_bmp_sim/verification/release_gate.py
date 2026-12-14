"""Review matching local evidence for the supported evaluator/study workflows.

Evidence is unsigned JSON, not an attestation or scientific validation. The
gate requires actual Windows and Linux runs; an absent platform stays missing.
"""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from importlib import resources
import json
from pathlib import Path
import re

from basin_bmp_sim.verification.evidence_io import write_report
from basin_bmp_sim.verification.release_evidence import (
    content_digest, evaluation_contract_sha256, evaluator_source_sha256, framework_source_sha256,
)
from basin_bmp_sim.verification.report_contract import (
    ACCEPTANCE_CHECKS, PORTABILITY_CHECKS, GATE_SCHEMA_VERSION, IDENTITY_FIELDS,
    validate_report_contract,
)


def audit_reference_evaluator(source: str | None = None) -> dict:
    """Statically check the bundled callable example's framework imports.

    Parameters
    ----------
    source : str or None, optional
        Python source text to inspect; None reads the bundled inventory
        demonstration evaluator.

    Returns
    -------
    dict
        Observed import list and successful public-boundary audit; forbidden
        framework imports raise ValueError.
    """
    if source is None:
        source = resources.files('reference_backend').joinpath('inventory_demo.py').read_text(encoding='utf-8')
    checked = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        checked.update(name for name in names if name == 'basin_bmp_sim' or name.startswith('basin_bmp_sim.'))
    forbidden = checked - {'basin_bmp_sim.contracts.evaluation'}
    if forbidden:
        raise ValueError('Reference evaluator imports private framework APIs: ' + ', '.join(sorted(forbidden)))
    return {'passed': not forbidden, 'project_imports': sorted(checked),
            'scope': 'static imports in reference_backend.inventory_demo'}


def _read_report(path):
    """Read one evidence object and retain its exact file identity.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    tuple of dict and dict
        Decoded report and origin metadata containing resolved filename and raw-
        byte digest.
    """
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError('Release evidence must be a file')
    raw = path.read_bytes()
    try:
        report = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Malformed release evidence JSON: {path}') from exc
    if not isinstance(report, dict):
        raise ValueError('Release evidence must contain a JSON object')
    return report, {'file': str(path), 'sha256': sha256(raw).hexdigest()}


def _sha(value):
    """Check the canonical representation of a SHA-256 digest.

    Parameters
    ----------
    value : object
        Input value whose representation or validity is being checked.

    Returns
    -------
    bool
        True only for a lowercase hexadecimal string with exactly 64 characters.
    """
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _integer(value, low=0, high=None):
    """Check a nonboolean Python integer against inclusive bounds.

    Parameters
    ----------
    value : object
        Input value whose representation or validity is being checked.
    low : int, optional
        Inclusive minimum, default zero.
    high : int or None, optional
        Inclusive maximum, or None for no upper bound.

    Returns
    -------
    bool
        True only when the input is a Python integer within the specified range.
    """
    return type(value) is int and value >= low and (high is None or value <= high)


def _checks(data, required):
    """Require exactly the expected observed checks with literal True results.

    Parameters
    ----------
    data : dict
        Decoded verification report whose schema, checks and source identities
        are being validated.
    required : sequence of str
        Complete set of required verification check names.

    Returns
    -------
    bool
        True when the report contains every required check, no additional check
        and no unsuccessful check.
    """
    checks = data.get('checks')
    return isinstance(checks, dict) and set(checks) == set(required) and all(checks[k] is True for k in required)


def _validate_identity(data, label):
    """Require well-formed evidence matching the installed contract and source.

    Parameters
    ----------
    data : dict
        Decoded verification report whose schema, checks and source identities
        are being validated.
    label : str
        Context included in validation errors and diagnostics.

    Returns
    -------
    tuple of str
        Validated source/configuration digest tuple in the shared identity-field
        order.
    """
    identity = tuple(data.get(name) for name in IDENTITY_FIELDS)
    if not all(_sha(value) for value in identity):
        raise ValueError(f'{label} lacks valid source and configuration hashes')
    if data['evaluation_contract_sha256'] != evaluation_contract_sha256():
        raise ValueError(f'{label} was generated for a different evaluator contract')
    if data['framework_source_sha256'] != framework_source_sha256():
        raise ValueError(f'{label} was generated for different framework source code or bundled data')
    factory, runtime = data.get('factory'), data.get('runtime')
    if (not isinstance(factory, str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', factory)
            or not isinstance(runtime, dict) or not isinstance(runtime.get('python'), str)
            or not runtime['python'] or not isinstance(runtime.get('implementation'), str)
            or not isinstance(runtime.get('distributions'), dict)):
        raise ValueError(f'{label} lacks evaluator or runtime identity')
    if data['evaluator_source_sha256'] != evaluator_source_sha256(factory):
        raise ValueError(f'{label} was generated for different evaluator entrypoint source')
    return identity


def _validate_acceptance(data):
    """Validate complete evaluator probes and their installed source identity.

    Parameters
    ----------
    data : dict
        Decoded verification report whose schema, checks and source identities
        are being validated.

    Returns
    -------
    tuple of str
        Validated acceptance configuration and source identity.
    """
    validate_report_contract(data, 'acceptance')
    cases = data.get('cases')
    if (data.get('operating_system') not in {'Windows', 'Linux'}
            or not _checks(data, ACCEPTANCE_CHECKS) or not isinstance(cases, list) or not cases
            or data.get('probe_case_count') != len(cases) or type(data.get('probe_case_count')) is not int):
        raise ValueError('Evaluator acceptance evidence is incomplete')
    identities = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Evaluator acceptance case must be an object')
        ids = case.get('inventory_ids')
        if (not isinstance(case.get('strategy'), str) or not case['strategy']
                or not _integer(case.get('parameter_set_id'), 1)
                or not isinstance(ids, list) or len(ids) != 2 or not all(_integer(i, 1) for i in ids)
                or ids[0] == ids[1] or case.get('replicate_id') != 1 or type(case.get('replicate_id')) is not int
                or not _checks(case, ACCEPTANCE_CHECKS)
                or type(case.get('validated_evaluations')) is not int or case['validated_evaluations'] != 5
                or type(case.get('closed_lifetimes')) is not int or case['closed_lifetimes'] != 3
                or not _integer(case.get('optional_close_hooks_called'), 0, 3)
                or not _sha(case.get('result_sha256'))):
            raise ValueError('Evaluator acceptance lacks completed repeatability or lifetime probes')
        identity = (case['strategy'], case['parameter_set_id'])
        if identity in identities:
            raise ValueError('Duplicate evaluator acceptance case')
        identities.add(identity)
    if data.get('result_sha256') != content_digest(cases):
        raise ValueError('Evaluator acceptance case digest differs')
    return _validate_identity(data, 'Acceptance report')


def _validate_portability(data, system):
    """Validate observed spawn, resume, reporting and scientific comparison evidence.

    Parameters
    ----------
    data : dict
        Decoded verification report whose schema, checks and source identities
        are being validated.
    system : {'Windows', 'Linux'}
        Operating system whose observed portability evidence is required.

    Returns
    -------
    tuple of str
        Validated portability configuration and source identity for the
        requested platform.
    """
    validate_report_contract(data, 'portability')
    rows = data.get('strategies')
    if (data.get('operating_system') != system or data.get('process_start_method') != 'spawn'
            or not _integer(data.get('workers'), 2, 64) or not _checks(data, PORTABILITY_CHECKS)
            or not isinstance(rows, list) or not rows or data.get('strategy_count') != len(rows)
            or type(data.get('strategy_count')) is not int or not _integer(data.get('plot_count'))
            or not _sha(data.get('report_sha256'))):
        raise ValueError(f'{system} report lacks completed spawned-study, resume or reporting checks')
    names = set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('strategy'), str)
                or not row['strategy'] or row['strategy'] in names
                or not _integer(row.get('inventories'), 2) or not _integer(row.get('evaluations'), row['inventories'])
                or not _sha(row.get('summary_sha256'))):
            raise ValueError(f'{system} report has invalid scientific result counts or identity')
        names.add(row['strategy'])
        for key, limit in (('retained_inventories', row['inventories']), ('retained_evaluations', row['evaluations'])):
            records = row.get(key)
            if (not isinstance(records, dict) or not _integer(records.get('count'), 0, limit)
                    or not _sha(records.get('sha256'))):
                raise ValueError(f'{system} report lacks retained-record comparison evidence')
    if (type(data.get('inventory_count')) is not int or data['inventory_count'] != sum(r['inventories'] for r in rows)
            or type(data.get('evaluation_count')) is not int or data['evaluation_count'] != sum(r['evaluations'] for r in rows)
            or data.get('result_sha256') != content_digest(rows)):
        raise ValueError(f'{system} scientific result digest or totals differ')
    return _validate_identity(data, f'{system} portability report')


def evaluate_release_gate(*, acceptance=None, windows=None, linux=None) -> dict:
    """Require matching configured-input/source identities and both real platforms.

    Scientific result hashes are compared serial/parallel within each platform.
    They need not match across operating systems or dependency builds.

    Parameters
    ----------
    acceptance : str or pathlib.Path or None, optional
        Acceptance report to validate, or None to record missing evidence.
    windows : str or pathlib.Path or None, optional
        Observed Windows portability report, or None to record missing evidence.
    linux : str or pathlib.Path or None, optional
        Observed Linux portability report, or None to record missing evidence.

    Returns
    -------
    dict
        Release-review status, validated evidence identities and remaining
        missing checks; malformed or mismatched supplied evidence raises
        ValueError.
    """
    audit = audit_reference_evaluator()
    checks = {'reference_evaluator_public_imports': 'passed' if audit['passed'] else 'failed'}
    evidence, identity, factory = {}, None, None
    for label, path, validate in (
        ('evaluator_acceptance', acceptance, _validate_acceptance),
        ('windows_study_portability', windows, lambda data: _validate_portability(data, 'Windows')),
        ('linux_study_portability', linux, lambda data: _validate_portability(data, 'Linux')),
    ):
        if path is None:
            checks[label] = 'missing'
            continue
        data, origin = _read_report(path)
        current = validate(data)
        if identity is not None and current != identity:
            raise ValueError('Release reports refer to different study configurations, scientific inputs or source')
        if factory is not None and data['factory'] != factory:
            raise ValueError('Release reports refer to different evaluator factories')
        identity, factory = current, data['factory']
        checks[label] = 'passed'
        evidence[label] = origin
    ready = all(value == 'passed' for value in checks.values())
    return {
        'release_gate_schema_version': GATE_SCHEMA_VERSION,
        'status': 'ready_for_architecture_release_review' if ready else 'pending_evidence',
        'ready': ready, 'checks': checks, 'evidence': evidence,
        'factory': factory, 'identity': dict(zip(IDENTITY_FIELDS, identity)) if identity else None,
        'evaluation_contract_sha256': evaluation_contract_sha256(),
        'framework_source_sha256': framework_source_sha256(), 'reference_evaluator_audit': audit,
        'limitations': [
            'Reports are local unsigned JSON; confirm their provenance independently.',
            'Readiness covers the declared verification workloads, not every model, input or failure mode.',
            'Scientific validity and undeclared transitive evaluator dependencies are outside these software verification checks.',
            'Runtime versions are recorded; bitwise numerical agreement across operating systems is not asserted.',
        ],
    }


def main(argv=None):
    """Review available release evidence and optionally require a ready result.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.
    """
    parser = argparse.ArgumentParser(description='Review evaluator acceptance and Windows/Linux study verification evidence.')
    parser.add_argument('--acceptance')
    parser.add_argument('--windows')
    parser.add_argument('--linux')
    parser.add_argument('--report')
    parser.add_argument('--require-ready', action='store_true')
    args = parser.parse_args(argv)
    report = evaluate_release_gate(acceptance=args.acceptance, windows=args.windows, linux=args.linux)
    if args.report:
        write_report(args.report, report, protected=(args.acceptance, args.windows, args.linux))
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.require_ready and not report['ready']:
        parser.exit(1, 'Architecture release gate: required evidence is missing\n')


if __name__ == '__main__':
    main()
