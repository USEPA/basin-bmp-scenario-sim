"""Reject incomplete installed-wheel observations before release-gate promotion.

Receipt fixtures in this module are synthetic test data, never platform
acceptance evidence. Real installed workflows are exercised by the CI helper.
"""

from importlib import util
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest


SPEC = util.spec_from_file_location(
    'installed_distribution_verification',
    Path(__file__).resolve().parents[1] / 'scripts/verify_installed_distribution.py',
)
helper = util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


def _receipts(root):
    """Create bound synthetic Windows receipts in a native temporary directory.

    Parameters
    ----------
    root : pathlib.Path
        Existing test directory for the artifact and downloaded host files.

    Returns
    -------
    tuple
        Host directory, wheel identity file, and the two mutable receipt objects.
    """
    wheel = root / 'fixture.whl'
    wheel.write_bytes(b'Artifact identity fixture; not an installable wheel.')
    host = root / 'downloaded' / 'installed-wheel-Windows'
    evidence = host / 'evidence'
    evidence.mkdir(parents=True)
    for name in ('acceptance.json', 'windows.json'):
        (evidence / name).write_text('{"synthetic_fixture": true}\n', encoding='utf-8')
    installation = {
        'wheel_sha256': helper.file_digest(wheel),
        'prefix': 'C:\\verification\\environment',
        'python': 'synthetic Windows interpreter',
        'versions': {'basin-bmp-sim': '0.1.0', 'matplotlib': '3.8.0'},
        'origins': {'basin_bmp_sim': 'C:\\verification\\environment\\Lib\\site-packages\\basin_bmp_sim\\__init__.py'},
        'checked_wheel_members': {'basin_bmp_sim/__init__.py': 'a' * 64},
    }
    common = {
        'status': 'complete', 'operating_system': 'Windows',
        'wheel_sha256': helper.file_digest(wheel), 'script_sha256': helper.script_digest(),
        'example_sha256': {'study.yaml': 'b' * 64}, 'installation': installation,
    }
    core = dict(common, stage='core')
    reporting = json.loads(json.dumps(dict(common, stage='reporting')))
    reporting['evidence_sha256'] = helper.tree_digests(evidence)
    _write_receipts(host, core, reporting)
    return host, wheel, core, reporting


def _write_receipts(host, core, reporting):
    """Publish synthetic receipts with a fresh reference to the core bytes.

    Parameters
    ----------
    host : pathlib.Path
        Existing synthetic host directory.
    core : dict
        Core-stage fixture to write.
    reporting : dict
        Reporting-stage fixture whose core binding is updated.
    """
    path = host / 'core.json'
    path.write_text(json.dumps(core), encoding='utf-8')
    reporting['core_evidence_sha256'] = helper.file_digest(path)
    (host / 'reporting.json').write_text(json.dumps(reporting), encoding='utf-8')


def test_downloaded_windows_receipts_do_not_resolve_remote_paths(tmp_path):
    """Accept internally matching host paths without opening them on Linux.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Native temporary directory holding downloaded receipt fixtures.
    """
    host, wheel, _, _ = _receipts(tmp_path)
    result = helper.completed_host_evidence(host, wheel, 'Windows')
    assert result == {'acceptance': host / 'evidence/acceptance.json',
                      'portability': host / 'evidence/windows.json'}


@pytest.mark.parametrize('incomplete', ['missing', 'core', 'reporting'])
def test_raw_platform_reports_do_not_complete_an_unfinished_stage(tmp_path, incomplete):
    """Withhold existing scientific reports until both package stages finish.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated synthetic host directory.
    incomplete : str
        Missing reporting receipt or stage with an unsuccessful status.
    """
    host, wheel, core, reporting = _receipts(tmp_path)
    if incomplete == 'missing':
        (host / 'reporting.json').unlink()
    else:
        (core if incomplete == 'core' else reporting)['status'] = 'failed'
        _write_receipts(host, core, reporting)
    assert (host / 'evidence/windows.json').is_file()
    assert helper.completed_host_evidence(host, wheel, 'Windows') is None


@pytest.mark.parametrize('changed', ['wheel', 'helper', 'environment', 'versions', 'inputs', 'producer'])
def test_completed_receipts_reject_mixed_builds_or_hosts(tmp_path, changed):
    """Reject complete-looking evidence combined from incompatible executions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated synthetic receipt population.
    changed : str
        Build or host identity deliberately made inconsistent.
    """
    host, wheel, core, reporting = _receipts(tmp_path)
    if changed == 'wheel':
        wheel.write_bytes(b'A different artifact with the same filename.')
    elif changed == 'helper':
        reporting['script_sha256'] = 'c' * 64
    elif changed == 'environment':
        reporting['installation']['origins']['basin_bmp_sim'] = 'C:\\another\\checkout\\src\\basin_bmp_sim\\__init__.py'
    elif changed == 'versions':
        reporting['installation']['versions']['matplotlib'] = '3.9.0'
    elif changed == 'inputs':
        reporting['example_sha256']['study.yaml'] = 'd' * 64
    else:
        reporting['operating_system'] = 'Linux'
    _write_receipts(host, core, reporting)
    with pytest.raises(ValueError):
        helper.completed_host_evidence(host, wheel, 'Windows')


def test_reporting_binds_exact_core_receipt_bytes(tmp_path):
    """Detect replacement of the earlier receipt even with equivalent JSON.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary host directory containing the bound receipt pair.
    """
    host, wheel, _, _ = _receipts(tmp_path)
    path = host / 'core.json'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='completed core receipt'):
        helper.completed_host_evidence(host, wheel, 'Windows')


@pytest.mark.parametrize('change', ['missing', 'modified'])
def test_completed_receipts_require_original_scientific_evidence(tmp_path, change):
    """Reject a missing or replaced report behind a successful receipt.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary downloaded evidence directory.
    change : str
        Removal or byte modification of the referenced portability report.
    """
    host, wheel, _, _ = _receipts(tmp_path)
    report = host / 'evidence/windows.json'
    if change == 'missing':
        report.unlink()
    else:
        report.write_text('{"replacement": true}', encoding='utf-8')
    with pytest.raises(ValueError, match='Previously verified file changed'):
        helper.completed_host_evidence(host, wheel, 'Windows')


def test_evidence_receipt_cannot_reference_files_outside_its_directory(tmp_path):
    """Keep the promoted evidence population confined to its own directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated fixture directory containing a neighboring file.
    """
    host, wheel, core, reporting = _receipts(tmp_path)
    neighbor = host / 'neighbor.json'
    neighbor.write_text('{}', encoding='utf-8')
    reporting['evidence_sha256']['../neighbor.json'] = helper.file_digest(neighbor)
    _write_receipts(host, core, reporting)
    with pytest.raises(ValueError, match='Previously verified file changed'):
        helper.completed_host_evidence(host, wheel, 'Windows')


def test_failed_command_retains_exit_code_and_log(tmp_path):
    """Preserve a real child failure without marking the stage complete.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary external command and log directory.
    """
    (tmp_path / 'logs').mkdir()
    commands = []
    with pytest.raises(RuntimeError, match='exit code 7'):
        helper.run_command([sys.executable, '-I', '-c', "print('fixture failure'); raise SystemExit(7)"],
                           tmp_path, tmp_path, commands, 'failed_command')
    assert commands[0]['returncode'] == 7
    assert 'fixture failure' in (tmp_path / 'logs/failed_command.log').read_text()
    assert not (tmp_path / 'core.json').exists()


def test_installation_probe_rejects_inherited_system_packages(tmp_path):
    """Reject an actual venv that could mask missing dependencies.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for a disposable venv without pip bootstrapping.
    """
    environment = tmp_path / 'inherited'
    # Match python -m venv. A copied relocatable POSIX interpreter can lose
    # its standard library before the probe sees the environment settings.
    venv.EnvBuilder(system_site_packages=True, with_pip=False,
                    symlinks=os.name != 'nt').create(environment)
    python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    wheel = tmp_path / 'unused.whl'
    wheel.write_bytes(b'Probe must reject the environment before reading this artifact.')
    result = subprocess.run([str(python), '-I', '-c', helper.INSTALLATION_PROBE,
                             str(wheel)], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Virtual environment must exclude system site packages' in result.stderr


def test_helper_identity_ignores_checkout_line_endings(tmp_path, monkeypatch):
    """Permit the same verification source on Windows and Linux checkouts.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary source file with controlled line endings.
    monkeypatch : pytest.MonkeyPatch
        Fixture redirecting only the helper's source-identity read.
    """
    source = tmp_path / 'helper.py'
    source.write_bytes(b'first line\nsecond line\n')
    monkeypatch.setattr(helper, '__file__', str(source))
    expected = helper.script_digest()
    source.write_bytes(b'first line\r\nsecond line\r\n')
    assert helper.script_digest() == expected
