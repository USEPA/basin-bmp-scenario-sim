"""Exercise one wheel in an isolated virtual environment outside the checkout.

Install the wheel once. Run the ``core`` and ``reporting`` checks in order in
that same environment. This script does not install packages or synthesize
evidence for another platform.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
from time import perf_counter


INSTALLATION_PROBE = r'''
import base64, csv, hashlib, importlib, importlib.metadata, io, json
from pathlib import Path
import sys, zipfile

wheel = Path(sys.argv[1]).resolve(strict=True)
prefix = Path(sys.prefix).resolve()
if sys.prefix == sys.base_prefix or not sys.flags.isolated:
    raise ValueError('Use the isolated interpreter of a virtual environment')
cfg = dict((key.strip().lower(), value.strip().lower()) for key, value in
           (line.split('=', 1) for line in (prefix / 'pyvenv.cfg').read_text().splitlines() if '=' in line))
if cfg.get('include-system-site-packages') != 'false':
    raise ValueError('Virtual environment must exclude system site packages')
distribution = importlib.metadata.distribution('basin-bmp-sim')
direct_url = json.loads(distribution.read_text('direct_url.json') or '{}')
if direct_url.get('dir_info', {}).get('editable'):
    raise ValueError('Editable project installations are not accepted')
# Exercise native bindings as well as checking distribution metadata. Importing
# the Whitebox frontend does not instantiate the tool or download its executable.
dependencies = ['numpy', 'pandas', 'yaml', 'matplotlib', 'python_calamine',
                'geopandas', 'shapely', 'pyproj', 'rasterio', 'pyogrio', 'fiona',
                'requests', 'urllib3', 'whitebox', 'psutil', 'pytest', 'pyarrow', 'xlsxwriter']
for name in dependencies:
    importlib.import_module(name)
origins = {}
for name in ['basin_bmp_sim', 'reference_backend.inventory_demo']:
    origin = Path(importlib.import_module(name).__file__).resolve()
    if not origin.is_relative_to(prefix):
        raise ValueError('Imported project source is outside this environment: ' + str(origin))
    origins[name] = str(origin)
checked = {}
with zipfile.ZipFile(wheel) as archive:
    if archive.testzip() is not None:
        raise ValueError('Wheel ZIP integrity failed')
    names = archive.namelist()
    record_name, = [name for name in names if name.endswith('.dist-info/RECORD')]
    records = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
    for name, digest, size in records:
        if not digest:
            if name != record_name:
                raise ValueError('Wheel member lacks its RECORD digest: ' + name)
            continue
        if name not in names or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Invalid wheel RECORD member: ' + name)
        expected = archive.read(name)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(expected).digest()).decode().rstrip('=')
        if digest != 'sha256=' + encoded or int(size) != len(expected):
            raise ValueError('Wheel RECORD does not match its member bytes: ' + name)
        installed = Path(distribution.locate_file(name)).resolve()
        if not installed.is_relative_to(prefix) or not installed.is_file():
            raise ValueError('Wheel member is not installed in this environment: ' + name)
        if installed.read_bytes() != expected:
            raise ValueError('Installed bytes differ from the wheel: ' + name)
        checked[name] = hashlib.sha256(expected).hexdigest()
    required = ['reference_backend/inventory_demo.py',
                'basin_bmp_sim/data/afo/manure_excretion_reference.csv']
    if not all(name in checked for name in required):
        raise ValueError('Required evaluator or package data is missing')
    licenses = [name for name in checked if '.dist-info/' in name and name.endswith('/license.md')]
    if len(licenses) != 1:
        raise ValueError('Wheel license is missing or ambiguous')
expected_commands = {'basin-bmp-generate', 'basin-bmp-analyze', 'basin-bmp-stream',
                     'basin-bmp-plot', 'basin-bmp-run', 'basin-bmp-report'}
commands = {entry.name: entry.value for entry in distribution.entry_points if entry.group == 'console_scripts'}
if set(commands) != expected_commands:
    raise ValueError('Installed console entry points do not match the package contract')
print(json.dumps({'wheel_sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
 'prefix': str(prefix), 'python': sys.version, 'isolated': bool(sys.flags.isolated),
 'system_site_packages': False, 'origins': origins, 'imported_dependencies': dependencies,
 'checked_wheel_members': checked, 'console_scripts': commands,
 'versions': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}))
'''

DERIVE_STUDY = r'''
from pathlib import Path
import yaml
p = Path('examples/independent/study.yaml')
study = yaml.safe_load(p.read_text(encoding='utf-8'))
study['execution']['retention'] = 'detailed'
study['execution']['batch_size'] = 2
with p.with_name('verification_study.yaml').open('w', encoding='utf-8', newline='\n') as stream:
    yaml.safe_dump(study, stream, sort_keys=False)
'''


def file_digest(path):
    """Return the SHA-256 identity of a file.

    Parameters
    ----------
    path : pathlib.Path
        Existing file to read.

    Returns
    -------
    str
        Lowercase hexadecimal content digest.
    """
    return sha256(path.read_bytes()).hexdigest()


def script_digest():
    """Identify this helper while normalizing platform text line endings.

    Returns
    -------
    str
        SHA-256 of UTF-8 source with universal newlines, permitting matching
        Linux and Windows checkouts to validate each other's receipts.
    """
    return sha256(Path(__file__).read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def tree_digests(directory):
    """Record identities of regular files beneath a directory.

    Parameters
    ----------
    directory : pathlib.Path
        Existing directory to inspect without following symbolic links.

    Returns
    -------
    dict
        Relative POSIX paths mapped to exact file hashes.
    """
    return {path.relative_to(directory).as_posix(): file_digest(path)
            for path in sorted(directory.rglob('*'))
            if path.is_file() and not path.is_symlink()}


def verify_digests(directory, expected):
    """Reject changed or missing files in a previously recorded population.

    Parameters
    ----------
    directory : pathlib.Path
        Parent of the recorded relative paths.
    expected : dict
        Previously recorded file identities.
    """
    for name, digest in expected.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file() or file_digest(path) != digest:
            raise ValueError('Previously verified file changed: ' + str(path))


def read_json(path):
    """Read a UTF-8 JSON evidence object.

    Parameters
    ----------
    path : pathlib.Path
        Existing JSON file.

    Returns
    -------
    dict
        Decoded object.
    """
    return json.loads(path.read_text(encoding='utf-8'))


def run_command(command, workspace, output, commands, label):
    """Execute an argument vector with a sanitized environment and saved log.

    Parameters
    ----------
    command : list of str
        Program and arguments without shell interpretation.
    workspace : pathlib.Path
        External working directory for the child process.
    output : pathlib.Path
        Stage evidence directory.
    commands : list
        Mutable collection receiving observed command results.
    label : str
        Unique log basename for this invocation.

    Returns
    -------
    pathlib.Path
        Log containing both child output streams.
    """
    environment = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        environment.pop(name, None)
    environment['PYTHONNOUSERSITE'] = '1'
    log = output / 'logs' / (label + '.log')
    started = perf_counter()
    with log.open('x', encoding='utf-8') as stream:
        result = subprocess.run(command, cwd=workspace, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    commands.append({'command': command, 'cwd': str(workspace),
                     'returncode': result.returncode, 'seconds': perf_counter() - started,
                     'log': str(log.relative_to(output))})
    if result.returncode:
        raise RuntimeError(f'{label} failed with exit code {result.returncode}; see {log}')
    return log


def command_path(name):
    """Locate a console executable belonging to the current environment.

    Parameters
    ----------
    name : str
        Installed project console-script name.

    Returns
    -------
    str
        Absolute executable path, including the Windows suffix when required.
    """
    executable = Path(sysconfig.get_path('scripts')) / (name + ('.exe' if os.name == 'nt' else ''))
    if not executable.is_file():
        raise ValueError('Console script is not installed: ' + str(executable))
    return str(executable)


def check_run(directory, evaluations, retained, source_hashes=None):
    """Check completed counts, retained rows and original inventory identities.

    Parameters
    ----------
    directory : pathlib.Path
        Completed stream directory.
    evaluations : int
        Expected scientific evaluation count for the shipped fixture.
    retained : bool
        Whether all inventories and responses should be retained.
    source_hashes : dict or None, optional
        Original standalone inventory digests keyed by integer inventory ID.

    Returns
    -------
    dict
        Observed completed and retained counts.
    """
    manifest = read_json(directory / 'run_manifest.json')
    if (manifest['status'] != 'complete' or manifest['completed_inventories'] != 12
            or manifest['completed_evaluations'] != evaluations):
        raise ValueError('Unexpected completed fixture population: ' + str(directory))
    with sqlite3.connect((directory / 'stream.sqlite').resolve().as_uri() + '?mode=ro', uri=True) as database:
        inventories = database.execute('SELECT COUNT(*) FROM inventories').fetchone()[0]
        rows = [json.loads(row[0]) for row in database.execute('SELECT payload FROM evaluations')]
    if inventories != (12 if retained else 0) or len(rows) != (evaluations if retained else 0):
        raise ValueError('Retained rows do not match the configured fixture')
    if source_hashes is not None and any(row['inventory_sha256'] != source_hashes[row['realization_id']]
                                         for row in rows):
        raise ValueError('Scientific evaluation changed an original inventory identity')
    return {'inventories': 12, 'evaluations': evaluations,
            'retained_inventories': inventories, 'retained_evaluations': len(rows)}


def check_figures(directory):
    """Verify every declared figure exists and belongs to its report index.

    Parameters
    ----------
    directory : pathlib.Path
        Directory containing a completed plot index and its SVG files.

    Returns
    -------
    int
        Number of declared figures.
    """
    index = read_json(directory / 'plot_index.json')
    plots = index['plots']
    if not plots or any(not (directory / plot['file']).is_file() for plot in plots):
        raise ValueError('Plot index does not identify a complete figure set')
    return len(plots)


def completed_host_evidence(directory, wheel, system):
    """Validate completed stage receipts before promoting one host's evidence.

    Parameters
    ----------
    directory : pathlib.Path
        Downloaded or local stage output containing core/reporting receipts.
    wheel : pathlib.Path
        The single wheel artifact used by every platform job.
    system : str
        Actual producer platform, either ``Linux`` or ``Windows``. The caller
        derives this from its platform job, not from a report filename.

    Returns
    -------
    dict or None
        Paths under ``acceptance`` and ``portability`` after all bindings pass,
        or None when a required stage receipt is missing or incomplete.

    Raises
    ------
    ValueError
        Complete receipts are malformed, incompatible or changed, or the
        referenced local evidence is missing or does not match its digest.
    """
    directory, wheel = Path(directory).resolve(), Path(wheel).resolve(strict=True)
    if system not in {'Linux', 'Windows'}:
        raise ValueError('Producer platform must be Linux or Windows')
    core_path, reporting_path = directory / 'core.json', directory / 'reporting.json'
    if not core_path.is_file() or not reporting_path.is_file():
        return None
    try:
        core, reporting = read_json(core_path), read_json(reporting_path)
        if not isinstance(core, dict) or not isinstance(reporting, dict):
            raise ValueError('Stage receipts must be JSON objects')
        if core.get('status') != 'complete' or reporting.get('status') != 'complete':
            return None
        wheel_sha, helper_sha = file_digest(wheel), script_digest()
        for stage, receipt in [('core', core), ('reporting', reporting)]:
            if (receipt['stage'] != stage or receipt['operating_system'] != system
                    or receipt['wheel_sha256'] != wheel_sha or receipt['script_sha256'] != helper_sha
                    or receipt['installation']['wheel_sha256'] != wheel_sha):
                raise ValueError('Complete stage receipt does not match its producer, wheel or helper')
        if reporting['core_evidence_sha256'] != file_digest(core_path):
            raise ValueError('Reporting receipt no longer identifies its completed core receipt')
        for key in ('prefix', 'python', 'origins', 'checked_wheel_members', 'versions'):
            if not core['installation'][key] or core['installation'][key] != reporting['installation'][key]:
                raise ValueError('Core and reporting used different installed environments')
        if (not isinstance(core['example_sha256'], dict) or not core['example_sha256']
                or core['example_sha256'] != reporting['example_sha256']):
            raise ValueError('Core and reporting do not identify the same example inputs')
        hashes = reporting['evidence_sha256']
        name = system.lower() + '.json'
        if not isinstance(hashes, dict) or not {'acceptance.json', name} <= set(hashes):
            raise ValueError('Completed reporting receipt lacks current-host evidence identities')
        verify_digests(directory / 'evidence', hashes)
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise ValueError('Malformed or unavailable completed host evidence') from exc
    return {'acceptance': directory / 'evidence/acceptance.json',
            'portability': directory / 'evidence' / name}


def verify_stage(stage, example_dir, output_dir, wheel):
    """Run the core or reporting acceptance stage against one installed wheel.

    Parameters
    ----------
    stage : str
        ``core`` for generation and analysis, then ``reporting`` for plots and portability.
    example_dir : pathlib.Path
        Unmodified repository independent-example directory.
    output_dir : pathlib.Path
        New external directory for core, or the same completed core directory.
    wheel : pathlib.Path
        Exact wheel artifact installed in the current virtual environment.

    Returns
    -------
    dict
        Completed stage evidence, including commands and verified output hashes.
    """
    source, output, artifact = example_dir.resolve(strict=True), output_dir.resolve(), wheel.resolve(strict=True)
    checkout = Path(__file__).resolve().parents[1]
    if output.is_relative_to(checkout) or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Acceptance output must be outside the checkout and example inputs')
    if sys.prefix == sys.base_prefix or not sys.flags.isolated:
        raise ValueError('Invoke the virtual environment Python with -I')
    if stage == 'core':
        output.mkdir(parents=True, exist_ok=False)
        (output / 'logs').mkdir()
        shutil.copytree(source, output / 'workspace/examples/independent')
        previous = None
    else:
        previous = read_json(output / 'core.json')
        if previous.get('status') != 'complete' or (output / 'reporting.json').exists():
            raise ValueError('Reporting requires one completed core stage and a new report')
        if previous['wheel_sha256'] != file_digest(artifact) or previous['script_sha256'] != script_digest():
            raise ValueError('Wheel or verification script changed since the core stage')
        verify_digests(output / 'workspace', previous['workspace_sha256'])
        verify_digests(source, previous['example_sha256'])
    workspace, commands = output / 'workspace', []
    source_hashes = tree_digests(source)
    copied_hashes = tree_digests(workspace / 'examples/independent')
    if source_hashes != copied_hashes:
        raise ValueError('Copied examples differ from the supplied source directory')
    probe = run_command([sys.executable, '-I', '-c', INSTALLATION_PROBE, str(artifact)],
                        workspace, output, commands, stage + '_installation')
    installation = read_json(probe)
    if previous is not None and any(installation[key] != previous['installation'][key]
                                    for key in ('prefix', 'python', 'origins', 'checked_wheel_members', 'versions')):
        raise ValueError('Reporting must use the same installed wheel and interpreter as the core stage')
    run_command([sys.executable, '-I', '-m', 'pip', 'check'], workspace, output, commands, stage + '_pip_check')
    for name in installation['console_scripts']:
        command_path(name)
    result = {'stage': stage, 'status': 'complete', 'operating_system': platform.system(),
              'wheel_sha256': file_digest(artifact), 'script_sha256': script_digest(),
              'example_sha256': source_hashes, 'installation': installation, 'commands': commands}
    if stage == 'core':
        run_command([command_path('basin-bmp-generate'), 'examples/independent/strategy.yaml',
                     'outputs/independent_modes/inventories'], workspace, output, commands, 'core_generate')
        inventories = workspace / 'outputs/independent_modes/inventories'
        original = {i: file_digest(inventories / f'inventory_{i}.json') for i in range(1, 13)}
        runs = {}
        for name, filename, count in [('deterministic', 'evaluation.yaml', 12),
                                      ('parameter_perturbation', 'parameter_perturbation.yaml', 36),
                                      ('stochastic', 'experiment.yaml', 144)]:
            run_command([command_path('basin-bmp-stream'), 'outputs/independent_modes/inventories',
                         'examples/independent/' + filename, 'outputs/independent_modes/' + name,
                         '--source-kind', 'inventory', '--retention', 'detailed', '--workers', '2',
                         '--batch-size', '2'], workspace, output, commands, 'core_' + name)
            runs[name] = check_run(workspace / 'outputs/independent_modes' / name, count, True, original)
        run_command([command_path('basin-bmp-analyze'), 'examples/independent/mode_comparison.yaml',
                     'outputs/independent_modes_report/decision_report.json'], workspace, output, commands, 'core_analysis')
        report = read_json(workspace / 'outputs/independent_modes_report/decision_report.json')
        if [(r['name'], r['evaluated_implementation']['n_inventories'], r['decisions']['n_evaluations'])
                for r in report['strategies']] != [(n, 12, r['evaluations']) for n, r in runs.items()]:
            raise ValueError('Numerical comparison counts differ from the completed runs')
        run_command([command_path('basin-bmp-stream'), 'examples/independent/strategy.yaml',
                     'examples/independent/experiment.yaml', 'outputs/generated', '--retention', 'summary',
                     '--workers', '2', '--batch-size', '2'], workspace, output, commands, 'core_generated')
        runs['generated_summary'] = check_run(workspace / 'outputs/generated', 144, False)
        result['runs'] = runs
        result['source_inventory_sha256'] = original
    else:
        run_command([command_path('basin-bmp-run'), 'examples/independent/study.yaml', 'outputs/study'],
                    workspace, output, commands, 'reporting_study')
        run_command([command_path('basin-bmp-report'), 'outputs/study'],
                    workspace, output, commands, 'reporting_report')
        run_command([command_path('basin-bmp-plot'), 'outputs/independent_modes_report/decision_report.json',
                     'outputs/independent_modes_report/figures', '--metric', 'recharge_volume', '--location', 'basin'],
                    workspace, output, commands, 'reporting_comparison')
        result['summary_study'] = check_run(workspace / 'outputs/study/runs/illustrative_strategy', 144, False)
        result['study_figures'] = check_figures(workspace / 'outputs/study/report/figures')
        result['comparison_figures'] = check_figures(workspace / 'outputs/independent_modes_report/figures')
        for name in ('study_manifest.json', 'report/report_manifest.json'):
            if read_json(workspace / 'outputs/study' / name)['status'] != 'complete':
                raise ValueError('Original summary study or report did not complete')
        run_command([sys.executable, '-I', '-c', DERIVE_STUDY], workspace, output, commands, 'reporting_derive_study')
        evidence = output / 'evidence'
        run_command([sys.executable, '-I', '-m', 'basin_bmp_sim.verification.local_verification',
                     'examples/independent/verification_study.yaml', str(evidence), '--workers', '2'],
                    workspace, output, commands, 'reporting_local_verification')
        portability = read_json(evidence / (platform.system().lower() + '.json'))
        if (portability['operating_system'] != platform.system() or not all(portability['checks'].values())
                or portability['evaluation_count'] != 144
                or any(row['retained_evaluations']['count'] != 144 for row in portability['strategies'])):
            raise ValueError('Detailed current-platform verification is incomplete')
        result['verification_study_changes'] = {'execution.retention': 'detailed', 'execution.batch_size': 2}
        result['verification_study_sha256'] = file_digest(workspace / 'examples/independent/verification_study.yaml')
        result['portability'] = {'operating_system': portability['operating_system'],
                                 'evaluations_per_route': 144, 'retained_evaluations_per_route': 144,
                                 'checks': portability['checks']}
        result['evidence_sha256'] = tree_digests(evidence)
        verify_digests(workspace, previous['workspace_sha256'])
        result['core_evidence_sha256'] = file_digest(output / 'core.json')
    verify_digests(source, source_hashes)
    verify_digests(workspace / 'examples/independent', copied_hashes)
    result['workspace_sha256'] = tree_digests(workspace)
    (output / (stage + '.json')).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if stage == 'reporting':
        completed_host_evidence(output, artifact, platform.system())
    return result


def main(argv=None):
    """Parse the installed-wheel acceptance command and report completion.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command arguments, or None for the current process arguments.

    Returns
    -------
    int
        Zero after successful verification; failures propagate with their logs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('core', 'reporting'))
    parser.add_argument('example_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--wheel', type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify_stage(args.stage, args.example_dir, args.output_dir, args.wheel)
    print(json.dumps({'stage': result['stage'], 'status': result['status'],
                      'operating_system': result['operating_system'], 'wheel_sha256': result['wheel_sha256']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
