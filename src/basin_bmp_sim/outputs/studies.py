"""Publish and verify study manifests against the snapshots in their output directory."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from basin_bmp_sim.common.json_io import decode_json, publish_bytes, publish_json
from basin_bmp_sim.common.paths import confined_child
from basin_bmp_sim.common.provenance import _file_content_sha256, read_verified_bytes
from basin_bmp_sim.common.validation import fields, integer, list_value, text


def check_inline_strategies(root: Path, plan: dict) -> None:
    """Verify that each retained inline strategy matches its prepared source.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.
    """
    for row in plan['strategies']:
        if 'inline_path' in row:
            snapshot = confined_child(root, row['inline_path'])
            if snapshot.read_bytes() != row['inline_strategy'].encode('utf-8'):
                raise ValueError('Inline strategy snapshot differs from study plan')


def _analysis_snapshot(root, plan):
    """Locate the analysis file or its template for the replicated studies.

    Parameters
    ----------
    root : pathlib.Path
        Resolved study directory.
    plan : dict
        Prepared study plan.

    Returns
    -------
    pathlib.Path
        Protected path to the retained analysis YAML.
    """
    return confined_child(root, 'analysis_template.yaml' if 'independent_replications' in plan else 'analysis.yaml')


def study_snapshots_match(root: Path, plan: dict, study_raw: bytes, analysis_raw: bytes) -> bool:
    """Compare persisted study configuration snapshots with the prepared plan.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.
    study_raw : bytes
        Exact source study YAML bytes retained in the checkpoint.
    analysis_raw : bytes
        Generated analysis YAML bytes retained in the checkpoint.

    Returns
    -------
    bool
        True when study YAML, analysis YAML and prepared plan snapshots are
        unchanged. Inline strategy files are checked separately.
    """
    return (decode_json(confined_child(root, 'study_plan.json').read_bytes()) == plan
            and confined_child(root, 'study.yaml').read_bytes() == study_raw
            and _analysis_snapshot(root, plan).read_bytes() == analysis_raw)


def _check_replication_start(root: Path) -> None:
    """Allow only a prefix of the files published before a child plan.

    Generated children use file-backed strategies. Only the next snapshot
    can have a staging file. The immutable publishers verify the bytes of
    every earlier snapshot before completing that next write.

    Parameters
    ----------
    root : pathlib.Path
        Existing replication directory without a committed plan.
    """
    if not root.is_dir():
        raise ValueError(f'Expected a replication directory: {root}')
    remaining = set()
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Unsafe entry in unfinished replication: {path}')
        remaining.add(path.name)
    for name in ('study.yaml', 'analysis.yaml', 'study_plan.json'):
        if name not in remaining:
            if remaining - {Path(name).with_suffix('.tmp').name}:
                raise ValueError(f'Unexpected files in unfinished replication: {root}')
            return
        remaining.remove(name)


def open_study_checkpoint(
    root: Path, plan: dict, study_raw: bytes, analysis_raw: bytes, *, resume: bool, replication: bool = False,
) -> None:
    """Create or verify an incomplete study checkpoint and its source snapshots.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.
    study_raw : bytes
        Exact source study YAML bytes retained in the checkpoint.
    analysis_raw : bytes
        Generated analysis YAML bytes retained in the checkpoint.
    resume : bool
        Whether to reopen and verify an existing checkpoint instead of reserving
        a fresh run.
    replication : bool, optional
        Allow a verified parent to finish initializing its generated child.
    """
    plan_path = confined_child(root, 'study_plan.json')
    initializing = resume and replication and not plan_path.is_file()
    if resume and not initializing:
        if not root.is_dir() or not plan_path.is_file():
            raise ValueError('No study checkpoint to resume')
        if confined_child(root, 'study_manifest.json').exists():
            load_completed_study(root)
        if not study_snapshots_match(root, plan, study_raw, analysis_raw):
            raise ValueError('Study plan or inputs differ; use a new output directory')
    else:
        if initializing and root.exists():
            _check_replication_start(root)
        elif root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError('Study output directory must be new or empty')
        root.mkdir(parents=True, exist_ok=True)
        publish_bytes(confined_child(root, 'study.yaml'), study_raw)
        publish_bytes(_analysis_snapshot(root, plan), analysis_raw)
        for row in plan['strategies']:
            if 'inline_path' in row:
                path = confined_child(root, row['inline_path'])
                path.parent.mkdir(parents=True, exist_ok=True)
                publish_bytes(path, row['inline_strategy'].encode('utf-8'))
        publish_json(plan_path, plan)
    check_inline_strategies(root, plan)


def strategy_manifest_digests(root: Path, strategy: dict) -> dict[str, str]:
    """Read the completed child manifests for one strategy and hash their exact bytes.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    strategy : dict
        Prepared strategy entry containing its name and relative output
        directory.

    Returns
    -------
    dict of str to str
        Paths relative to the study root mapped to completed child manifest
        digests.
    """
    directory = strategy['directory']
    paths = (f'{directory}/run_manifest.json',)
    digests = {}
    for relative in paths:
        raw = confined_child(root, relative).read_bytes()
        child = decode_json(raw)
        if not isinstance(child, dict) or child.get('status') != 'complete':
            raise ValueError(f"Strategy did not complete: {strategy['name']}")
        digests[relative] = sha256(raw).hexdigest()
    return digests


def replication_manifest_digests(root, index):
    """Verify a child study and its retained inputs without external files.

    Parameters
    ----------
    root : pathlib.Path
        Resolved parent study directory.
    index : int
        One-based study replication number.

    Returns
    -------
    dict
        Child manifest digest keyed by its relative path. The manifest binds
        the plan, which in turn binds the generated input files.
    """
    directory = f'replications/{index}'
    child = confined_child(root, directory)
    relative = f'{directory}/study_manifest.json'
    digest = _file_content_sha256(confined_child(root, relative))
    plan, manifest = load_completed_study(child)
    if 'independent_replications' in plan:
        raise ValueError('Nested independent replications are unsupported')
    hashes = plan['configuration_sha256']
    expected = {'study.yaml': manifest['study_sha256'], 'evaluation.yaml': hashes[plan['evaluation']]}
    for row in plan['strategies']:
        if 'strategy' in row:
            expected[f"strategies/{row['name']}.yaml"] = hashes[row['strategy']]
    for path, fingerprint in expected.items():
        if _file_content_sha256(confined_child(root, f'inputs/{index}/{path}')) != fingerprint:
            raise ValueError(f'Replication {index} inputs differ from its completed study')
    return {relative: digest}


def study_run_digests(root: Path, plan: dict) -> dict[str, str]:
    """Collect every completed child run manifest referenced by the study plan.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.

    Returns
    -------
    dict of str to str
        Expected study-relative child manifest paths and their content digests.
    """
    runs = {}
    if 'independent_replications' in plan:
        for index in range(1, plan['independent_replications']['count'] + 1):
            runs.update(replication_manifest_digests(root, index))
    else:
        for strategy in plan['strategies']:
            runs.update(strategy_manifest_digests(root, strategy))
    return runs


def load_completed_study(study_dir: str | Path) -> tuple[dict, dict]:
    """Read a verified study plan and manifest using only files in the output directory.

    Parameters
    ----------
    study_dir : str or pathlib.Path
        Directory containing the completed study checkpoint and child runs.

    Returns
    -------
    tuple of dict and dict
        Verified prepared study plan and completed manifest, including unchanged
        child-manifest references.
    """
    root = Path(study_dir).resolve(strict=True)
    raw = confined_child(root, 'study_plan.json').read_bytes()
    plan = decode_json(raw)
    manifest_path = confined_child(root, 'study_manifest.json')
    if not manifest_path.is_file():
        raise ValueError('Study has not completed; no study manifest')
    manifest = decode_json(manifest_path.read_bytes())
    if (not isinstance(plan, dict) or not isinstance(manifest, dict)
            or plan.get('kind') != 'bmp_study_plan' or plan.get('schema_version') != 2
            or manifest.get('kind') != 'bmp_study' or manifest.get('schema_version') != 2
            or manifest.get('status') != 'complete' or manifest.get('plan_sha256') != sha256(raw).hexdigest()
            or manifest.get('study_sha256') != _file_content_sha256(confined_child(root, 'study.yaml'))
            or manifest.get('analysis_sha256') != plan['analysis_sha256']
            or manifest['analysis_sha256'] != _file_content_sha256(_analysis_snapshot(root, plan))
            or manifest['runs'] != study_run_digests(root, plan)):
        raise ValueError('Expected verified complete study; study artifacts differ')
    check_inline_strategies(root, plan)
    return plan, manifest


def publish_completed_study(
    root: Path, plan: dict, study_raw: bytes, analysis_raw: bytes, runs: dict[str, str],
) -> Path:
    """Publish study completion after rechecking all snapshots and child manifests.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.
    study_raw : bytes
        Exact source study YAML bytes retained in the checkpoint.
    analysis_raw : bytes
        Generated analysis YAML bytes retained in the checkpoint.
    runs : dict
        Completed child manifests and their verified SHA-256 digests.

    Returns
    -------
    pathlib.Path
        Completed study manifest recording the verified child run digests.
    """
    check_inline_strategies(root, plan)
    if not study_snapshots_match(root, plan, study_raw, analysis_raw):
        raise ValueError('Study configuration snapshots changed during execution')
    if runs != study_run_digests(root, plan):
        raise ValueError('Strategy manifests changed during study execution')
    destination = confined_child(root, 'study_manifest.json')
    publish_json(destination, {
        'schema_version': 2, 'kind': 'bmp_study', 'status': 'complete',
        'plan_sha256': _file_content_sha256(confined_child(root, 'study_plan.json')),
        'study_sha256': sha256(study_raw).hexdigest(), 'analysis_sha256': sha256(analysis_raw).hexdigest(),
        'runs': runs,
    })
    return destination


def publish_study_report(
    root: Path, out: Path, plan: dict, manifest: dict, report: Path, plot_index: Path,
) -> Path:
    """Verify figure contents and bind report artifacts to their completed study.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    out : pathlib.Path
        Resolved destination directory for the published artifacts.
    plan : dict
        Prepared study plan defining strategies, execution and reporting
        configuration.
    manifest : dict
        Completed run manifest containing identities and artifact hashes.
    report : pathlib.Path
        Published decision-report JSON whose exact bytes are included in the
        report manifest.
    plot_index : pathlib.Path
        Published figure index containing the digest of its decision report
        and every final SVG. Each referenced file is verified before completion.

    Returns
    -------
    pathlib.Path
        Report manifest binding the analysis output and verified figure index
        to the completed study.
    """
    if load_completed_study(root) != (plan, manifest):
        raise ValueError('Study changed during reporting')
    report_digest, plot_digest = _verified_report_plots(report, plot_index)
    diagnostic_digests = _verified_report_diagnostics(out, report, report_digest)
    destination = out / 'report_manifest.json'
    publish_json(destination, {
        'schema_version': 1, 'kind': 'bmp_study_report', 'status': 'complete',
        'study_manifest_sha256': _file_content_sha256(confined_child(root, 'study_manifest.json')),
        'decision_report_sha256': report_digest, 'plot_index_sha256': plot_digest,
        'diagnostics_sha256': diagnostic_digests,
    })
    return destination


def _verified_report_plots(report: Path, plot_index: Path) -> tuple[str, str]:
    """Verify the decision-report identity and every indexed figure's final bytes.

    Parameters
    ----------
    report : pathlib.Path
        Decision report used to produce the figures.
    plot_index : pathlib.Path
        Current plot index with a required digest for each named SVG. Paths
        must be unique files directly inside the figure directory.

    Returns
    -------
    tuple of str and str
        Verified decision-report and plot-index digests for publication.

    Raises
    ------
    ValueError
        The index has an invalid identity, lacks a required file digest,
        references an unsafe or duplicate file, or any artifact has changed.
    """
    raw = plot_index.read_bytes()
    index = decode_json(raw)
    report_digest = _file_content_sha256(report)
    if (not isinstance(index, dict) or index.get('kind') != 'bmp_decision_plots'
            or type(index.get('schema_version')) is not int or index['schema_version'] != 1
            or index.get('report_sha256') != report_digest or not isinstance(index.get('plots'), list)):
        raise ValueError('Plot index does not match the current decision report')
    names = set()
    for entry in index['plots']:
        if not isinstance(entry, dict):
            raise ValueError('Invalid figure entry in plot index')
        name = entry.get('file')
        if (not isinstance(name, str) or Path(name).name != name or Path(name).suffix != '.svg'
                or name in names):
            raise ValueError('Invalid or duplicate figure path in plot index')
        names.add(name)
        path = confined_child(plot_index.parent, name)
        if _file_content_sha256(path) != entry.get('sha256'):
            raise ValueError('Figure differs from its plot-index digest')
    if plot_index.read_bytes() != raw or _file_content_sha256(report) != report_digest:
        raise ValueError('Report artifacts changed during figure verification')
    return report_digest, sha256(raw).hexdigest()


def _verified_report_diagnostics(out: Path, report: Path, report_digest: str) -> dict[str, str]:
    """Verify exported tables against their index and analyzed source identities.

    Parameters
    ----------
    out : pathlib.Path
        Resolved report directory containing any requested diagnostic export.
    report : pathlib.Path
        Verified decision report declaring its diagnostic index and sources.
    report_digest : str
        Decision-report digest already verified against the plot index.

    Returns
    -------
    dict of str to str
        Report-relative diagnostic index and CSV filenames mapped to their
        verified content digests. Empty when no diagnostic export was requested.

    Raises
    ------
    ValueError
        The export index, source identities, table paths or file digests differ
        from the declared completed export, or the report changes during checks.
    """
    decision = decode_json(read_verified_bytes(report, report_digest))
    directory = confined_child(out, 'diagnostics')
    if 'diagnostic_tables' not in decision:
        if directory.exists():
            raise ValueError('Undeclared diagnostic export in report directory')
        return {}
    declaration = fields(decision['diagnostic_tables'], {'index'}, set(), 'diagnostic export declaration')
    index_path = confined_child(directory, 'index.json')
    if declaration['index'] != str(index_path):
        raise ValueError('Diagnostic index path differs from the report declaration')
    raw = index_path.read_bytes()
    index = fields(decode_json(raw), {'schema_version', 'kind', 'sources'}, set(), 'diagnostic index')
    if (integer(index['schema_version'], 'diagnostic index schema', 1) != 1
            or index['kind'] != 'bmp_diagnostic_tables'):
        raise ValueError('Unsupported diagnostic export index')
    sources = list_value(index['sources'], 'diagnostic sources')
    expected_sources = [{key: row[key] for key in ('name', 'results_dir', 'results_manifest_sha256')}
                        for row in decision['strategies']]
    if len(sources) != len(expected_sources):
        raise ValueError('Diagnostic source identities differ from the decision report')
    digests, filenames = {}, set()
    for source, expected in zip(sources, expected_sources, strict=True):
        fields(source, {'name', 'results_dir', 'results_manifest_sha256', 'tables'}, set(), 'diagnostic source')
        if {key: source[key] for key in expected} != expected:
            raise ValueError('Diagnostic source identities differ from the decision report')
        table_names = set()
        for table in list_value(source['tables'], 'diagnostic tables'):
            fields(table, {'name', 'file', 'n_rows', 'columns', 'sha256'}, set(), 'diagnostic table')
            name = text(table['name'], 'diagnostic table name')
            filename = text(table['file'], 'diagnostic CSV filename')
            columns = list_value(table['columns'], 'diagnostic columns')
            integer(table['n_rows'], 'diagnostic row count')
            if (name in table_names or filename in filenames or Path(filename).name != filename
                    or Path(filename).suffix != '.csv'
                    or any(not isinstance(column, str) for column in columns)
                    or len(set(columns)) != len(columns)):
                raise ValueError('Invalid or duplicate diagnostic table or CSV path')
            table_names.add(name)
            filenames.add(filename)
            path = confined_child(directory, filename)
            if _file_content_sha256(path) != table['sha256']:
                raise ValueError('Diagnostic CSV differs from its export-index digest')
            digests[path.relative_to(out).as_posix()] = table['sha256']
    if {path.name for path in directory.iterdir()} != filenames | {'index.json'}:
        raise ValueError('Diagnostic files differ from their export index')
    if index_path.read_bytes() != raw or _file_content_sha256(report) != report_digest:
        raise ValueError('Diagnostic report artifacts changed during verification')
    digests[index_path.relative_to(out).as_posix()] = sha256(raw).hexdigest()
    return digests
