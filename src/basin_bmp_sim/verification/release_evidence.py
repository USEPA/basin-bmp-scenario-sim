"""Portable identities of configured evaluator/study verification inputs.

Absolute checkout/output locations are excluded. Configuration text and source
code normalize CRLF to LF; scientific assets retain exact bytes. External
entrypoint source is identified, but undeclared transitive dependencies are
not discovered or executed by this module.
"""
from __future__ import annotations

from hashlib import sha256
from importlib import metadata
from pathlib import Path
import platform

from basin_bmp_sim.common.json_io import canonical_json
from basin_bmp_sim.common.provenance import external_factory_source, read_verified_bytes
from basin_bmp_sim.verification.study_inputs import VerificationStudy, prepare_verification_study


def canonical_bytes(value) -> bytes:
    """Encode finite JSON-compatible content deterministically as ASCII.

    Parameters
    ----------
    value : JSON-compatible object
        Record whose object keys are sorted and whose nonfinite numbers are
        rejected.

    Returns
    -------
    bytes
        Compact canonical JSON bytes with sorted object keys.
    """
    return canonical_json(value).encode('ascii')


def content_digest(value) -> str:
    """Hash the canonical finite JSON representation of a value.

    Parameters
    ----------
    value : object
        Input value whose representation or validity is being checked.

    Returns
    -------
    str
        Lowercase SHA-256 digest independent of mapping insertion order.
    """
    return sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file incrementally without normalizing its content.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    str
        SHA-256 digest of the exact file bytes.
    """
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _text_digest(path: Path, *, expected_hashes=None) -> str:
    """Hash text after normalizing Windows CRLF line endings to LF.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.
    expected_hashes : dict or None, optional
        Plan hashes keyed by absolute path, checked before normalization.

    Returns
    -------
    str
        SHA-256 digest after CRLF normalization, independent of the file
        location.
    """
    raw = path.read_bytes() if expected_hashes is None else read_verified_bytes(path, expected_hashes[str(path)])
    return sha256(raw.replace(b'\r\n', b'\n')).hexdigest()


def evaluator_source_sha256(factory: str) -> str:
    """Identify the installed entrypoint without executing evaluator code.

    Parameters
    ----------
    factory : str
        Trusted module:callable factory name whose source file must be
        locatable.

    Returns
    -------
    str
        Entrypoint file digest, normalized for Python text line endings;
        transitive evaluator dependencies are outside this identity.
    """
    source = external_factory_source(factory)
    if source is None:
        raise ValueError('Verification requires a locatable evaluator factory entrypoint file')
    return _text_digest(source) if source.suffix.lower() in {'.py', '.pyw'} else sha256_file(source)


def evaluation_contract_sha256() -> str:
    """Fingerprint the public evaluator boundary and physical inventory contract.

    Returns
    -------
    str
        Path-independent digest of the contract, inventory schema and evaluation
        implementation source.
    """
    package = Path(__file__).resolve().parents[1]
    owners = ('contracts/evaluation.py', 'domain/inventory.py', 'execution/evaluation.py')
    return content_digest({name: _text_digest(package / name) for name in owners})


def framework_source_sha256() -> str:
    """Hash installed framework source/data independently of checkout path/EOL.

    Returns
    -------
    str
        Digest of package Python, JSON and CSV source/data keyed by package-
        relative path.
    """
    package = Path(__file__).resolve().parents[1]
    return content_digest({p.relative_to(package).as_posix(): _text_digest(p)
                           for p in sorted(package.rglob('*'))
                           if p.is_file() and p.suffix in {'.py', '.json', '.csv'}})


def runtime_identity() -> dict:
    """Record the executing Python runtime and core scientific dependency versions.

    Returns
    -------
    dict
        Python version and implementation with selected distribution versions;
        unavailable distributions have None values.
    """
    versions = {}
    for name in ('numpy', 'pandas', 'PyYAML', 'matplotlib'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'implementation': platform.python_implementation(),
            'distributions': versions}


def source_identity(study_path) -> dict:
    """Bind evidence to source, declared assets, and all study configurations.

    Inline parameters and factory names are covered by configuration identity.
    An evaluator with no file assets is valid. Saved inventory identities and
    selections are included without reopening their original generation inputs.
    Asset labels and paths relative to each declared asset root preserve
    identity across machines.

    Parameters
    ----------
    study_path : str or pathlib.Path
        Path to the study YAML declaring strategies, evaluation and analysis
        settings.

    Returns
    -------
    dict of str to str
        Configuration, scientific asset, evaluator contract, framework source
        and evaluator entrypoint hashes used to compare evidence across hosts.
    """
    return prepared_identity(prepare_verification_study(study_path))


def prepared_identity(prepared: VerificationStudy) -> dict:
    """Build the initial identity from the plan used by a verification probe.

    Use source_identity on the live study after the probe to check for changes.

    Parameters
    ----------
    prepared : VerificationStudy
        Newly prepared plan and the corresponding configuration and assets.

    Returns
    -------
    dict of str to str
        Portable digests for the inputs, framework and evaluator.
    """
    plan = prepared.plan

    hashes = plan['configuration_sha256']
    configurations = {'study': _text_digest(prepared.source, expected_hashes=hashes),
                      'evaluation': _text_digest(Path(plan['evaluation']), expected_hashes=hashes)}
    for row in plan['strategies']:
        if 'inventory_source' in row:
            configurations['inventory_source:' + row['name']] = content_digest({
                'identity': row['inventory_source_identity'], 'inventory_ids': row['inventory_ids'],
            })
        elif 'inline_strategy' not in row:
            configurations['strategy:' + row['name']] = _text_digest(
                Path(row['strategy']), expected_hashes=hashes,
            )
    assets = []
    landscape_indexes = {}
    for label, root in prepared.inputs.items():
        root = Path(root)
        if label.startswith('landscape:'):
            # Study's internal label includes an absolute path. Its ordered
            # strategy input declaration supplies a portable semantic label.
            name = label.split(':', 2)[1]
            index = landscape_indexes.get(name, 0)
            landscape_indexes[name] = index + 1
            portable_label = f'landscape:{name}:{index}'
        else:
            portable_label = label
        members = []
        for row in plan['assets'][label]:
            path = Path(row['path'])
            relative = path.relative_to(root).as_posix() if root.is_dir() else path.name
            members.append({'member': relative, 'sha256': row['sha256']})
        assets.append({'label': portable_label, 'files': sorted(members, key=lambda r: r['member'])})
    factory = prepared.config['factory']
    return {
        'configuration_sha256': content_digest(configurations),
        'scientific_inputs_sha256': content_digest(sorted(assets, key=lambda r: r['label'])),
        'evaluation_contract_sha256': evaluation_contract_sha256(),
        'framework_source_sha256': framework_source_sha256(),
        'evaluator_source_sha256': evaluator_source_sha256(factory),
    }
