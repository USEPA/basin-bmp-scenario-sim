"""Content identities for declared assets and installed evaluator software.

This module hashes explicit files and directories. Scientific configuration
discovery belongs to its configuration owner and never runs an evaluator.
"""
from __future__ import annotations
from hashlib import sha256
from importlib import metadata, util
from importlib.machinery import PathFinder
import platform
import sys
from pathlib import Path
from typing import Any

_SHAPEFILE_SIDECARS = (".dbf", ".shx", ".prj", ".cpg", ".qpj")


_SQLITE_SUFFIXES = frozenset({".gpkg", ".sqlite", ".sqlite3", ".db"})


def read_bytes_with_sha256(path: Path) -> tuple[bytes, str]:
    """Read one byte snapshot and return the digest of those exact bytes.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    tuple of bytes and str
        Exact file snapshot and its lowercase SHA-256 digest.
    """
    raw = path.read_bytes()
    return raw, sha256(raw).hexdigest()


def read_verified_bytes(path: Path, expected_sha256: str) -> bytes:
    """Return artifact bytes only when they match their declared digest.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.
    expected_sha256 : str
        Expected lowercase SHA-256 digest of the complete artifact bytes.

    Returns
    -------
    bytes
        Exact snapshot whose digest matches the recorded artifact hash.
    """
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError(f"Missing artifact hash: {path}")
    raw, digest = read_bytes_with_sha256(path)
    if digest != expected_sha256:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return raw


def _file_content_sha256(path: Path) -> str:
    """Hash a file incrementally without retaining all its bytes.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    str
        Lowercase SHA-256 digest of the file content.
    """
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sqlite_companions(path: Path) -> tuple[Path, ...]:
    """SQLite may store committed data outside the main database file.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    tuple of pathlib.Path
        WAL, shared-memory and rollback-journal sidecar paths for recognized
        SQLite suffixes; otherwise an empty tuple.
    """
    if path.suffix.lower() not in _SQLITE_SUFFIXES:
        return ()
    return tuple(path.with_name(path.name + suffix)
                 for suffix in ("-wal", "-shm", "-journal"))


def _require_stable_database(path: Path) -> None:
    # A live WAL may contain committed rows not present in the hashed main file.
    # Do not hash volatile journal contents or modify the operator's database.
    """Reject active nonempty SQLite WAL or rollback-journal files.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.
    """
    for companion in sqlite_companions(path):
        if (not companion.name.endswith("-shm") and companion.exists()
                and companion.stat().st_size > 0):
            raise ValueError(f"Scientific database has an active WAL or journal: {companion}; "
                             "checkpoint and close database writers before running")


def source_file_sha256(path: Path) -> str:
    """Hash a source file, checking for SQLite sidecar writes on both sides of the read.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    str
        SHA-256 digest of a source whose database sidecars were checked before
        and after reading.
    """
    _require_stable_database(path)
    digest = _file_content_sha256(path)
    _require_stable_database(path)
    return digest


def _files_for_path(path: Path) -> tuple[Path, ...]:
    """Expand GeoPackage/CSV files, shapefile datasets, and directory inputs.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.

    Returns
    -------
    tuple of pathlib.Path
        Explicit input files, including recognized shapefile sidecars or
        recursively listed directory contents.
    """
    if path.is_file():
        paths = [path]
        if path.suffix.lower() == ".shp":
            # A shapefile's geometry, attributes and projection live in
            # separate files; a .shp hash alone would be insufficient.
            paths.extend(side for side in path.parent.iterdir()
                         if side.is_file() and side.stem.casefold() == path.stem.casefold()
                         and side.suffix.lower() in _SHAPEFILE_SIDECARS)
        return tuple(paths)
    if path.is_dir():
        files = tuple(sorted((item for item in path.rglob("*") if item.is_file()),
                             key=lambda item: item.as_posix()))
        if not files:
            raise ValueError(f"Scientific input directory is empty: {path}")
        return files
    raise FileNotFoundError(f"Scientific input file or directory does not exist: {path}")


_RUNTIME_DISTRIBUTIONS = (
    "basin-bmp-sim", "numpy", "pandas", "geopandas", "shapely",
    "pyproj", "pyyaml", "python-calamine", "pyogrio", "fiona",
    "rasterio", "requests",
)


def external_factory_source(external_factory: str | None) -> Path | None:
    """Find a factory's source without executing it or its parent packages.

    Normal filesystem packages and namespace packages are discoverable. A
    dynamic importer or package that creates its search path during import may
    have no discoverable file; declare its source assets explicitly instead.

    Parameters
    ----------
    external_factory : str or None, optional
        Importable module:callable evaluator factory name, or None for
        framework-only identity.

    Returns
    -------
    pathlib.Path or None
        Existing source file when discoverable without executing the factory or
        parent packages.
    """
    if external_factory is None:
        return None
    name = external_factory.split(":", 1)[0]
    module = sys.modules.get(name)
    origin = getattr(module, "__file__", None)
    if module is None:
        try:
            parts = name.split(".")
            spec = util.find_spec(parts[0])
            for index in range(1, len(parts)):
                parent = sys.modules.get(".".join(parts[:index]))
                search_path = (getattr(parent, "__path__", None) if parent is not None
                               else getattr(spec, "submodule_search_locations", None))
                if search_path is None:
                    return None
                spec = PathFinder.find_spec(".".join(parts[:index + 1]), search_path)
                if spec is None:
                    return None
        except (ImportError, AttributeError, ValueError):
            # The ordinary backend loader reports unavailable factories.
            return None
        origin = spec.origin if spec is not None else None
    source = Path(origin).resolve() if origin else None
    return source if source is not None and source.is_file() else None


def scientific_software_manifest(external_factory: str | None = None) -> dict[str, Any]:
    """Content-address installed framework source/data, plus runtime versions.

    This detects dirty working-tree edits as well as released code changes.
    External factory files are hashed when discoverable; operators must declare
    additional plugin modules, assets and environment constraints separately.

    Parameters
    ----------
    external_factory : str or None, optional
        Importable module:callable evaluator factory name, or None for
        framework-only identity.

    Returns
    -------
    dict
        Framework file hashes, installed distribution versions, runtime/platform
        metadata and optional external factory identity.
    """
    package = Path(__file__).resolve().parents[1]
    files = {p.relative_to(package).as_posix(): _file_content_sha256(p)
             for p in sorted(package.rglob("*"))
             if p.is_file() and p.suffix in {".py", ".json", ".csv"}}
    versions = {}
    for name in _RUNTIME_DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    external = None
    if external_factory is not None:
        source = external_factory_source(external_factory)
        external = {"factory": external_factory,
                    "path": str(source) if source is not None else None,
                    "sha256": _file_content_sha256(source) if source is not None else None}
    return {"framework_files": files, "distributions": versions,
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.system(), "machine": platform.machine(),
            "external_factory_source": external}


def snapshot_assets(assets):
    """Fingerprint every declared scientific asset from stable source files.

    Parameters
    ----------
    assets : mapping of str to pathlib.Path
        Declared scientific input files or directories resolved to absolute
        paths.

    Returns
    -------
    dict of str to list of dict
        Asset labels mapped to sorted absolute paths and their SHA-256 content
        digests.
    """
    result = {}
    for label, path in assets.items():
        files = []
        for file in _files_for_path(path):
            file = file.resolve()
            files.append({"path": str(file), "sha256": source_file_sha256(file)})
        result[label] = sorted(files, key=lambda x: x["path"])
    return result
