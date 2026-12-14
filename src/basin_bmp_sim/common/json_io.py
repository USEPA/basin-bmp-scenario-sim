"""Strict JSON exchange and atomic output publication."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from basin_bmp_sim.common.paths import replace_with_windows_retry


def _dump_json(stream, payload):
    """Write an indented finite JSON value and one trailing newline.

    Parameters
    ----------
    stream : text stream
        Open writable UTF-8 text stream.
    payload : JSON-compatible object
        Record to serialize; nonfinite numeric values are rejected.
    """
    json.dump(payload, stream, indent=2, allow_nan=False)
    stream.write("\n")


def artifact_json_bytes(payload: Any) -> bytes:
    """Encode the exact indented JSON bytes used by file-based artifacts.

    Parameters
    ----------
    payload : JSON-compatible object
        Record to serialize in insertion order, with non-ASCII characters
        escaped and nonfinite numeric values rejected.

    Returns
    -------
    bytes
        UTF-8 JSON with two-space indentation, one final newline, and the
        host's native line endings, matching the atomic artifact writer.
        Compact canonical JSON is used separately inside the run database.

    Raises
    ------
    ValueError
        A numeric value is nonfinite or the object contains a circular reference.
    TypeError
        A value cannot be represented by the standard JSON encoder.
    """
    return (json.dumps(payload, indent=2, allow_nan=False) + "\n").replace(
        "\n", os.linesep,
    ).encode("utf-8")


def write_json(path, payload):
    """Exclusively create an indented JSON artifact.

    Parameters
    ----------
    path : pathlib.Path
        New destination file; the parent directory must already exist.
    payload : JSON-compatible object
        Record to serialize; nonfinite numeric values are rejected.

    Raises
    ------
    FileExistsError
        The destination already exists, including an incomplete earlier write.
    ValueError
        A numeric value is nonfinite. The reserved file may remain incomplete.
    """
    with path.open("xb") as stream:
        stream.write(artifact_json_bytes(payload))


def replace_reserved_json(path: Path, payload: Any) -> None:
    """Complete a reserved manifest using the same file mode as its initial write.

    Parameters
    ----------
    path : pathlib.Path
        Reserved manifest replaced only after the staged JSON is fully written
        and flushed.
    payload : JSON-compatible object
        Record to serialize; nonfinite numeric values are rejected.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    stream = temporary.open("x", encoding="utf-8")
    try:
        with stream:
            _dump_json(stream, payload)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_windows_retry(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def decode_json(raw):
    """Decode JSON while rejecting duplicate keys and nonfinite numbers.

    Parameters
    ----------
    raw : bytes or str
        Complete JSON document as encoded bytes or decoded text.

    Returns
    -------
    object
        Decoded JSON value with exact integer tokens and finite floating-point
        tokens.

    Raises
    ------
    ValueError
        The document is malformed, has duplicate object keys, or contains a
        nonfinite numeric constant or a floating-point exponent overflow.
    """
    def unique(pairs):
        """Build an object from distinct JSON member names.

        Parameters
        ----------
        pairs : list of tuple
            Decoded name/value pairs in source order.

        Returns
        -------
        dict
            Object with unique member names.
        """
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}")
            result[key] = value
        return result

    def invalid(token):
        """Reject a nonstandard JSON numeric constant.

        Parameters
        ----------
        token : str
            NaN or signed Infinity token supplied by the JSON parser.
        """
        raise ValueError(f"Nonfinite JSON constant {token}")

    def finite_float(token):
        """Parse a JSON floating-point token without accepting exponent overflow.

        Parameters
        ----------
        token : str
            Decimal or exponent-form JSON number.

        Returns
        -------
        float
            Finite floating-point representation of the token.
        """
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite JSON number {token}")
        return value

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid,
                      parse_float=finite_float)


def canonical_json(value: Any) -> str:
    """Encode a compact, sorted JSON record with ASCII escapes.

    Parameters
    ----------
    value : JSON-compatible object
        Record whose keys are sorted and nonfinite numeric values rejected.

    Returns
    -------
    str
        Compact deterministic ASCII JSON encoding.
    """
    return json.dumps(value, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def publish_json(path: Path, payload: Any) -> None:
    """Publish an immutable canonical JSON file with a single LF terminator.

    Parameters
    ----------
    path : pathlib.Path
        Immutable destination file; an existing file is accepted only when its
        bytes match the requested canonical encoding.
    payload : JSON-compatible object
        Record to serialize; nonfinite numeric values are rejected.
    """
    publish_bytes(path, (canonical_json(payload) + "\n").encode("ascii"))


def publish_bytes(path: Path, raw: bytes) -> None:
    """Publish immutable bytes and accept an identical file on retry.

    Parameters
    ----------
    path : pathlib.Path
        Immutable destination file beneath the caller-owned output directory.
    raw : bytes
        Exact immutable file contents to publish.

    Raises
    ------
    ValueError
        An existing destination differs, or a destination/staging path is an
        unsafe symlink or other unsupported filesystem entry.
    """
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError(f"Existing stream output differs: {path}")
        return
    temporary = path.with_suffix(".tmp")
    # A crashed run may have left this dedicated staging file behind.
    if temporary.exists():
        if temporary.is_symlink() or not temporary.is_file():
            raise ValueError(f"Unsafe temporary output: {temporary}")
        temporary.unlink()
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_windows_retry(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, value: Any) -> None:
    """Write a complete JSON file by atomic same-directory replacement.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem path of the artifact being read or written.
    value : JSON-compatible object
        Complete finite JSON value to publish at the destination.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            _dump_json(file, value)
            file.flush()
            os.fsync(file.fileno())
        replace_with_windows_retry(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
