"""Windows-safe atomic publication for the parcel-routing CLI outputs."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from utils import atomic_files
from utils.whitebox_parcel_routing import write_candidate_diagnostics


def _windows_lock(code: int) -> PermissionError:
    """Create the Windows locking error used to test publication retries.

    Parameters
    ----------
    code : int
        Code supplied by the fixture or patched caller.

    Returns
    -------
    PermissionError
        Constructed or selected ``error`` fixture value.
    """
    error = PermissionError(13, "Access is denied")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32])
def test_transient_windows_lock_retries_atomic_diagnostic_write(monkeypatch, tmp_path, code):
    """The original failure occurred on the temp-to-staged CSV rename.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    code : int
        Code selected by the parameterized test.
    """
    original_replace = atomic_files.os.replace
    sleeps: list[float] = []
    attempts = 0

    def replacement(source, destination):
        """Retry the replacement after the configured Windows locking failures.

        Parameters
        ----------
        source : object
            Input source read, copied or compared by the helper.
        destination : pathlib.Path
            Path used for the destination fixture or test output.

        Returns
        -------
        object
            Result of the fixture call to ``original_replace``.
        """
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise _windows_lock(code)
        return original_replace(source, destination)

    monkeypatch.setattr(atomic_files.os, "replace", replacement)
    monkeypatch.setattr(atomic_files, "sleep", sleeps.append)
    path = tmp_path / ".diagnostics.csv.run.staged"
    write_candidate_diagnostics(path, [
        {"upstream_pid": 11, "downstream_pid": None, "origin_cells": 2,
         "origin_area_m2": 1.0, "parcel_cells": 3, "share": 2 / 3,
         "decision": "outside_parcel_domain", "reason": "largest_share"},
    ])
    assert attempts == 3
    assert sleeps == [0.05, 0.1]
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["downstream_pid"] == "OUTSIDE"
    assert not list(tmp_path.glob("*.tmp"))


def test_persistent_windows_lock_preserves_prior_file(monkeypatch, tmp_path):
    """Verify persistent windows lock preserves prior file.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    original = tmp_path / "diagnostics.csv"
    original.write_bytes(b"previous completed file")
    source = tmp_path / "candidate.tmp"
    source.write_bytes(b"new content")
    attempts = 0

    def denied(_source, _destination):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        _source : object
            Source supplied by the fixture or patched caller.
        _destination : object
            Destination supplied by the fixture or patched caller.
        """
        nonlocal attempts
        attempts += 1
        raise _windows_lock(5)

    monkeypatch.setattr(atomic_files.os, "replace", denied)
    monkeypatch.setattr(atomic_files, "sleep", lambda _: None)
    with pytest.raises(PermissionError, match="Access is denied"):
        atomic_files.replace_with_windows_retry(source, original)
    assert attempts == 7
    assert original.read_bytes() == b"previous completed file"
    assert source.read_bytes() == b"new content"


def test_non_windows_permission_error_is_not_retried(monkeypatch, tmp_path):
    """Verify non windows permission error is not retried.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    attempts = 0

    def denied(*_args):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        *_args : tuple
            Positional arguments accepted by the fixture or patched callable.
        """
        nonlocal attempts
        attempts += 1
        raise PermissionError("actual file permission denial")

    monkeypatch.setattr(atomic_files.os, "replace", denied)
    monkeypatch.setattr(atomic_files, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.raises(PermissionError, match="actual file permission denial"):
        atomic_files.replace_with_windows_retry(tmp_path / "a", tmp_path / "b")
    assert attempts == 1


def test_failed_diagnostic_publication_cleans_temp_file(monkeypatch, tmp_path):
    """Verify failed diagnostic publication cleans temp file.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    monkeypatch.setattr(atomic_files.os, "replace", lambda *_: (_ for _ in ()).throw(_windows_lock(32)))
    monkeypatch.setattr(atomic_files, "sleep", lambda _: None)
    dest = tmp_path / "diagnostics.csv"
    dest.write_bytes(b"original")
    with pytest.raises(PermissionError):
        write_candidate_diagnostics(dest, [])
    assert dest.read_bytes() == b"original"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["diagnostics.csv"]
