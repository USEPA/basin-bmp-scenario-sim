"""Atomic publication and immutable primary streaming output behavior."""
from __future__ import annotations

from pathlib import Path

import pytest

from basin_bmp_sim.common import paths
from basin_bmp_sim.common.json_io import publish_json, replace_reserved_json, write_json, write_json_atomic
from basin_bmp_sim.execution import stream_inventory
from basin_bmp_sim.execution.stream_workers import InventoryWorker
from test_streaming_ensemble import _write


def _windows_permission_error(code: int = 5) -> PermissionError:
    """Create a permission error with the Windows status under test.

    Parameters
    ----------
    code : int, optional
        Code supplied by the fixture or patched caller. Defaults to ``5``.

    Returns
    -------
    PermissionError
        Constructed or selected ``error`` fixture value.
    """
    error = PermissionError(13, "Access is denied")
    error.winerror = code
    return error


def _publish(destination: Path) -> None:
    """Publish a known JSON payload through the atomic writer.

    Parameters
    ----------
    destination : pathlib.Path
        Path used for the destination fixture or test output.
    """
    write_json_atomic(destination, {"status": "complete", "items": [{"id": 10, "seed": 42}]})


def _assert_no_temporary_files(tmp_path: Path) -> None:
    """Assert that atomic publication left no staging files behind.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    assert list(tmp_path.glob(".*.tmp")) == []


def test_failed_completion_preserves_reservation_and_can_retry(tmp_path):
    """Verify failed completion preserves reservation and can retry.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    manifest = tmp_path / "run_manifest.json"
    write_json(manifest, {"status": "incomplete"})
    original = manifest.read_bytes()
    mode = manifest.stat().st_mode
    with pytest.raises(ValueError):
        replace_reserved_json(manifest, {"value": float("nan")})
    assert manifest.read_bytes() == original
    assert not (tmp_path / "run_manifest.json.tmp").exists()
    replace_reserved_json(manifest, {"status": "complete"})
    expected = tmp_path / "expected.json"
    write_json(expected, {"status": "complete"})
    assert manifest.read_bytes() == expected.read_bytes()
    assert manifest.stat().st_mode == mode


def test_manifest_completion_respects_existing_staging_file(tmp_path):
    """Verify manifest completion respects existing staging file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    manifest = tmp_path / "run_manifest.json"
    write_json(manifest, {"status": "incomplete"})
    original = manifest.read_bytes()
    staged = tmp_path / "run_manifest.json.tmp"
    staged.write_bytes(b"another writer")
    with pytest.raises(FileExistsError):
        replace_reserved_json(manifest, {"status": "complete"})
    assert staged.read_bytes() == b"another writer"
    assert manifest.read_bytes() == original


def test_identical_completed_resume_does_not_replace_existing_result(tmp_path, monkeypatch):
    """Verify identical completed resume does not replace existing result.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    source, evaluation, _ = _write(tmp_path)
    output = tmp_path / "stream"
    stream_inventory.stream_ensemble(source, evaluation, output)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
              for p in output.iterdir() if p.is_file()}

    def fail_if_replaced(self, target):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.
        """
        pytest.fail("An unchanged completed run should not be replaced")

    monkeypatch.setattr(Path, "replace", fail_if_replaced)
    monkeypatch.setattr(InventoryWorker, "evaluate", lambda *args: pytest.fail("completed run evaluated again"))
    stream_inventory.stream_ensemble(source, evaluation, output, resume=True)
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in output.iterdir() if p.is_file()} == before
    _assert_no_temporary_files(output)


@pytest.mark.parametrize("winerror", [5, 32])
def test_retry_transient_windows_replacement_failure(tmp_path, monkeypatch, winerror):
    """Verify retry transient windows replacement failure.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    winerror : int
        Winerror selected by the parameterized test.
    """
    destination = tmp_path / "ensemble.json"
    destination.write_bytes(b"previous result")
    original_replace = Path.replace
    calls = []
    delays = []

    def flaky_replace(self, target):
        """Fail initial file replacements before allowing publication to succeed.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.

        Returns
        -------
        object
            Result of the fixture call to ``original_replace``.
        """
        calls.append((self, target))
        if len(calls) <= 2:
            raise _windows_permission_error(winerror)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(paths, "sleep", delays.append)
    _publish(destination)
    assert len(calls) == 3
    assert delays == [0.05, 0.1]
    assert destination.read_bytes() != b"previous result"
    _assert_no_temporary_files(tmp_path)


def test_persistent_windows_denial_preserves_existing_result(tmp_path, monkeypatch):
    """Verify persistent windows denial preserves existing result.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    destination = tmp_path / "ensemble.json"
    destination.write_bytes(b"previous result")
    calls = []
    delays = []

    def always_denied(self, target):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.
        """
        calls.append(target)
        raise _windows_permission_error()

    monkeypatch.setattr(Path, "replace", always_denied)
    monkeypatch.setattr(paths, "sleep", delays.append)
    with pytest.raises(PermissionError, match="Access is denied"):
        _publish(destination)
    assert len(calls) == 7
    assert len(delays) == 6
    assert destination.read_bytes() == b"previous result"
    _assert_no_temporary_files(tmp_path)


def test_non_windows_permission_denial_is_not_retried(tmp_path, monkeypatch):
    """Verify non windows permission denial is not retried.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    destination = tmp_path / "ensemble.json"
    destination.write_bytes(b"previous result")
    calls = []

    def denied(self, target):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.
        """
        calls.append(target)
        raise PermissionError("ordinary permission denial")

    monkeypatch.setattr(Path, "replace", denied)
    monkeypatch.setattr(paths, "sleep", lambda _: pytest.fail("Must not retry"))
    with pytest.raises(PermissionError, match="ordinary permission denial"):
        _publish(destination)
    assert len(calls) == 1
    assert destination.read_bytes() == b"previous result"
    _assert_no_temporary_files(tmp_path)


def test_metadata_publication_retries_windows_denial(tmp_path, monkeypatch):
    """Verify metadata publication retries windows denial.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    destination = tmp_path / "run.json"
    original_replace = Path.replace
    calls = []
    monkeypatch.setattr(paths, "sleep", lambda _: None)

    def flaky_replace(self, target):
        """Fail initial file replacements before allowing publication to succeed.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.

        Returns
        -------
        object
            Result of the fixture call to ``original_replace``.
        """
        calls.append(target)
        if len(calls) == 1:
            raise _windows_permission_error(32)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    write_json_atomic(destination, {"run": 1})
    assert len(calls) == 2
    assert destination.read_text(encoding="utf-8") == '{\n  "run": 1\n}\n'
    _assert_no_temporary_files(tmp_path)


def test_atomic_writer_replaces_modified_file_with_complete_record(tmp_path):
    """Verify atomic writer replaces modified file with complete record.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    destination = tmp_path / "ensemble.json"
    _publish(destination)
    original = destination.read_bytes()
    destination.write_bytes(b"incomplete or modified result")
    _publish(destination)
    assert destination.read_bytes() == original
    _assert_no_temporary_files(tmp_path)


def test_stream_publication_never_overwrites_different_existing_output(tmp_path):
    """Verify stream publication never overwrites different existing output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    destination = tmp_path / "summary.json"
    publish_json(destination, {"status": "complete"})
    expected = destination.read_bytes()
    with pytest.raises(ValueError, match="Existing stream output differs"):
        publish_json(destination, {"status": "changed"})
    assert destination.read_bytes() == expected
    _assert_no_temporary_files(tmp_path)


def test_immutable_publication_removes_failed_staging_file_and_can_retry(tmp_path, monkeypatch):
    """Verify immutable publication removes failed staging file and can retry.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    destination = tmp_path / "summary.json"
    payload = {"z": "é", "a": 1}

    def deny_replace(self, target):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        self : pathlib.Path
            Source path receiving the patched replacement operation.
        target : object
            Destination or target specification selected for the test.
        """
        raise _windows_permission_error(32)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", deny_replace)
        patch.setattr(paths, "sleep", lambda _: None)
        with pytest.raises(PermissionError):
            publish_json(destination, payload)
    assert not destination.exists()
    assert not destination.with_suffix(".tmp").exists()

    publish_json(destination, payload)
    assert destination.read_bytes() == b'{"a":1,"z":"\\u00e9"}\n'
