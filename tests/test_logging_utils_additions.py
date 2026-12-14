"""Regression tests for logging utils additions."""

from __future__ import annotations

from pathlib import Path

from basin_bmp_sim.common.logging import make_logger


def test_make_logger_writes_top_level_log_file(tmp_path) -> None:
    """Write the utility log in its requested output directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger, log_path = make_logger(tmp_path, verbose=False, console=False)

    assert log_path == tmp_path / "log.txt"
    assert log_path.parent == tmp_path
    logger.handlers[0].flush()




def test_make_logger_creates_parent_directories_for_log_path(tmp_path) -> None:
    """Verify make logger creates parent directories for log path.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    outputs = tmp_path / "nested" / "outputs"

    logger, log_path = make_logger(outputs, verbose=False, console=False)

    assert outputs.exists()
    assert (outputs).exists()
    assert log_path.exists()
    logger.handlers[0].flush()


def test_make_logger_writes_emitted_message_to_file(tmp_path) -> None:
    """Verify make logger writes emitted message to file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger, log_path = make_logger(tmp_path, verbose=False, console=False)

    logger.info("hello batch 5")
    for handler in logger.handlers:
        handler.flush()

    text = log_path.read_text(encoding="utf-8")
    assert "hello batch 5" in text




def test_make_logger_returns_path_objects_under_requested_output_dir(tmp_path) -> None:
    """Verify make logger returns path objects under requested output dir.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger, log_path = make_logger(tmp_path, verbose=True, console=False)

    assert isinstance(log_path, Path)
    assert tmp_path in log_path.parents or log_path.parent == tmp_path
    logger.handlers[0].flush()