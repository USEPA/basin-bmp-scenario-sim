"""Scoped verbose logging and optional file/console setup for scientific utilities.

Scientific and generation modules use the VERBOSE level and indentation scopes.
Utilities may create one ``log.txt`` file and an optional INFO-level console
handler in their explicitly selected output directory.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple

VERBOSE_LEVEL_NUM = 15

# Define a VERBOSE level between INFO (20) and DEBUG (10)
logging.addLevelName(VERBOSE_LEVEL_NUM, "VERBOSE")


def _verbose(self: logging.Logger, msg: str, *args, **kwargs) -> None:
    """Emit a message at the custom VERBOSE level when enabled.

    Parameters
    ----------
    self : logging.Logger
        Logger receiving the call; this function is installed as its
        ``verbose`` method.
    msg : str
        Log message format string.
    *args : tuple
        Values interpolated into the message by the logging implementation.
    **kwargs : dict
        Keyword options forwarded to ``logging.Logger.log``.
    """
    if self.isEnabledFor(VERBOSE_LEVEL_NUM):
        self.log(VERBOSE_LEVEL_NUM, msg, *args, **kwargs)


# Add the .verbose() convenience method to all Logger instances
logging.Logger.verbose = _verbose  # type: ignore[attr-defined]


# Thread-local indentation depth
_TL = threading.local()
_TL.depth = 0


def _get_depth() -> int:
    """Return the current logging indentation depth.

        Returns
        -------
        int
            Current indentation depth.
        
    """
    d = getattr(_TL, "depth", 0)
    try:
        return int(d)
    except Exception:
        return 0


def push_indent(n: int = 1) -> None:
    """Increase the current indentation depth by n (default 1).

        Parameters
        ----------
        n : int
            Number of indentation levels to add or remove.
        
    """
    setattr(_TL, "depth", max(0, _get_depth() + int(n)))


def pop_indent(n: int = 1) -> None:
    """Decrease the current indentation depth by n (default 1).

        Parameters
        ----------
        n : int
            Number of indentation levels to add or remove.
        
    """
    setattr(_TL, "depth", max(0, _get_depth() - int(n)))


@contextmanager
def log_scope(label: Optional[str] = None, logger: Optional[logging.Logger] = None, level: int = VERBOSE_LEVEL_NUM):
    """Context manager that indents logs within the scope and optionally logs BEGIN/END.

        Parameters
        ----------
        label : Optional[str]
            If provided with logger, logs 'BEGIN {label}' and 'END {label}'.
        logger : Optional[logging.Logger]
            Logger to emit BEGIN/END lines to.
        level : int
            Logging level for BEGIN/END; defaults to VERBOSE.

        Yields
        ------
        None
            Control is yielded to the body of the logging scope.
        
    """
    if label and logger is not None:
        logger.log(level, f"BEGIN {label}")
    push_indent(1)
    try:
        yield
    finally:
        pop_indent(1)
        if label and logger is not None:
            logger.log(level, f"END {label}")


class StackIndentFilter(logging.Filter):
    """Injects an 'indent' attribute based on the current thread-local depth."""
    def __init__(self, indent_unit: str = "  "):
        """Initialize the indentation filter.

                Parameters
                ----------
                indent_unit : str
                    String used for one indentation level.
                
        """
        super().__init__()
        self.indent_unit = indent_unit

    def filter(self, record: logging.LogRecord) -> bool:
        """Add indentation metadata to a log record.

                Parameters
                ----------
                record : logging.LogRecord
                    Log record to annotate with indentation metadata.

                Returns
                -------
                bool
                    Always ``True`` so the record remains eligible for emission.
                
        """
        depth = _get_depth()
        # Precompute indent string for the formatter
        record.indent = self.indent_unit * depth
        return True


class StackIndentFormatter(logging.Formatter):
    """Formatter that respects an 'indent' attribute inserted by StackIndentFilter.

    If 'indent' is missing, it defaults to empty string.
    """
    def format(self, record: logging.LogRecord) -> str:
        """Format a log record with indentation.

                Parameters
                ----------
                record : logging.LogRecord
                    Log record to format.

                Returns
                -------
                str
                    Formatted log-message string.
                
        """
        if not hasattr(record, "indent"):
            record.indent = ""
        return super().format(record)


class ConsoleVisibilityFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        """Suppress records explicitly marked for file-only logging.

        Parameters
        ----------
        record : logging.LogRecord
            Log record whose optional file_only flag controls console visibility.

        Returns
        -------
        bool
            True when the record should be emitted to the console.
        """
        return not getattr(record, "file_only", False)


def _make_console_handler() -> logging.Handler:
    """Create the console handler with INFO-level output.

    Returns
    -------
    logging.Handler
        Console handler with scoped indentation and file-only filtering.
    """
    ch = logging.StreamHandler()
    ch.addFilter(StackIndentFilter(indent_unit="  "))
    ch.addFilter(ConsoleVisibilityFilter())
    ch.setFormatter(StackIndentFormatter("%(indent)s%(message)s"))
    ch.setLevel(logging.INFO)  # INFO-only on console
    return ch


def _make_file_handler(path: Path, verbose: bool) -> logging.Handler:
    """Create a file logging handler.

        Parameters
        ----------
        path : Path
            Path to the log file.
        verbose : bool
            Whether verbose logging is enabled.

        Returns
        -------
        logging.Handler
            Configured file logging handler.
        
    """
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.addFilter(StackIndentFilter(indent_unit="  "))
    fh.setFormatter(StackIndentFormatter("%(asctime)s | %(levelname)s | %(indent)s%(message)s"))
    fh.setLevel(VERBOSE_LEVEL_NUM if verbose else logging.INFO)
    return fh


def _reset_logger(logger: logging.Logger) -> None:
    """Remove and close existing handlers/filters before reconfiguration.

        Parameters
        ----------
        logger : logging.Logger
            Logger used for diagnostic and progress messages.
        
    """
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            # Best effort: keep logger reconfiguration resilient.
            pass
    logger.filters = []


def make_logger(
    outputs_dir: Path,
    verbose: bool = True,
    console: bool = True,
) -> Tuple[logging.Logger, Optional[Path]]:
    """Create a file logger with optional console output.

    Parameters
    ----------
    outputs_dir : Path
        Root outputs directory.
    verbose : bool, default True
        If True, include VERBOSE messages in the log file.
    console : bool, default True
        If True, also log to console (INFO-only).

    Returns
    -------
    (logging.Logger, Optional[Path])
        The logger and the log file path.
    """
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("bmp-sim")
    _reset_logger(logger)
    logger.propagate = False

    # Attach a single indent filter at logger level (applies to all handlers)
    logger.addFilter(StackIndentFilter(indent_unit="  "))

    # Default threshold is INFO; when verbose is True, lower to VERBOSE
    logger.setLevel(VERBOSE_LEVEL_NUM if verbose else logging.INFO)

    log_path = outputs_dir / "log.txt"
    logger.addHandler(_make_file_handler(log_path, verbose=verbose))

    # Console handler: attach only when console True (INFO-only)
    if console:
        logger.addHandler(_make_console_handler())

    logger.log(VERBOSE_LEVEL_NUM, "Logger initialized")
    return logger, log_path
