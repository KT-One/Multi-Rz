"""
utils.py — Shared output and filesystem utilities.

Provides:
  - _Tee         : write to both a stream and a log file
  - setup_logging: redirect sys.stdout/stderr to _Tee instances
  - ensure_dir   : os.makedirs wrapper that returns the path
  - project_root : returns the repository root (2 levels up from this file)
"""

import sys
import os


# ---------------------------------------------------------------------------
# Dual logging
# ---------------------------------------------------------------------------


class _Tee:
    """Write to both the original stream and a log file."""

    def __init__(self, stream, log_path):
        self._stream = stream
        self._log = open(log_path, "a", buffering=1)

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def reconfigure(self, **kw):
        pass  # absorb any reconfigure calls after replacement


def setup_logging(log_path):
    """Redirect sys.stdout and sys.stderr to _Tee instances writing to log_path."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    sys.stdout = _Tee(sys.stdout, log_path)
    sys.stderr = _Tee(sys.stderr, log_path)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def ensure_dir(path):
    """Create directory (and parents) if it does not exist. Returns path."""
    os.makedirs(path, exist_ok=True)
    return path


def project_root():
    """Return the project root directory (2 levels up from this file)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
