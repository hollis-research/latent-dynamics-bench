"""Test-session configuration.

The only job of this module is to pin every numeric backend to a single thread
*before* numpy is imported.  The suite is CPU-bound numpy work and is run under
pytest-xdist (`-n auto`), so each worker is already a separate process.  If the
BLAS/OpenMP pools inside each worker were left at their defaults they would each
size themselves to the full core count, and N workers would fight over N*N
threads -- routinely making the parallel run slower than the serial one.

These assignments must happen at import time, not in a hook: OpenMP and the BLAS
backends read their environment once, when their shared library is first loaded
(i.e. on `import numpy`).  Setting them later has no effect on the already
initialised pools.  `tests/conftest.py` is imported by pytest during collection,
which for a worker process happens before any test module -- and therefore
before numpy -- is imported.  See `_thread_pinning_is_effective` below for the
runtime check that this ordering actually held.
"""

from __future__ import annotations

import os

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# Respect an explicit operator override; otherwise pin to one thread per worker.
for _var in _THREAD_ENV_VARS:
    os.environ.setdefault(_var, "1")

# Record whether numpy had *already* been imported by the time this module ran.
# If it had, the assignments above came too late to influence its thread pools
# and the pinning is cosmetic only.  This is surfaced by the `-q` header line
# added in `pytest_report_header` so the situation is visible rather than
# silently assumed.
import sys  # noqa: E402  (deliberately after the environment is set)

_NUMPY_ALREADY_IMPORTED = "numpy" in sys.modules


def pytest_report_header() -> list[str]:
    """Surface the thread-pinning state in the pytest header."""
    threads = ", ".join(f"{var}={os.environ[var]}" for var in _THREAD_ENV_VARS)
    status = "LATE (numpy already imported)" if _NUMPY_ALREADY_IMPORTED else "ok"
    return [f"thread pinning: {status}", f"thread env: {threads}"]
