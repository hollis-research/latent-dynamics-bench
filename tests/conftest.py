"""Pin BLAS/OpenMP pools to 1 thread per pytest-xdist worker before numpy imports."""

from __future__ import annotations

import os

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

for _var in _THREAD_ENV_VARS:
    os.environ.setdefault(_var, "1")

import sys  # noqa: E402 (must run after setting thread env vars)

_NUMPY_ALREADY_IMPORTED = "numpy" in sys.modules


def pytest_report_header() -> list[str]:
    """Surface the thread-pinning state in the pytest header."""
    threads = ", ".join(f"{var}={os.environ[var]}" for var in _THREAD_ENV_VARS)
    status = "LATE (numpy already imported)" if _NUMPY_ALREADY_IMPORTED else "ok"
    return [f"thread pinning: {status}", f"thread env: {threads}"]
