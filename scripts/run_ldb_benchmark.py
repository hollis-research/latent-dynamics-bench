#!/usr/bin/env python3
"""World-agnostic CLI entrypoint for Latent Dynamics Bench (LDB v1).

Delegates cleanly to the campaign runner when installed alongside concrete world
packages, exposing a world-neutral command interface (``--world <id> --model <alias>
--tier <L1..L3> --seed <int> --mode benchmark|dev``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_ladder_runner() -> Any:
    try:
        from scripts import run_o010_3model_ladder as _ladder

        return _ladder
    except ImportError:
        from workcell import harness_runner as _harness_runner

        return _harness_runner


def build_parser() -> argparse.ArgumentParser:
    """Return an LDB v1 benchmark parser sharing the active campaign runner arguments."""
    parser = _load_ladder_runner().build_parser()
    parser.prog = "run_ldb_benchmark"
    parser.description = (
        "Latent Dynamics Bench (LDB v1) World-Agnostic Benchmark Runner "
        "(supports --world, --model, --tier L1/L2/L3, --seed, --mode benchmark|dev)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse LDB v1 benchmark arguments and delegate to the active campaign runner."""
    runner = _load_ladder_runner()
    return int(runner.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
