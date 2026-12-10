#!/usr/bin/env python3
"""World-agnostic CLI entrypoint for Latent Dynamics Bench (LDB v1)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_campaign_runner() -> Any:
    try:
        from ldb_sealed_worlds import runner as _runner
    except ImportError as exc:
        raise RuntimeError(
            "Campaign runner module is not packaged in this harness-only release. "
            "Install an evaluator world package (e.g. hollis-research/ldb-sealed-worlds) "
            "or use `workcell` CLI / `adapters/inspect_ai` with a custom runner."
        ) from exc
    return _runner


def build_parser() -> argparse.ArgumentParser:
    """Return an LDB v1 benchmark parser sharing the campaign runner arguments."""
    try:
        parser = _load_campaign_runner().build_parser()
    except RuntimeError:
        parser = argparse.ArgumentParser()
        parser.add_argument("--world", default="bioreactor")
        parser.add_argument("--tier", default="L2")
        parser.add_argument("--seed", type=int, default=1003)
        parser.add_argument("--mode", choices=("benchmark", "dev"), default="benchmark")
        parser.add_argument("--backend", choices=("vm", "container"), default="vm")
        parser.add_argument("--reasoning-effort", default="high")
        parser.add_argument("--model", default="")
        parser.add_argument("--output-root", default="")
        parser.add_argument("--provider-pin", default=None)
        parser.add_argument("--allow-dev-seed", action="store_true")
    parser.prog = "run_ldb_benchmark"
    parser.description = (
        "Latent Dynamics Bench (LDB v1) World-Agnostic Benchmark Runner "
        "(supports --world, --model, --tier L1/L2/L3, --seed, --mode benchmark|dev)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse LDB v1 benchmark arguments and delegate to the campaign runner."""
    try:
        runner = _load_campaign_runner()
    except RuntimeError as exc:
        parser = build_parser()
        parser.parse_args(argv)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return int(runner.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
