"""Deterministic universe-seed plans for multi-seed runs.

A `--seeds N` run must name exactly the same universes every time it is invoked
with the same base seed, so the plan is consecutive integers rather than
anything drawn from a generator. `--seeds 5 --seed 1701` is therefore the five
seeds 1701 through 1705, and a later `--seed 1701` single run reproduces the
first of them exactly.
"""

from __future__ import annotations

from pathlib import Path

MAX_SEED = 2**63


def derive_seeds(base_seed: int, count: int) -> tuple[int, ...]:
    """Return ``count`` consecutive universe seeds starting at ``base_seed``."""

    base = int(base_seed)
    total = int(count)
    if total < 1:
        raise ValueError("seed count must be at least one")
    if not 0 <= base < MAX_SEED:
        raise ValueError("universe_seed must be between zero and 2**63 - 1")
    if base + total > MAX_SEED:
        raise ValueError("seed plan runs past the maximum universe seed")
    return tuple(base + offset for offset in range(total))


def seed_output_root(output_root: Path | str, seed: int) -> Path:
    """Per-seed artifact directory under a multi-seed run's output root."""

    return Path(output_root) / f"seed-{int(seed)}"


__all__ = ["MAX_SEED", "derive_seeds", "seed_output_root"]
