"""Deterministic consecutive seed plans starting at a base seed."""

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
