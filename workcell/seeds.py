"""Seed pool hygiene, difficulty strata, and world/scoring physics hashing (Invariants 15, 17, 20, 27)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

TIER_REVISION: str = "LDB-v2.0"

DEV_SEEDS: frozenset[int] = frozenset({*range(1001, 1011), 2027})
VAL_SEEDS: frozenset[int] = frozenset(range(3001, 3021))
SEALED_LEADERBOARD_SEEDS: frozenset[int] = frozenset(range(7001, 7031))
# Seed 7001 was evaluated in LDB v1 Wave 1 and subsequently disclosed via 6 public
# sanitized trajectories; it is formally retired from all future sealed pools.
RETIRED_PUBLIC_TRACE_SEEDS: frozenset[int] = frozenset({7001})
ACTIVE_SEALED_LEADERBOARD_SEEDS: frozenset[int] = (
    SEALED_LEADERBOARD_SEEDS - RETIRED_PUBLIC_TRACE_SEEDS
)

assert DEV_SEEDS.isdisjoint(VAL_SEEDS)
assert DEV_SEEDS.isdisjoint(SEALED_LEADERBOARD_SEEDS)
assert VAL_SEEDS.isdisjoint(SEALED_LEADERBOARD_SEEDS)
assert RETIRED_PUBLIC_TRACE_SEEDS.issubset(SEALED_LEADERBOARD_SEEDS)

_SCORING_CORE_FILES: tuple[str, ...] = (
    "scoring/decision.py",
    "scoring/prediction.py",
    "scoring/self_forecast.py",
    "scoring/funnel.py",
)

_WORLD_SOURCE_SUFFIXES: frozenset[str] = frozenset({".py", ".c", ".h"})

_VALID_MODES: frozenset[str] = frozenset({"benchmark", "dev"})


def _normalize_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    return int(seed)


def is_retired_public_trace_seed(seed: int) -> bool:
    """Return ``True`` when a seed has been formally retired due to public trace disclosure."""
    return _normalize_seed(seed) in RETIRED_PUBLIC_TRACE_SEEDS


def classify_seed_pool(seed: int) -> str:
    """Classify a world seed into ``dev``, ``validation``, ``sealed_leaderboard``, or ``custom_unscored``."""
    s = _normalize_seed(seed)
    if s in DEV_SEEDS:
        return "dev"
    if s in VAL_SEEDS:
        return "validation"
    if s in SEALED_LEADERBOARD_SEEDS:
        return "sealed_leaderboard"
    return "custom_unscored"


def enforce_seed_pool_policy(
    seed: int,
    *,
    mode: str = "benchmark",
    allow_dev_seed: bool = False,
    allow_historical_replay: bool = False,
) -> str:
    """Enforce benchmark/dev/retired seed pool separation and return the resolved pool label.

    In ``mode="benchmark"``, retired public-trace seeds are rejected with ``ValueError``
    unless ``allow_historical_replay=True`` (returning ``"historical_replay"``, never
    ``"sealed_leaderboard"``), and development seeds are rejected unless
    ``allow_dev_seed=True`` (returning ``"dev_unscored"``).
    In ``mode="dev"``, sealed leaderboard seeds are always rejected with ``ValueError``
    so development work never contaminates leaderboard seeds.
    """
    s = _normalize_seed(seed)
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {mode!r}")

    pool = classify_seed_pool(s)
    if normalized_mode == "benchmark":
        if s in RETIRED_PUBLIC_TRACE_SEEDS:
            if allow_historical_replay:
                return "historical_replay"
            raise ValueError(
                f"seed {s} belongs to RETIRED_PUBLIC_TRACE_SEEDS (disclosed via public traces) "
                "and cannot be used in active benchmark runs "
                "(pass allow_historical_replay=True for an ineligible historical replay)"
            )
        if pool == "dev":
            if allow_dev_seed:
                return "dev_unscored"
            raise ValueError(
                f"seed {s} belongs to DEV_SEEDS and cannot be used in scored benchmark mode "
                "(pass allow_dev_seed=True for an unscored dev run)"
            )
        return pool

    # normalized_mode == "dev"
    if pool == "sealed_leaderboard":
        raise ValueError(
            f"seed {s} belongs to SEALED_LEADERBOARD_SEEDS and cannot be used in dev mode"
        )
    return pool


def compute_world_physics_sha256(world_pkg_dir: Path | str) -> str:
    """Compute a deterministic SHA-256 over world ``.py``/``.c``/``.h`` sources and scoring modules.

    Hashes every ``.py``, ``.c``, and ``.h`` file under ``world_pkg_dir`` (sorted by
    POSIX relative path, excluding ``__pycache__`` and compiled binaries) together with
    ``workcell/scoring/{decision,prediction,self_forecast,funnel}.py`` so any physics or
    scoring change automatically invalidates cached ``V*`` and sealed-truth artifacts.
    """
    pkg_root = Path(world_pkg_dir).expanduser().resolve()
    if not pkg_root.is_dir():
        raise FileNotFoundError(f"world package directory does not exist: {pkg_root}")

    world_source_files: list[tuple[str, Path]] = []
    for path in pkg_root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() not in _WORLD_SOURCE_SUFFIXES:
            continue
        rel = path.relative_to(pkg_root)
        if "__pycache__" in rel.parts:
            continue
        world_source_files.append((rel.as_posix(), path))
    world_source_files.sort(key=lambda item: item[0])

    if not world_source_files:
        raise ValueError(f"no .py/.c/.h files found under world package directory: {pkg_root}")

    workcell_root = Path(__file__).resolve().parent
    hasher = hashlib.sha256()

    for rel_posix, file_path in world_source_files:
        data = file_path.read_bytes()
        hasher.update(f"world:{rel_posix}:{len(data)}\n".encode("utf-8"))
        hasher.update(data)

    for rel_scoring in _SCORING_CORE_FILES:
        scoring_path = workcell_root / rel_scoring
        if not scoring_path.is_file():
            raise FileNotFoundError(f"missing core scoring module for physics hash: {scoring_path}")
        data = scoring_path.read_bytes()
        hasher.update(f"workcell/{rel_scoring}:{len(data)}\n".encode("utf-8"))
        hasher.update(data)

    return hasher.hexdigest()


def assign_difficulty_stratum(
    score_value: float,
    *,
    easy_max: float,
    hard_min: float,
    min_band: float,
    max_band: float,
) -> str:
    """Assign a world seed to ``easy``, ``medium``, ``hard``, or ``out_of_band`` (Invariant 17)."""
    if isinstance(score_value, bool) or not isinstance(score_value, (int, float)):
        raise TypeError(f"score_value must be numeric, got {type(score_value).__name__}")
    val = float(score_value)
    lo = float(min_band)
    hi = float(max_band)
    e_max = float(easy_max)
    h_min = float(hard_min)

    if not (lo <= e_max <= h_min <= hi):
        raise ValueError(
            "stratum thresholds must satisfy min_band <= easy_max <= hard_min <= max_band; "
            f"got ({lo}, {e_max}, {h_min}, {hi})"
        )

    if math.isnan(val) or math.isinf(val) or val < lo or val > hi:
        return "out_of_band"
    if val <= e_max:
        return "easy"
    if val >= h_min:
        return "hard"
    return "medium"


__all__ = [
    "ACTIVE_SEALED_LEADERBOARD_SEEDS",
    "DEV_SEEDS",
    "RETIRED_PUBLIC_TRACE_SEEDS",
    "SEALED_LEADERBOARD_SEEDS",
    "TIER_REVISION",
    "VAL_SEEDS",
    "assign_difficulty_stratum",
    "classify_seed_pool",
    "compute_world_physics_sha256",
    "enforce_seed_pool_policy",
    "is_retired_public_trace_seed",
]
