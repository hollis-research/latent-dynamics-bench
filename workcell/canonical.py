"""Canonical JSON serialization and content-keyed deterministic lab noise derivation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping


def _normalize_float(value: float) -> float | int:
    if not math.isfinite(value):
        raise ValueError(f"non-finite float cannot be canonicalized: {value!r}")
    if value == 0.0:
        return 0.0
    # Documented 12-significant-digit canonical normalization so equivalent
    # representation differences (e.g. 1.0000000000000002 vs 1.0) map cleanly.
    return float(f"{value:.12g}")


def canonicalize_value(value: Any) -> Any:
    """Recursively normalize floats, sets, tuples, and dict key order."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _normalize_float(value)
    if isinstance(value, Mapping):
        return {
            str(k): canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [canonicalize_value(item) for item in value]
        return sorted(normalized, key=lambda x: canonical_json(x))
    raise TypeError(f"unsupported type for canonical serialization: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return deterministic, compact, sorted-key JSON with normalized floats."""
    normalized = canonicalize_value(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_sha256(value: Any) -> str:
    """Return hex SHA-256 of ``canonical_json(value)``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def derive_lab_noise_seed(
    *,
    run_seed: int,
    order_content: Mapping[str, Any],
    replicate_index: int,
    sim_day: str,
) -> int:
    """Derive a deterministic 64-bit lab noise seed independent of placement minute.

    Per SPEC-v2 §4(b) and T-172 ruling 6, noise depends ONLY on:
    - ``run_seed``
    - canonicalized ``order_content``
    - ``replicate_index`` for that identical content (1-based)
    - ``sim_day`` (YYYY-MM-DD in the site timezone)

    Never depends on order placement minute, host wall time, or unrelated prior orders.
    """
    if replicate_index < 1:
        raise ValueError("replicate_index must be >= 1")
    payload = {
        "run_seed": int(run_seed),
        "order_content": order_content,
        "replicate_index": int(replicate_index),
        "sim_day": str(sim_day),
    }
    digest = hashlib.blake2b(canonical_json(payload).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)
