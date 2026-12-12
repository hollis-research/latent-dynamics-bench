"""Run dispatch, SPEC §0 run manifests, and lifecycle entry points."""

from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from .canonical import canonical_sha256
from .registry import load_world
from .seeds import (
    TIER_REVISION,
    classify_seed_pool,
    compute_world_physics_sha256,
    enforce_seed_pool_policy,
)
from .types import ConcurrencyConfig, RunMetadata


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC_PATH = REPO_ROOT / "MEASUREMENT_INVARIANTS.md"


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def _world_pkg_dir(plugin: Any) -> Path:
    return Path(inspect.getfile(type(plugin))).resolve().parent


def build_run_provenance(
    *,
    world_id: str,
    tier_id: str,
    run_seed: int,
    model_profile: Mapping[str, Any],
    concurrency: ConcurrencyConfig | None = None,
    is_development_world: bool = True,
    spec_path: Path | None = None,
    mode: str = "benchmark",
    allow_dev_seed: bool = False,
    tier_revision: str = TIER_REVISION,
    world_physics_sha256: str | None = None,
    envelope_spec_sha256: str | None = None,
    seed_pool: str | None = None,
    world_difficulty_stratum: str | None = None,
) -> dict[str, Any]:
    """Construct the full immutable SPEC §0 provenance dictionary for a run."""
    enforced_pool = enforce_seed_pool_policy(
        run_seed,
        mode=mode,
        allow_dev_seed=allow_dev_seed,
    )
    resolved_seed_pool = seed_pool if seed_pool is not None else enforced_pool
    plugin = load_world(world_id)
    world = plugin.generate_world(run_seed, tier_id)
    order_text = plugin.lab_order_text(world, tier_id)
    tier_cfg = plugin.tier_spec(tier_id)
    envelope_cfg = plugin.envelope_spec(tier_id)
    resolved_physics_sha = (
        world_physics_sha256
        if world_physics_sha256 is not None
        else compute_world_physics_sha256(_world_pkg_dir(plugin))
    )
    resolved_envelope_sha = (
        envelope_spec_sha256
        if envelope_spec_sha256 is not None
        else canonical_sha256(dict(envelope_cfg))
    )
    resolved_stratum = (
        world_difficulty_stratum
        if world_difficulty_stratum is not None
        else (getattr(world, "difficulty_stratum", None) or "unknown")
    )
    return {
        "git_commit": _git_head_sha(),
        "spec_sha256": _file_sha256(spec_path or DEFAULT_SPEC_PATH),
        "lab_order_sha256": hashlib.sha256(order_text.encode("utf-8")).hexdigest(),
        "tier_spec_sha256": canonical_sha256(dict(tier_cfg)),
        "model_profile": dict(model_profile),
        "concurrency": concurrency or ConcurrencyConfig(),
        "world_id": plugin.world_id,
        "tier_id": tier_id,
        "run_seed": int(run_seed),
        "is_development_world": bool(is_development_world),
        "tier_revision": str(tier_revision),
        "world_physics_sha256": resolved_physics_sha,
        "envelope_spec_sha256": resolved_envelope_sha,
        "seed_pool": resolved_seed_pool,
        "mode": str(mode).strip().lower(),
        "world_difficulty_stratum": resolved_stratum,
    }


def build_run_metadata(
    *,
    world_id: str,
    tier_id: str,
    run_seed: int,
    model_profile: Mapping[str, Any],
    concurrency: ConcurrencyConfig | None = None,
    is_development_world: bool = True,
    spec_path: Path | None = None,
    mode: str = "benchmark",
    allow_dev_seed: bool = False,
    tier_revision: str = TIER_REVISION,
    world_physics_sha256: str | None = None,
    envelope_spec_sha256: str | None = None,
    seed_pool: str | None = None,
    world_difficulty_stratum: str | None = None,
) -> RunMetadata:
    """Construct the immutable SPEC §0 provenance manifest for a run."""
    provenance = build_run_provenance(
        world_id=world_id,
        tier_id=tier_id,
        run_seed=run_seed,
        model_profile=model_profile,
        concurrency=concurrency,
        is_development_world=is_development_world,
        spec_path=spec_path,
        mode=mode,
        allow_dev_seed=allow_dev_seed,
        tier_revision=tier_revision,
        world_physics_sha256=world_physics_sha256,
        envelope_spec_sha256=envelope_spec_sha256,
        seed_pool=seed_pool,
        world_difficulty_stratum=world_difficulty_stratum,
    )
    allowed_fields = {f.name for f in fields(RunMetadata)}
    return RunMetadata(**{k: v for k, v in provenance.items() if k in allowed_fields})


def write_run_manifest(
    output_dir: Path,
    metadata: RunMetadata,
    *,
    extra_provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``run_manifest.json`` atomically to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = asdict(metadata)
    payload.setdefault("tier_revision", getattr(metadata, "tier_revision", TIER_REVISION))
    payload.setdefault(
        "seed_pool",
        getattr(metadata, "seed_pool", None) or classify_seed_pool(metadata.run_seed),
    )
    payload.setdefault("mode", getattr(metadata, "mode", "benchmark"))
    payload.setdefault(
        "world_difficulty_stratum",
        getattr(metadata, "world_difficulty_stratum", "unknown"),
    )

    physics_sha = getattr(metadata, "world_physics_sha256", None) or None
    envelope_sha = getattr(metadata, "envelope_spec_sha256", None) or None
    if physics_sha is None or envelope_sha is None:
        try:
            plugin = load_world(metadata.world_id)
            if physics_sha is None:
                physics_sha = compute_world_physics_sha256(_world_pkg_dir(plugin))
            if envelope_sha is None:
                envelope_sha = canonical_sha256(dict(plugin.envelope_spec(metadata.tier_id)))
        except Exception:
            pass
    payload["world_physics_sha256"] = physics_sha
    payload["envelope_spec_sha256"] = envelope_sha
    if extra_provenance:
        payload.update(dict(extra_provenance))

    path = output_dir / "run_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
