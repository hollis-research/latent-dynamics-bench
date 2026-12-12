"""Hosted O-009 difficulty-ladder draw runner (Gemini 4 Neon & Flash shakedowns).

Enforces:
- Committed C1-C5 certificate check (``passed=True`` and matching ``spec_sha256``)
- Isolated ``o009-ladder`` spend ledger ($100 phase review / $12 single-draw alert)
- Pinned ``google-ai-studio/flex`` route with prompt caching and receipt-anchored counting
- ``score_sealed_outcomes=False`` so zero scores touch disk prior to two-auditor blind attribution
- Automatic score-free blind audit bundle export + cached-token share summary
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from typing import Any

from organon import v1
from organon.audit.blind_pack import export_blind_audit_bundle, validate_blind_audit_bundle
from organon.campaign import campaign_disclosure, run_model_campaign
from organon.config import PriceConfig
from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from organon.labos.spend_review import (
    O009_DRAW_THRESHOLD_USD,
    O009_PROGRAM_ID,
    O009_PROGRAM_THRESHOLD_USD,
    SpendReview,
    default_o009_spend_config,
)
from organon.levels import LevelSpec, resolve_level

REPO = Path(__file__).resolve().parents[2]
PROFILES_PATH = REPO / "results" / "phase1-20261130" / "validation" / "o008c" / "profiles-v1-5model.json"
COMPUTE_IMAGE = "sha256:8a7e5aadac36d46ac633be60449a27caefa513caa00c8e788ebb60932a098625"


def _load_env_key(name: str, repo: Path = REPO) -> str:
    val = os.environ.get(name)
    if val:
        return val
    env_path = repo / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                return line.partition("=")[2].strip().strip("\"'")
    raise RuntimeError(f"missing required credential {name}")


def _verify_docker_image(image: str = COMPUTE_IMAGE) -> None:
    found = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        text=True,
        timeout=20,
    ).strip()
    if found != image:
        raise RuntimeError(f"qualified compute image mismatch: expected {image}, got {found}")


def _verify_certificate(cert_path: Path, level_spec: LevelSpec) -> dict[str, Any]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    if not cert.get("passed", False):
        raise RuntimeError(f"refusing to run {level_spec.level_id}: certificate {cert_path} did not pass")
    if cert.get("level_id") != level_spec.level_id:
        raise RuntimeError(f"certificate level_id mismatch: {cert.get('level_id')} != {level_spec.level_id}")
    if cert.get("spec_sha256") != level_spec.spec_sha256:
        raise RuntimeError(
            f"certificate spec_sha256 drift for {level_spec.level_id}: "
            f"{cert.get('spec_sha256')} != {level_spec.spec_sha256}"
        )
    return cert


def _derive_anchor_seeds(level_id: str, anchor_seed: int) -> tuple[int, int, bytes]:
    probe_digest = hashlib.sha256(f"o009-probe:{level_id}:{anchor_seed}".encode("utf-8")).digest()
    ep_digest = hashlib.sha256(f"o009-episode:{level_id}:{anchor_seed}".encode("utf-8")).digest()
    key = hashlib.sha256(f"o009-idkey:{level_id}:{anchor_seed}".encode("utf-8")).digest()
    probe_seed = int.from_bytes(probe_digest[:8], "big") & ((1 << 63) - 1)
    episode_seed = int.from_bytes(ep_digest[:8], "big") & ((1 << 63) - 1)
    return probe_seed, episode_seed, key


def _extract_receipt_cache_summary(campaign_dir: Path, ledger_path: Path, watermark: int) -> dict[str, Any]:
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    usage_events = 0
    transcript_path = campaign_dir / "transcripts" / "director.jsonl"
    if transcript_path.is_file():
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "usage":
                p = ev.get("payload", {})
                prompt_tokens += int(p.get("prompt_tokens") or 0)
                cached_tokens += int(p.get("cached_prompt_tokens") or p.get("cached_tokens") or 0)
                completion_tokens += int(p.get("completion_tokens") or 0)
                reasoning_tokens += int(p.get("reasoning_tokens") or 0)
                usage_events += 1
    cached_share = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0

    settled_nanos = 0
    held_nanos = 0
    n_attempts = 0
    if ledger_path.is_file():
        with sqlite3.connect(ledger_path) as db:
            rows = db.execute(
                "SELECT status, billed, reserved FROM attempts WHERE id > ?",
                (watermark,),
            ).fetchall()
            n_attempts = len(rows)
            for status, billed, reserved in rows:
                if status == "settled":
                    settled_nanos += int(billed or 0)
                else:
                    held_nanos += int(reserved or 0)
    return {
        "usage_events": usage_events,
        "ledger_attempts": n_attempts,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_tokens,
        "cached_token_share": round(cached_share, 6),
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "settled_usd": round(settled_nanos / 1e9, 6),
        "held_usd": round(held_nanos / 1e9, 6),
    }


def run_hosted_ladder_draw(
    level_id: str,
    *,
    role: str = "neon",
    certificate_path: Path | str,
    output_dir: Path | str,
    anchor_seed: int | None = None,
    attempt: int = 1,
    draw_threshold_usd: str = O009_DRAW_THRESHOLD_USD,
    program_threshold_usd: str = O009_PROGRAM_THRESHOLD_USD,
) -> dict[str, Any]:
    """Execute one unscored public-anchor draw on a certified O-009 level."""
    from scripts import o007_v1 as v1_runner
    from scripts.o007_v1_review import trusted_snapshot

    spec = resolve_level(level_id)
    cert_path = Path(certificate_path).resolve()
    cert = _verify_certificate(cert_path, spec)
    _verify_docker_image(COMPUTE_IMAGE)

    resolved_anchor = int(anchor_seed if anchor_seed is not None else cert["anchor_seed"])
    probe_seed, episode_seed, id_key = _derive_anchor_seeds(spec.level_id, resolved_anchor)

    profiles_doc = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    profiles_map = profiles_doc.get("profiles", profiles_doc)
    if role not in profiles_map:
        raise ValueError(f"role {role!r} not in {PROFILES_PATH}")
    profile = profiles_map[role]

    try:
        api_key = _load_env_key("OPENROUTER_LADDER_API_KEY")
    except RuntimeError:
        api_key = _load_env_key("OPENROUTER_API_KEY")
    if role == "neon":
        # Ensure GEMINI_API_KEY is available in environment for native :countTokens
        os.environ.setdefault("GEMINI_API_KEY", _load_env_key("GEMINI_API_KEY"))

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    campaign_dir = out_root / "campaign"
    blind_dir = out_root / "blind-audit"

    # Build isolated o009-ladder PhaseSpend + SpendReview
    spend_cfg = default_o009_spend_config()
    ledger_path = Path(spend_cfg["ledger_path"])
    ledger_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    # Create a minimal dummy journal compatible with o007_v1.make_client
    class _LadderJournal:
        def require_running(self, _role: str) -> None:
            return None

        def halt(self, _role: str, reason: str) -> None:
            raise PhaseSpendError(reason)

    client = v1_runner.make_client(profile, api_key, _LadderJournal())
    # Point PhaseSpend to an isolated o009-ladder policy & SQLite ledger (never touching o007-v1)
    src_policy_path = Path(profile["phase_spend_policy"]).resolve()
    src_policy = json.loads(src_policy_path.read_text(encoding="utf-8"))
    o009_policy_dir = ledger_path.parent / "policies"
    o009_policy_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    o009_routes: dict[str, Any] = {}
    for model_key, entry in src_policy["routes"].items():
        cat_path = (src_policy_path.parent / entry["catalog"]).resolve()
        o009_routes[model_key] = {**entry, "catalog": str(cat_path)}
    o009_policy = {
        "ledger": str(ledger_path),
        "limit_usd": str(program_threshold_usd),
        "routes": o009_routes,
    }
    o009_policy_path = o009_policy_dir / f"{role}-o009.json"
    o009_policy_path.write_text(json.dumps(o009_policy, indent=2) + "\n", encoding="utf-8")
    phase = PhaseSpend(str(o009_policy_path))
    draw_id = f"o009:{spec.level_id}:{role}:anchor-{resolved_anchor}:attempt-{attempt}"
    review = SpendReview(
        phase,
        draw_id=draw_id,
        draw_threshold_usd=draw_threshold_usd,
        cohort_attempt_ids=(),
        artifact_dir=Path(spend_cfg["artifact_dir"]),
        program_id=O009_PROGRAM_ID,
        program_threshold_usd=program_threshold_usd,
        snapshot=lambda: trusted_snapshot(campaign_dir),
    )
    phase.spend_review = review
    client.phase_spend = phase

    with sqlite3.connect(ledger_path) as db:
        watermark = int(db.execute("SELECT COALESCE(MAX(id), 0) FROM attempts").fetchone()[0])

    # Assemble OrganonConfig honoring frozen SPEC §4-§7 + level offer & tariffs
    base_cfg = v1_runner.configured(profile, 0, 0)
    run_cfg = replace(
        base_cfg,
        prices=PriceConfig(
            experiment_run=spec.experiment_price,
            instrument_build=spec.instrument_price,
        ),
        campaign=replace(
            base_cfg.campaign,
            initial_credits=spec.offer,
            compute_image=COMPUTE_IMAGE,
            compute_cpu_credits_per_second=v1.COMPUTE_CPU_SECOND,
            compute_memory_credits_per_gib_second=v1.COMPUTE_GIB_SECOND,
        ),
    )

    ngym = spec.build_numerical_gym()
    disc = campaign_disclosure(run_cfg, numerical_gym=ngym, level_spec=spec)
    condition_sha = str(disc["condition_digest"])

    result = run_model_campaign(
        campaign_dir,
        model=profile["model"],
        config=run_cfg,
        universe_seed=resolved_anchor,
        terminal_probe_seed=probe_seed,
        episode_seed=episode_seed,
        identifier_key=id_key,
        client=client,
        run_observability_attainment=False,
        mode="benchmark",
        numerical_gym=ngym,
        funded_gym_condition=condition_sha,
        score_sealed_outcomes=False,
        level_spec=spec,
        skip_compute_worker_check=False,
    )

    campaign_root = Path(result.scorecard.artifacts["campaign_root"]).resolve()
    telemetry = _extract_receipt_cache_summary(campaign_root, ledger_path, watermark)
    blind_export_path = export_blind_audit_bundle(
        campaign_root,
        blind_dir,
        include_reasoning=True,
    )
    blind_check = validate_blind_audit_bundle(blind_export_path)
    if not blind_check.valid:
        raise RuntimeError(f"blind audit bundle failed anti-leak validation: {blind_check.violations}")

    manifest = {
        "order": "O-009",
        "draw_id": draw_id,
        "level_id": spec.level_id,
        "spec_sha256": spec.spec_sha256,
        "certificate_path": str(cert_path),
        "role": role,
        "model": profile["model"],
        "pin": profile["pin"],
        "anchor_seed": resolved_anchor,
        "probe_seed": probe_seed,
        "episode_seed": episode_seed,
        "campaign_root": str(campaign_root),
        "score_sealed_outcomes": False,
        "status": result.scorecard.status,
        "abort_reason": result.scorecard.abort_reason,
        "termination": result.scorecard.telemetry.get("termination"),
        "requests_used": result.scorecard.telemetry.get("research_requests", {}).get("requests_used"),
        "credits_spent": str(result.scorecard.credits.get("spent")),
        "offer": str(spec.offer),
        "containment_breached": bool(result.scorecard.containment.get("breached", True)),
        "ledger_valid": bool(result.ledger_verification.valid),
        "telemetry": telemetry,
        "blind_bundle_dir": str(blind_export_path),
        "blind_bundle_valid": blind_check.valid,
        "blind_bundle_files": sorted(
            str(p.relative_to(blind_export_path))
            for p in blind_export_path.rglob("*")
            if p.is_file()
        ),
    }
    (out_root / "draw-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
