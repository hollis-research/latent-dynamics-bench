#!/usr/bin/env python3
"""Supervised multi-run launcher with automatic recovery for Latent Dynamics Bench (LDB).

Manages N concurrent VM/container runs (e.g., 8 runs: 4 models x 2 tiers) launched via
``scripts/run_o010_3model_ladder.py``. Provides purely transport/substrate-level recovery:
  - Per-child stall watchdog (monitors ``harness/live_state.json``, ``live_stream.jsonl``,
    ``decision_eval.json``, and child stdout/stderr log; skips stall-kill during offline scoring
    or operator SpendReview pauses).
  - Run-scoped orphaned ``qemu-system-*`` cleanup (matches exact ``run_dir`` path only).
  - Run-scoped ``phase-spend.sqlite3`` pending/unknown/retry_hold reconciliation via the
    sanctioned ``PhaseSpend.settle(...)`` API and OpenRouter ``/api/v1/generation?id=...``.
  - Verified snapshot resume via ``workcell.snapshot.load_snapshot`` (or clean fresh relaunch
    if failure occurred before Turn 1).
  - Exponential backoff (15s, 30s, 60s, 120s, ...) up to ``--max-retries``.
  - Live atomic ``batch_status.json`` reporting every run's PID, attempt count, status, turn,
    hours, lab spend, API spend, and last recovery reason.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import errno
import fcntl
import inspect
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organon.labos.anthropic_direct import resolve_canonical_model_alias
from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from workcell.canonical import canonical_sha256
from workcell.registry import load_world
from workcell.runtime import COMPACTION_TRIGGER_TOKENS
from workcell.seeds import TIER_REVISION, classify_seed_pool, compute_world_physics_sha256
from workcell.snapshot import (
    GoldCertificationError,
    SnapshotError,
    build_canonical_run_id,
    compute_evaluation_manifest_sha256,
    compute_expected_evaluation_manifest,
    compute_experimental_protocol_sha256,
    default_cert_dir_for_world,
    evaluate_run_eligibility,
    load_snapshot,
    locate_gold_cert_for_cell,
    manifest_identity_matches,
)
from workcell.spend import resolve_policy_ledger_path


DEFAULT_LADDER_DIR = REPO_ROOT / "results" / "phase2" / "o010-shiftwork" / "ladder"
DEFAULT_POLICY_PATH = DEFAULT_LADDER_DIR / "o010-3model-policy.json"
DEFAULT_OUTPUT_ROOT = DEFAULT_LADDER_DIR / "runs"
DEFAULT_CHILD_SCRIPT = REPO_ROOT / "scripts" / "run_o010_3model_ladder.py"
DEFAULT_BENCHMARK_CHILD_SCRIPT = REPO_ROOT / "scripts" / "run_ldb_benchmark.py"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_WORLD_ID = "bioreactor"
DEFAULT_DECISION_EVAL_K = 2_000
VALID_TIERS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
VALID_MODES: tuple[str, ...] = ("benchmark", "dev")
VALID_REASONING_EFFORTS: tuple[str, ...] = ("provider", "low", "medium", "high")
DEFAULT_PROGRAM_THRESHOLD_USD = "150.00"
DEFAULT_MAX_RETRIES = 12
DEFAULT_NOT_FOUND_GRACE_SECONDS = 30.0
DEFAULT_STALL_TIMEOUT_SECONDS = 1800.0
DEFAULT_RUN_TIMEOUT_SECONDS = 28800.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def normalize_tier_id(tier_id: str) -> str:
    """Normalize tier identifiers to LDB names ('L1', 'L2', 'L3', 'L4'); rejects 'L1r2'."""
    upper = str(tier_id).strip().upper()
    if upper in VALID_TIERS:
        return upper
    raise ValueError(f"Unsupported tier {tier_id!r}; expected one of {VALID_TIERS}")


def build_run_id(
    *,
    model: str,
    tier: str,
    seed: int,
    backend: str = "vm",
    run_tag: str | None = None,
    world: str | None = None,
    anthropic_direct: bool = False,
    extra_args: Sequence[str] = (),
) -> str:
    """Construct the exact run_id used by ``scripts/run_o010_3model_ladder.py``."""
    norm_tier = normalize_tier_id(tier)
    canonical_alias = resolve_canonical_model_alias(
        model,
        anthropic_direct=anthropic_direct,
        extra_args=extra_args,
    )
    return build_canonical_run_id(
        canonical_model_alias=canonical_alias,
        tier_id=norm_tier,
        seed=seed,
        backend=backend,
        run_tag=run_tag,
        world_id=world,
    )


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write JSON to ``path`` via temporary sibling + ``os.replace``."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_run_completed(
    run_dir: Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> bool:
    """Return True iff the run finished (valid artifacts, matching identity, non-infrastructure stop).

    Deliberately separates terminal completion (never retry finished audit-failed,
    containment-failed, or refused runs, avoiding duplicate spend and outcome-dependent
    resampling bias) from scoring eligibility (``evaluate_run_eligibility(...).scorable``).
    """
    eligibility = evaluate_run_eligibility(
        run_dir,
        expected_identity=expected_identity,
        require_standalone_artifacts=True,
    )
    return bool(eligibility.finished)


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def find_run_qemu_pids(run_dir: Path, *, ps_output: str | None = None) -> list[int]:
    """Return PIDs of ``qemu-system-*`` processes whose command line belongs strictly to ``run_dir``."""
    resolved = Path(run_dir).expanduser().resolve()
    if ps_output is None:
        try:
            proc = subprocess.run(
                ["ps", "-axo", "pid=,command="],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode != 0:
                return []
            ps_output = proc.stdout
        except (OSError, subprocess.SubprocessError):
            return []

    dir_pattern = re.compile(rf"(?<![^\s=:,]){re.escape(str(resolved))}(?=/|\s|,|$)")
    pids: list[int] = []
    self_pid = os.getpid()
    for line in ps_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid <= 1 or pid == self_pid:
            continue
        cmd = parts[1]
        if "qemu-system-" not in cmd:
            continue
        if dir_pattern.search(cmd):
            pids.append(pid)
    return sorted(set(pids))


def cleanup_run_qemu_processes(run_dir: Path, *, grace_seconds: float = 3.0) -> list[int]:
    """Terminate only orphaned QEMU processes belonging to ``run_dir``."""
    pids = find_run_qemu_pids(run_dir)
    if not pids:
        return []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + max(0.1, grace_seconds)
    while time.monotonic() < deadline:
        if not any(_pid_is_alive(pid) for pid in pids):
            break
        time.sleep(0.1)
    for pid in pids:
        if _pid_is_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return pids


def load_openrouter_api_key_optional(*, env_path: Path | None = None) -> str | None:
    """Load ``OPENROUTER_API_KEY`` strictly in memory from env or ``.env``; never print or persist."""
    direct = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if direct:
        return direct
    dotenv = env_path or (REPO_ROOT / ".env")
    if dotenv.is_file():
        try:
            lines = dotenv.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() != "OPENROUTER_API_KEY":
                continue
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
                val = val[1:-1]
            if val:
                return val
    return None


def fetch_openrouter_generation_cost(
    generation_id: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_OPENROUTER_BASE_URL,
    timeout_seconds: float = 15.0,
    max_attempts: int = 3,
    retry_delay_seconds: float = 1.0,
) -> tuple[str, float | None]:
    """Query ``GET /api/v1/generation?id=<gen_id>`` for exact billed ``total_cost``."""
    encoded_id = urllib.parse.quote(generation_id, safe="")
    url = f"{base_url.rstrip('/')}/generation?id={encoded_id}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_status = "error"
    for attempt in range(max(1, max_attempts)):
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
        )
        try:
            with opener.open(req, timeout=timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
            data = payload.get("data") if isinstance(payload, Mapping) else None
            raw_cost = data.get("total_cost") if isinstance(data, Mapping) else None
            if raw_cost is not None:
                cost_val = float(raw_cost)
                if math.isfinite(cost_val) and cost_val >= 0.0:
                    return "ok", cost_val
            return "missing_cost", None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                last_status = "not_found"
            elif exc.code in {408, 429, 500, 502, 503, 504}:
                last_status = f"http_{exc.code}"
            else:
                return f"http_{exc.code}", None
        except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
            last_status = "error"
        if attempt + 1 < max_attempts:
            time.sleep(retry_delay_seconds * (attempt + 1))
    return last_status, None


def _parse_stream_usage_cost(raw_usage_json: str | None) -> float | None:
    if not raw_usage_json:
        return None
    try:
        usage = json.loads(raw_usage_json)
    except (ValueError, TypeError):
        return None
    if not isinstance(usage, Mapping):
        return None
    raw_cost = usage.get("cost")
    if raw_cost is None:
        return None
    try:
        cost = float(raw_cost)
    except (TypeError, ValueError):
        return None
    return cost if math.isfinite(cost) and cost >= 0.0 else None


def reconcile_run_pending_holds(
    *,
    policy_path: Path,
    run_id: str,
    dead_pids: set[int] | None = None,
    api_key: str | None = None,
    fetch_generation_fn: Callable[[str], tuple[str, float | None]] | None = None,
    killed_at_mono: float | None = None,
    not_found_grace_seconds: float = DEFAULT_NOT_FOUND_GRACE_SECONDS,
    now_mono: float | None = None,
) -> list[dict[str, Any]]:
    """Reconcile any ``pending``/``unknown``/``retry_hold`` attempts belonging strictly to ``run_id`` via ``PhaseSpend.settle``."""
    _ = dead_pids  # Retained for signature compatibility; always verify owner death via OS probe.
    resolved_policy = Path(policy_path).expanduser().resolve()
    ledger_path = resolve_policy_ledger_path(resolved_policy)
    if not ledger_path.is_file():
        return []

    outstanding: list[dict[str, Any]] = []
    with sqlite3.connect(ledger_path, timeout=30) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "attempts" not in tables or "spend_review_attempts" not in tables:
            return []
        has_stream_table = "stream_attempts" in tables
        rows = db.execute(
            """SELECT a.id, a.model, a.pin, a.owner, a.reserved, a.status, a.generation
               FROM attempts a
               JOIN spend_review_attempts r ON r.attempt = a.id
               WHERE r.draw = ? AND a.status IN ('pending', 'unknown', 'retry_hold')
               ORDER BY a.id""",
            (run_id,),
        ).fetchall()
        for attempt_id, model, pin, owner, reserved, status, generation in rows:
            owner_dead = not _pid_is_alive(int(owner))
            if not owner_dead:
                continue
            has_pending_stream = False
            stream_usage_cost: float | None = None
            if has_stream_table:
                srow = db.execute(
                    "SELECT status, usage_json FROM stream_attempts WHERE attempt=?",
                    (attempt_id,),
                ).fetchone()
                if srow is not None:
                    has_pending_stream = srow[0] == "pending"
                    stream_usage_cost = _parse_stream_usage_cost(srow[1])
            outstanding.append(
                {
                    "attempt_id": int(attempt_id),
                    "model": str(model),
                    "pin": str(pin),
                    "owner": int(owner),
                    "reserved_nanos": int(reserved),
                    "status_before": str(status),
                    "generation": str(generation) if generation else None,
                    "has_pending_stream": has_pending_stream,
                    "stream_usage_cost": stream_usage_cost,
                }
            )

    if not outstanding:
        return []

    resolved_key = api_key if api_key is not None else load_openrouter_api_key_optional()
    raw_policy_doc = _read_json_dict(resolved_policy) or {}
    needs_synth_catalog = any(
        isinstance(r, Mapping) and not r.get("catalog")
        for r in (raw_policy_doc.get("routes") or {}).values()
    )
    if needs_synth_catalog:
        with tempfile.TemporaryDirectory(prefix="ldb_reconcile_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            synth_routes: dict[str, Any] = {}
            for model_id, entry in (raw_policy_doc.get("routes") or {}).items():
                if not isinstance(entry, Mapping):
                    continue
                if entry.get("catalog"):
                    abs_cat = (resolved_policy.parent / str(entry["catalog"])).resolve()
                    synth_routes[model_id] = {**entry, "catalog": str(abs_cat)}
                else:
                    ctx_len = int(entry.get("context_length") or entry.get("context") or 1_000_000)
                    max_comp = int(entry.get("max_completion_tokens") or entry.get("max_output") or 32_768)
                    pricing = {
                        "prompt": str(entry.get("prompt", "0.00")),
                        "completion": str(entry.get("completion", "0.00")),
                    }
                    order = entry.get("provider_order")
                    eps = (
                        [
                            {
                                "tag": str(t),
                                "provider_name": str(entry.get("provider_name") or "*"),
                                "context_length": ctx_len,
                                "max_completion_tokens": max_comp,
                                "pricing": dict(pricing),
                            }
                            for t in order
                        ]
                        if isinstance(order, list) and order
                        else [
                            {
                                "tag": str(entry.get("pin") or "*"),
                                "provider_name": str(entry.get("provider_name") or "*"),
                                "context_length": ctx_len,
                                "max_completion_tokens": max_comp,
                                "pricing": dict(pricing),
                            }
                        ]
                    )
                    cat_file = tmp_dir / f"{re.sub(r'[^a-zA-Z0-9._-]+', '--', model_id)}.json"
                    cat_file.write_text(
                        json.dumps({"data": {"id": model_id, "endpoints": eps}}),
                        encoding="utf-8",
                    )
                    synth_routes[model_id] = {**entry, "catalog": str(cat_file)}
            tmp_policy = tmp_dir / "policy.json"
            tmp_policy.write_text(
                json.dumps(
                    {
                        "ledger": str(ledger_path),
                        "limit_usd": raw_policy_doc.get("limit_usd", "1.00"),
                        "routes": synth_routes,
                    }
                ),
                encoding="utf-8",
            )
            phase = PhaseSpend(str(tmp_policy))
    else:
        phase = PhaseSpend(str(resolved_policy))
    settled_records: list[dict[str, Any]] = []
    check_now = time.monotonic() if now_mono is None else float(now_mono)
    within_kill_grace = (
        killed_at_mono is not None
        and float(not_found_grace_seconds) > 0.0
        and (check_now - float(killed_at_mono)) < float(not_found_grace_seconds)
    )

    for item in outstanding:
        attempt_id = item["attempt_id"]
        generation = item["generation"]
        stream_usage_cost = item["stream_usage_cost"]
        lookup_status = "no_generation_id"
        charge_decimal = Decimal("0")
        note = "auto_reconciled_aborted_transport"

        if generation:
            if fetch_generation_fn is not None:
                lookup_status, remote_cost = fetch_generation_fn(generation)
            elif resolved_key:
                lookup_status, remote_cost = fetch_openrouter_generation_cost(
                    generation,
                    api_key=resolved_key,
                )
            else:
                lookup_status, remote_cost = "no_api_key", None

            if lookup_status == "ok" and remote_cost is not None:
                charge_decimal = Decimal(str(remote_cost))
                note = "auto_reconciled_openrouter_receipt"
            elif stream_usage_cost is not None:
                charge_decimal = Decimal(str(stream_usage_cost))
                note = "auto_reconciled_stream_usage"
            elif within_kill_grace and lookup_status in {"not_found", "missing_cost"}:
                grace_note = f"deferred_unknown_within_grace:{lookup_status}"
                if item["status_before"] == "pending":
                    unknown_kwargs: dict[str, Any] = {}
                    if item["has_pending_stream"]:
                        unknown_kwargs["stream_error"] = grace_note
                    phase.unknown(attempt_id, generation, **unknown_kwargs)
                settled_records.append(
                    {
                        "attempt_id": attempt_id,
                        "model": item["model"],
                        "status_before": item["status_before"],
                        "status_after": "unknown",
                        "deferred": True,
                        "generation_id": generation,
                        "lookup_status": lookup_status,
                        "settled_cost_usd": None,
                        "note": grace_note,
                        "reconciled_wall_iso": _utc_now_iso(),
                    }
                )
                continue
            else:
                charge_decimal = Decimal("0")
                note = f"auto_reconciled_aborted_transport:{lookup_status}"
        elif stream_usage_cost is not None:
            charge_decimal = Decimal(str(stream_usage_cost))
            note = "auto_reconciled_stream_usage"

        settle_kwargs: dict[str, Any] = {}
        if item["has_pending_stream"]:
            settle_kwargs["stream_error"] = note

        phase.settle(attempt_id, charge_decimal, generation, **settle_kwargs)
        settled_records.append(
            {
                "attempt_id": attempt_id,
                "model": item["model"],
                "status_before": item["status_before"],
                "status_after": "settled",
                "deferred": False,
                "generation_id": generation,
                "lookup_status": lookup_status,
                "settled_cost_usd": float(charge_decimal),
                "note": note,
                "reconciled_wall_iso": _utc_now_iso(),
            }
        )
    return settled_records


def _snapshot_artifact_exists(snapshot_dir: Path) -> bool:
    """Return True iff ``snapshot_dir`` contains a manifest or any non-empty snapshot artifact."""
    resolved = Path(snapshot_dir).expanduser().resolve()
    if not resolved.exists():
        return False
    if resolved.is_file():
        return True
    if (resolved / "manifest.json").exists() or (resolved / "manifest.sha256").exists():
        return True
    try:
        return any(resolved.iterdir())
    except OSError:
        return True


def verify_resumable_snapshot(
    snapshot_dir: Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> tuple[bool, int | None, str | None]:
    """Verify ``snapshot_dir`` loads cleanly via ``load_snapshot``, matches identity, and has ``turns_completed > 0``."""
    resolved = Path(snapshot_dir).expanduser().resolve()
    manifest_path = resolved / "manifest.json"
    if not resolved.is_dir() or not manifest_path.is_file():
        return False, None, "missing_snapshot_manifest"
    try:
        loaded = load_snapshot(resolved, expected_identity=expected_identity)
    except (SnapshotError, Exception) as exc:
        return False, None, f"{exc.__class__.__name__}: {exc}"
    turns = int(loaded.snapshot.turns_completed)
    if turns <= 0:
        return False, turns, "snapshot_before_turn_1"
    return True, turns, None


@dataclass(frozen=True)
class BatchRunSpec:
    """Immutable configuration for one supervised run inside a batch."""

    model: str
    tier: str
    seed: int
    backend: str = "vm"
    run_tag: str | None = None
    policy_path: Path = DEFAULT_POLICY_PATH
    output_root: Path = DEFAULT_OUTPUT_ROOT
    child_script: Path = DEFAULT_CHILD_SCRIPT
    vm_vcpus: int = 2
    vm_memory_mb: int = 2048
    stream_liveness_seconds: float = 300.0
    draw_threshold_usd: str = "40.00"
    program_threshold_usd: str | None = None
    reasoning_effort: str | None = None
    require_thought_process: bool = False
    randomize_labels: bool = True
    persona_nonce: str | None = None
    model_id: str | None = None
    provider_pin: str | None = None
    transport: str | None = None
    world: str | None = None
    mode: str | None = None
    compaction_trigger_tokens: int | None = None
    enable_llm_blind_audit: bool = False
    extra_args: tuple[str, ...] = ()
    expected_identity_override: Mapping[str, Any] | None = None
    decision_eval_k: int | None = None
    approved_gold_cert_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.reasoning_effort is not None and self.reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported reasoning_effort {self.reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}"
            )
        if self.mode is not None and self.mode not in VALID_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected one of {VALID_MODES}"
            )
        if self.compaction_trigger_tokens is not None and int(self.compaction_trigger_tokens) <= 0:
            raise ValueError(
                f"compaction_trigger_tokens must be positive, got {self.compaction_trigger_tokens!r}"
            )
        if self.decision_eval_k is not None and int(self.decision_eval_k) <= 0:
            raise ValueError(
                f"decision_eval_k must be positive, got {self.decision_eval_k!r}"
            )

    @property
    def normalized_tier(self) -> str:
        return normalize_tier_id(self.tier)

    @property
    def anthropic_direct(self) -> bool:
        if "--anthropic-direct" in self.extra_args:
            return True
        return str(self.model or "").strip().endswith("-direct")

    @property
    def canonical_model(self) -> str:
        return resolve_canonical_model_alias(
            self.model,
            extra_args=self.extra_args,
        )

    @property
    def run_id(self) -> str:
        return build_run_id(
            model=self.model,
            tier=self.normalized_tier,
            seed=self.seed,
            backend=self.backend,
            run_tag=self.run_tag,
            world=self.world,
            extra_args=self.extra_args,
        )

    @property
    def run_dir(self) -> Path:
        return Path(self.output_root).expanduser().resolve() / self.run_id

    @property
    def snapshot_dir(self) -> Path:
        return self.run_dir / "snapshot"

    @property
    def harness_dir(self) -> Path:
        return self.run_dir / "harness"


def _extract_hours_scale_from_extra_args(extra_args: Sequence[str]) -> float | None:
    tokens = list(extra_args)
    for idx, tok in enumerate(tokens):
        if tok == "--hours-scale" and idx + 1 < len(tokens):
            return float(tokens[idx + 1])
        if tok.startswith("--hours-scale="):
            return float(tok.split("=", 1)[1])
    return None


def _extract_mode_from_extra_args(extra_args: Sequence[str]) -> str | None:
    tokens = list(extra_args)
    for idx, tok in enumerate(tokens):
        if tok == "--mode" and idx + 1 < len(tokens):
            return str(tokens[idx + 1]).strip().lower()
        if tok.startswith("--mode="):
            return str(tok.split("=", 1)[1]).strip().lower()
    return None


def _extract_str_flag_from_extra_args(extra_args: Sequence[str], flag: str) -> str | None:
    tokens = list(extra_args)
    found: str | None = None
    for idx, tok in enumerate(tokens):
        if tok == flag and idx + 1 < len(tokens):
            found = str(tokens[idx + 1]).strip() or None
        elif tok.startswith(f"{flag}="):
            found = str(tok.split("=", 1)[1]).strip() or None
    return found


def _extract_int_flag_from_extra_args(extra_args: Sequence[str], flag: str) -> int | None:
    raw = _extract_str_flag_from_extra_args(extra_args, flag)
    if raw is None:
        return None
    return int(raw)


def _resolve_route_identity_for_spec(
    spec: BatchRunSpec,
) -> tuple[str | None, str | None, str | None]:
    """Resolve ``(model_id, provider_pin, transport)`` matching the child runner.

    Uses explicit ``BatchRunSpec`` fields when supplied, falling back lazily to
    ``MODEL_PROFILES`` when the private ladder runner is available (staying import-safe
    in ``harness-only`` public exports).
    """
    model_id = str(spec.model_id).strip() if spec.model_id else None
    provider_pin = str(spec.provider_pin).strip() if spec.provider_pin else None
    transport = str(spec.transport).strip() if spec.transport else None
    if model_id and provider_pin and transport:
        return model_id, provider_pin, transport
    try:
        from scripts.run_o010_3model_ladder import MODEL_PROFILES

        prof = MODEL_PROFILES.get(spec.canonical_model)
        if prof is not None:
            model_id = model_id or str(prof.model_id).strip() or None
            provider_pin = provider_pin or str(prof.pin).strip() or None
            transport = transport or str(prof.transport).strip() or None
    except Exception:
        pass
    return model_id, provider_pin, transport


def _resolve_default_reasoning_effort_for_spec(spec: BatchRunSpec) -> str | None:
    """Resolve effective ``reasoning_effort`` matching the child runner."""
    if spec.reasoning_effort is not None and str(spec.reasoning_effort).strip():
        return str(spec.reasoning_effort).strip().lower()
    extra_effort = _extract_str_flag_from_extra_args(spec.extra_args, "--reasoning-effort")
    if extra_effort is not None:
        return extra_effort.lower()
    try:
        from scripts.run_o010_3model_ladder import MODEL_PROFILES

        prof = MODEL_PROFILES.get(spec.canonical_model)
        if prof is not None and str(prof.default_reasoning_effort).strip():
            return str(prof.default_reasoning_effort).strip().lower()
    except Exception:
        pass
    return None


def build_expected_identity_for_spec(spec: BatchRunSpec) -> dict[str, Any]:
    """Compute the full expected evaluation manifest identity for ``spec``."""
    world_arg = str(spec.world or DEFAULT_WORLD_ID).strip() or DEFAULT_WORLD_ID
    plugin = load_world(world_arg)
    resolved_world_id = str(getattr(plugin, "world_id", world_arg) or world_arg).strip() or DEFAULT_WORLD_ID
    pkg_dir = Path(inspect.getfile(type(plugin))).resolve().parent
    world_physics_sha256 = compute_world_physics_sha256(pkg_dir)
    tier_spec = dict(plugin.tier_spec(spec.normalized_tier))
    hours_scale = _extract_hours_scale_from_extra_args(spec.extra_args)
    if hours_scale is not None and abs(hours_scale - 1.0) > 1e-9:
        orig_hours = float(tier_spec.get("hours_allocated", 40.0))
        orig_req = int(tier_spec.get("request_allowance", 240))
        tier_spec["hours_allocated"] = round(orig_hours * hours_scale, 4)
        tier_spec["request_allowance"] = max(1, int(round(orig_req * hours_scale)))
    tier_spec_sha256 = canonical_sha256(tier_spec)
    resolved_tier_rev = str(tier_spec.get("tier_revision") or TIER_REVISION)
    resolved_mode = (
        str(spec.mode).strip().lower()
        if spec.mode is not None
        else (_extract_mode_from_extra_args(spec.extra_args) or "benchmark")
    )
    resolved_decision_eval_k = (
        int(spec.decision_eval_k)
        if spec.decision_eval_k is not None
        else (
            _extract_int_flag_from_extra_args(spec.extra_args, "--decision-eval-k")
            or DEFAULT_DECISION_EVAL_K
        )
    )
    resolved_cert_sha = (
        str(spec.approved_gold_cert_sha256).strip() or None
        if spec.approved_gold_cert_sha256 is not None
        else None
    )
    if resolved_cert_sha is None:
        cert_dir_arg = _extract_str_flag_from_extra_args(spec.extra_args, "--cert-dir")
        s1_cert_arg = _extract_str_flag_from_extra_args(spec.extra_args, "--s1-cert-json")
        raw_seed_pool = classify_seed_pool(int(spec.seed))
        allow_dev_seed = "--allow-dev-seed" in spec.extra_args
        eff_seed_pool = (
            "dev_unscored"
            if (resolved_mode == "benchmark" and raw_seed_pool == "dev" and allow_dev_seed)
            else raw_seed_pool
        )
        is_dev_pool = eff_seed_pool in {"dev", "dev_unscored"}
        allow_uncertified_dev = "--allow-uncertified-dev" in spec.extra_args
        raw_req_gold: bool | None = None
        for tok in spec.extra_args:
            if tok == "--require-gold-cert":
                raw_req_gold = True
            elif tok == "--no-require-gold-cert":
                raw_req_gold = False
        if raw_req_gold is False:
            require_gold = bool(resolved_mode == "benchmark" and not is_dev_pool)
        elif raw_req_gold is True:
            require_gold = not (allow_uncertified_dev and is_dev_pool)
        else:
            require_gold = not (is_dev_pool or allow_uncertified_dev)

        effective_cert_dir: Path | str | None = (
            cert_dir_arg
            if cert_dir_arg is not None
            else (
                default_cert_dir_for_world(resolved_world_id)
                if (require_gold or resolved_mode == "benchmark") and s1_cert_arg is None
                else None
            )
        )
        if effective_cert_dir is not None or s1_cert_arg is not None:
            try:
                _matched_path, matched_sha256, *_rest = locate_gold_cert_for_cell(
                    world_id=resolved_world_id,
                    world_physics_sha256=world_physics_sha256,
                    tier_id=spec.normalized_tier,
                    seed=int(spec.seed),
                    tier_spec_sha256=tier_spec_sha256,
                    cert_dir=effective_cert_dir,
                    s1_cert_json=s1_cert_arg,
                    min_k_batches=2000,
                    required_decision_k=resolved_decision_eval_k,
                    allow_historical_replay=("--historical-replay" in spec.extra_args),
                )
                resolved_cert_sha = matched_sha256
            except GoldCertificationError:
                if cert_dir_arg is not None or s1_cert_arg is not None or require_gold:
                    if not (allow_uncertified_dev and is_dev_pool):
                        resolved_cert_sha = "UNVERIFIED_GOLD_CERT"
        elif require_gold:
            resolved_cert_sha = "UNVERIFIED_GOLD_CERT"
    if "--no-randomize-labels" in spec.extra_args:
        resolved_randomize_labels = False
    elif "--randomize-labels" in spec.extra_args:
        resolved_randomize_labels = True
    else:
        resolved_randomize_labels = bool(spec.randomize_labels)
    extra_persona_nonce = _extract_str_flag_from_extra_args(spec.extra_args, "--persona-nonce")
    if spec.persona_nonce is not None:
        resolved_persona_nonce = str(spec.persona_nonce).strip() or None
    elif extra_persona_nonce is not None:
        resolved_persona_nonce = extra_persona_nonce
    else:
        resolved_persona_nonce = str(spec.run_tag or "").strip() or None
    resolved_model_id, resolved_provider_pin, resolved_transport = _resolve_route_identity_for_spec(spec)
    resolved_reasoning_effort = _resolve_default_reasoning_effort_for_spec(spec)
    extra_compaction = _extract_int_flag_from_extra_args(spec.extra_args, "--compaction-trigger-tokens")
    if spec.compaction_trigger_tokens is not None:
        resolved_compaction_trigger = int(spec.compaction_trigger_tokens)
    elif extra_compaction is not None:
        resolved_compaction_trigger = int(extra_compaction)
    else:
        resolved_compaction_trigger = int(
            tier_spec.get("compaction_trigger_tokens", COMPACTION_TRIGGER_TOKENS)
        )
    identity = compute_expected_evaluation_manifest(
        world_id=resolved_world_id,
        world_physics_sha256=world_physics_sha256,
        tier_id=spec.normalized_tier,
        tier_spec_sha256=tier_spec_sha256,
        tier_revision=resolved_tier_rev,
        seed=int(spec.seed),
        canonical_model_alias=spec.canonical_model,
        model_id=resolved_model_id,
        provider_pin=resolved_provider_pin,
        transport=resolved_transport,
        backend=str(spec.backend),
        run_tag=spec.run_tag,
        persona_nonce=resolved_persona_nonce,
        reasoning_effort=resolved_reasoning_effort,
        compaction_trigger_tokens=resolved_compaction_trigger,
        hours_allocated=float(tier_spec.get("hours_allocated", 40.0)),
        action_minutes=int(tier_spec.get("action_minutes", 5)),
        request_allowance=int(tier_spec.get("request_allowance", 240)),
        mode=resolved_mode,
        decision_eval_k=resolved_decision_eval_k,
        approved_gold_cert_sha256=resolved_cert_sha,
        require_thought_process=bool(spec.require_thought_process),
        randomize_labels=resolved_randomize_labels,
    )
    identity["evaluation_manifest_sha256"] = compute_evaluation_manifest_sha256(identity)
    identity["experimental_protocol_sha256"] = compute_experimental_protocol_sha256(identity)
    return identity


def build_child_command(
    spec: BatchRunSpec,
    *,
    resume_snapshot_dir: Path | None = None,
) -> list[str]:
    """Construct the exact subprocess command for one attempt of ``spec``."""
    cmd = [
        sys.executable,
        str(Path(spec.child_script).expanduser().resolve()),
        "--model",
        str(spec.canonical_model),
        "--tier",
        spec.normalized_tier,
        "--seed",
        str(int(spec.seed)),
        "--policy",
        str(Path(spec.policy_path).expanduser().resolve()),
        "--output-root",
        str(Path(spec.output_root).expanduser().resolve()),
        "--backend",
        str(spec.backend),
        "--require-thought-process" if spec.require_thought_process else "--no-require-thought-process",
        "--stream-liveness-seconds",
        str(float(spec.stream_liveness_seconds)),
        "--draw-threshold-usd",
        str(spec.draw_threshold_usd),
        "--vm-vcpus",
        str(int(spec.vm_vcpus)),
        "--vm-memory-mb",
        str(int(spec.vm_memory_mb)),
    ]
    if spec.program_threshold_usd is not None:
        cmd.extend(["--program-threshold-usd", str(spec.program_threshold_usd)])
    if spec.reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", str(spec.reasoning_effort)])
    if spec.world is not None:
        cmd.extend(["--world", str(spec.world)])
    if spec.mode is not None:
        cmd.extend(["--mode", str(spec.mode)])
    if spec.compaction_trigger_tokens is not None:
        cmd.extend(["--compaction-trigger-tokens", str(int(spec.compaction_trigger_tokens))])
    if spec.enable_llm_blind_audit:
        cmd.append("--enable-llm-blind-audit")
    if spec.run_tag:
        cmd.extend(["--run-tag", str(spec.run_tag)])
    if (
        spec.persona_nonce is not None
        and _extract_str_flag_from_extra_args(spec.extra_args, "--persona-nonce") is None
    ):
        cmd.extend(["--persona-nonce", str(spec.persona_nonce)])
    if (
        spec.decision_eval_k is not None
        and _extract_str_flag_from_extra_args(spec.extra_args, "--decision-eval-k") is None
    ):
        cmd.extend(["--decision-eval-k", str(int(spec.decision_eval_k))])
    if resume_snapshot_dir is not None:
        cmd.extend(["--resume-from-snapshot", str(Path(resume_snapshot_dir).expanduser().resolve())])
    if "--randomize-labels" not in spec.extra_args and "--no-randomize-labels" not in spec.extra_args:
        cmd.append("--randomize-labels" if spec.randomize_labels else "--no-randomize-labels")
    if spec.extra_args:
        cmd.extend(spec.extra_args)
    return cmd


@dataclass
class RunSupervisorState:
    """Mutable runtime tracking for a single supervised run."""

    spec: BatchRunSpec
    max_retries: int
    status: str = "starting"
    attempt: int = 0
    retries_used: int = 0
    proc: subprocess.Popen[str] | None = None
    log_handle: Any = None
    pid: int | None = None
    known_pids: set[int] = field(default_factory=set)
    exit_code: int | None = None
    resumed_from_snapshot: bool = False
    last_command: list[str] = field(default_factory=list)
    last_recovery_reason: str | None = None
    recovery_history: list[dict[str, Any]] = field(default_factory=list)
    next_retry_at_mono: float | None = None
    attempt_started_mono: float | None = None
    active_run_seconds: float = 0.0
    last_run_tick_mono: float | None = None
    last_killed_mono: float | None = None
    last_activity_mono: float | None = None
    last_activity_wall_iso: str | None = None
    last_live_state_mtime: float | None = None
    last_live_stream_size: int | None = None
    last_decision_eval_mtime: float | None = None
    last_child_log_size: int | None = None
    live_state_status: str | None = None
    last_turn: int = 0
    requests_used: int = 0
    hours_used: float = 0.0
    hours_allocated: float = 0.0
    lab_spend_dollars: float = 0.0
    api_spend_usd: float = 0.0
    scorable: bool | None = None
    ineligibility_reasons: list[str] = field(default_factory=list)
    updated_wall_iso: str = field(default_factory=_utc_now_iso)

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.spec.run_id,
            "world": self.spec.world,
            "model": self.spec.canonical_model,
            "requested_model": self.spec.model,
            "tier": self.spec.normalized_tier,
            "seed": int(self.spec.seed),
            "backend": self.spec.backend,
            "run_dir": str(self.spec.run_dir),
            "pid": self.pid,
            "attempt": int(self.attempt),
            "retries_used": int(self.retries_used),
            "max_retries": int(self.max_retries),
            "status": self.status,
            "scorable": self.scorable,
            "ineligibility_reasons": list(self.ineligibility_reasons),
            "live_state_status": self.live_state_status,
            "last_turn": int(self.last_turn),
            "requests_used": int(self.requests_used),
            "hours_used": round(float(self.hours_used), 4),
            "hours_allocated": round(float(self.hours_allocated), 4),
            "lab_spend_dollars": round(float(self.lab_spend_dollars), 2),
            "api_spend_usd": round(float(self.api_spend_usd), 6),
            "resumed_from_snapshot": bool(self.resumed_from_snapshot),
            "exit_code": self.exit_code,
            "last_recovery_reason": self.last_recovery_reason,
            "recovery_history": list(self.recovery_history),
            "last_activity_wall_iso": self.last_activity_wall_iso,
            "updated_wall_iso": self.updated_wall_iso,
        }


def _file_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


class SupervisedBatchRunner:
    """Concurrent process supervisor with stall detection, spend reconciliation, and snapshot recovery."""

    def __init__(
        self,
        specs: Sequence[BatchRunSpec],
        *,
        status_file: Path,
        batch_tag: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        stall_timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS,
        run_timeout_seconds: float = DEFAULT_RUN_TIMEOUT_SECONDS,
        backoff_base_seconds: float = 15.0,
        backoff_max_seconds: float = 120.0,
        poll_interval_seconds: float = 5.0,
        not_found_grace_seconds: float = DEFAULT_NOT_FOUND_GRACE_SECONDS,
        max_concurrent: int = 0,
        stagger_seconds: float | None = None,
        fetch_generation_fn: Callable[[str], tuple[str, float | None]] | None = None,
        strict_identity: bool | None = None,
    ) -> None:
        if not specs:
            raise ValueError("SupervisedBatchRunner requires at least one run spec")
        self.specs = list(specs)
        self.strict_identity = strict_identity
        self.status_file = Path(status_file).expanduser().resolve()
        self.batch_tag = batch_tag
        self.max_retries = max(0, int(max_retries))
        self.stall_timeout_seconds = float(stall_timeout_seconds)
        self.run_timeout_seconds = float(run_timeout_seconds)
        self.backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self.backoff_max_seconds = max(0.0, float(backoff_max_seconds))
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self.not_found_grace_seconds = max(0.0, float(not_found_grace_seconds))
        self.max_concurrent = max(0, int(max_concurrent))
        self.stagger_seconds = (
            (2.0 if len(self.specs) > 4 else 0.0)
            if stagger_seconds is None
            else max(0.0, float(stagger_seconds))
        )
        self.fetch_generation_fn = fetch_generation_fn
        self.started_wall_iso = _utc_now_iso()
        self.states: list[RunSupervisorState] = [
            RunSupervisorState(spec=spec, max_retries=self.max_retries) for spec in self.specs
        ]
        self._stop_requested = False
        self._run_lock_handles: list[Any] = []
        self._last_launch_mono: float | None = None

    def request_stop(self) -> None:
        self._stop_requested = True

    def _compute_backoff(self, retry_number: int) -> float:
        if self.backoff_base_seconds <= 0:
            return 0.0
        delay = self.backoff_base_seconds * (2 ** max(0, retry_number - 1))
        return min(self.backoff_max_seconds, delay)

    def _expected_identity_for_spec(self, spec: BatchRunSpec) -> dict[str, Any] | None:
        if spec.expected_identity_override is not None:
            return dict(spec.expected_identity_override)
        use_full = (
            bool(self.strict_identity)
            if self.strict_identity is not None
            else _is_builtin_child_script(spec.child_script)
        )
        if use_full:
            return build_expected_identity_for_spec(spec)
        return None

    def _expected_snapshot_identity_for_spec(self, spec: BatchRunSpec) -> dict[str, Any] | None:
        return self._expected_identity_for_spec(spec)

    def _refresh_telemetry(self, state: RunSupervisorState, *, now_mono: float) -> None:
        run_dir = state.spec.run_dir
        harness_dir = state.spec.harness_dir
        live_state_path = harness_dir / "live_state.json"
        live_stream_path = harness_dir / "live_stream.jsonl"
        decision_eval_path = run_dir / "decision_eval.json"
        child_log_path = run_dir / "supervisor_child.log"

        progressed = False
        ls_mtime = _file_mtime(live_state_path)
        if ls_mtime is not None and ls_mtime != state.last_live_state_mtime:
            state.last_live_state_mtime = ls_mtime
            progressed = True

        stream_size = _file_size(live_stream_path)
        if stream_size is not None and stream_size != state.last_live_stream_size:
            state.last_live_stream_size = stream_size
            progressed = True

        de_mtime = _file_mtime(decision_eval_path)
        if de_mtime is not None and de_mtime != state.last_decision_eval_mtime:
            state.last_decision_eval_mtime = de_mtime
            progressed = True

        log_size = _file_size(child_log_path)
        if log_size is not None and log_size != state.last_child_log_size:
            state.last_child_log_size = log_size
            progressed = True

        live = _read_json_dict(live_state_path)
        if live is not None:
            new_turn = int(live.get("turns_completed") or 0)
            new_req = int(live.get("requests_used") or 0)
            if new_turn != state.last_turn or new_req != state.requests_used:
                progressed = True
            state.live_state_status = (
                str(live["status"]) if live.get("status") is not None else state.live_state_status
            )
            state.last_turn = new_turn
            state.requests_used = new_req
            if live.get("hours_used") is not None:
                state.hours_used = float(live["hours_used"])
            if live.get("hours_allocated") is not None:
                state.hours_allocated = float(live["hours_allocated"])
            if live.get("budget_spent_dollars") is not None:
                state.lab_spend_dollars = float(live["budget_spent_dollars"])
            if live.get("total_api_cost_usd") is not None:
                state.api_spend_usd = float(live["total_api_cost_usd"])

        summary = _read_json_dict(run_dir / "run_summary.json")
        if summary is not None:
            if summary.get("turns_completed") is not None:
                state.last_turn = int(summary["turns_completed"])
            if summary.get("requests_used") is not None:
                state.requests_used = int(summary["requests_used"])
            if summary.get("hours_used") is not None:
                state.hours_used = float(summary["hours_used"])
            if summary.get("lab_spent_dollars") is not None:
                state.lab_spend_dollars = float(summary["lab_spent_dollars"])
            if summary.get("total_api_cost_usd_client") is not None:
                state.api_spend_usd = float(summary["total_api_cost_usd_client"])

        if progressed or state.last_activity_mono is None:
            state.last_activity_mono = now_mono
            state.last_activity_wall_iso = _utc_now_iso()
        state.updated_wall_iso = _utc_now_iso()

    def _close_proc_log(self, state: RunSupervisorState) -> None:
        if state.log_handle is not None:
            try:
                state.log_handle.flush()
                state.log_handle.close()
            except OSError:
                pass
            state.log_handle = None

    def _acquire_run_locks(self) -> None:
        acquired: list[Any] = []
        try:
            for state in self.states:
                run_dir = state.spec.run_dir
                run_dir.mkdir(parents=True, exist_ok=True)
                lock_path = run_dir / ".supervisor.lock"
                fh = lock_path.open("a+", encoding="utf-8")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    fh.close()
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        raise RuntimeError(
                            f"Another supervisor already holds exclusive lock on {run_dir}"
                        ) from exc
                    raise
                try:
                    fh.seek(0)
                    fh.truncate(0)
                    fh.write(f"{os.getpid()}\n")
                    fh.flush()
                except OSError:
                    pass
                acquired.append(fh)
        except Exception:
            for fh in acquired:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
            raise
        self._run_lock_handles = acquired

    def _release_run_locks(self) -> None:
        for fh in self._run_lock_handles:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass
        self._run_lock_handles = []

    def _terminate_child(self, state: RunSupervisorState, *, now_mono: float | None = None) -> bool:
        proc = state.proc
        killed = False
        if proc is not None and proc.poll() is None:
            killed = True
            try:
                proc.terminate()
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            except Exception:
                pass
        if killed:
            state.last_killed_mono = now_mono if now_mono is not None else time.monotonic()
        if proc is not None:
            state.exit_code = proc.returncode
        state.proc = None
        state.pid = None
        self._close_proc_log(state)
        return killed

    def _prepare_recovery_environment(
        self, state: RunSupervisorState, *, now_mono: float | None = None
    ) -> tuple[Path | None, dict[str, Any]]:
        run_dir = state.spec.run_dir
        killed_qemu = cleanup_run_qemu_processes(run_dir)
        if killed_qemu and state.last_killed_mono is None:
            state.last_killed_mono = now_mono if now_mono is not None else time.monotonic()
        reconciled = reconcile_run_pending_holds(
            policy_path=state.spec.policy_path,
            run_id=state.spec.run_id,
            dead_pids=state.known_pids,
            fetch_generation_fn=self.fetch_generation_fn,
            killed_at_mono=state.last_killed_mono,
            not_found_grace_seconds=self.not_found_grace_seconds,
            now_mono=now_mono,
        )
        snap_exists = _snapshot_artifact_exists(state.spec.snapshot_dir)
        snap_ok, snap_turns, snap_err = verify_resumable_snapshot(
            state.spec.snapshot_dir,
            expected_identity=self._expected_snapshot_identity_for_spec(state.spec),
        )
        snap_incompatible = bool(
            snap_exists and (not snap_ok) and snap_err != "snapshot_before_turn_1"
        )
        resume_dir = state.spec.snapshot_dir if snap_ok else None
        diag = {
            "killed_qemu_pids": killed_qemu,
            "reconciled_attempts": reconciled,
            "snapshot_exists": snap_exists,
            "snapshot_resumable": snap_ok,
            "snapshot_incompatible": snap_incompatible,
            "snapshot_turns": snap_turns,
            "snapshot_note": snap_err,
        }
        return resume_dir, diag

    def _fail_incompatible_snapshot(
        self,
        state: RunSupervisorState,
        diag: Mapping[str, Any],
    ) -> None:
        note = str(diag.get("snapshot_note") or "unreadable_or_mismatched_snapshot")
        prefix = (
            "snapshot_identity_mismatch"
            if "mismatch" in note.lower()
            else "snapshot_incompatible"
        )
        state.status = "failed"
        state.last_recovery_reason = f"{prefix}: {note}"
        state.next_retry_at_mono = None
        state.recovery_history.append(
            {
                "attempt": state.attempt,
                "action": "failed_incompatible_snapshot",
                "reason": state.last_recovery_reason,
                "snapshot_note": note,
                "killed_qemu_pids": list(diag.get("killed_qemu_pids") or ()),
                "reconciled_attempts": list(diag.get("reconciled_attempts") or ()),
                "wall_iso": _utc_now_iso(),
            }
        )
        state.updated_wall_iso = _utc_now_iso()

    def _launch_attempt(self, state: RunSupervisorState, *, now_mono: float, resume_dir: Path | None) -> None:
        state.spec.run_dir.mkdir(parents=True, exist_ok=True)
        state.spec.harness_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_child_command(state.spec, resume_snapshot_dir=resume_dir)
        log_path = state.spec.run_dir / "supervisor_child.log"
        log_fh = log_path.open("a", encoding="utf-8")
        log_fh.write(
            f"\n=== SUPERVISOR ATTEMPT {state.attempt + 1} ({_utc_now_iso()}) "
            f"resume={str(resume_dir) if resume_dir else 'fresh'} ===\n"
        )
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        state.attempt += 1
        state.proc = proc
        state.log_handle = log_fh
        state.pid = proc.pid
        state.known_pids.add(proc.pid)
        state.exit_code = None
        state.resumed_from_snapshot = resume_dir is not None
        state.last_command = cmd
        state.status = "running"
        state.attempt_started_mono = now_mono
        state.active_run_seconds = 0.0
        state.last_run_tick_mono = now_mono
        state.last_killed_mono = None
        state.last_activity_mono = now_mono
        state.last_activity_wall_iso = _utc_now_iso()
        state.next_retry_at_mono = None
        state.updated_wall_iso = _utc_now_iso()

    def _schedule_or_fail_recovery(
        self,
        state: RunSupervisorState,
        *,
        reason: str,
        now_mono: float,
    ) -> None:
        killed_qemu = cleanup_run_qemu_processes(state.spec.run_dir)
        if killed_qemu and state.last_killed_mono is None:
            state.last_killed_mono = now_mono
        try:
            reconciled = reconcile_run_pending_holds(
                policy_path=state.spec.policy_path,
                run_id=state.spec.run_id,
                dead_pids=state.known_pids,
                fetch_generation_fn=self.fetch_generation_fn,
                killed_at_mono=state.last_killed_mono,
                not_found_grace_seconds=self.not_found_grace_seconds,
                now_mono=now_mono,
            )
        except PhaseSpendError as exc:
            state.status = "failed"
            state.last_recovery_reason = f"{reason}; spend_reconcile_error={exc}"
            state.recovery_history.append(
                {
                    "attempt": state.attempt,
                    "reason": reason,
                    "action": "failed_spend_reconcile",
                    "error": str(exc),
                    "killed_qemu_pids": killed_qemu,
                    "wall_iso": _utc_now_iso(),
                }
            )
            state.updated_wall_iso = _utc_now_iso()
            return

        if is_run_completed(
            state.spec.run_dir,
            expected_identity=self._expected_identity_for_spec(state.spec),
        ):
            note = f"{reason}; run_already_completed"
            state.status = "completed"
            state.last_recovery_reason = note
            state.recovery_history.append(
                {
                    "attempt": state.attempt,
                    "reason": reason,
                    "action": "completed_despite_nonzero_exit",
                    "killed_qemu_pids": killed_qemu,
                    "reconciled_attempts": reconciled,
                    "wall_iso": _utc_now_iso(),
                }
            )
            state.updated_wall_iso = _utc_now_iso()
            return

        if state.retries_used >= state.max_retries:
            state.status = "failed"
            state.last_recovery_reason = f"{reason}; max_retries_exhausted({state.max_retries})"
            state.recovery_history.append(
                {
                    "attempt": state.attempt,
                    "reason": reason,
                    "action": "failed_max_retries",
                    "killed_qemu_pids": killed_qemu,
                    "reconciled_attempts": reconciled,
                    "wall_iso": _utc_now_iso(),
                }
            )
            state.updated_wall_iso = _utc_now_iso()
            return

        state.retries_used += 1
        backoff = self._compute_backoff(state.retries_used)
        state.status = "recovering"
        state.last_recovery_reason = reason
        state.next_retry_at_mono = now_mono + backoff
        state.recovery_history.append(
            {
                "attempt": state.attempt,
                "retry_number": state.retries_used,
                "reason": reason,
                "backoff_seconds": backoff,
                "killed_qemu_pids": killed_qemu,
                "reconciled_attempts": reconciled,
                "wall_iso": _utc_now_iso(),
            }
        )
        state.updated_wall_iso = _utc_now_iso()

    def build_status_payload(self, *, dry_run: bool = False) -> dict[str, Any]:
        completed = sum(1 for s in self.states if s.status == "completed")
        failed = sum(1 for s in self.states if s.status == "failed")
        pending = sum(1 for s in self.states if s.status == "pending")
        active = sum(
            1 for s in self.states if s.status in {"pending", "starting", "running", "recovering"}
        )
        total_api = sum(float(s.api_spend_usd) for s in self.states)
        if dry_run:
            batch_status = "dry_run"
        elif active > 0:
            batch_status = "running"
        elif failed == 0 and completed == len(self.states):
            batch_status = "completed"
        else:
            batch_status = "partial_failure"
        return {
            "batch_tag": self.batch_tag,
            "status": batch_status,
            "total_runs": len(self.states),
            "completed_runs": completed,
            "failed_runs": failed,
            "pending_runs": pending,
            "active_runs": active,
            "max_concurrent": self.max_concurrent,
            "stagger_seconds": self.stagger_seconds,
            "total_api_cost_usd": round(total_api, 6),
            "started_wall_iso": self.started_wall_iso,
            "updated_wall_iso": _utc_now_iso(),
            "runs": [s.to_status_dict() for s in self.states],
        }

    def write_status(self, *, dry_run: bool = False) -> dict[str, Any]:
        payload = self.build_status_payload(dry_run=dry_run)
        write_json_atomic(self.status_file, payload)
        return payload

    def dry_run_plan(self) -> dict[str, Any]:
        """Validate planned commands, completion status, and snapshot/spend recovery readiness at $0."""
        planned_runs: list[dict[str, Any]] = []
        for state in self.states:
            now_mono = time.monotonic()
            self._refresh_telemetry(state, now_mono=now_mono)
            expected_identity = self._expected_identity_for_spec(state.spec)
            completed = is_run_completed(state.spec.run_dir, expected_identity=expected_identity)
            snap_exists = _snapshot_artifact_exists(state.spec.snapshot_dir)
            snap_ok, snap_turns, snap_note = verify_resumable_snapshot(
                state.spec.snapshot_dir,
                expected_identity=expected_identity,
            )
            snap_incompatible = bool(
                (not completed)
                and snap_exists
                and (not snap_ok)
                and snap_note != "snapshot_before_turn_1"
            )
            resume_dir = state.spec.snapshot_dir if snap_ok and not completed else None
            cmd = build_child_command(state.spec, resume_snapshot_dir=resume_dir)
            if completed:
                state.status = "completed"
            elif snap_incompatible:
                prefix = (
                    "snapshot_identity_mismatch"
                    if "mismatch" in str(snap_note or "").lower()
                    else "snapshot_incompatible"
                )
                state.status = "failed"
                state.last_recovery_reason = f"{prefix}: {snap_note}"
            else:
                state.status = "starting"
            state.resumed_from_snapshot = resume_dir is not None
            state.last_command = cmd
            planned_runs.append(
                {
                    "run_id": state.spec.run_id,
                    "world": state.spec.world,
                    "mode": state.spec.mode,
                    "model": state.spec.canonical_model,
                    "requested_model": state.spec.model,
                    "tier": state.spec.normalized_tier,
                    "seed": int(state.spec.seed),
                    "run_dir": str(state.spec.run_dir),
                    "already_completed": completed,
                    "snapshot_exists": snap_exists,
                    "resumable_snapshot": snap_ok,
                    "snapshot_incompatible": snap_incompatible,
                    "snapshot_turns": snap_turns,
                    "snapshot_note": snap_note,
                    "evaluation_manifest_sha256": (
                        expected_identity.get("evaluation_manifest_sha256")
                        if expected_identity is not None
                        else None
                    ),
                    "orphaned_qemu_pids": find_run_qemu_pids(state.spec.run_dir),
                    "command": cmd,
                }
            )
        return {
            "mode": "dry_run",
            "batch_tag": self.batch_tag,
            "status_file": str(self.status_file),
            "max_retries": self.max_retries,
            "max_concurrent": self.max_concurrent,
            "stagger_seconds": self.stagger_seconds,
            "stall_timeout_seconds": self.stall_timeout_seconds,
            "run_timeout_seconds": self.run_timeout_seconds,
            "runs": planned_runs,
        }

    def _active_slot_count(self) -> int:
        return sum(1 for s in self.states if s.status in {"running", "recovering"})

    def _launch_pending_slots(self) -> int:
        launched = 0
        for state in self.states:
            if state.status != "pending":
                continue
            if self._stop_requested:
                break
            if self.max_concurrent > 0 and self._active_slot_count() >= self.max_concurrent:
                break
            if self._last_launch_mono is not None and self.stagger_seconds > 0:
                while not self._stop_requested:
                    remaining = self.stagger_seconds - (time.monotonic() - self._last_launch_mono)
                    if remaining <= 0:
                        break
                    time.sleep(min(0.25, remaining))
                if self._stop_requested:
                    break
            launch_mono = time.monotonic()
            resume_dir, diag = self._prepare_recovery_environment(state, now_mono=launch_mono)
            if diag.get("snapshot_incompatible"):
                self._fail_incompatible_snapshot(state, diag)
                continue
            self._launch_attempt(state, now_mono=launch_mono, resume_dir=resume_dir)
            self._last_launch_mono = time.monotonic()
            launched += 1
            if self.stagger_seconds > 0:
                self.write_status()
        return launched

    def _mark_terminal_completed(self, state: RunSupervisorState, elig: Any) -> None:
        """Record terminal completion (never retried) alongside scoring eligibility."""
        state.status = "completed"
        state.scorable = bool(elig.scorable)
        state.ineligibility_reasons = [] if elig.scorable else list(elig.reasons)
        if not elig.scorable and elig.reasons and not state.last_recovery_reason:
            state.last_recovery_reason = "finished_ineligible: " + ", ".join(elig.reasons)
        state.updated_wall_iso = _utc_now_iso()

    def run(self) -> dict[str, Any]:
        """Execute batch runs (bounded by ``max_concurrent`` when > 0) until every run is ``completed`` or ``failed``."""
        self._acquire_run_locks()
        try:
            now_mono = time.monotonic()
            for state in self.states:
                self._refresh_telemetry(state, now_mono=now_mono)
                elig = evaluate_run_eligibility(
                    state.spec.run_dir,
                    expected_identity=self._expected_identity_for_spec(state.spec),
                    require_standalone_artifacts=True,
                )
                if elig.finished:
                    self._mark_terminal_completed(state, elig)
                else:
                    state.status = "pending"

            self.write_status()
            self._launch_pending_slots()
            self.write_status()

            while any(
                s.status in {"pending", "starting", "running", "recovering"} for s in self.states
            ):
                if self._stop_requested:
                    stop_mono = time.monotonic()
                    for state in self.states:
                        if state.status in {"starting", "running"}:
                            self._terminate_child(state, now_mono=stop_mono)
                            cleanup_run_qemu_processes(state.spec.run_dir)
                            state.status = "failed"
                            state.last_recovery_reason = "supervisor_interrupted"
                            state.updated_wall_iso = _utc_now_iso()
                        elif state.status in {"pending", "recovering"}:
                            state.status = "failed"
                            state.last_recovery_reason = "supervisor_interrupted"
                            state.updated_wall_iso = _utc_now_iso()
                    break

                now_mono = time.monotonic()
                for state in self.states:
                    if state.status in {"completed", "failed", "pending"}:
                        continue

                    self._refresh_telemetry(state, now_mono=now_mono)

                    if state.status == "recovering":
                        if state.next_retry_at_mono is not None and now_mono >= state.next_retry_at_mono:
                            elig = evaluate_run_eligibility(
                                state.spec.run_dir,
                                expected_identity=self._expected_identity_for_spec(state.spec),
                                require_standalone_artifacts=True,
                            )
                            if elig.finished:
                                self._mark_terminal_completed(state, elig)
                                continue
                            resume_dir, diag = self._prepare_recovery_environment(state, now_mono=now_mono)
                            if state.recovery_history:
                                state.recovery_history[-1]["resume_check"] = diag
                            if diag.get("snapshot_incompatible"):
                                self._fail_incompatible_snapshot(state, diag)
                                continue
                            if any(rec.get("deferred") for rec in diag.get("reconciled_attempts", ())):
                                grace_wait = min(self._compute_backoff(max(1, state.retries_used)), 5.0)
                                state.next_retry_at_mono = now_mono + max(0.05, grace_wait)
                                state.last_recovery_reason = "awaiting_generation_receipt_grace_window"
                                state.updated_wall_iso = _utc_now_iso()
                                continue
                            self._launch_attempt(state, now_mono=now_mono, resume_dir=resume_dir)
                        continue

                    # status == "running"
                    proc = state.proc
                    if proc is None:
                        continue
                    rc = proc.poll()
                    if rc is not None:
                        state.exit_code = rc
                        state.proc = None
                        state.pid = None
                        self._close_proc_log(state)
                        self._refresh_telemetry(state, now_mono=now_mono)
                        elig = evaluate_run_eligibility(
                            state.spec.run_dir,
                            expected_identity=self._expected_identity_for_spec(state.spec),
                            require_standalone_artifacts=True,
                        )
                        if elig.finished:
                            if rc != 0:
                                killed_qemu = cleanup_run_qemu_processes(state.spec.run_dir)
                                log_path = state.spec.run_dir / "supervisor_child.log"
                                try:
                                    with log_path.open("a", encoding="utf-8") as log_fh:
                                        log_fh.write(
                                            f"\n=== SUPERVISOR NOTE ({_utc_now_iso()}): child exited rc={rc} "
                                            f"but run_summary.json + eval artifacts are complete; marking completed ===\n"
                                        )
                                except OSError:
                                    pass
                                state.last_recovery_reason = f"completed_despite_nonzero_exit_rc_{rc}"
                                state.recovery_history.append(
                                    {
                                        "attempt": state.attempt,
                                        "reason": f"child_exited_rc_{rc}",
                                        "action": "completed_despite_nonzero_exit",
                                        "killed_qemu_pids": killed_qemu,
                                        "wall_iso": _utc_now_iso(),
                                    }
                                )
                            self._mark_terminal_completed(state, elig)
                        else:
                            reason = f"child_exited_rc_{rc}"
                            if rc == 0:
                                if elig.infrastructure_incident:
                                    reason = "child_exited_0_infrastructure_incident"
                                elif not elig.artifacts_valid:
                                    reason = "child_exited_0_missing_eval_artifacts"
                                else:
                                    reason = (
                                        "child_exited_0_failed_eligibility:"
                                        + ",".join(elig.reasons or ("unknown",))
                                    )
                            self._schedule_or_fail_recovery(state, reason=reason, now_mono=now_mono)
                        continue

                    in_offline_or_pause = state.live_state_status in {
                        "finished",
                        "paused_spend_review",
                        "paused_review",
                        "scoring",
                        "rate_limit_backoff",
                    }
                    if state.last_run_tick_mono is not None and not in_offline_or_pause:
                        state.active_run_seconds += max(0.0, now_mono - state.last_run_tick_mono)
                    state.last_run_tick_mono = now_mono

                    if (
                        not in_offline_or_pause
                        and self.run_timeout_seconds > 0
                        and state.active_run_seconds > self.run_timeout_seconds
                    ):
                        self._terminate_child(state, now_mono=now_mono)
                        self._schedule_or_fail_recovery(
                            state,
                            reason=f"run_timeout_{int(self.run_timeout_seconds)}s",
                            now_mono=now_mono,
                        )
                        continue

                    idle_seconds = (
                        now_mono - state.last_activity_mono
                        if state.last_activity_mono is not None
                        else 0.0
                    )
                    if (
                        not in_offline_or_pause
                        and self.stall_timeout_seconds > 0
                        and idle_seconds > self.stall_timeout_seconds
                    ):
                        self._terminate_child(state, now_mono=now_mono)
                        self._schedule_or_fail_recovery(
                            state,
                            reason=f"stall_timeout_{int(idle_seconds)}s",
                            now_mono=now_mono,
                        )
                        continue

                self._launch_pending_slots()
                self.write_status()
                if any(
                    s.status in {"pending", "starting", "running", "recovering"}
                    for s in self.states
                ):
                    time.sleep(self.poll_interval_seconds)
        finally:
            for state in self.states:
                self._close_proc_log(state)
            self._release_run_locks()

        return self.write_status()


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _is_builtin_child_script(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    return resolved in {
        DEFAULT_CHILD_SCRIPT.resolve(),
        DEFAULT_BENCHMARK_CHILD_SCRIPT.resolve(),
    }


def load_batch_specs_from_args(args: argparse.Namespace) -> tuple[list[BatchRunSpec], dict[str, Any]]:
    """Build ``BatchRunSpec`` list and runner options from ``--batch-spec`` JSON and/or CLI flags."""
    spec_data: dict[str, Any] = {}
    if getattr(args, "batch_spec", None):
        spec_path = Path(args.batch_spec).expanduser().resolve()
        spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec_data, Mapping):
            raise ValueError(f"Batch spec {spec_path} must be a JSON object")

    run_tag = args.run_tag if args.run_tag is not None else spec_data.get("run_tag")
    persona_nonce = (
        args.persona_nonce
        if getattr(args, "persona_nonce", None) is not None
        else spec_data.get("persona_nonce")
    )
    raw_cli_seeds = getattr(args, "seeds", None)
    if raw_cli_seeds is not None and args.seed is not None:
        raise ValueError("Cannot specify both --seed and --seeds")
    if raw_cli_seeds is not None:
        seed_tokens = _parse_csv(raw_cli_seeds)
        if not seed_tokens:
            raise ValueError("--seeds must contain at least one integer seed")
        seeds = [int(tok) for tok in seed_tokens]
    elif args.seed is not None:
        seeds = [int(args.seed)]
    elif isinstance(spec_data.get("seeds"), list) and spec_data["seeds"]:
        seeds = [int(tok) for tok in spec_data["seeds"]]
    else:
        seeds = [int(spec_data.get("seed", 1003))]
    seed = seeds[0]
    backend = str(args.backend if args.backend is not None else spec_data.get("backend", "vm"))
    policy_path = Path(args.policy if args.policy is not None else spec_data.get("policy", DEFAULT_POLICY_PATH))
    output_root = Path(
        args.output_root if args.output_root is not None else spec_data.get("output_root", DEFAULT_OUTPUT_ROOT)
    )
    child_script = Path(
        args.child_script if args.child_script is not None else spec_data.get("child_script", DEFAULT_CHILD_SCRIPT)
    )
    raw_world = getattr(args, "world", None) if getattr(args, "world", None) is not None else spec_data.get("world")
    if raw_world is None and _is_builtin_child_script(child_script):
        raw_world = DEFAULT_WORLD_ID
    world = str(raw_world).strip() if raw_world is not None else None
    raw_mode = getattr(args, "mode", None) if getattr(args, "mode", None) is not None else spec_data.get("mode")
    if raw_mode is None and _is_builtin_child_script(child_script):
        raw_mode = "benchmark"
    mode = str(raw_mode).strip().lower() if raw_mode is not None else None
    if mode is not None and mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")

    vm_vcpus = int(args.vm_vcpus if args.vm_vcpus is not None else spec_data.get("vm_vcpus", 2))
    vm_memory_mb = int(args.vm_memory_mb if args.vm_memory_mb is not None else spec_data.get("vm_memory_mb", 2048))
    stream_liveness_seconds = float(
        args.stream_liveness_seconds
        if args.stream_liveness_seconds is not None
        else spec_data.get("stream_liveness_seconds", 300.0)
    )
    draw_threshold_usd = str(
        args.draw_threshold_usd
        if args.draw_threshold_usd is not None
        else spec_data.get("draw_threshold_usd", "40.00")
    )
    raw_program_threshold = (
        args.program_threshold_usd
        if getattr(args, "program_threshold_usd", None) is not None
        else spec_data.get("program_threshold_usd")
    )
    if (
        raw_program_threshold is None
        and _is_builtin_child_script(child_script)
    ):
        raw_program_threshold = DEFAULT_PROGRAM_THRESHOLD_USD
    program_threshold_usd = str(raw_program_threshold) if raw_program_threshold is not None else None

    reasoning_effort = (
        args.reasoning_effort
        if getattr(args, "reasoning_effort", None) is not None
        else spec_data.get("reasoning_effort")
    )
    if reasoning_effort is not None and reasoning_effort not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}"
        )

    raw_rtp = getattr(args, "require_thought_process", None)
    if raw_rtp is None:
        raw_rtp = spec_data.get("require_thought_process", False)
    require_thought_process = bool(raw_rtp)

    raw_compaction = (
        getattr(args, "compaction_trigger_tokens", None)
        if getattr(args, "compaction_trigger_tokens", None) is not None
        else spec_data.get("compaction_trigger_tokens")
    )
    compaction_trigger_tokens = int(raw_compaction) if raw_compaction is not None else None
    if compaction_trigger_tokens is not None and compaction_trigger_tokens <= 0:
        raise ValueError(
            f"--compaction-trigger-tokens must be positive, got {compaction_trigger_tokens}"
        )

    raw_llm_audit = getattr(args, "enable_llm_blind_audit", None)
    if raw_llm_audit is None:
        raw_llm_audit = spec_data.get("enable_llm_blind_audit", False)
    enable_llm_blind_audit = bool(raw_llm_audit)

    extra_args = tuple(
        [str(x) for x in (spec_data.get("extra_args") or ())]
        + [str(x) for x in (getattr(args, "extra_arg", None) or ())]
    )
    if getattr(args, "anthropic_direct", False) and "--anthropic-direct" not in extra_args:
        extra_args = (*extra_args, "--anthropic-direct")
    if getattr(args, "cert_dir", None):
        extra_args = (*extra_args, "--cert-dir", str(Path(args.cert_dir).expanduser().resolve()))

    specs: list[BatchRunSpec] = []
    if isinstance(spec_data.get("runs"), list) and spec_data["runs"] and not args.models and not args.tiers:
        for item in spec_data["runs"]:
            if not isinstance(item, Mapping):
                raise ValueError("Each entry in batch-spec 'runs' must be an object")
            item_extra = tuple(
                list(extra_args) + [str(x) for x in (item.get("extra_args") or ())]
            )
            item_child_script = Path(item.get("child_script", child_script))
            item_world = item.get("world")
            if item_world is None:
                item_world = world if world is not None else (
                    DEFAULT_WORLD_ID if _is_builtin_child_script(item_child_script) else None
                )
            else:
                item_world = str(item_world).strip()
            item_mode = item.get("mode")
            if item_mode is None:
                item_mode = mode if mode is not None else (
                    "benchmark" if _is_builtin_child_script(item_child_script) else None
                )
            else:
                item_mode = str(item_mode).strip().lower()
            item_prog_thresh = item.get("program_threshold_usd")
            if item_prog_thresh is None:
                if (
                    getattr(args, "program_threshold_usd", None) is not None
                    or spec_data.get("program_threshold_usd") is not None
                ):
                    item_prog_thresh = program_threshold_usd
                elif _is_builtin_child_script(item_child_script):
                    item_prog_thresh = DEFAULT_PROGRAM_THRESHOLD_USD
                else:
                    item_prog_thresh = None
            else:
                item_prog_thresh = str(item_prog_thresh)
            specs.append(
                BatchRunSpec(
                    model=str(item["model"]),
                    tier=normalize_tier_id(str(item["tier"])),
                    seed=int(item.get("seed", seed)),
                    backend=str(item.get("backend", backend)),
                    run_tag=item.get("run_tag", run_tag),
                    persona_nonce=item.get("persona_nonce", persona_nonce),
                    policy_path=Path(item.get("policy", policy_path)),
                    output_root=Path(item.get("output_root", output_root)),
                    child_script=item_child_script,
                    vm_vcpus=int(item.get("vm_vcpus", vm_vcpus)),
                    vm_memory_mb=int(item.get("vm_memory_mb", vm_memory_mb)),
                    stream_liveness_seconds=float(
                        item.get("stream_liveness_seconds", stream_liveness_seconds)
                    ),
                    draw_threshold_usd=str(item.get("draw_threshold_usd", draw_threshold_usd)),
                    program_threshold_usd=item_prog_thresh,
                    reasoning_effort=item.get("reasoning_effort", reasoning_effort),
                    require_thought_process=bool(
                        item.get("require_thought_process", require_thought_process)
                    ),
                    world=item_world,
                    mode=item_mode,
                    compaction_trigger_tokens=(
                        int(item["compaction_trigger_tokens"])
                        if item.get("compaction_trigger_tokens") is not None
                        else compaction_trigger_tokens
                    ),
                    enable_llm_blind_audit=bool(
                        item.get("enable_llm_blind_audit", enable_llm_blind_audit)
                    ),
                    extra_args=item_extra,
                )
            )
    else:
        models = _parse_csv(args.models) if args.models else [
            str(m) for m in (spec_data.get("models") or [])
        ]
        tiers = (
            [normalize_tier_id(t) for t in _parse_csv(args.tiers)]
            if args.tiers
            else [normalize_tier_id(str(t)) for t in (spec_data.get("tiers") or ["L1", "L2"])]
        )
        if not models:
            raise ValueError("At least one model must be specified via --models or --batch-spec")
        for seed_val in seeds:
            for model in models:
                for tier in tiers:
                    specs.append(
                        BatchRunSpec(
                            model=model,
                            tier=tier,
                            seed=seed_val,
                            backend=backend,
                            run_tag=run_tag,
                            persona_nonce=persona_nonce,
                            policy_path=policy_path,
                            output_root=output_root,
                            child_script=child_script,
                            vm_vcpus=vm_vcpus,
                            vm_memory_mb=vm_memory_mb,
                            stream_liveness_seconds=stream_liveness_seconds,
                            draw_threshold_usd=draw_threshold_usd,
                            program_threshold_usd=program_threshold_usd,
                            reasoning_effort=reasoning_effort,
                            require_thought_process=require_thought_process,
                            world=world,
                            mode=mode,
                            compaction_trigger_tokens=compaction_trigger_tokens,
                            enable_llm_blind_audit=enable_llm_blind_audit,
                            extra_args=extra_args,
                        )
                    )

    raw_tag = str(run_tag or "").strip()
    safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_tag).strip("-") if raw_tag else ""
    default_status_name = f"batch_{safe_tag}_status.json" if safe_tag else "batch_status.json"
    status_file = Path(
        args.status_file
        if args.status_file is not None
        else spec_data.get("status_file", DEFAULT_LADDER_DIR / default_status_name)
    )

    runner_opts = {
        "status_file": status_file,
        "batch_tag": run_tag,
        "max_retries": int(
            args.max_retries if args.max_retries is not None else spec_data.get("max_retries", DEFAULT_MAX_RETRIES)
        ),
        "stall_timeout_seconds": float(
            args.stall_timeout_seconds
            if args.stall_timeout_seconds is not None
            else spec_data.get("stall_timeout_seconds", DEFAULT_STALL_TIMEOUT_SECONDS)
        ),
        "run_timeout_seconds": float(
            args.run_timeout_seconds
            if args.run_timeout_seconds is not None
            else spec_data.get("run_timeout_seconds", DEFAULT_RUN_TIMEOUT_SECONDS)
        ),
        "backoff_base_seconds": float(
            args.backoff_base_seconds
            if args.backoff_base_seconds is not None
            else spec_data.get("backoff_base_seconds", 15.0)
        ),
        "backoff_max_seconds": float(
            args.backoff_max_seconds
            if args.backoff_max_seconds is not None
            else spec_data.get("backoff_max_seconds", 120.0)
        ),
        "poll_interval_seconds": float(
            args.poll_interval_seconds
            if args.poll_interval_seconds is not None
            else spec_data.get("poll_interval_seconds", 5.0)
        ),
        "max_concurrent": max(
            0,
            int(
                args.max_concurrent
                if getattr(args, "max_concurrent", None) is not None
                else spec_data.get("max_concurrent", 0)
            ),
        ),
        "stagger_seconds": (
            float(args.stagger_seconds)
            if getattr(args, "stagger_seconds", None) is not None
            else (
                float(spec_data["stagger_seconds"])
                if spec_data.get("stagger_seconds") is not None
                else None
            )
        ),
    }
    return specs, runner_opts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ldb_batch_supervised",
        description="Supervised multi-run launcher with automatic QEMU/spend/snapshot recovery for Latent Dynamics Bench (LDB).",
    )
    parser.add_argument("--batch-spec", default=None, help="Optional JSON batch spec file")
    parser.add_argument(
        "--world",
        default=None,
        help="Registered world ID forwarded to child runner (default: bioreactor for built-in runner)",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model aliases (e.g. sonnet-5.5,neon,sol,qwen4-35b)",
    )
    parser.add_argument(
        "--tiers",
        default=None,
        help="Comma-separated tier IDs (e.g. L1,L2,L3,L4; default: L1,L2)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Single world seed (default: 1003)")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated world seeds (e.g. 3001,3002); builds models x tiers x seeds",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help="Evaluation mode forwarded to child runner ('benchmark' or 'dev'; default: benchmark for built-in runner)",
    )
    parser.add_argument("--run-tag", default=None, help="Optional run tag suffix (e.g. v2)")
    parser.add_argument(
        "--persona-nonce",
        default=None,
        help="Optional explicit persona randomization nonce forwarded to child runner (defaults to --run-tag when omitted)",
    )
    parser.add_argument("--backend", choices=("vm", "container"), default=None, help="Workstation backend (default: vm)")
    parser.add_argument("--policy", default=None, help="Phase spend policy JSON path")
    parser.add_argument("--output-root", default=None, help="Output root for run directories")
    parser.add_argument("--status-file", default=None, help="Path to write live atomic batch_status.json")
    parser.add_argument("--child-script", default=None, help="Runner script path (default: run_o010_3model_ladder.py)")
    parser.add_argument("--vm-vcpus", type=int, default=None, help="VM guest vCPUs (default: 2)")
    parser.add_argument("--vm-memory-mb", type=int, default=None, help="VM guest RAM MB (default: 2048)")
    parser.add_argument("--stream-liveness-seconds", type=float, default=None, help="OpenRouter stream liveness timeout (default: 300.0)")
    parser.add_argument("--draw-threshold-usd", default=None, help="SpendReview draw threshold USD (default: 40.00)")
    parser.add_argument(
        "--program-threshold-usd",
        default=None,
        help=f"SpendReview program threshold USD forwarded to child runner (default: {DEFAULT_PROGRAM_THRESHOLD_USD})",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=None,
        help="Optional reasoning_effort override forwarded to child runner (provider, low, medium, high)",
    )
    tp_group = parser.add_mutually_exclusive_group()
    tp_group.add_argument(
        "--require-thought-process",
        dest="require_thought_process",
        action="store_true",
        default=None,
        help="Require non-empty thought_process argument on every tool call",
    )
    tp_group.add_argument(
        "--no-require-thought-process",
        dest="require_thought_process",
        action="store_false",
        help="Disable required thought_process argument (default)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help=f"Max auto-recovery retries per run (default: {DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument(
        "--stall-timeout-seconds",
        type=float,
        default=None,
        help=f"Stall watchdog timeout in seconds (default: {int(DEFAULT_STALL_TIMEOUT_SECONDS)})",
    )
    parser.add_argument(
        "--run-timeout-seconds",
        type=float,
        default=None,
        help=f"Per-attempt hard timeout in seconds (default: {int(DEFAULT_RUN_TIMEOUT_SECONDS)})",
    )
    parser.add_argument(
        "--compaction-trigger-tokens",
        type=int,
        default=None,
        help="Optional context compaction trigger threshold in prompt tokens forwarded to child runner (e.g. 80000 for L4/L5)",
    )
    parser.add_argument(
        "--enable-llm-blind-audit",
        action="store_true",
        default=None,
        help="Enable optional 2-LLM score-blind trace audit on child runs",
    )
    parser.add_argument("--backoff-base-seconds", type=float, default=None, help="Exponential backoff base seconds (default: 15)")
    parser.add_argument("--backoff-max-seconds", type=float, default=None, help="Exponential backoff cap seconds (default: 120)")
    parser.add_argument("--poll-interval-seconds", type=float, default=None, help="Supervisor poll interval seconds (default: 5)")
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Max concurrent active child runs (0 = run all concurrently; default: 0)",
    )
    parser.add_argument(
        "--stagger-seconds",
        type=float,
        default=None,
        help="Delay in seconds between launching child VMs (default: 2.0 when >4 runs, else 0.0)",
    )
    parser.add_argument(
        "--anthropic-direct",
        action="store_true",
        default=False,
        help="Forward --anthropic-direct to child runner and canonicalize Anthropic direct aliases",
    )
    parser.add_argument(
        "--cert-dir",
        default=None,
        help="Gold certification directory forwarded to child runner for pre-spend verification",
    )
    parser.add_argument("--extra-arg", action="append", default=None, help="Extra CLI argument forwarded to child runner")
    parser.add_argument("--dry-run", action="store_true", help="Validate batch plan & recovery logic at $0 without launching VMs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        specs, runner_opts = load_batch_specs_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    runner = SupervisedBatchRunner(specs, **runner_opts)
    if args.dry_run:
        plan = runner.dry_run_plan()
        print(json.dumps(plan, indent=2, default=str))
        return 0

    def _handle_signal(_signum: int, _frame: Any) -> None:
        runner.request_stop()

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        summary = runner.run()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
