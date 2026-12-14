"""Atomic full-run snapshot, resume, and deterministic action-log replay."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Mapping, Sequence
import uuid

from .canonical import canonical_json, canonical_sha256
from .clock import SimulatedClock, resolve_clock_timing
from .events import EventQueue, HookRegistry
from .seeds import TIER_REVISION
from .types import (
    BackgroundJobRecord,
    ConcurrencyConfig,
    RunMetadata,
    WorkstationExecResult,
)
from .world_api import WorldPlugin


SNAPSHOT_SCHEMA_VERSION = 1
_MANIFEST_FILENAME = "manifest.json"
_CHECKSUM_FILENAME = "manifest.sha256"
_WORKSTATION_SUBDIR = "workstation"


class SnapshotError(RuntimeError):
    """Raised when saving, validating, or restoring a run snapshot fails."""


class ReplayMismatchError(RuntimeError):
    """Raised when deterministic replay diverges from recorded state or outputs."""


def _json_clone(value: Any) -> Any:
    """Deep-convert mappings/sequences into plain JSON-compatible Python values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_clone(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clone(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_clone(value.to_dict())
    return str(value)


def metadata_to_dict(metadata: RunMetadata) -> dict[str, Any]:
    """Serialize ``RunMetadata`` into a JSON-compatible dictionary."""
    return {
        "git_commit": metadata.git_commit,
        "spec_sha256": metadata.spec_sha256,
        "lab_order_sha256": metadata.lab_order_sha256,
        "tier_spec_sha256": metadata.tier_spec_sha256,
        "model_profile": _json_clone(metadata.model_profile),
        "concurrency": {
            "max_concurrent_runs": metadata.concurrency.max_concurrent_runs,
            "threads_per_run": metadata.concurrency.threads_per_run,
            "housekeeping_threads": metadata.concurrency.housekeeping_threads,
            "performance_governor": metadata.concurrency.performance_governor,
            "turbo_disabled": metadata.concurrency.turbo_disabled,
        },
        "world_id": metadata.world_id,
        "tier_id": metadata.tier_id,
        "run_seed": int(metadata.run_seed),
        "is_development_world": bool(metadata.is_development_world),
        "tier_revision": str(getattr(metadata, "tier_revision", TIER_REVISION) or TIER_REVISION),
        "world_physics_sha256": getattr(metadata, "world_physics_sha256", None),
        "envelope_spec_sha256": getattr(metadata, "envelope_spec_sha256", None),
        "seed_pool": getattr(metadata, "seed_pool", None),
        "mode": getattr(metadata, "mode", None),
        "world_difficulty_stratum": getattr(metadata, "world_difficulty_stratum", None),
    }


def metadata_from_dict(data: Mapping[str, Any]) -> RunMetadata:
    """Deserialize ``RunMetadata`` from a snapshot dictionary with legacy backward compatibility."""
    conc_raw = data.get("concurrency", {})
    concurrency = ConcurrencyConfig(
        max_concurrent_runs=int(conc_raw.get("max_concurrent_runs", 4)),
        threads_per_run=int(conc_raw.get("threads_per_run", 4)),
        housekeeping_threads=int(conc_raw.get("housekeeping_threads", 4)),
        performance_governor=bool(conc_raw.get("performance_governor", False)),
        turbo_disabled=bool(conc_raw.get("turbo_disabled", False)),
    )
    candidate: dict[str, Any] = {
        "git_commit": str(data["git_commit"]),
        "spec_sha256": str(data["spec_sha256"]),
        "lab_order_sha256": str(data["lab_order_sha256"]),
        "tier_spec_sha256": str(data["tier_spec_sha256"]),
        "model_profile": dict(data.get("model_profile", {})),
        "concurrency": concurrency,
        "world_id": str(data["world_id"]),
        "tier_id": str(data["tier_id"]),
        "run_seed": int(data["run_seed"]),
        "is_development_world": bool(data.get("is_development_world", True)),
        "tier_revision": str(data.get("tier_revision") or TIER_REVISION),
        "world_physics_sha256": (
            str(data["world_physics_sha256"]) if data.get("world_physics_sha256") is not None else ""
        ),
        "envelope_spec_sha256": (
            str(data["envelope_spec_sha256"]) if data.get("envelope_spec_sha256") is not None else ""
        ),
        "seed_pool": str(data["seed_pool"]) if data.get("seed_pool") is not None else "dev",
        "mode": str(data["mode"]) if data.get("mode") is not None else "benchmark",
        "world_difficulty_stratum": (
            str(data["world_difficulty_stratum"])
            if data.get("world_difficulty_stratum") is not None
            else "unknown"
        ),
    }
    allowed_fields = {f.name for f in fields(RunMetadata)}
    return RunMetadata(**{k: v for k, v in candidate.items() if k in allowed_fields})


@dataclass(frozen=True)
class ActionLogEntry:
    """One recorded action or turn event for SPEC §4(a) deterministic replay."""

    seq: int
    turn_index: int
    kind: str
    tool_name: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    recorded_exec: Mapping[str, Any] | None = None
    expected_lab_response: Mapping[str, Any] | None = None
    expected_harness_text: str | None = None
    expected_sim_time_iso: str | None = None
    expected_ledger: Mapping[str, Any] | None = None
    used_tools: bool | None = None
    request_index: int | None = None
    malformed_error: str | None = None
    sleep_charged_seconds: float = 0.0
    fs_writes: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "turn_index": int(self.turn_index),
            "kind": str(self.kind),
            "tool_name": self.tool_name,
            "arguments": _json_clone(self.arguments),
            "recorded_exec": _json_clone(self.recorded_exec) if self.recorded_exec is not None else None,
            "expected_lab_response": (
                _json_clone(self.expected_lab_response)
                if self.expected_lab_response is not None
                else None
            ),
            "expected_harness_text": self.expected_harness_text,
            "expected_sim_time_iso": self.expected_sim_time_iso,
            "expected_ledger": _json_clone(self.expected_ledger) if self.expected_ledger is not None else None,
            "used_tools": self.used_tools,
            "request_index": int(self.request_index) if self.request_index is not None else None,
            "malformed_error": self.malformed_error,
            "sleep_charged_seconds": float(self.sleep_charged_seconds),
            "fs_writes": {str(k): str(v) for k, v in self.fs_writes.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionLogEntry":
        return cls(
            seq=int(data["seq"]),
            turn_index=int(data["turn_index"]),
            kind=str(data["kind"]),
            tool_name=str(data["tool_name"]) if data.get("tool_name") is not None else None,
            arguments=dict(data.get("arguments") or {}),
            recorded_exec=dict(data["recorded_exec"]) if data.get("recorded_exec") is not None else None,
            expected_lab_response=(
                dict(data["expected_lab_response"])
                if data.get("expected_lab_response") is not None
                else None
            ),
            expected_harness_text=(
                str(data["expected_harness_text"])
                if data.get("expected_harness_text") is not None
                else None
            ),
            expected_sim_time_iso=(
                str(data["expected_sim_time_iso"])
                if data.get("expected_sim_time_iso") is not None
                else None
            ),
            expected_ledger=dict(data["expected_ledger"]) if data.get("expected_ledger") is not None else None,
            used_tools=data.get("used_tools"),
            request_index=int(data["request_index"]) if data.get("request_index") is not None else None,
            malformed_error=(
                str(data["malformed_error"])
                if data.get("malformed_error") is not None
                else None
            ),
            sleep_charged_seconds=float(data.get("sleep_charged_seconds", 0.0) or 0.0),
            fs_writes={str(k): str(v) for k, v in (data.get("fs_writes") or {}).items()},
        )


@dataclass(frozen=True)
class RunSnapshot:
    """Complete serializable state of a run for atomic checkpoint and resume."""

    schema_version: int
    snapshot_id: str
    created_sim_iso: str
    stop_reason: str | None
    metadata: RunMetadata
    clock_state: Mapping[str, Any]
    event_queue_state: Mapping[str, Any]
    hook_registry_state: Mapping[str, Any]
    ledger_state: Mapping[str, Any]
    lab_service_state: Mapping[str, Any]
    workstation_metadata: Mapping[str, Any]
    messages: tuple[Mapping[str, Any], ...]
    action_log: tuple[Mapping[str, Any], ...]
    receipt_log: tuple[Mapping[str, Any], ...]
    standing_decision: Mapping[str, Any] | None = None
    standing_predictor: Mapping[str, Any] | None = None
    self_forecast: Mapping[str, Any] | None = None
    requests_used: int = 0
    compaction_count: int = 0
    last_receipt_prompt_tokens: int | None = None
    turns_completed: int = 0
    background_jobs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    bg_job_counter: int = 0
    spill_counter: int = 0
    declared_finish: bool = False
    tier_revision: str = TIER_REVISION
    world_physics_sha256: str | None = None
    seed_pool: str | None = None
    final_window_completed: bool = False
    self_forecast_completed: bool = False
    harness_authored_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "snapshot_id": self.snapshot_id,
            "created_sim_iso": self.created_sim_iso,
            "stop_reason": self.stop_reason,
            "metadata": metadata_to_dict(self.metadata),
            "clock_state": _json_clone(self.clock_state),
            "event_queue_state": _json_clone(self.event_queue_state),
            "hook_registry_state": _json_clone(self.hook_registry_state),
            "ledger_state": _json_clone(self.ledger_state),
            "lab_service_state": _json_clone(self.lab_service_state),
            "workstation_metadata": _json_clone(self.workstation_metadata),
            "messages": [_json_clone(m) for m in self.messages],
            "action_log": [_json_clone(a) for a in self.action_log],
            "receipt_log": [_json_clone(r) for r in self.receipt_log],
            "standing_decision": _json_clone(self.standing_decision) if self.standing_decision is not None else None,
            "standing_predictor": _json_clone(self.standing_predictor) if self.standing_predictor is not None else None,
            "self_forecast": _json_clone(self.self_forecast) if self.self_forecast is not None else None,
            "requests_used": int(self.requests_used),
            "compaction_count": int(self.compaction_count),
            "last_receipt_prompt_tokens": (
                int(self.last_receipt_prompt_tokens)
                if self.last_receipt_prompt_tokens is not None
                else None
            ),
            "turns_completed": int(self.turns_completed),
            "background_jobs": _json_clone(self.background_jobs),
            "bg_job_counter": int(self.bg_job_counter),
            "spill_counter": int(self.spill_counter),
            "declared_finish": bool(self.declared_finish),
            "tier_revision": str(self.tier_revision),
            "world_physics_sha256": self.world_physics_sha256,
            "seed_pool": self.seed_pool,
            "final_window_completed": bool(self.final_window_completed),
            "self_forecast_completed": bool(self.self_forecast_completed),
            "harness_authored_paths": [str(p) for p in self.harness_authored_paths],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunSnapshot":
        version = int(data.get("schema_version", 0))
        if version != SNAPSHOT_SCHEMA_VERSION:
            raise SnapshotError(f"unsupported snapshot schema_version {version!r}")
        raw_meta = data.get("metadata") or {}
        raw_physics = (
            data.get("world_physics_sha256")
            if data.get("world_physics_sha256") is not None
            else raw_meta.get("world_physics_sha256")
        )
        raw_pool = (
            data.get("seed_pool")
            if data.get("seed_pool") is not None
            else raw_meta.get("seed_pool")
        )
        return cls(
            schema_version=version,
            snapshot_id=str(data["snapshot_id"]),
            created_sim_iso=str(data["created_sim_iso"]),
            stop_reason=str(data["stop_reason"]) if data.get("stop_reason") is not None else None,
            metadata=metadata_from_dict(data["metadata"]),
            clock_state=dict(data["clock_state"]),
            event_queue_state=dict(data["event_queue_state"]),
            hook_registry_state=dict(data["hook_registry_state"]),
            ledger_state=dict(data["ledger_state"]),
            lab_service_state=dict(data["lab_service_state"]),
            workstation_metadata=dict(data.get("workstation_metadata") or {}),
            messages=tuple(dict(m) for m in data.get("messages", ())),
            action_log=tuple(dict(a) for a in data.get("action_log", ())),
            receipt_log=tuple(dict(r) for r in data.get("receipt_log", ())),
            standing_decision=dict(data["standing_decision"]) if data.get("standing_decision") is not None else None,
            standing_predictor=dict(data["standing_predictor"]) if data.get("standing_predictor") is not None else None,
            self_forecast=dict(data["self_forecast"]) if data.get("self_forecast") is not None else None,
            requests_used=int(data.get("requests_used", 0)),
            compaction_count=int(data.get("compaction_count", 0)),
            last_receipt_prompt_tokens=(
                int(data["last_receipt_prompt_tokens"])
                if data.get("last_receipt_prompt_tokens") is not None
                else None
            ),
            turns_completed=int(data.get("turns_completed", 0)),
            background_jobs={
                str(k): dict(v) for k, v in (data.get("background_jobs") or {}).items()
            },
            bg_job_counter=int(data.get("bg_job_counter", 0)),
            spill_counter=int(data.get("spill_counter", 0)),
            declared_finish=bool(data.get("declared_finish", False)),
            tier_revision=str(
                data.get("tier_revision") or raw_meta.get("tier_revision") or TIER_REVISION
            ),
            world_physics_sha256=str(raw_physics) if raw_physics is not None else None,
            seed_pool=str(raw_pool) if raw_pool is not None else None,
            final_window_completed=bool(data.get("final_window_completed", False)),
            self_forecast_completed=bool(data.get("self_forecast_completed", False)),
            harness_authored_paths=tuple(str(p) for p in (data.get("harness_authored_paths") or ())),
        )


@dataclass(frozen=True)
class LoadedSnapshot:
    """Hydrated snapshot components returned by ``load_snapshot``."""

    snapshot: RunSnapshot
    clock: SimulatedClock
    event_queue: EventQueue
    hook_registry: HookRegistry
    ledger: Any
    lab_service: Any
    workstation_dir: Path


@dataclass(frozen=True)
class ReplayReport:
    """Verification report produced by ``replay_action_log``."""

    ok: bool
    steps_verified: int
    mismatches: tuple[str, ...]
    final_clock_state: Mapping[str, Any]
    final_ledger_state: Mapping[str, Any]
    lab_responses: tuple[Mapping[str, Any], ...]
    harness_texts: tuple[str, ...]


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_swap_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace ``target_dir`` with ``staging_dir`` on the same filesystem."""
    if not target_dir.exists():
        os.replace(staging_dir, target_dir)
        _fsync_dir(target_dir.parent)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.bak-{uuid.uuid4().hex[:8]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except BaseException:
        if not target_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    _fsync_dir(target_dir.parent)


def _snapshot_component(component: Any) -> Mapping[str, Any]:
    if isinstance(component, Mapping):
        return _json_clone(component)
    if hasattr(component, "snapshot_state") and callable(component.snapshot_state):
        return _json_clone(component.snapshot_state())
    raise SnapshotError(f"component {type(component).__name__} lacks snapshot_state()")


def save_snapshot(
    snapshot_dir: Path | str,
    *,
    metadata: RunMetadata,
    clock: SimulatedClock | Mapping[str, Any],
    event_queue: EventQueue | Mapping[str, Any],
    hook_registry: HookRegistry | Mapping[str, Any],
    ledger: Any,
    lab_service: Any,
    workstation: Any | None = None,
    workstation_metadata: Mapping[str, Any] | None = None,
    messages: Sequence[Mapping[str, Any]] = (),
    action_log: Sequence[ActionLogEntry | Mapping[str, Any]] = (),
    receipt_log: Sequence[Mapping[str, Any]] = (),
    stop_reason: str | None = None,
    standing_decision: Mapping[str, Any] | None = None,
    standing_predictor: Mapping[str, Any] | None = None,
    self_forecast: Mapping[str, Any] | None = None,
    requests_used: int = 0,
    compaction_count: int = 0,
    last_receipt_prompt_tokens: int | None = None,
    turns_completed: int = 0,
    background_jobs: Mapping[str, Mapping[str, Any]] | None = None,
    bg_job_counter: int = 0,
    spill_counter: int = 0,
    declared_finish: bool = False,
    tier_revision: str | None = None,
    world_physics_sha256: str | None = None,
    seed_pool: str | None = None,
    final_window_completed: bool = False,
    self_forecast_completed: bool = False,
    harness_authored_paths: Sequence[str] = (),
    snapshot_id: str | None = None,
) -> Path:
    """Atomically write a complete, checksummed run snapshot to ``snapshot_dir``."""
    target = Path(snapshot_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}.tmp-"))
    try:
        ws_dir = staging / _WORKSTATION_SUBDIR
        ws_dir.mkdir(parents=True, exist_ok=True)
        ws_meta: Mapping[str, Any]
        if workstation is not None:
            ws_meta = dict(workstation.snapshot(ws_dir))
        else:
            ws_meta = dict(workstation_metadata or {})

        clock_state = _snapshot_component(clock)
        created_iso = str(clock_state.get("now_iso", ""))
        normalized_actions = tuple(
            entry.to_dict() if isinstance(entry, ActionLogEntry) else _json_clone(entry)
            for entry in action_log
        )
        snap = RunSnapshot(
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            snapshot_id=snapshot_id or f"SNAP-{uuid.uuid4().hex[:12]}",
            created_sim_iso=created_iso,
            stop_reason=stop_reason,
            metadata=metadata,
            clock_state=clock_state,
            event_queue_state=_snapshot_component(event_queue),
            hook_registry_state=_snapshot_component(hook_registry),
            ledger_state=_snapshot_component(ledger),
            lab_service_state=_snapshot_component(lab_service),
            workstation_metadata=_json_clone(ws_meta),
            messages=tuple(_json_clone(m) for m in messages),
            action_log=normalized_actions,
            receipt_log=tuple(_json_clone(r) for r in receipt_log),
            standing_decision=_json_clone(standing_decision) if standing_decision is not None else None,
            standing_predictor=_json_clone(standing_predictor) if standing_predictor is not None else None,
            self_forecast=_json_clone(self_forecast) if self_forecast is not None else None,
            requests_used=int(requests_used),
            compaction_count=int(compaction_count),
            last_receipt_prompt_tokens=last_receipt_prompt_tokens,
            turns_completed=int(turns_completed),
            background_jobs={
                str(k): _json_clone(v) for k, v in (background_jobs or {}).items()
            },
            bg_job_counter=int(bg_job_counter),
            spill_counter=int(spill_counter),
            declared_finish=bool(declared_finish),
            tier_revision=str(
                tier_revision
                if tier_revision is not None
                else (getattr(metadata, "tier_revision", None) or TIER_REVISION)
            ),
            world_physics_sha256=(
                str(world_physics_sha256)
                if world_physics_sha256 is not None
                else (getattr(metadata, "world_physics_sha256", None) or None)
            ),
            seed_pool=(
                str(seed_pool)
                if seed_pool is not None
                else (getattr(metadata, "seed_pool", None) or None)
            ),
            final_window_completed=bool(final_window_completed),
            self_forecast_completed=bool(self_forecast_completed),
            harness_authored_paths=tuple(str(p) for p in harness_authored_paths),
        )

        manifest_bytes = json.dumps(
            snap.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8")
        manifest_path = staging / _MANIFEST_FILENAME
        with manifest_path.open("wb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        digest = hashlib.sha256(manifest_bytes).hexdigest()
        checksum_path = staging / _CHECKSUM_FILENAME
        with checksum_path.open("w", encoding="utf-8") as handle:
            handle.write(f"{digest}  {_MANIFEST_FILENAME}\n")
            handle.flush()
            os.fsync(handle.fileno())

        _fsync_dir(staging)
        _atomic_swap_directory(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def _try_restore_ledger(
    ledger_state: Mapping[str, Any],
    clock: SimulatedClock,
    ledger_loader: Callable[[Mapping[str, Any], SimulatedClock], Any] | None,
) -> Any:
    if ledger_loader is not None:
        return ledger_loader(ledger_state, clock)
    try:
        from .ledger import ProjectLedger  # type: ignore[import-not-found]
    except ImportError:
        return dict(ledger_state)
    if hasattr(ProjectLedger, "from_snapshot"):
        try:
            return ProjectLedger.from_snapshot(ledger_state)
        except TypeError:
            return ProjectLedger.from_snapshot(ledger_state, clock=clock)
    return dict(ledger_state)


def _try_restore_lab_service(
    lab_state: Mapping[str, Any],
    clock: SimulatedClock,
    event_queue: EventQueue,
    hook_registry: HookRegistry,
    ledger: Any,
    lab_service_loader: Callable[[Mapping[str, Any], SimulatedClock, EventQueue, HookRegistry, Any], Any] | None,
    *,
    world_plugin: WorldPlugin | None = None,
    world: Any | None = None,
) -> Any:
    if lab_service_loader is not None:
        return lab_service_loader(lab_state, clock, event_queue, hook_registry, ledger)
    try:
        from .lab_service import LabService  # type: ignore[import-not-found]
    except ImportError:
        return dict(lab_state)
    if (
        hasattr(LabService, "from_snapshot")
        and world_plugin is not None
        and isinstance(lab_state, Mapping)
        and "world_id" in lab_state
        and "clock" in lab_state
    ):
        return LabService.from_snapshot(
            lab_state,
            world_plugin=world_plugin,
            world=world,
            ledger=ledger,
        )
    return dict(lab_state)


def load_snapshot(
    snapshot_dir: Path | str,
    *,
    workstation: Any | None = None,
    ledger_loader: Callable[[Mapping[str, Any], SimulatedClock], Any] | None = None,
    lab_service_loader: Callable[[Mapping[str, Any], SimulatedClock, EventQueue, HookRegistry, Any], Any] | None = None,
    world_plugin: WorldPlugin | None = None,
    world: Any | None = None,
) -> LoadedSnapshot:
    """Verify integrity and restore a full run snapshot from ``snapshot_dir``."""
    root = Path(snapshot_dir).expanduser().resolve()
    manifest_path = root / _MANIFEST_FILENAME
    checksum_path = root / _CHECKSUM_FILENAME
    if not manifest_path.is_file():
        raise SnapshotError(f"missing snapshot manifest at {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    if not checksum_path.is_file():
        raise SnapshotError(f"missing snapshot checksum at {checksum_path}")
    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(manifest_bytes).hexdigest()
    if expected != actual:
        raise SnapshotError(
            f"snapshot checksum mismatch at {root}: expected {expected}, got {actual}"
        )
    try:
        raw = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"corrupt snapshot manifest at {manifest_path}: {exc}") from exc

    snap = RunSnapshot.from_dict(raw)
    clock = SimulatedClock.from_snapshot(dict(snap.clock_state))
    event_queue = EventQueue.from_snapshot(snap.event_queue_state)
    hook_registry = HookRegistry.from_snapshot(snap.hook_registry_state)
    ws_dir = root / _WORKSTATION_SUBDIR
    if workstation is not None:
        workstation.restore(ws_dir, snap.workstation_metadata)
    ledger = _try_restore_ledger(snap.ledger_state, clock, ledger_loader)
    lab_service = _try_restore_lab_service(
        snap.lab_service_state,
        clock,
        event_queue,
        hook_registry,
        ledger,
        lab_service_loader,
        world_plugin=world_plugin,
        world=world,
    )
    if hasattr(lab_service, "clock") and hasattr(lab_service, "event_queue") and hasattr(lab_service, "hook_registry"):
        clock = lab_service.clock
        event_queue = lab_service.event_queue
        hook_registry = lab_service.hook_registry
    return LoadedSnapshot(
        snapshot=snap,
        clock=clock,
        event_queue=event_queue,
        hook_registry=hook_registry,
        ledger=ledger,
        lab_service=lab_service,
        workstation_dir=ws_dir,
    )


class _ReplayWorkstation:
    """Deterministic workstation shim backed by recorded outputs and durations."""

    def __init__(self, initial_files: Mapping[str, str] | None = None) -> None:
        self._files: dict[str, str] = dict(initial_files or {})
        self._notepad_dir = Path("/tmp/replay_notepad")
        self._next_exec: WorkstationExecResult | None = None
        self._next_bg_job: Mapping[str, Any] | None = None
        self._last_sleep_charged_seconds: float = 0.0
        self._frozen = True

    @property
    def backend_kind(self) -> str:
        return "replay"

    @property
    def notepad_dir(self) -> Path:
        return self._notepad_dir

    @property
    def last_sleep_charged_seconds(self) -> float:
        return self._last_sleep_charged_seconds

    def queue_recorded_exec(
        self,
        recorded: Mapping[str, Any] | None,
        *,
        sleep_charged_seconds: float = 0.0,
    ) -> None:
        if recorded is None:
            self._next_exec = None
            self._next_bg_job = None
            return
        if "exit_code" in recorded or "raw_wall_seconds" in recorded:
            sleep_val = float(recorded.get("sleep_charged_seconds", sleep_charged_seconds) or 0.0)
            self._next_exec = WorkstationExecResult(
                exit_code=int(recorded.get("exit_code", 0)),
                stdout=str(recorded.get("stdout", "")),
                stderr=str(recorded.get("stderr", "")),
                raw_wall_seconds=float(recorded.get("raw_wall_seconds", 0.0)),
                charged_minutes=int(recorded.get("charged_minutes", 0)),
                timed_out_idle=bool(recorded.get("timed_out_idle", False)),
                spilled_output_path=(
                    str(recorded["spilled_output_path"])
                    if recorded.get("spilled_output_path") is not None
                    else None
                ),
                sleep_charged_seconds=sleep_val,
            )
        if "job_id" in recorded or "core_hours_charged" in recorded:
            self._next_bg_job = dict(recorded)

    def apply_fs_writes(self, fs_writes: Mapping[str, str]) -> None:
        for path, content in fs_writes.items():
            self._files[str(path)] = str(content)

    def start(self, *, sim_now_iso: str, boot_iso: str, lab_order_filename: str, lab_order_text: str) -> None:
        self._files[lab_order_filename] = lab_order_text

    def step_clock(
        self,
        sim_now_iso: str,
        uptime_seconds: float,
        *,
        shift_remaining_seconds: float | None = None,
    ) -> None:
        return None

    def freeze(self) -> None:
        self._frozen = True

    def thaw(self) -> None:
        self._frozen = False

    def exec(self, command: str, *, idle_timeout_seconds: float = 60.0) -> WorkstationExecResult:
        if self._next_exec is None:
            raise ReplayMismatchError(f"missing recorded workstation exec result for {command!r}")
        res = self._next_exec
        self._next_exec = None
        self._last_sleep_charged_seconds = float(res.sleep_charged_seconds)
        return res

    def submit_background_job(
        self,
        *,
        job_id: str,
        command: str,
        snapshot_files: Sequence[str],
        sim_now_iso: str,
    ) -> Mapping[str, Any]:
        if self._next_bg_job is None:
            raise ReplayMismatchError(f"missing recorded background job result for {command!r}")
        rec = dict(self._next_bg_job)
        self._next_bg_job = None
        return rec

    def read_file(self, path: str) -> str:
        if path not in self._files:
            raise FileNotFoundError(path)
        return self._files[path]

    def write_file(self, path: str, content: str, *, sim_ns: int | None = None) -> None:
        self._files[path] = content

    def edit_file(self, path: str, target: str, replacement: str, *, sim_ns: int | None = None) -> None:
        if path not in self._files:
            raise FileNotFoundError(path)
        if target not in self._files[path]:
            raise ValueError(f"target not found in {path}")
        self._files[path] = self._files[path].replace(target, replacement, 1)

    def delete_file(self, path: str) -> None:
        if path not in self._files:
            raise FileNotFoundError(path)
        del self._files[path]

    def list_files(self, root: str = ".") -> tuple[str, ...]:
        return tuple(sorted(self._files))

    def restamp_mtimes(self, sim_ns: int) -> None:
        return None

    def snapshot(self, dest_dir: Path) -> Mapping[str, Any]:
        return {"files": dict(self._files)}

    def restore(self, snapshot_dir: Path, metadata: Mapping[str, Any]) -> None:
        self._files = dict(metadata.get("files", {}))

    def stop(self) -> None:
        return None


def replay_action_log(
    action_log: Sequence[ActionLogEntry | Mapping[str, Any]],
    *,
    world_plugin: WorldPlugin,
    metadata: RunMetadata,
    ledger_factory: Callable[[WorldPlugin, Any, SimulatedClock], Any] | None = None,
    lab_service_factory: Callable[[WorldPlugin, Any, int, SimulatedClock, EventQueue, HookRegistry, Any], Any] | None = None,
    predictor_validator: Any | None = None,
    lab_order_filename: str = "work_order.md",
    strict: bool = True,
) -> ReplayReport:
    """Deterministically replay a recorded action log per SPEC-v2 §4(a).

    Replays with recorded foreground compute durations and workstation outputs,
    re-executing lab operations, simulated clock, event queue, hook registry,
    ledger, and harness formatting live, then verifying byte-identical equality
    across lab responses, simulated clock, ledger, and harness text.
    """
    from .runtime import WorkcellRuntime  # lazy to avoid module-import cycle

    entries = [
        entry if isinstance(entry, ActionLogEntry) else ActionLogEntry.from_dict(entry)
        for entry in action_log
    ]
    world = world_plugin.generate_world(metadata.run_seed, metadata.tier_id)
    tier_spec = dict(world_plugin.tier_spec(metadata.tier_id))
    start_iso = str(tier_spec["start_iso"])
    deadline_days = int(tier_spec["deadline_days"])
    hours_allocated = float(tier_spec["hours_allocated"])

    from datetime import datetime, timedelta

    start_dt = datetime.fromisoformat(start_iso)
    deadline_iso = (
        str(tier_spec["deadline_iso"])
        if "deadline_iso" in tier_spec
        else (start_dt + timedelta(days=deadline_days)).isoformat()
    )
    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=world_plugin.site_timezone,
        hours_allocated=hours_allocated,
        **resolve_clock_timing(tier_spec),
    )
    event_queue = EventQueue(run_seed=metadata.run_seed)
    hook_registry = HookRegistry()

    if ledger_factory is not None:
        ledger = ledger_factory(world_plugin, tier_spec, clock)
    else:
        from .ledger import ProjectLedger  # type: ignore[import-not-found]

        ledger = ProjectLedger.from_tier_spec(tier_spec)

    if lab_service_factory is not None:
        lab_service = lab_service_factory(
            world_plugin, world, metadata.run_seed, clock, event_queue, hook_registry, ledger
        )
    else:
        from .lab_service import LabService  # type: ignore[import-not-found]

        lab_service = LabService(
            world_plugin=world_plugin,
            world=world,
            run_seed=metadata.run_seed,
            tier_id=metadata.tier_id,
            clock=clock,
            event_queue=event_queue,
            hook_registry=hook_registry,
            ledger=ledger,
        )

    meta_order_filename: str | None = None
    if isinstance(metadata.model_profile, Mapping):
        raw_meta_fname = metadata.model_profile.get("lab_order_filename")
        if isinstance(raw_meta_fname, str) and raw_meta_fname.strip():
            meta_order_filename = raw_meta_fname.strip()
    if meta_order_filename is None:
        raw_attr = getattr(metadata, "lab_order_filename", None)
        if isinstance(raw_attr, str) and raw_attr.strip():
            meta_order_filename = raw_attr.strip()
    resolved_order_filename = (
        meta_order_filename
        if (
            lab_order_filename is None
            or (lab_order_filename == "work_order.md" and meta_order_filename == "SYSTEM_PROMPT.md")
        )
        else lab_order_filename
    ) or "work_order.md"

    order_text = world_plugin.lab_order_text(world, metadata.tier_id)
    replay_ws = _ReplayWorkstation({resolved_order_filename: order_text})
    ledger_snap = _snapshot_component(ledger)
    raw_allowance = ledger_snap.get("request_allowance")
    replay_request_allowance = int(raw_allowance) if raw_allowance is not None else None
    with tempfile.TemporaryDirectory(prefix="workcell_replay_") as tmp_dir:
        runtime = WorkcellRuntime(
            world_plugin=world_plugin,
            world=world,
            metadata=metadata,
            clock=clock,
            event_queue=event_queue,
            hook_registry=hook_registry,
            ledger=ledger,
            lab_service=lab_service,
            workstation=replay_ws,
            client=None,
            model="replay",
            harness_dir=Path(tmp_dir),
            lab_order_filename=resolved_order_filename,
            request_allowance=replay_request_allowance,
            predictor_validator=predictor_validator,
        )

        mismatches: list[str] = []
        lab_responses: list[Mapping[str, Any]] = []
        harness_texts: list[str] = []
        steps_verified = 0

        for entry in entries:
            if entry.kind == "turn_start":
                used_tools = bool(entry.used_tools)
                runtime.begin_replay_turn(used_tools=used_tools)
                if entry.fs_writes:
                    replay_ws.apply_fs_writes(entry.fs_writes)
                steps_verified += 1
            elif entry.kind in {"tool_call", "final_window_tool"}:
                assert entry.tool_name is not None
                replay_ws.queue_recorded_exec(
                    entry.recorded_exec,
                    sleep_charged_seconds=entry.sleep_charged_seconds,
                )
                is_final = entry.kind == "final_window_tool"
                # If a predictor validation occurred in live run, supply recorded validation
                # when no custom validator is supplied.
                if (
                    entry.tool_name in {"validate_predictor", "submit_predictor"}
                    and entry.recorded_exec is not None
                ):
                    runtime.queue_replay_predictor_result(entry.recorded_exec)
                reply_dict, harness_text = runtime.execute_tool_for_replay(
                    entry.tool_name,
                    entry.arguments,
                    final_window=is_final,
                    malformed_error=entry.malformed_error,
                )
                if entry.fs_writes:
                    replay_ws.apply_fs_writes(entry.fs_writes)
                harness_texts.append(harness_text)
                if entry.tool_name in {"place_order", "poll_order", "list_orders"}:
                    lab_responses.append(reply_dict)
                    if entry.expected_lab_response is not None:
                        actual_json = canonical_json(reply_dict)
                        expected_json = canonical_json(entry.expected_lab_response)
                        if actual_json != expected_json:
                            mismatches.append(
                                f"seq={entry.seq} lab response mismatch for {entry.tool_name}: "
                                f"{actual_json} != {expected_json}"
                            )
                if entry.expected_harness_text is not None and harness_text != entry.expected_harness_text:
                    mismatches.append(
                        f"seq={entry.seq} harness text mismatch for {entry.tool_name}"
                    )
                steps_verified += 1
            elif entry.kind == "empty_turn":
                harness_text = runtime.execute_empty_turn_for_replay()
                harness_texts.append(harness_text)
                if entry.expected_harness_text is not None and harness_text != entry.expected_harness_text:
                    mismatches.append(f"seq={entry.seq} empty_turn harness text mismatch")
                steps_verified += 1
            else:
                steps_verified += 1

            if entry.expected_sim_time_iso is not None and clock.now_iso != entry.expected_sim_time_iso:
                mismatches.append(
                    f"seq={entry.seq} sim_time mismatch: {clock.now_iso} != {entry.expected_sim_time_iso}"
                )
            if entry.expected_ledger is not None:
                actual_ledger = canonical_json(_snapshot_component(ledger))
                expected_ledger = canonical_json(entry.expected_ledger)
                if actual_ledger != expected_ledger:
                    mismatches.append(
                        f"seq={entry.seq} ledger mismatch: {actual_ledger} != {expected_ledger}"
                    )

        report = ReplayReport(
            ok=not mismatches,
            steps_verified=steps_verified,
            mismatches=tuple(mismatches),
            final_clock_state=clock.snapshot_state(),
            final_ledger_state=_snapshot_component(ledger),
            lab_responses=tuple(lab_responses),
            harness_texts=tuple(harness_texts),
        )
        if strict and not report.ok:
            raise ReplayMismatchError("; ".join(report.mismatches))
        return report
