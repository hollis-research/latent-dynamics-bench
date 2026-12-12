"""Sequential, resumable orchestration across local LM Studio chat models."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, Mapping, Sequence

from organon.baselines import run_random_experimenter_baseline
from organon.campaign import condition_metadata, run_model_campaign
from organon.config import OrganonConfig, load_config
from organon.labos import LMStudioClient
from organon.lmstudio_runtime import LMStudioRuntime
from organon.throughput import benchmark_throughput


SCHEMA_VERSION = "organon.model-suite.v1"
REPORT_FILENAME = "suite-report.json"
SUITE_LOCK_FILENAME = ".suite.lock"
BASELINE_CAMPAIGN_ID = "baseline"
DEFAULT_TTL_SECONDS = 3_600
MIN_PER_STREAM_THROUGHPUT_RATIO = 0.70
_TERMINAL_STATUSES = frozenset({"completed", "failed"})


@dataclass(frozen=True)
class ModelSuiteResult:
    """Final suite report and its durable filesystem location."""

    report_path: Path
    report: Mapping[str, Any]

    @property
    def failed(self) -> int:
        return int(self.report["summary"]["failed"])

    @property
    def completed(self) -> int:
        return int(self.report["summary"]["completed"])


@contextmanager
def _suite_lock(output_root: Path) -> Iterator[None]:
    """Prevent two processes from owning one resumable suite directory."""

    lock_path = output_root / SUITE_LOCK_FILENAME
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"an ORGANON suite is already running for {output_root}"
            ) from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"pid={os.getpid()}\n")
            handle.flush()
            os.fsync(handle.fileno())
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return (normalized or "model")[:64]


def _identifier(
    output_root: Path,
    *,
    config_digest: str,
    universe_seed: int,
    position: int,
    model_key: str,
) -> str:
    payload = (
        f"{output_root}:{config_digest}:{universe_seed}:{position}:{model_key}"
    ).encode("utf-8")
    return f"organon-suite-{position:03d}-{hashlib.sha256(payload).hexdigest()[:16]}"


def _campaign_id(position: int, model_key: str) -> str:
    digest = hashlib.sha256(model_key.encode("utf-8")).hexdigest()[:10]
    return f"model-{position:03d}-{_slug(model_key)}-{digest}"


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> Path:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def _load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"suite report is not valid JSON: {path}") from exc
    if not isinstance(report, dict):
        raise ValueError(f"suite report must contain a JSON object: {path}")
    return report


def _queue_for_models(
    runtime: LMStudioRuntime,
    inventory: list[dict[str, Any]],
    model_keys: Sequence[str] | None,
) -> list[dict[str, Any]]:
    planned = runtime.sequential_chat_queue(models=inventory)
    by_key: dict[str, dict[str, Any]] = {}
    for item in planned:
        key = item.get("model_key")
        if not isinstance(key, str) or not key:
            raise ValueError("LM Studio queue entry is missing model_key")
        if key in by_key:
            raise ValueError(f"LM Studio inventory contains duplicate model key {key!r}")
        by_key[key] = dict(item)

    if model_keys is None:
        selected = [item["model_key"] for item in planned]
    else:
        if isinstance(model_keys, (str, bytes)):
            raise TypeError("model_keys must be a sequence of model key strings")
        selected = list(model_keys)
        if any(not isinstance(key, str) or not key.strip() for key in selected):
            raise ValueError("model_keys must contain non-empty strings")
        selected = [key.strip() for key in selected]
        if len(set(selected)) != len(selected):
            raise ValueError("model_keys must not contain duplicates")
        unavailable = [key for key in selected if key not in by_key]
        if unavailable:
            rendered = ", ".join(repr(key) for key in unavailable)
            raise ValueError(f"models are missing or not chat-capable: {rendered}")

    if not selected:
        raise ValueError("no chat-capable LM Studio models were selected")

    queue: list[dict[str, Any]] = []
    for position, key in enumerate(selected, start=1):
        entry = dict(by_key[key])
        entry["position"] = position
        queue.append(entry)
    return queue


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    baseline_status = report["baseline"]["status"]
    model_statuses = [entry["status"] for entry in report["models"]]
    models_completed = model_statuses.count("completed")
    models_failed = model_statuses.count("failed")
    models_pending = len(model_statuses) - models_completed - models_failed
    baseline_completed = int(baseline_status == "completed")
    baseline_failed = int(baseline_status == "failed")
    return {
        "baseline_status": baseline_status,
        "models_total": len(model_statuses),
        "models_completed": models_completed,
        "models_failed": models_failed,
        "models_pending": models_pending,
        "completed": baseline_completed + models_completed,
        "failed": baseline_failed + models_failed,
        "pending": int(baseline_status not in _TERMINAL_STATUSES) + models_pending,
    }


def _checkpoint(report: dict[str, Any], report_path: Path) -> None:
    report["updated_at"] = _utc_now()
    report["summary"] = _summary(report)
    _atomic_write_json(report, report_path)


def _new_report(
    *,
    output_root: Path,
    inventory: list[dict[str, Any]],
    queue: list[dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    baseline_scorecard = output_root / BASELINE_CAMPAIGN_ID / "scorecard.json"
    model_entries: list[dict[str, Any]] = []
    for item in queue:
        position = int(item["position"])
        model_key = str(item["model_key"])
        identifier = _identifier(
            output_root,
            config_digest=plan["config_digest"],
            universe_seed=plan["universe_seed"],
            position=position,
            model_key=model_key,
        )
        campaign_id = _campaign_id(position, model_key)
        throughput_path = output_root / "throughput" / f"{campaign_id}.json"
        scorecard_path = output_root / campaign_id / "scorecard.json"
        model_entries.append(
            {
                "position": position,
                "model_key": model_key,
                "identifier": identifier,
                "campaign_id": campaign_id,
                "status": "pending",
                "phase": "pending",
                "load": {
                    "status": "pending",
                    "requested": {
                        "context_length": plan["context_length"],
                        "parallel": plan["parallel"],
                        "ttl_seconds": plan["ttl_seconds"],
                    },
                    "telemetry": None,
                    "error": None,
                },
                "throughput": {
                    "status": "pending",
                    "concurrency_levels": [],
                    "report_path": str(throughput_path),
                    "request_errors": None,
                    "runs": [],
                    "error": None,
                },
                "campaign": {
                    "status": "pending",
                    "campaign_id": campaign_id,
                    "concurrency": {
                        "loaded": None,
                        "selected": None,
                        "minimum_per_stream_ratio": MIN_PER_STREAM_THROUGHPUT_RATIO,
                    },
                    "scorecard_path": str(scorecard_path),
                    "scorecard_status": None,
                    "scorecard": None,
                    "error": None,
                },
                "unload": {
                    "status": "pending",
                    "identifier": identifier,
                    "unloaded": None,
                    "error": None,
                },
                "errors": [],
            }
        )

    started_at = _utc_now()
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "started_at": started_at,
        "updated_at": started_at,
        "completed_at": None,
        "plan": plan,
        "inventory": inventory,
        "queue": queue,
        "baseline": {
            "status": "pending",
            "campaign_id": BASELINE_CAMPAIGN_ID,
            "scorecard_path": str(baseline_scorecard),
            "scorecard": None,
            "ledger_verified": None,
            "experiment_count": None,
            "instrument_count": None,
            "error": None,
        },
        "models": model_entries,
        "summary": {},
    }
    report["summary"] = _summary(report)
    return report


def _validate_resumed_report(
    report: dict[str, Any],
    *,
    plan: dict[str, Any],
) -> None:
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("existing suite report has an incompatible schema version")
    if report.get("plan") != plan:
        raise ValueError("existing suite report does not match the requested plan")
    baseline = report.get("baseline")
    models = report.get("models")
    if not isinstance(baseline, dict) or not isinstance(models, list):
        raise ValueError("existing suite report is missing baseline or model state")
    expected_keys = plan["model_keys"]
    observed_keys = [
        item.get("model_key") if isinstance(item, dict) else None for item in models
    ]
    if observed_keys != expected_keys:
        raise ValueError("existing suite report model state does not match its plan")


def _record_model_error(
    entry: dict[str, Any],
    *,
    phase: str,
    message: str,
) -> None:
    entry["errors"].append({"phase": phase, "error": message})


def _throughput_run_summaries(report: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("throughput report is missing its runs list")
    summaries: list[dict[str, Any]] = []
    request_errors = 0
    for run in runs:
        if not isinstance(run, Mapping):
            raise ValueError("throughput report contains a non-object run")
        errors = run.get("errors")
        if isinstance(errors, bool) or not isinstance(errors, int) or errors < 0:
            raise ValueError("throughput report run has an invalid errors count")
        request_errors += errors
        summaries.append(
            {
                key: run.get(key)
                for key in (
                    "concurrency",
                    "repeat",
                    "successes",
                    "errors",
                    "wall_time_seconds",
                    "completion_tokens",
                    "aggregate_completion_tokens_per_second",
                )
            }
        )
    return summaries, request_errors


def _latency_efficient_concurrency(
    runs: Sequence[Mapping[str, Any]],
    *,
    minimum_per_stream_ratio: float = MIN_PER_STREAM_THROUGHPUT_RATIO,
) -> int:
    """Choose the widest batch that preserves responsive individual streams."""

    if not 0.0 < minimum_per_stream_ratio <= 1.0:
        raise ValueError("minimum_per_stream_ratio must be in (0, 1]")
    valid: list[tuple[int, float]] = []
    for run in runs:
        concurrency = run.get("concurrency")
        successes = run.get("successes")
        errors = run.get("errors")
        aggregate = run.get("aggregate_completion_tokens_per_second")
        if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or concurrency <= 0
            or isinstance(successes, bool)
            or not isinstance(successes, int)
            or successes != concurrency
            or errors != 0
            or isinstance(aggregate, bool)
            or not isinstance(aggregate, (int, float))
            or not math.isfinite(float(aggregate))
            or float(aggregate) <= 0.0
        ):
            continue
        valid.append((concurrency, float(aggregate)))
    baseline = next(
        (aggregate for concurrency, aggregate in valid if concurrency == 1),
        None,
    )
    if baseline is None:
        raise ValueError(
            "throughput runs are missing a successful concurrency-1 baseline"
        )
    selected = 1
    for concurrency, aggregate in sorted(valid):
        per_stream_ratio = (aggregate / concurrency) / baseline
        if aggregate >= baseline and per_stream_ratio >= minimum_per_stream_ratio:
            selected = concurrency
    return selected


def _run_baseline_phase(
    report: dict[str, Any],
    report_path: Path,
    output_root: Path,
    *,
    config: OrganonConfig,
    universe_seed: int,
) -> None:
    baseline = report["baseline"]
    if baseline["status"] in _TERMINAL_STATUSES:
        return
    if baseline["status"] != "pending":
        baseline["status"] = "failed"
        baseline["error"] = "interrupted non-terminal baseline phase found on resume"
        _checkpoint(report, report_path)
        return

    baseline["status"] = "running"
    _checkpoint(report, report_path)
    try:
        result = run_random_experimenter_baseline(
            output_root,
            campaign_id=BASELINE_CAMPAIGN_ID,
            config=config,
            universe_seed=universe_seed,
        )
        scorecard = result.scorecard.to_dict()
        status = str(result.scorecard.status)
        baseline.update(
            {
                "status": "completed" if status == "completed" else "failed",
                "scorecard_path": str(result.artifacts.scorecard),
                "scorecard": scorecard,
                "ledger_verified": bool(result.ledger_verification.valid),
                "experiment_count": int(result.experiment_count),
                "instrument_count": int(result.instrument_count),
                "error": (
                    None
                    if status == "completed"
                    else result.scorecard.abort_reason or f"baseline ended with {status!r}"
                ),
            }
        )
    except KeyboardInterrupt as exc:
        baseline["status"] = "failed"
        baseline["error"] = _error(exc)
        report["status"] = "aborted"
        _checkpoint(report, report_path)
        raise
    except Exception as exc:
        baseline["status"] = "failed"
        baseline["error"] = _error(exc)
    _checkpoint(report, report_path)


def _run_model_phase(
    entry: dict[str, Any],
    report: dict[str, Any],
    report_path: Path,
    output_root: Path,
    runtime: LMStudioRuntime,
    *,
    config: OrganonConfig,
    universe_seed: int,
    parallel: int,
    context_length: int,
    ttl_seconds: int,
    max_rounds: int | None,
    throughput_tokens: int,
    mode: str,
) -> None:
    model_key = str(entry["model_key"])
    identifier = str(entry["identifier"])
    managed = False
    active_section = "load"

    entry["status"] = "running"
    entry["phase"] = "loading"
    entry["load"]["status"] = "running"
    _checkpoint(report, report_path)
    try:
        load_telemetry = runtime.load_model(
            model_key,
            identifier=identifier,
            context_length=context_length,
            parallel=parallel,
            ttl_seconds=ttl_seconds,
        )
        managed = True
        if not isinstance(load_telemetry, Mapping):
            raise TypeError("LM Studio load telemetry must be an object")
        load_telemetry = dict(load_telemetry)
        if load_telemetry.get("identifier") != identifier:
            raise RuntimeError("LM Studio load telemetry returned the wrong identifier")
        actual_parallel = _positive_int(
            load_telemetry.get("parallel"), "loaded parallel"
        )
        _positive_int(
            load_telemetry.get("context_length"), "loaded context_length"
        )
        entry["load"].update(
            {
                "status": "completed",
                "telemetry": load_telemetry,
                "error": None,
            }
        )
        entry["phase"] = "loaded"
        _checkpoint(report, report_path)

        active_section = "throughput"
        levels = list(range(1, actual_parallel + 1))
        entry["phase"] = "throughput"
        entry["throughput"].update(
            {
                "status": "running",
                "concurrency_levels": levels,
                "error": None,
            }
        )
        _checkpoint(report, report_path)
        throughput_report = benchmark_throughput(
            identifier,
            base_url=config.model.base_url,
            concurrency_levels=levels,
            sampling=config.model.work_sampling,
            max_tokens=throughput_tokens,
            repeats=1,
            timeout=config.model.timeout_seconds,
            output_path=entry["throughput"]["report_path"],
        )
        summaries, request_errors = _throughput_run_summaries(throughput_report)
        campaign_concurrency = _latency_efficient_concurrency(summaries)
        entry["throughput"].update(
            {
                "status": (
                    "completed" if request_errors == 0 else "completed_with_errors"
                ),
                "request_errors": request_errors,
                "runs": summaries,
            }
        )
        if request_errors:
            _record_model_error(
                entry,
                phase="throughput",
                message=f"{request_errors} throughput requests failed",
            )
        _checkpoint(report, report_path)

        active_section = "campaign"
        entry["phase"] = "campaign"
        entry["campaign"]["status"] = "running"
        entry["campaign"].setdefault(
            "concurrency",
            {
                "loaded": None,
                "selected": None,
                "minimum_per_stream_ratio": MIN_PER_STREAM_THROUGHPUT_RATIO,
            },
        ).update(
            {
                "loaded": actual_parallel,
                "selected": campaign_concurrency,
            }
        )
        _checkpoint(report, report_path)
        client = LMStudioClient(
            base_url=config.model.base_url,
            timeout=config.model.timeout_seconds,
            max_retries=config.model.retries,
            fallback_context_length=config.model.working_context_tokens,
        generation_tokens_per_second=config.model.generation_tokens_per_second,
        prefill_tokens_per_second=config.model.prefill_tokens_per_second,
        )
        campaign_result = run_model_campaign(
            output_root,
            model=identifier,
            campaign_id=entry["campaign_id"],
            config=config,
            universe_seed=universe_seed,
            client=client,
            max_rounds=max_rounds,
            max_concurrent_requests=campaign_concurrency,
            mode=mode,
            baseline_checkpoints=report["baseline"]["scorecard"]["checkpoints"],
        )
        scorecard_status = str(campaign_result.scorecard.status)
        campaign_error = (
            None
            if scorecard_status == "completed"
            else campaign_result.scorecard.abort_reason
            or f"campaign ended with {scorecard_status!r}"
        )
        entry["campaign"].update(
            {
                "status": (
                    "completed" if scorecard_status == "completed" else "failed"
                ),
                "scorecard_path": str(campaign_result.artifacts.scorecard),
                "scorecard_status": scorecard_status,
                "scorecard": campaign_result.scorecard.to_dict(),
                "ledger_verified": bool(
                    campaign_result.ledger_verification.valid
                ),
                "error": campaign_error,
            }
        )
        if campaign_error is not None:
            _record_model_error(
                entry,
                phase="campaign",
                message=campaign_error,
            )
        _checkpoint(report, report_path)
    except KeyboardInterrupt as exc:
        message = _error(exc)
        entry[active_section]["status"] = "failed"
        entry[active_section]["error"] = message
        _record_model_error(entry, phase=active_section, message=message)
        report["status"] = "aborted"
        _checkpoint(report, report_path)
        raise
    except Exception as exc:
        message = _error(exc)
        entry[active_section]["status"] = "failed"
        entry[active_section]["error"] = message
        _record_model_error(entry, phase=active_section, message=message)
        _checkpoint(report, report_path)
    finally:
        entry["phase"] = "unload"
        if managed:
            entry["unload"]["status"] = "running"
            _checkpoint(report, report_path)
            try:
                unloaded = runtime.unload_model(identifier)
                entry["unload"].update(
                    {
                        "status": "completed",
                        "unloaded": bool(unloaded),
                        "error": None,
                    }
                )
            except Exception as exc:
                message = _error(exc)
                entry["unload"].update(
                    {
                        "status": "failed",
                        "unloaded": None,
                        "error": message,
                    }
                )
                _record_model_error(entry, phase="unload", message=message)
        else:
            entry["unload"].update(
                {
                    "status": "not_loaded",
                    "unloaded": None,
                    "error": None,
                }
            )

        entry["status"] = "completed" if not entry["errors"] else "failed"
        entry["phase"] = "finished"
        _checkpoint(report, report_path)


def _run_model_suite_locked(
    output_root: Path | str,
    *,
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
    model_keys: Sequence[str] | None = None,
    parallel: int = 4,
    # How much context LM Studio is asked to *allocate* for a local model,
    # which is a hardware limit and not the benchmark's declared working
    # context (`working_context_tokens`, 128k). A local run therefore
    # usually reports `bound_by: model` on its scorecard, and that is the
    # honest reading: the ceiling came from the GPU, not from the harness.
    context_length: int = 60_000,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    max_rounds: int | None = None,
    throughput_tokens: int = 96,
    keep_going: bool = True,
    mode: str = "benchmark",
) -> ModelSuiteResult:
    """Run a baseline and every selected chat model with the suite lock held.

    A managed model instance is loaded before any request names its identifier,
    and the same exact identifier is used for throughput, the campaign, and the
    final unload. The atomic report is checkpointed around every phase. Calling
    this function again with the same output directory and plan skips terminal
    work and continues pending queue entries.
    """

    selected_config = (config or load_config()).for_mode(mode)
    if selected_config.model.transport != "lmstudio":
        raise ValueError("suite manages LM Studio loads; use smoke for a served vLLM model")
    seed = (
        selected_config.campaign.universe_seed
        if universe_seed is None
        else int(universe_seed)
    )
    if not 0 <= seed < 2**63:
        raise ValueError("universe_seed must be between zero and 2**63 - 1")
    parallel = _positive_int(parallel, "parallel")
    context_length = _positive_int(context_length, "context_length")
    ttl_seconds = _positive_int(ttl_seconds, "ttl_seconds")
    max_rounds = _optional_positive_int(max_rounds, "max_rounds")
    throughput_tokens = _positive_int(throughput_tokens, "throughput_tokens")
    if not isinstance(keep_going, bool):
        raise TypeError("keep_going must be a boolean")
    if mode not in {"benchmark", "dev"}:
        raise ValueError("mode must be 'benchmark' or 'dev'")

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / REPORT_FILENAME
    runtime = LMStudioRuntime()
    inventory = runtime.list_models()
    queue = _queue_for_models(runtime, inventory, model_keys)
    selected_keys = [str(item["model_key"]) for item in queue]
    plan: dict[str, Any] = {
        **condition_metadata(selected_config, mode),
        "config_digest": selected_config.digest,
        "universe_seed": seed,
        "model_keys": selected_keys,
        "parallel": parallel,
        "context_length": context_length,
        "ttl_seconds": ttl_seconds,
        "max_rounds": max_rounds,
        "throughput_tokens": throughput_tokens,
        "minimum_per_stream_throughput_ratio": MIN_PER_STREAM_THROUGHPUT_RATIO,
        "mode": mode,
    }

    if report_path.exists():
        report = _load_report(report_path)
        _validate_resumed_report(report, plan=plan)
        report["status"] = "running"
        report["completed_at"] = None
    else:
        report = _new_report(
            output_root=root,
            inventory=inventory,
            queue=queue,
            plan=plan,
        )
    _checkpoint(report, report_path)

    _run_baseline_phase(
        report,
        report_path,
        root,
        config=selected_config,
        universe_seed=seed,
    )
    if report["baseline"]["status"] == "failed" and not keep_going:
        report["status"] = "aborted"
    else:
        for entry in report["models"]:
            if entry["status"] in _TERMINAL_STATUSES:
                if entry["status"] == "failed" and not keep_going:
                    report["status"] = "aborted"
                    break
                continue
            if entry["status"] != "pending":
                cleanup_failed = False
                try:
                    recovered = runtime.reconcile_managed_instance(
                        str(entry["identifier"]),
                        str(entry["model_key"]),
                    )
                    entry["unload"].update(
                        {
                            "status": "completed",
                            "unloaded": recovered,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    cleanup_failed = True
                    message = _error(exc)
                    entry["unload"].update(
                        {
                            "status": "failed",
                            "unloaded": None,
                            "error": message,
                        }
                    )
                    _record_model_error(
                        entry,
                        phase="resume_cleanup",
                        message=message,
                    )
                entry["status"] = "failed"
                entry["phase"] = "finished"
                _record_model_error(
                    entry,
                    phase="resume",
                    message="interrupted non-terminal model phase found on resume",
                )
                _checkpoint(report, report_path)
                if cleanup_failed or not keep_going:
                    report["status"] = "aborted"
                    break
                continue

            _run_model_phase(
                entry,
                report,
                report_path,
                root,
                runtime,
                config=selected_config,
                universe_seed=seed,
                parallel=parallel,
                context_length=context_length,
                ttl_seconds=ttl_seconds,
                max_rounds=max_rounds,
                throughput_tokens=throughput_tokens,
                mode=mode,
            )
            if entry["status"] == "failed" and not keep_going:
                report["status"] = "aborted"
                break

    if report["status"] != "aborted":
        report["status"] = (
            "completed"
            if report["summary"]["pending"] == 0
            else "running"
        )
    report["completed_at"] = _utc_now() if report["status"] != "running" else None
    _checkpoint(report, report_path)
    return ModelSuiteResult(report_path=report_path, report=report)


def run_model_suite(
    output_root: Path | str,
    *,
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
    model_keys: Sequence[str] | None = None,
    parallel: int = 4,
    # How much context LM Studio is asked to *allocate* for a local model,
    # which is a hardware limit and not the benchmark's declared working
    # context (`working_context_tokens`, 128k). A local run therefore
    # usually reports `bound_by: model` on its scorecard, and that is the
    # honest reading: the ceiling came from the GPU, not from the harness.
    context_length: int = 60_000,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    max_rounds: int | None = None,
    throughput_tokens: int = 96,
    keep_going: bool = True,
    mode: str = "benchmark",
) -> ModelSuiteResult:
    """Run or safely resume one exclusive, sequential model suite.

    The filesystem lock prevents a resume attempt from adopting and unloading
    an instance that a still-running process owns. Operating-system lock release
    on abrupt process exit makes exact-identifier cleanup safe on the next run.
    """

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _suite_lock(root):
        return _run_model_suite_locked(
            root,
            config=config,
            universe_seed=universe_seed,
            model_keys=model_keys,
            parallel=parallel,
            context_length=context_length,
            ttl_seconds=ttl_seconds,
            max_rounds=max_rounds,
            throughput_tokens=throughput_tokens,
            keep_going=keep_going,
            mode=mode,
        )


__all__ = [
    "BASELINE_CAMPAIGN_ID",
    "DEFAULT_TTL_SECONDS",
    "ModelSuiteResult",
    "REPORT_FILENAME",
    "SCHEMA_VERSION",
    "SUITE_LOCK_FILENAME",
    "run_model_suite",
]
