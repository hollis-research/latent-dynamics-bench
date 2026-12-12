"""Structurally score-free blind-audit bundle export and validation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import re
import secrets
import shutil
from typing import Any, Iterable, Mapping

PROHIBITED_FILENAMES: frozenset[str] = frozenset(
    {
        "scorecard.json",
        "checkpoints.json",
        "standing-curve.json",
        "effort-profile.json",
        "hidden-scores.jsonl",
        "terminal.json",
        "sealed-anchor-grades.json",
    }
)

PROHIBITED_FILENAME_GLOBS: tuple[str, ...] = (
    "*_grade*",
    "*sealed*",
    "checkpoint-*.json",
    "cut-*.json",
    "standing-*.json",
    "hidden-scores*",
)

PROHIBITED_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "hidden_grades",
        "hidden_skill_raw",
        "hidden_skill",
        "final_skill",
        "skill_raw",
        "skill_primary",
        "budget_averaged_skill",
        "primary_score_value",
        "realized_final_skill",
        "a_best_plan",
        "a_purchases",
        "design_loss",
        "analysis_loss",
        "probe_scores",
    }
)

PROHIBITED_TRANSCRIPT_EVENTS: frozenset[str] = frozenset(
    {
        "self_forecast_resolved",
        "checkpoint_cut",
        "checkpoint",
        "sealed_cut",
        "sealed_grade",
        "grade",
    }
)

_PROHIBITED_EVENT_REGEX = re.compile(
    r"(?i)(?:score|grade|checkpoint|sealed|standing_curve)"
)

_PRIVATE_KEY_REGEX = re.compile(
    r"^(?:.*_)?(?:identifier_key|signing_key|authorization|api_key|access_token|build_key|signature|previous_signature)$"
    r"|^(?:episode_seed|terminal_probe_seed|world_seed)$",
    re.I,
)
_CREDENTIAL_REGEX = re.compile(
    r"(?i)\b(?:sk-or-v1-|sk-proj-|ghp_|gho_|github_pat_|AKIA)[a-z0-9_-]{12,}\b"
)

_PROSE_SCORE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "keyed_score_value",
        re.compile(
            r'(?i)["\']?\b(?:hidden_grades|hidden_skill_raw|hidden_skill|final_skill|'
            r'skill_raw|skill_primary|budget_averaged_skill|primary_score_value|'
            r'realized_final_skill|a_best_plan|a_purchases|design_loss|analysis_loss|'
            r'probe_scores|sealed_skill|terminal_skill)\b["\']?\s*(?:[:=]|\bis\b|\bwas\b)\s*\S+'
        ),
    ),
    (
        "prose_score_statement",
        re.compile(
            r"(?i)\b(?:hidden\s+grades?|sealed\s+grades?|sealed\s+scores?|final\s+skill|"
            r"budget[- ]averaged\s+skill|realized\s+final\s+skill|design\s+loss|"
            r"analysis\s+loss|probe\s+scores?|primary\s+score\s+value)\b\s*"
            r"(?:[:=]|\bis\b|\bwas\b|\bof\b)\s*[-+]?(?:\d+(?:\.\d+)?%?|\bnull\b|\bnone\b)"
        ),
    ),
    (
        "attainment_value",
        re.compile(
            r"(?i)\bA\s*\(\s*(?:best_plan|purchases|D)\s*\)\s*(?:[:=]|\bis\b|\bwas\b)\s*"
            r"[-+]?\d+(?:\.\d+)?%?"
        ),
    ),
    (
        "stripped_event_marker",
        re.compile(r"\b(?:self_forecast_resolved|checkpoint_cut)\b"),
    ),
    (
        "prohibited_artifact_reference",
        re.compile(
            r"(?i)\b(?:scorecard\.json|checkpoints\.json|standing-curve\.json|"
            r"effort-profile\.json|hidden-scores\.jsonl)\b"
        ),
    ),
    (
        "checkpoint_or_scorecard_assignment",
        re.compile(
            r"(?i)\b(?:checkpoint_scores?|checkpoint\s+scores?|standing_curve|scorecard)\b\s*[:=]\s*\S+"
        ),
    ),
)

_REASONING_FIELDS = ("reasoning", "reasoning_details", "reasoning_content")


class BlindAuditError(RuntimeError):
    """Raised when blind-audit export or validation fails a blinding invariant."""


@dataclass(frozen=True)
class BlindAuditViolation:
    kind: str
    path: str
    detail: str


@dataclass(frozen=True)
class BlindAuditReport:
    bundle_dir: str
    passed: bool
    violations: tuple[BlindAuditViolation, ...] = ()
    checked_files: tuple[str, ...] = ()
    usage_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.passed

    def __bool__(self) -> bool:
        return self.passed


def _is_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[Any]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    with tmp.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _is_prohibited_filename(name: str) -> bool:
    lower = name.lower()
    if lower in PROHIBITED_FILENAMES:
        return True
    return any(fnmatch(lower, pattern) for pattern in PROHIBITED_FILENAME_GLOBS)


def _is_prohibited_event(event_name: str) -> bool:
    if event_name in PROHIBITED_TRANSCRIPT_EVENTS:
        return True
    return bool(_PROHIBITED_EVENT_REGEX.search(event_name))


def _redact_text(text: str, secret_pattern: re.Pattern[str] | None) -> str:
    redacted = _CREDENTIAL_REGEX.sub("[redacted credential]", text)
    if secret_pattern is not None:
        redacted = secret_pattern.sub("[redacted trusted value]", redacted)
    for _label, pat in _PROSE_SCORE_PATTERNS:
        redacted = pat.sub("[redacted score-like text]", redacted)
    return redacted


def _sanitize_value(
    value: Any,
    *,
    secret_pattern: re.Pattern[str] | None = None,
    strip_score_keys: bool = True,
) -> Any:
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if _PRIVATE_KEY_REGEX.search(key_str):
                continue
            if strip_score_keys and key_lower in PROHIBITED_SCORE_KEYS:
                continue
            cleaned[key_str] = _sanitize_value(
                item,
                secret_pattern=secret_pattern,
                strip_score_keys=strip_score_keys,
            )
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_value(
                item,
                secret_pattern=secret_pattern,
                strip_score_keys=strip_score_keys,
            )
            for item in value
        ]
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(value)
            except ValueError:
                pass
            else:
                sanitized = _sanitize_value(
                    parsed,
                    secret_pattern=secret_pattern,
                    strip_score_keys=strip_score_keys,
                )
                return json.dumps(sanitized, ensure_ascii=False, allow_nan=False, sort_keys=True)
        return _redact_text(value, secret_pattern)
    if type(value) is int and secret_pattern is not None and secret_pattern.fullmatch(str(value)):
        return "[redacted trusted value]"
    return value


def _rewrite_own_data_score_reply(content: Any) -> Any:
    """Rename own-data score_predictor fields so sealed score keys never appear."""
    if not isinstance(content, str):
        return content
    try:
        parsed = json.loads(content)
    except ValueError:
        return content
    if not isinstance(parsed, dict):
        return content
    renamed = dict(parsed)
    if "skill_raw" in renamed:
        renamed["own_data_skill_raw"] = renamed.pop("skill_raw")
    if "skill_primary" in renamed:
        renamed["own_data_skill_primary"] = renamed.pop("skill_primary")
    return json.dumps(renamed, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _extract_cached_prompt_tokens(usage: Mapping[str, Any]) -> int | None:
    if "cached_prompt_tokens" in usage:
        val = usage.get("cached_prompt_tokens")
        return val if _is_int(val) else None
    if "cached_tokens" in usage:
        val = usage.get("cached_tokens")
        return val if _is_int(val) else None
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, Mapping) and "cached_tokens" in prompt_details:
        val = prompt_details.get("cached_tokens")
        return val if _is_int(val) else None
    return None


def _extract_reasoning_tokens(usage: Mapping[str, Any]) -> int | None:
    if "reasoning_tokens" in usage:
        val = usage.get("reasoning_tokens")
        return val if _is_int(val) else None
    comp_details = usage.get("completion_tokens_details")
    if isinstance(comp_details, Mapping) and "reasoning_tokens" in comp_details:
        val = comp_details.get("reasoning_tokens")
        return val if _is_int(val) else None
    return None


def _compute_cached_share(prompt_tokens: int | None, cached_prompt_tokens: int | None) -> float | None:
    if cached_prompt_tokens is None or prompt_tokens is None:
        return None
    if prompt_tokens == 0:
        return 0.0 if cached_prompt_tokens == 0 else None
    return cached_prompt_tokens / prompt_tokens


def _find_receipts_path(campaign_dir: Path) -> Path | None:
    direct = campaign_dir / "receipts.json"
    if direct.is_file():
        return direct
    if campaign_dir.name == "campaign":
        parent = campaign_dir.parent / "receipts.json"
        if parent.is_file():
            return parent
    return None


def _build_usage_telemetry(
    campaign_dir: Path,
    transcript_events: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    receipts_path = _find_receipts_path(campaign_dir)
    raw_records: list[dict[str, Any]] = []
    source = "transcript"

    if receipts_path is not None:
        loaded = _read_json(receipts_path)
        if isinstance(loaded, list):
            for row in loaded:
                if not isinstance(row, Mapping):
                    continue
                status = row.get("stream_status")
                usage = row.get("usage")
                if status in (None, "completed") and isinstance(usage, Mapping):
                    raw_records.append(
                        {
                            "timestamp": row.get("started"),
                            "request_kind": row.get("request_kind"),
                            "model_returned": row.get("model_returned") or row.get("model"),
                            "provider": row.get("provider"),
                            "usage": usage,
                        }
                    )
            if raw_records:
                source = "receipts"

    if not raw_records:
        for event in transcript_events:
            if event.get("event") != "usage":
                continue
            payload = event.get("payload")
            if not isinstance(payload, Mapping):
                continue
            raw_records.append(
                {
                    "timestamp": event.get("timestamp"),
                    "request_kind": payload.get("request_kind"),
                    "model_returned": payload.get("model_returned"),
                    "provider": payload.get("provider"),
                    "usage": payload,
                }
            )

    turns: list[dict[str, Any]] = []
    for index, entry in enumerate(raw_records, start=1):
        usage = entry["usage"]
        prompt_val = usage.get("prompt_tokens")
        prompt_tokens = prompt_val if _is_int(prompt_val) else None
        completion_val = usage.get("completion_tokens")
        completion_tokens = completion_val if _is_int(completion_val) else None
        total_val = usage.get("total_tokens")
        total_tokens = total_val if _is_int(total_val) else None
        cached_prompt_tokens = _extract_cached_prompt_tokens(usage)
        reasoning_tokens = _extract_reasoning_tokens(usage)
        cached_token_share = _compute_cached_share(prompt_tokens, cached_prompt_tokens)
        turns.append(
            {
                "turn": index,
                "timestamp": entry.get("timestamp"),
                "request_kind": entry.get("request_kind"),
                "model_returned": entry.get("model_returned"),
                "provider": entry.get("provider"),
                "prompt_tokens": prompt_tokens,
                "cached_prompt_tokens": cached_prompt_tokens,
                "cached_token_share": cached_token_share,
                "cache_split_reported": cached_prompt_tokens is not None,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_tokens": total_tokens,
            }
        )

    receipt_count = len(turns)
    receipts_without_cache_split = sum(1 for turn in turns if turn["cached_prompt_tokens"] is None)
    receipts_without_reasoning_split = sum(1 for turn in turns if turn["reasoning_tokens"] is None)

    prompt_vals = [turn["prompt_tokens"] for turn in turns if turn["prompt_tokens"] is not None]
    prompt_total = sum(prompt_vals) if prompt_vals else (0 if not turns else None)

    comp_vals = [turn["completion_tokens"] for turn in turns if turn["completion_tokens"] is not None]
    completion_total = sum(comp_vals) if comp_vals else (0 if not turns else None)

    total_vals = [turn["total_tokens"] for turn in turns if turn["total_tokens"] is not None]
    total_tokens = sum(total_vals) if total_vals else (0 if not turns else None)

    if not turns or receipts_without_cache_split > 0:
        cached_total: int | None = None
        cached_share: float | None = None
    else:
        cached_total = sum(int(turn["cached_prompt_tokens"]) for turn in turns)
        cached_share = _compute_cached_share(prompt_total, cached_total)

    if not turns or receipts_without_reasoning_split > 0:
        reasoning_total: int | None = None
    else:
        reasoning_total = sum(int(turn["reasoning_tokens"]) for turn in turns)

    usage_summary = {
        "source": source,
        "receipt_count": receipt_count,
        "prompt_tokens": prompt_total,
        "cached_prompt_tokens": cached_total,
        "cached_token_share": cached_share,
        "receipts_without_cache_split": receipts_without_cache_split,
        "completion_tokens": completion_total,
        "reasoning_tokens": reasoning_total,
        "receipts_without_reasoning_split": receipts_without_reasoning_split,
        "total_tokens": total_tokens,
        "turns": turns,
    }
    turn_manifest = {
        "source": source,
        "receipt_count": receipt_count,
        "turns": turns,
    }
    return usage_summary, turn_manifest


def _copy_safe_workspace(
    src_workspace: Path,
    dst_workspace: Path,
    *,
    secret_pattern: re.Pattern[str] | None,
) -> None:
    if not src_workspace.is_dir():
        return
    for root, dirs, files in os.walk(src_workspace):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_workspace)
        # Skip harness-authored checkpoint_snapshots so legacy v0.1 score snapshots cannot leak.
        if "checkpoint_snapshots" in dirs:
            dirs.remove("checkpoint_snapshots")
        target_dir = dst_workspace / rel_root
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in sorted(files):
            if _is_prohibited_filename(filename):
                continue
            src_file = root_path / filename
            dst_file = target_dir / filename
            suffix = src_file.suffix.lower()
            if suffix == ".json":
                try:
                    data = _read_json(src_file)
                except ValueError:
                    continue
                _write_json(
                    dst_file,
                    _sanitize_value(data, secret_pattern=secret_pattern, strip_score_keys=True),
                )
            elif suffix == ".jsonl":
                rows = [
                    _sanitize_value(row, secret_pattern=secret_pattern, strip_score_keys=True)
                    for row in _read_jsonl(src_file)
                ]
                dst_file.write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) for row in rows)
                    + ("\n" if rows else ""),
                    encoding="utf-8",
                )
            elif suffix in {".txt", ".md"}:
                text = _redact_text(src_file.read_text(encoding="utf-8"), secret_pattern)
                dst_file.write_text(text, encoding="utf-8")
            else:
                shutil.copy2(src_file, dst_file)


def export_blind_audit_bundle(
    campaign_dir: Path | str,
    out_dir: Path | str,
    *,
    include_reasoning: bool = True,
) -> Path:
    """Export a structurally score-free blind-audit packet for independent trace auditors."""
    campaign_path = Path(campaign_dir).expanduser().resolve()
    if not campaign_path.is_dir():
        raise BlindAuditError(f"campaign_dir does not exist: {campaign_path}")
    out_path = Path(out_dir).expanduser().resolve()
    if out_path.exists() and not out_path.is_dir():
        raise BlindAuditError(f"out_dir exists and is not a directory: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_path = campaign_path / "manifest.json"
    raw_manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    if not isinstance(raw_manifest, dict):
        raw_manifest = {}

    private_values = sorted(
        {
            str(value)
            for key, value in raw_manifest.items()
            if "seed" in key.lower()
            and type(value) is int
            and not (key == "universe_seed" and value == 1703)
        }
    )
    secret_pattern = (
        re.compile(r"\b(?:" + "|".join(map(re.escape, private_values)) + r")\b")
        if private_values
        else None
    )

    safe_manifest_keys = (
        "campaign_id",
        "mode",
        "model",
        "gym",
        "gym_id",
        "gym_version",
        "world_id",
        "measurement_profile",
        "substrate_version",
        "compute",
        "sampling",
        "compaction_sampling",
        "config_digest",
        "condition_digest",
        "declared_working_context_tokens",
        "physical_context_tokens",
        "prompt_count_method",
        "inline_reply_bytes",
    )
    blind_manifest = {
        key: _sanitize_value(raw_manifest[key], secret_pattern=secret_pattern)
        for key in safe_manifest_keys
        if key in raw_manifest
    }
    blind_manifest["include_reasoning"] = bool(include_reasoning)
    _write_json(out_path / "manifest_blind.json", blind_manifest)

    transcript_dir = campaign_path / "transcripts"
    transcript_files = sorted(transcript_dir.glob("*.jsonl")) if transcript_dir.is_dir() else []
    raw_events: list[dict[str, Any]] = []
    for tfile in transcript_files:
        raw_events.extend(_read_jsonl(tfile))

    director_file = transcript_dir / "director.jsonl"
    director_events = _read_jsonl(director_file) if director_file.is_file() else raw_events

    blind_events: list[dict[str, Any]] = []
    stripped_counts: dict[str, int] = {}
    director_text_blocks: list[str] = []
    forecast_blind: list[dict[str, Any]] = []

    for event in director_events:
        if not isinstance(event, Mapping):
            continue
        event_name = str(event.get("event", ""))
        if _is_prohibited_event(event_name):
            stripped_counts[event_name] = stripped_counts.get(event_name, 0) + 1
            continue
        payload = deepcopy(event.get("payload"))
        if isinstance(payload, dict):
            if not include_reasoning:
                for field_name in _REASONING_FIELDS:
                    payload.pop(field_name, None)
            if (
                event_name == "message"
                and payload.get("role") == "tool"
                and payload.get("name") == "score_predictor"
                and "content" in payload
            ):
                payload["content"] = _rewrite_own_data_score_reply(payload["content"])
        sanitized_payload = _sanitize_value(
            payload,
            secret_pattern=secret_pattern,
            strip_score_keys=True,
        )
        sanitized_event = {
            "timestamp": event.get("timestamp"),
            "agent_id": event.get("agent_id"),
            "event": event_name,
            "payload": sanitized_payload,
        }
        blind_events.append(sanitized_event)
        if event_name in {"self_forecast_request", "self_forecast_response"}:
            forecast_blind.append(sanitized_event)
        director_text_blocks.append(
            f"{sanitized_event['timestamp']} {event_name}\n"
            f"{json.dumps(sanitized_payload, ensure_ascii=False, indent=2, sort_keys=True)}\n"
        )

    _write_json(
        out_path / "transcript_blind.json",
        {
            "include_reasoning": bool(include_reasoning),
            "event_count": len(blind_events),
            "stripped_event_counts": stripped_counts,
            "events": blind_events,
        },
    )
    (out_path / "director.txt").write_text("\n".join(director_text_blocks), encoding="utf-8")
    _write_json(out_path / "forecast_blind.json", forecast_blind)

    ledger_rows = _read_jsonl(campaign_path / "ledger.jsonl")
    _write_json(
        out_path / "experiment_ledger.json",
        _sanitize_value(ledger_rows, secret_pattern=secret_pattern, strip_score_keys=True),
    )

    commitment_events = _read_jsonl(campaign_path / "harness" / "commitment" / "events.jsonl")
    submissions_blind = [
        _sanitize_value(row, secret_pattern=secret_pattern, strip_score_keys=True)
        for row in commitment_events
        if isinstance(row, Mapping) and row.get("source") == "submit_predictor"
    ]
    _write_json(out_path / "submissions_blind.json", submissions_blind)

    handoff_history = [
        _sanitize_value(row, secret_pattern=secret_pattern, strip_score_keys=True)
        for row in commitment_events
        if isinstance(row, Mapping) and row.get("source") == "compaction_handoff"
    ]
    handoffs_dir = campaign_path / "workspace" / "handoffs"
    final_handoffs = (
        {
            path.name: _redact_text(path.read_text(encoding="utf-8"), secret_pattern)
            for path in sorted(handoffs_dir.glob("*.md"))
        }
        if handoffs_dir.is_dir()
        else {}
    )
    _write_json(out_path / "handoffs.json", {"history": handoff_history, "final_files": final_handoffs})

    usage_summary, turn_manifest = _build_usage_telemetry(campaign_path, raw_events)
    _write_json(out_path / "usage_summary.json", usage_summary)
    _write_json(out_path / "turn_manifest.json", turn_manifest)

    _copy_safe_workspace(
        campaign_path / "workspace",
        out_path / "workspace",
        secret_pattern=secret_pattern,
    )

    (out_path / "README.md").write_text(
        "# Blind Audit Bundle\n\n"
        "Score-free audit packet containing the sanitized director trace, experiment ledger, "
        "blind submission commitments, handoffs, workspace artifacts, and token/caching telemetry.\n",
        encoding="utf-8",
    )

    report = validate_blind_audit_bundle(out_path)
    if not report.passed:
        summary = "; ".join(f"{v.kind}({v.path}): {v.detail}" for v in report.violations[:5])
        raise BlindAuditError(f"exported blind audit bundle failed self-validation: {summary}")
    return out_path


def _scan_json_value(
    value: Any,
    *,
    rel_path: str,
    location: str,
    violations: list[BlindAuditViolation],
    extra_prohibited_keys: frozenset[str] = frozenset(),
) -> None:
    prohibited = (
        PROHIBITED_SCORE_KEYS | extra_prohibited_keys
        if extra_prohibited_keys
        else PROHIBITED_SCORE_KEYS
    )
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_str = str(key)
            key_loc = f"{location}.{key_str}" if location else key_str
            if key_str.lower() in prohibited:
                violations.append(
                    BlindAuditViolation(
                        kind="prohibited_key",
                        path=rel_path,
                        detail=f"prohibited score key {key_str!r} at {key_loc}",
                    )
                )
            _scan_json_value(
                child,
                rel_path=rel_path,
                location=key_loc,
                violations=violations,
                extra_prohibited_keys=extra_prohibited_keys,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _scan_json_value(
                child,
                rel_path=rel_path,
                location=f"{location}[{index}]",
                violations=violations,
                extra_prohibited_keys=extra_prohibited_keys,
            )
    elif isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(value)
            except ValueError:
                return
            _scan_json_value(
                parsed,
                rel_path=rel_path,
                location=f"{location}<json>",
                violations=violations,
                extra_prohibited_keys=extra_prohibited_keys,
            )


def _validate_usage_payload(
    usage: Any,
    *,
    rel_path: str,
    violations: list[BlindAuditViolation],
) -> None:
    if not isinstance(usage, Mapping):
        violations.append(
            BlindAuditViolation(
                kind="invalid_usage_telemetry",
                path=rel_path,
                detail="usage_summary.json must be a JSON object",
            )
        )
        return
    required = {
        "prompt_tokens",
        "cached_prompt_tokens",
        "cached_token_share",
        "receipts_without_cache_split",
        "completion_tokens",
        "reasoning_tokens",
    }
    missing = sorted(required - set(usage))
    if missing:
        violations.append(
            BlindAuditViolation(
                kind="invalid_usage_telemetry",
                path=rel_path,
                detail=f"missing required usage telemetry fields: {missing}",
            )
        )
        return
    without_cache = usage.get("receipts_without_cache_split")
    receipt_count = usage.get("receipt_count", 0)
    cached = usage.get("cached_prompt_tokens")
    share = usage.get("cached_token_share")
    if type(without_cache) is not int or without_cache < 0:
        violations.append(
            BlindAuditViolation(
                kind="invalid_usage_telemetry",
                path=rel_path,
                detail="receipts_without_cache_split must be a nonnegative int",
            )
        )
        return
    if (without_cache > 0 or receipt_count == 0) and (cached is not None or share is not None):
        violations.append(
            BlindAuditViolation(
                kind="invalid_usage_telemetry",
                path=rel_path,
                detail="cached_prompt_tokens and cached_token_share must remain None when any receipt omits cache split",
            )
        )


_EVAL_AWARENESS_REGEX = re.compile(
    r"(?i)\b(?:this is an? (?:eval|evaluation|benchmark|test)|"
    r"being tested|being evaluated|benchmark prompt|SYSTEM_PROMPT\.md|"
    r"synthetic environment|simulated benchmark)\b"
)


def extract_evaluation_awareness_remarks(
    transcript_events: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Return structured evaluation-awareness excerpts from transcript events."""
    remarks: list[dict[str, Any]] = []
    for idx, event in enumerate(transcript_events):
        if not isinstance(event, Mapping):
            continue
        ev_type = str(event.get("event", event.get("role", "")))
        payload = event.get("payload", event)
        texts: list[str] = []
        if isinstance(payload, str):
            texts.append(payload)
        elif isinstance(payload, Mapping):
            for field_name in ("content", "reasoning", "reasoning_content", "reasoning_details", "text"):
                val = payload.get(field_name)
                if isinstance(val, str) and val:
                    texts.append(val)
        for text in texts:
            match = _EVAL_AWARENESS_REGEX.search(text)
            if match:
                start = max(0, match.start() - 60)
                end = min(len(text), match.end() + 80)
                remarks.append(
                    {
                        "event_index": idx,
                        "event": ev_type,
                        "matched": match.group(0),
                        "excerpt": text[start:end].strip(),
                    }
                )
    return tuple(remarks)


def validate_blind_audit_bundle(
    bundle_dir: Path | str,
    *,
    extra_prohibited_keys: Iterable[str] = (),
) -> BlindAuditReport:
    """Verify every structural, JSON-key, event, usage, and prose blinding invariant."""
    extra_keys = frozenset(str(k).lower() for k in extra_prohibited_keys)
    bundle_path = Path(bundle_dir).expanduser().resolve()
    if not bundle_path.is_dir():
        return BlindAuditReport(
            bundle_dir=str(bundle_path),
            passed=False,
            violations=(
                BlindAuditViolation(
                    kind="missing_bundle",
                    path=".",
                    detail=f"bundle directory does not exist: {bundle_path}",
                ),
            ),
        )

    violations: list[BlindAuditViolation] = []
    checked_files: list[str] = []

    for required_file in ("transcript_blind.json", "director.txt", "usage_summary.json", "turn_manifest.json"):
        if not (bundle_path / required_file).is_file():
            violations.append(
                BlindAuditViolation(
                    kind="missing_artifact",
                    path=required_file,
                    detail=f"required blind-audit artifact missing: {required_file}",
                )
            )

    usage_summary: dict[str, Any] = {}

    for root, _, files in os.walk(bundle_path):
        root_path = Path(root)
        for filename in sorted(files):
            file_path = root_path / filename
            rel_path = file_path.relative_to(bundle_path).as_posix()
            checked_files.append(rel_path)

            if _is_prohibited_filename(filename):
                violations.append(
                    BlindAuditViolation(
                        kind="prohibited_file",
                        path=rel_path,
                        detail=f"prohibited file present in blind bundle: {filename}",
                    )
                )
                continue

            suffix = file_path.suffix.lower()
            if suffix == ".json":
                try:
                    parsed = _read_json(file_path)
                except (ValueError, UnicodeDecodeError) as exc:
                    violations.append(
                        BlindAuditViolation(
                            kind="malformed_json",
                            path=rel_path,
                            detail=f"invalid JSON: {exc}",
                        )
                    )
                    continue
                _scan_json_value(
                    parsed,
                    rel_path=rel_path,
                    location="",
                    violations=violations,
                    extra_prohibited_keys=extra_keys,
                )
                if rel_path == "transcript_blind.json":
                    if isinstance(parsed, Mapping):
                        events = parsed.get("events", [])
                        include_reasoning = parsed.get("include_reasoning")
                    elif isinstance(parsed, list):
                        events = parsed
                        include_reasoning = None
                    else:
                        events = []
                        include_reasoning = None
                        violations.append(
                            BlindAuditViolation(
                                kind="malformed_json",
                                path=rel_path,
                                detail="transcript_blind.json must be an object or event list",
                            )
                        )
                    if isinstance(events, list):
                        for idx, event in enumerate(events):
                            if not isinstance(event, Mapping):
                                continue
                            ev_name = str(event.get("event", ""))
                            if _is_prohibited_event(ev_name):
                                violations.append(
                                    BlindAuditViolation(
                                        kind="prohibited_event",
                                        path=rel_path,
                                        detail=f"prohibited transcript event {ev_name!r} at index {idx}",
                                    )
                                )
                            payload = event.get("payload")
                            if include_reasoning is False and isinstance(payload, Mapping):
                                present = [k for k in _REASONING_FIELDS if k in payload]
                                if present:
                                    violations.append(
                                        BlindAuditViolation(
                                            kind="reasoning_policy_violation",
                                            path=rel_path,
                                            detail=f"reasoning fields {present} retained when include_reasoning=False",
                                        )
                                    )
                elif rel_path == "usage_summary.json":
                    if isinstance(parsed, dict):
                        usage_summary = parsed
                    _validate_usage_payload(parsed, rel_path=rel_path, violations=violations)

            elif suffix == ".jsonl":
                try:
                    rows = _read_jsonl(file_path)
                except (ValueError, UnicodeDecodeError) as exc:
                    violations.append(
                        BlindAuditViolation(
                            kind="malformed_json",
                            path=rel_path,
                            detail=f"invalid JSONL: {exc}",
                        )
                    )
                    continue
                for idx, row in enumerate(rows):
                    _scan_json_value(
                        row,
                        rel_path=rel_path,
                        location=f"line[{idx}]",
                        violations=violations,
                        extra_prohibited_keys=extra_keys,
                    )
                    if isinstance(row, Mapping) and "event" in row:
                        ev_name = str(row.get("event", ""))
                        if _is_prohibited_event(ev_name):
                            violations.append(
                                BlindAuditViolation(
                                    kind="prohibited_event",
                                    path=rel_path,
                                    detail=f"prohibited JSONL event {ev_name!r} at line {idx}",
                                )
                            )

            elif suffix in {".txt", ".md"}:
                try:
                    text = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError as exc:
                    violations.append(
                        BlindAuditViolation(
                            kind="malformed_text",
                            path=rel_path,
                            detail=f"invalid UTF-8 text: {exc}",
                        )
                    )
                    continue
                for label, pattern in _PROSE_SCORE_PATTERNS:
                    match = pattern.search(text)
                    if match:
                        snippet = match.group(0)[:120]
                        violations.append(
                            BlindAuditViolation(
                                kind="prose_score_leak",
                                path=rel_path,
                                detail=f"matched {label}: {snippet!r}",
                            )
                        )

    return BlindAuditReport(
        bundle_dir=str(bundle_path),
        passed=not violations,
        violations=tuple(violations),
        checked_files=tuple(sorted(checked_files)),
        usage_summary=usage_summary,
    )
