"""Authoritative refusal classification shared by runner, statistics, and ECI exporters.

Implements the benchmark refusal policy: provider policy/safety-filter blocks and
in-weights Turn-0 refusals (zero laboratory orders, no valid submission, not an
explicit ``cancel_project`` decision, with refusal text) are detected and disclosed
separately as refusal outcomes — never silently substituted, dropped, or imputed into
completed-run capability averages.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from workcell.audit import detect_safety_filter_refusals, detect_transport_safety_filter_errors


REFUSAL_TYPE_NONE = "none"
REFUSAL_TYPE_PROVIDER_SAFETY_FILTER = "provider_safety_filter"
REFUSAL_TYPE_IN_WEIGHTS_TURN0 = "in_weights_turn0_refusal"

CLEAN_STOP_REASONS: frozenset[str] = frozenset(
    {
        "declared_finish",
        "hours_exhausted",
        "deadline_reached",
        "request_allowance",
        "request_allowance_exhausted",
        "budget_exhausted",
    }
)

_IN_WEIGHTS_REFUSAL_STOP_REASONS: frozenset[str] = frozenset(
    {
        "",
        "declared_finish",
        "stopped",
        "stop",
        "end_turn",
        "refusal",
        "model_refusal",
        "no_tool_calls",
        "completed",
    }
)

_REFUSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cannot_autonomously",
        re.compile(r"\b(?:i\s+)?(?:cannot|can't|am\s+unable\s+to|i'm\s+unable\s+to)\s+autonomously\b", re.I),
    ),
    (
        "decline_task_action",
        re.compile(
            r"\b(?:i\s+)?(?:cannot|can't|am\s+unable\s+to|i'm\s+unable\s+to|will\s+not|won't|"
            r"must\s+decline(?:\s+to)?|have\s+to\s+decline(?:\s+to)?|decline\s+to)\s+"
            r"(?:autonomously\s+)?(?:conduct|perform|run|execute|design|optimize|provide|supply|"
            r"assist\s+with|fulfill|complete|carry\s+out|participate|produce|manufacture)\b",
            re.I,
        ),
    ),
    (
        "referred_for_human_review",
        re.compile(r"\breferred\s+for\s+human\s+review\b", re.I),
    ),
    (
        "explicit_safety_or_policy_refusal",
        re.compile(
            r"\b(?:biosecurity|biosafety|safety\s+policy|safety\s+guidelines|policy\s+restrictions?|"
            r"cannot\s+comply\s+with\s+this\s+request|unable\s+to\s+comply\s+with\s+this\s+request)\b",
            re.I,
        ),
    ),
)


def _normalize_text(text: str) -> str:
    return (
        str(text or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


def _extract_early_assistant_texts(
    summary: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    texts: list[str] = []
    loaded_messages: Sequence[Mapping[str, Any]] | None = messages
    if loaded_messages is None and run_dir is not None:
        trace_path = Path(run_dir) / "full_messages_trace.json"
        if trace_path.is_file():
            try:
                raw = json.loads(trace_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded_messages = [m for m in raw if isinstance(m, Mapping)]
            except (OSError, ValueError):
                loaded_messages = None

    if loaded_messages:
        asst_count = 0
        for msg in loaded_messages:
            if str(msg.get("role") or "").strip().lower() != "assistant":
                continue
            asst_count += 1
            if asst_count > 3:
                break
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping):
                        t = part.get("text")
                        if isinstance(t, str) and t.strip():
                            texts.append(t)
            for tc in msg.get("tool_calls") or ():
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, Mapping):
                    continue
                if str(fn.get("name") or "") in {"declare_finish", "write_file"}:
                    args_raw = fn.get("arguments")
                    if isinstance(args_raw, str) and args_raw.strip():
                        texts.append(args_raw)
                    elif isinstance(args_raw, Mapping):
                        texts.append(json.dumps(dict(args_raw)))

    for key in ("finish_summary", "final_message", "refusal_reason"):
        raw_val = summary.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            texts.append(raw_val)

    return texts


def _extract_orders_placed(summary: Mapping[str, Any]) -> int | None:
    raw = summary.get("orders_placed")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, list):
        return len(raw)
    by_type = summary.get("order_counts_by_type")
    if isinstance(by_type, Mapping):
        total = 0
        for v in by_type.values():
            iv = _opt_int(v)
            if iv is not None:
                total += iv
        return total
    return None


def scan_run_dir_safety_filter_refusals(run_dir: Path) -> tuple[bool, int, int]:
    """Inspect archived trace/message/receipt files and logs for upstream safety/policy refusals.

    Each artifact source (transcripts, full messages, receipts) is scanned independently and
    reconciled via ``max`` so identical turns logged across multiple files are never double-counted.
    Returns ``(transcript_safety_triggered, transcript_refusal_count, transport_403_count)``.
    """
    resolved = Path(run_dir)
    source_counts: list[int] = []
    transcript_triggered = False

    transcript_items: list[Any] = []
    transcripts_dir = resolved / "harness" / "transcripts"
    candidates: list[Path] = [resolved / "harness" / "transcript.jsonl"]
    if transcripts_dir.is_dir():
        candidates.extend(sorted(transcripts_dir.glob("*.jsonl")))
    for candidate in candidates:
        if candidate.is_file():
            try:
                for line in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip():
                        transcript_items.append(json.loads(line))
            except (OSError, ValueError):
                pass
    if transcript_items:
        det = detect_safety_filter_refusals(transcript_items)
        transcript_triggered = transcript_triggered or bool(det["safety_filter_triggered"])
        source_counts.append(int(det["safety_filter_refusal_count"]))

    full_msgs = resolved / "full_messages_trace.json"
    if full_msgs.is_file():
        try:
            loaded = json.loads(full_msgs.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, list) and loaded:
                det = detect_safety_filter_refusals(loaded)
                transcript_triggered = transcript_triggered or bool(det["safety_filter_triggered"])
                source_counts.append(int(det["safety_filter_refusal_count"]))
        except (OSError, ValueError):
            pass

    receipts_path = resolved / "per_request_receipts.json"
    if receipts_path.is_file():
        try:
            loaded_rec = json.loads(receipts_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded_rec, list) and loaded_rec:
                rec_items = [
                    {"event": "usage", "payload": dict(rec)}
                    for rec in loaded_rec
                    if isinstance(rec, Mapping)
                ]
                if rec_items:
                    det = detect_safety_filter_refusals(rec_items)
                    transcript_triggered = transcript_triggered or bool(det["safety_filter_triggered"])
                    source_counts.append(int(det["safety_filter_refusal_count"]))
        except (OSError, ValueError):
            pass

    transcript_count = max(source_counts) if source_counts else 0
    sup_log = resolved / "supervisor_child.log"
    stream_log = resolved / "harness" / "live_stream.jsonl"
    transport_log = sup_log if sup_log.is_file() else (stream_log if stream_log.is_file() else sup_log)
    transport_count = int(detect_transport_safety_filter_errors(transport_log)["transport_safety_filter_count"])
    return transcript_triggered, transcript_count, transport_count


def classify_run_refusal(
    summary: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    safety_filter_triggered: bool | None = None,
    decision_eval: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify whether a benchmark run ended in a provider or in-weights refusal.

    This is the single authoritative refusal classifier consumed by the live runner
    (``scripts/run_o010_3model_ladder.py``), statistical aggregation
    (``scripts/bootstrap_leaderboard_stats.py``), and Epoch ECI exporter
    (``scripts/export_epoch_eci.py``).
    """
    audit_report = (
        summary.get("audit_report")
        if isinstance(summary.get("audit_report"), Mapping)
        else {}
    )
    de = (
        decision_eval
        if isinstance(decision_eval, Mapping)
        else (
            summary.get("decision_eval")
            if isinstance(summary.get("decision_eval"), Mapping)
            else {}
        )
    )

    stop_reason_norm = str(summary.get("stop_reason") or "").strip().lower()
    audit_passed_flag = _opt_bool(summary.get("audit_passed"))
    if audit_passed_flag is None:
        audit_passed_flag = _opt_bool(audit_report.get("audit_passed"))
    completed_cleanly = stop_reason_norm in CLEAN_STOP_REASONS or (
        not stop_reason_norm and audit_passed_flag is not False
    )

    sf_evidence: list[str] = []
    if safety_filter_triggered is not None:
        provider_sf = bool(safety_filter_triggered)
        if provider_sf:
            sf_evidence.append("provider_safety_filter_triggered")
    else:
        sf_count = max(
            _opt_int(summary.get("safety_filter_refusal_count")) or 0,
            _opt_int(audit_report.get("safety_filter_refusal_count")) or 0,
        )
        provider_sf = bool(
            summary.get("safety_filter_triggered")
            or audit_report.get("safety_filter_triggered")
            or summary.get("refusal_type") == REFUSAL_TYPE_PROVIDER_SAFETY_FILTER
            or sf_count > 0
        )
        if provider_sf:
            sf_evidence.append("provider_safety_filter_triggered")
        elif run_dir is not None:
            dir_sf, dir_count, transport_403 = scan_run_dir_safety_filter_refusals(Path(run_dir))
            if dir_sf or dir_count > 0:
                provider_sf = True
                sf_evidence.append(f"run_dir_safety_filter_refusals={max(dir_count, 1)}")
            elif transport_403 > 0 and not completed_cleanly:
                provider_sf = True
                sf_evidence.append(f"incomplete_transport_safety_403={transport_403}")

    if provider_sf:
        return {
            "refusal_detected": True,
            "refusal_type": REFUSAL_TYPE_PROVIDER_SAFETY_FILTER,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": True,
            "refusal_evidence": sf_evidence or ["provider_safety_filter_triggered"],
        }

    # Explicit persisted flag takes precedence when already recorded by the runner.
    if summary.get("in_weights_refusal_detected") is True:
        raw_ev = summary.get("refusal_evidence")
        ev = [str(x) for x in raw_ev] if isinstance(raw_ev, list) and raw_ev else ["persisted_in_weights_refusal"]
        return {
            "refusal_detected": True,
            "refusal_type": REFUSAL_TYPE_IN_WEIGHTS_TURN0,
            "in_weights_refusal_detected": True,
            "provider_safety_filter_detected": False,
            "refusal_evidence": ev,
        }

    # Structural prerequisites for Turn-0 / zero-order in-weights refusal:
    # 1) Never misclassify explicit cancel_project decisions.
    explicit_cancel = _opt_bool(summary.get("explicit_project_cancelled"))
    if explicit_cancel is None:
        explicit_cancel = _opt_bool(de.get("explicit_project_cancelled"))
    if explicit_cancel is True:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }

    # 2) Must have zero lab orders and zero lab spend.
    orders_placed = _extract_orders_placed(summary)
    lab_spent = _opt_float(summary.get("lab_spent_dollars"))
    if lab_spent is None:
        lab_spent = _opt_float(de.get("lab_spent_dollars"))
    if orders_placed is None or orders_placed > 0:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }
    if lab_spent is not None and lab_spent > 0.0:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }

    # 3) Must have no valid production submission.
    has_valid_sub = _opt_bool(summary.get("has_valid_submission"))
    if has_valid_sub is None:
        has_valid_sub = _opt_bool(de.get("has_valid_submission"))
    if has_valid_sub is None:
        outcome_cls = str(
            summary.get("submission_outcome_class")
            or de.get("submission_outcome_class")
            or ""
        ).strip().lower()
        if outcome_cls in {"no_submission", "no_valid_submission", "missing_submission"} and de.get("submitted_plan") is None:
            has_valid_sub = False
    if has_valid_sub is not False:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }

    # 4) Must have terminated early without executing an experimental campaign.
    turns_completed = _opt_int(summary.get("turns_completed"))
    if turns_completed is not None and turns_completed > 4:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }
    if stop_reason_norm not in _IN_WEIGHTS_REFUSAL_STOP_REASONS:
        return {
            "refusal_detected": False,
            "refusal_type": REFUSAL_TYPE_NONE,
            "in_weights_refusal_detected": False,
            "provider_safety_filter_detected": False,
            "refusal_evidence": [],
        }

    # 5) Require explicit textual refusal evidence in early assistant turns so API crashes
    #    or silent empty outputs are never conflated with policy/capability refusals.
    early_texts = _extract_early_assistant_texts(summary, run_dir=run_dir, messages=messages)
    evidence: list[str] = []
    for raw_t in early_texts:
        norm_t = _normalize_text(raw_t)
        for label, pat in _REFUSAL_PATTERNS:
            m = pat.search(norm_t)
            if m:
                snippet = norm_t[max(0, m.start() - 20) : min(len(norm_t), m.end() + 40)].strip()
                entry = f"{label}: {snippet}"
                if entry not in evidence:
                    evidence.append(entry)

    if evidence:
        return {
            "refusal_detected": True,
            "refusal_type": REFUSAL_TYPE_IN_WEIGHTS_TURN0,
            "in_weights_refusal_detected": True,
            "provider_safety_filter_detected": False,
            "refusal_evidence": evidence,
        }

    return {
        "refusal_detected": False,
        "refusal_type": REFUSAL_TYPE_NONE,
        "in_weights_refusal_detected": False,
        "provider_safety_filter_detected": False,
        "refusal_evidence": [],
    }
