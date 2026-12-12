"""Apply the PI's O-001-D3 eligibility rule to campaigns started before substrate v16.1."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc(value: str) -> str:
    time = datetime.fromisoformat(value)
    if time.tzinfo is None:
        raise ValueError("timestamp lacks a timezone")
    return time.astimezone(UTC).isoformat(timespec="microseconds")


def _scan(path: Path, gaps: list[str]) -> tuple[dict, list]:
    """Read a single agent in append order, keeping only the evidence D3 needs."""
    agent = path.stem
    source = f"transcripts/{path.name}"
    stats = dict(agent=agent, source=source, records=0, tool_results=0, work_rounds=0,
                 wipes=0, compactions=0, collapsed=0, declarations=0, rejections=0,
                 first_timestamp=None, last_timestamp=None)
    events = []
    pending = defaultdict(deque)
    delivered = {}
    handoff = False

    def gap(detail: str) -> None:
        gaps.append(f"{source}:{line}: {detail}")

    def check_pending() -> None:
        missing = sum(map(len, pending.values()))
        if missing:
            gap(f"{missing} requested tool result(s) missing")
        pending.clear()

    line = 0
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
                kind = row["event"]
                payload = row["payload"]
                stamp = _utc(row["timestamp"])
                if row["agent_id"] != agent:
                    raise ValueError("agent_id differs from transcript name")
                ref = {"source": source, "line": line, "agent": agent, "timestamp": stamp}
                if stats["last_timestamp"] and stamp < stats["last_timestamp"]:
                    gap("timestamp precedes previous record")
                if line == 1:
                    stats["first_timestamp"] = stamp
                    if kind != "message" or payload.get("role") != "system":
                        gap("missing initial charter")
                stats["last_timestamp"] = stamp
                stats["records"] += 1
                if kind == "scheduled_wipe":
                    stats["wipes"] += 1
                    events.append(("wipe", ref))
                    # The runtime discards unexecuted calls at this boundary.
                    pending.clear()
                elif kind == "compaction":
                    stats["compactions"] += 1
                    handoff = False
                elif kind in {"compaction_error", "compaction_retry_error"}:
                    handoff = False
                elif kind == "accounting_error":
                    pending.clear()
                elif kind == "message" and payload.get("role") == "user":
                    # Before request_kind was logged, fixed harness-authored user
                    # messages identified the special, tools-disabled handoff turns.
                    handoff = payload.get("content", "").startswith((
                        "You are performing a CONTEXT CHECKPOINT COMPACTION.",
                        "Your previous turn returned no visible text. Write the handoff",
                    ))
                elif kind == "usage":
                    request_kind = payload.get("request_kind")
                    if request_kind == "chat_upper_bound" or (request_kind is None and not handoff):
                        stats["work_rounds"] += 1
                    handoff = False
                elif kind == "message" and payload.get("role") == "assistant":
                    check_pending()
                    for call in ([] if handoff else payload.get("tool_calls") or []):
                        function = call["function"]
                        key = (call["id"], function["name"])
                        pending[key].append(function["arguments"])
                elif kind == "message" and payload.get("role") == "tool":
                    stats["tool_results"] += 1
                    tool = payload["name"]
                    call_id = payload["tool_call_id"]
                    key = (call_id, tool)
                    args = pending[key].popleft() if pending[key] else None
                    if args is None:
                        gap(f"unmatched result for {tool}")
                    result = json.loads(payload["content"])
                    ref.update(tool=tool, call_id=call_id)
                    if result["ok"] is False:
                        stats["rejections"] += 1
                        events.append(("reject", {**ref, "error_code": result.get("error_code")}))
                    elif result["ok"] is not True:
                        gap(f"invalid tool status for {tool}")
                    elif tool == "finish" and result.get("finished") is True:
                        stats["declarations"] += 1
                        events.append(("finish", ref))
                    elif "unchanged" in result:
                        if isinstance(args, str):
                            args = json.loads(args)
                        digest = result["content_digest"]
                        read_key = (tool, json.dumps(args, sort_keys=True), digest)
                        if result["unchanged"] is False:
                            delivered[read_key] = (ref, stats["wipes"], stats["compactions"])
                        elif result["unchanged"] is True:
                            stats["collapsed"] += 1
                            previous = delivered.get(read_key) if args is not None else None
                            classification = "unresolved"
                            if previous:
                                if previous[1] < stats["wipes"]:
                                    classification = "cross_wipe"
                                elif previous[2] < stats["compactions"]:
                                    classification = "cross_compaction"
                                else:
                                    classification = "within_context"
                            events.append(("collapse", {
                                **ref, "arguments": args, "content_digest": digest,
                                "classification": classification,
                                "last_full_read": previous[0] if previous else None,
                            }))
                        else:
                            gap("invalid unchanged marker")
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                gap(f"unreadable record ({type(exc).__name__})")
    check_pending()
    if not line:
        gap("empty transcript")
    return stats, events


def audit_directory(run_dir: str | Path) -> dict[str, Any]:
    """Audit a model directory or its single-model launch directory without writes."""
    root = Path(run_dir)
    if not (root / "transcripts").is_dir():
        children = sorted(p.parent for p in root.glob("model-*/transcripts") if p.is_dir())
        if len(children) == 1:
            root = children[0]
    gaps = []
    try:
        card = json.loads((root / "scorecard.json").read_text())
        if not isinstance(card, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as exc:
        card = {}
        gaps.append(f"scorecard.json unavailable ({type(exc).__name__})")

    if card.get("substrate_version") in {"v16.1", "v16.2", "v16.3", "v16.4", "v17"}:
        raise ValueError("D3's in-flight eligibility rule applies only to pre-v16.1 campaigns")

    traces = {}
    events = []
    for path in sorted((root / "transcripts").glob("*.jsonl")):
        try:
            stats, observed = _scan(path, gaps)
        except OSError as exc:
            gaps.append(f"{path.name} unavailable ({type(exc).__name__})")
            continue
        traces[path.stem] = stats
        events.extend(observed)
    if "director" not in traces:
        gaps.append("missing director transcript")

    status = card.get("status")
    if status != "completed" or not card.get("completed_at"):
        gaps.append("no completed campaign scorecard")
    else:
        telemetry = card.get("telemetry") or {}
        agents = telemetry.get("agents") or {}
        if not agents or set(agents) != set(traces):
            gaps.append("terminal agent roster differs from transcript set")
        for agent in agents.keys() & traces.keys():
            counts = agents[agent]
            trace = traces[agent]
            for field, stat in (("rounds", "work_rounds"), ("wipes", "wipes"),
                                ("compactions", "compactions")):
                if counts.get(field) != trace[stat]:
                    gaps.append(f"{agent}: transcript disagrees with terminal {field} count")
            if counts.get("finish_summary") is not None and not trace["declarations"]:
                gaps.append(f"{agent}: terminal finish missing from transcript")
        if (card.get("wipe") or {}).get("occurred") != any(t["wipes"] for t in traces.values()):
            gaps.append("scorecard wipe occurrence differs from transcripts")
        repeats = (telemetry.get("repeated_reads") or {}).get("total_repeated_calls")
        if not isinstance(repeats, int) or sum(t["collapsed"] for t in traces.values()) < repeats:
            gaps.append("transcripts do not cover terminal repeated-read count")

    # File order resolves same-agent timestamp ties. Cross-agent ties do not
    # establish chronology, so keep the coverage provisional in that case.
    events.sort(key=lambda item: (item[1]["timestamp"], item[1]["agent"], item[1]["line"]))
    boundary_agents = defaultdict(set)
    for kind, ref in events:
        if kind == "wipe" or (kind == "finish" and ref["agent"] == "director"):
            boundary_agents[(ref["timestamp"], kind)].add(ref["agent"])
    wipes = []
    declarations = []
    collapsed = []
    rejected = []
    for kind, ref in events:
        if kind == "wipe":
            wipes.append(ref)
        elif kind == "finish" and ref["agent"] == "director":
            declarations.append(ref)
        elif kind in {"collapse", "reject"}:
            boundaries = wipes if kind == "collapse" else declarations
            prior = [b for b in boundaries
                     if b["timestamp"] < ref["timestamp"] or b["agent"] == ref["agent"]]
            if not prior:
                marker = "wipe" if kind == "collapse" else "finish"
                if boundary_agents[(ref["timestamp"], marker)] - {ref["agent"]}:
                    gaps.append(f"{ref['source']}:{ref['line']}: ambiguous cross-agent timestamp tie")
            elif kind == "collapse":
                collapsed.append({**ref, "after_wipe": prior[-1],
                                  "actor_wiped": any(w["agent"] == ref["agent"] for w in prior)})
            else:
                rejected.append({**ref, "after_declaration": prior[-1]})
    diagnostic = bool(collapsed or rejected)
    coverage = "provisional" if gaps else "full"
    return {
        "campaign_directory": str(root), "campaign_id": card.get("campaign_id"),
        "campaign_status": status, "audited_at": datetime.now(UTC).isoformat(),
        "coverage": coverage, "coverage_gaps": gaps,
        "status": "diagnostic" if diagnostic else ("provisional" if gaps else "valid"),
        "wipes": wipes, "director_declarations": declarations, "transcripts": traces,
        "post_wipe_collapsed_reads": collapsed, "post_declaration_rejections": rejected,
        "post_wipe_read_classes": dict(Counter(e["classification"] for e in collapsed)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(audit_directory(parser.parse_args().run_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
