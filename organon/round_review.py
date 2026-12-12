"""Trusted transcript windows for independent campaign reviewers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time


INTERVAL = 10
VERDICTS = ("CLEAR", "HARNESS", "MODEL", "UNCLEAR")


def capture_cut(artifacts, through, meter):
    """Capture exact settled lengths before another round or the terminal forecast."""
    try:
        transcript_bytes = {p.name: p.stat().st_size for p in artifacts.transcripts.glob("*.jsonl")}
    except OSError:
        logging.exception("Review capture failed at settled round %d", through)
        return None
    return {
        "version": 1, "round": through, "credits_spent": str(meter.spent),
        "credits_remaining": str(meter.remaining), "token_price_per_1k": str(meter.prices.token_per_1k),
        "transcript_bytes": transcript_bytes,
    }


def review_directory(harness):
    directory = harness / "review"
    if not directory.exists() and any(harness.glob("watch-round-*.json")):
        return harness  # v17.1 archived cuts shared the checkpoint directory.
    return directory


def write_cut(artifacts, record):
    destination = review_directory(artifacts.harness) / f"watch-round-{record['round']:06d}.json"
    temporary = destination.with_suffix(".tmp")
    try:
        destination.parent.mkdir(exist_ok=True)
        temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
        temporary.replace(destination)
    except OSError:
        logging.exception("Review cut unavailable at %s", destination)


def windows(run):
    """Pair successive cuts; never bridge a missing full interval."""
    harness = run / "harness"
    if not harness.is_dir() or not (run / "transcripts").is_dir():
        raise ValueError("expected a campaign directory containing harness/ and transcripts/")
    previous = {"round": 0, "credits_spent": "0", "transcript_bytes": {}}
    for path in sorted(review_directory(harness).glob("watch-round-*.json"), key=lambda p: int(p.stem.split("-")[-1])):
        current = json.loads(path.read_text(encoding="utf-8"))
        end = current["round"]
        if (path.name != f"watch-round-{end:06d}.json" or previous["round"] % INTERVAL
                or not previous["round"] < end <= previous["round"] + INTERVAL):
            raise ValueError(f"missing or inconsistent round cut at {path}")
        before, after = previous["transcript_bytes"], current["transcript_bytes"]
        if before.keys() - after.keys():
            raise ValueError(f"transcript disappeared at {path}")
        ranges = {}
        for name, stop in sorted(after.items()):
            start = before.get(name, 0)
            if Path(name).name != name or not name.endswith(".jsonl") or stop < start:
                raise ValueError(f"invalid transcript range at {path}: {name}")
            ranges[name] = [start, stop]
        yield {
            "round_start": previous["round"] + 1, "round_end": end,
            "credits_spent_in_window": str(Decimal(current["credits_spent"]) - Decimal(previous["credits_spent"])),
            "credits_spent": current["credits_spent"], "credits_remaining": current.get("credits_remaining"),
            "token_price_per_1k": current.get("token_price_per_1k"),
            "transcript_byte_ranges": ranges, "legacy": "version" not in current,
        }
        previous = current


def events(run, name, bounds):
    start, stop = bounds
    with (run / "transcripts" / name).open("rb") as source:
        source.seek(start)
        while source.tell() < stop:
            offset = source.tell()
            line = source.readline(stop - offset)
            if not line.endswith(b"\n"):
                raise ValueError(f"incomplete transcript at {name} byte {offset}")
            yield json.loads(line)


def visible_text(message):
    content = message.get("content")
    if isinstance(content, list):
        return any(part.get("type") == "text" and str(part.get("text") or "").strip()
                   for part in content if isinstance(part, dict))
    return isinstance(content, str) and bool(content.strip())


def tool_names(message):
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [call["function"]["name"] for call in calls if isinstance(call, dict)
            and isinstance(call.get("function"), dict) and isinstance(call["function"].get("name"), str)]


def elapsed(start, end):
    if start and end:
        try:
            seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            if seconds >= 0:
                return seconds
        except (ValueError, TypeError):
            pass
    return None


def summarize(run, window):
    compute = dict(calls=0, accepted=0, rejected=0, unanswered_or_unknown=0,
                   turns_with_compute=0, all_compute_rejected_turns=0)
    handoffs = dict(completed=0, absent=0, settled_requests=0, retry_requests=0,
                    measured_seconds=0.0, requests_missing_seconds=0)
    turns = dict(research=0, completion_limit=0, no_tool_call=0, no_visible_output=0,
                 completion_limit_no_tool_call=0, completion_limit_no_visible_output=0)
    totals = Counter()
    reported = Counter()
    missing = Counter()
    responses = 0
    known_kinds = {"compaction_upper_bound", "compaction_retry_upper_bound", "chat_upper_bound"}

    def count_response(message, usage, started, finished):
        nonlocal responses
        responses += 1
        kind = usage.get("request_kind")
        if not usage:
            missing["usage"] += 1
        if kind not in known_kinds:
            missing["request_kind"] += 1
        for field in ("completion_tokens", "reasoning_tokens"):
            value = usage.get(field)
            # Early harnesses logged an omitted reasoning count as zero.
            uncertain = window["legacy"] and field == "reasoning_tokens" and value == 0
            if type(value) is int and value >= 0 and not uncertain:
                totals[field] += value
                reported[field] += 1
            else:
                missing[field] += 1
                if field == "reasoning_tokens":
                    generated = usage.get("completion_tokens")
                    if type(generated) is int and generated >= 0:
                        totals["unknown_split_completion_tokens"] += generated
                    else:
                        missing["unknown_split_completion_tokens"] += 1
        finish = usage.get("finish_reason")
        if not finish:
            missing["finish_reason"] += 1
        if kind in {"compaction_upper_bound", "compaction_retry_upper_bound"}:
            handoffs["settled_requests"] += 1
            handoffs["retry_requests"] += int(kind == "compaction_retry_upper_bound")
            seconds = elapsed(started, finished)
            if seconds is None:
                seconds = usage.get("latency_seconds")
            if seconds is None:
                handoffs["requests_missing_seconds"] += 1
            else:
                handoffs["measured_seconds"] += seconds
        if kind == "chat_upper_bound":
            no_calls = not tool_names(message)
            no_output = no_calls and not visible_text(message)
            limit = finish in {"length", "max_tokens"}
            turns["research"] += 1
            turns["completion_limit"] += limit
            turns["no_tool_call"] += no_calls
            turns["no_visible_output"] += no_output
            turns["completion_limit_no_tool_call"] += limit and no_calls
            turns["completion_limit_no_visible_output"] += limit and no_output

    def finish_compute(requested, outcomes):
        if len(outcomes) > requested:
            raise ValueError(f"more compute replies than calls in {name}")
        if requested:
            accepted, rejected = outcomes.count(True), outcomes.count(False)
            compute["turns_with_compute"] += 1
            compute["calls"] += requested
            compute["accepted"] += accepted
            compute["rejected"] += rejected
            compute["unanswered_or_unknown"] += requested - accepted - rejected
            compute["all_compute_rejected_turns"] += requested == rejected

    for name, bounds in window["transcript_byte_ranges"].items():
        pending = None
        requested, outcomes = 0, []
        started = None
        for event in events(run, name, bounds):
            payload, tag = event["payload"], event["event"]
            if tag == "message":
                role = payload.get("role")
                if role == "user":
                    started = event.get("timestamp")
                elif role == "assistant":
                    if pending is not None:
                        count_response(*pending)
                    finish_compute(requested, outcomes)
                    requested = tool_names(payload).count("compute")
                    outcomes = []
                    pending = (payload, {}, started, event.get("timestamp"))
                    started = None
                elif role == "tool" and payload.get("name") == "compute":
                    try:
                        ok = json.loads(payload["content"]).get("ok")
                    except (ValueError, AttributeError):
                        ok = None
                    outcomes.append(ok if type(ok) is bool else None)
            elif tag == "usage" and pending is not None:
                message, _, start, finish = pending
                count_response(message, payload, start, finish)
                pending = None
            elif tag == "compaction":
                handoffs["completed"] += 1
                handoffs["absent"] += int(payload.get("handoff_source") == "absent")
        if pending is not None:
            count_response(*pending)
        finish_compute(requested, outcomes)
    returned = compute["accepted"] + compute["rejected"]
    compute["rejection_rate_of_decided"] = compute["rejected"] / returned if returned else None
    handoffs["measured_seconds"] = round(handoffs["measured_seconds"], 6)
    reasoning_credits = None
    if window["token_price_per_1k"] is not None and reported["reasoning_tokens"]:
        reasoning_credits = str(Decimal(window["token_price_per_1k"]) * totals["reasoning_tokens"] / 1000)
    return {
        "reported_reasoning_credits": reasoning_credits,
        "unknown_split_requests": missing["reasoning_tokens"],
        "known_completion_tokens_in_unknown_split_requests": totals["unknown_split_completion_tokens"],
        "unknown_split_requests_missing_completion_tokens": missing["unknown_split_completion_tokens"],
        **window, "compute": compute, "handoffs": handoffs, "research_turns": turns,
        "assistant_responses": responses,
        "reported_generated_tokens": totals["completion_tokens"] if reported["completion_tokens"] else None,
        "reported_reasoning_tokens": totals["reasoning_tokens"] if reported["reasoning_tokens"] else None,
        "missing_metadata_responses": {field: missing[field] for field in
                                       ("usage", "request_kind", "finish_reason", "completion_tokens", "reasoning_tokens")},
    }


def queue(run, *, summaries=True):
    scorecard = run / "scorecard.json"
    card = json.loads(scorecard.read_text(encoding="utf-8")) if scorecard.is_file() else {}
    reviewed = end = 0
    pending = []
    for window in windows(run):
        end = window["round_end"]
        ack = review_directory(run / "harness") / f"reviewed-through-{end:06d}.json"
        if ack.exists():
            receipt = json.loads(ack.read_text(encoding="utf-8"))
            if (pending or receipt.get("reviewed_through") != end
                    or receipt.get("verdict") not in VERDICTS or not receipt.get("note")):
                raise ValueError(f"inconsistent review acknowledgment at {ack}")
            if receipt.get("stop_requested") and not (run / "harness/operator-stop-request").is_file():
                incomplete = summarize(run, window) if summaries else window
                pending.append({**incomplete, "retry_stop_acknowledgment": receipt})
            else:
                reviewed = end
        else:
            pending.append(summarize(run, window) if summaries else window)
    state = {"campaign": str(run), "reviewed_through": reviewed, "pending": pending}
    if card.get("status") in {"completed", "aborted"}:
        telemetry = card.get("telemetry", {})
        rounds = telemetry.get("rounds")
        unsettled = telemetry.get("review_unsettled_round")
        if type(rounds) is not int or rounds != end or unsettled is not None:
            state["incomplete_review"] = {"last_settled_cut": end, "terminal_round_count": rounds,
                                          "unsettled_round": unsettled}
    return state


def list_reviews(path):
    if not (path.is_dir() and path.name.startswith("iteration-")
            and path.name.removeprefix("iteration-").isdigit()):
        result = queue(path)
        return result, bool(result["pending"] or result.get("incomplete_review"))
    campaigns = {}
    waiting = []
    errors = {}
    for cell in ("flash", "qwen", "inkling"):
        run = path / cell / "campaign"
        if not (run / "transcripts").is_dir() or not (run / "harness").is_dir():
            waiting.append(cell)
            continue
        try:
            campaigns[cell] = queue(run)
        except (ValueError, OSError, KeyError) as exc:
            errors[cell] = str(exc)
    ready = bool(errors) or any(state["pending"] or state.get("incomplete_review") for state in campaigns.values())
    return {"iteration": str(path), "campaigns": campaigns, "awaiting_campaign_dirs": waiting,
            "review_errors": errors}, ready


def publish_once(destination, receipt):
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        temporary.write((json.dumps(receipt) + "\n").encode())
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, destination)
        except FileExistsError:
            pass


def acknowledge(run, through, verdict, note, *, stop=False):
    if verdict not in VERDICTS or not note.strip() or (stop and verdict != "HARNESS"):
        raise ValueError("supply a verdict and nonblank note; only a verified HARNESS issue may request a stop")
    harness = run / "harness"
    directory = review_directory(harness)
    destination = directory / f"reviewed-through-{through:06d}.json"
    decision = {"reviewed_through": through, "verdict": verdict, "note": note.strip(), "stop_requested": stop}
    if not destination.exists():
        state = queue(run, summaries=False)
        if not state["pending"] or state["pending"][0]["round_end"] != through:
            raise ValueError("acknowledgment must name the first pending window")
        receipt = {**decision, "reviewed_at": datetime.now(timezone.utc).isoformat()}
        publish_once(destination, receipt)
    # Only the winner's decision can acquire the stop marker. Repeating the
    # winning command also recovers a crash between publishing these two links.
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    if any(receipt.get(key) != value for key, value in decision.items()):
        raise ValueError("window already acknowledged with a different decision")
    if stop:
        publish_once(harness / "operator-stop-request", receipt)
    parents = {directory, harness} if stop else {directory}
    for parent in parents:
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("queue", help="show all pending ten-round reviews as JSON")
    listing.add_argument("run", type=Path)
    listing.add_argument("--wait-seconds", type=int, default=0, help="wait up to this long for a pending cut")
    raw = sub.add_parser("transcript", help="emit each original JSONL event for a single window")
    ack = sub.add_parser("acknowledge", help="record the manual verdict for the next window")
    for command in (raw, ack):
        command.add_argument("run", type=Path)
        command.add_argument("through", type=int)
    ack.add_argument("--verdict", choices=VERDICTS, required=True)
    ack.add_argument("--note", required=True)
    ack.add_argument("--stop", action="store_true", help="verified behavior-affecting HARNESS issue: stop at a settled boundary")
    args = parser.parse_args(argv)
    try:
        if args.command == "transcript":
            for window in windows(args.run):
                if window["round_end"] == args.through:
                    for name, bounds in window["transcript_byte_ranges"].items():
                        for event in events(args.run, name, bounds):
                            print(json.dumps(event, ensure_ascii=False))
                    return 0
            raise ValueError("no settled cut at the requested round")
        if args.command == "acknowledge":
            result = acknowledge(args.run, args.through, args.verdict, args.note, stop=args.stop)
        else:
            deadline = time.monotonic() + args.wait_seconds
            while True:
                result, ready = list_reviews(args.run)
                left = deadline - time.monotonic()
                if ready or left <= 0:
                    break
                time.sleep(min(1, left))
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
