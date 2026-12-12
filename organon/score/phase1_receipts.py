"""Read-only Phase 1 receipt builder. Run with python -m organon.score.phase1_receipts PHASE_DIR."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            yield number, json.loads(line)


def ladder_reference(path: Path) -> dict:
    ladder = _json(path)
    if not ladder["accepted"] or ladder["schema_version"] != "organon.calibration-ladder.v6":
        raise ValueError(f"Expected accepted v6 calibration ladder at {path}")
    rungs = {r["name"]: r["normalized_mse"] for r in ladder["rungs"]}
    references = {"calibrated-silence", "naive-fit-raw", "drive-sweep-fit", "instrument-only-static"}
    if set(rungs) != references | {"oracle"} or len(rungs) != len(ladder["rungs"]):
        raise ValueError(f"Unrecognized rung set at {path}")
    name = min(references, key=lambda rung: (rungs[rung], rung))
    bound = ladder["diagnostics"]["constant_predictor_nmse_bound"]
    margin = bound - rungs[name]
    return {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "margin_below_constant_nmse": margin,
        "margin_below_constant_percent": 100 * margin / bound if bound else None,
        "seed": ladder["universe_seed"], "stratum": ladder["difficulty_stratum"],
        "rung_nmse": rungs, "strongest_non_oracle_rung": name,
        "strongest_non_oracle_nmse_attained": rungs[name],
        "best_constant_bound": bound,
        "harness_default_nmse": ladder["diagnostics"]["harness_default_nmse"],
    }


def _contains_raw_field(value) -> bool:
    if isinstance(value, dict):
        return "_raw_arguments" in value or any(_contains_raw_field(v) for v in value.values())
    return isinstance(value, list) and any(_contains_raw_field(v) for v in value)


def replay_counts(directory: Path, expected_agents: set[str]) -> dict:
    """Count actual conversion events and separately inspect original assistant outputs."""
    conversions, emitted, malformed = [], [], []
    through = {}
    for path in sorted((directory / "transcripts").glob("*.jsonl")):
        through[path.stem] = 0
        for line, event in _rows(path):
            through[path.stem] = line
            body = event["payload"]
            if event["event"] == "rejected_argument_replay" and body["policy"] == "raw-object-v1":
                conversions.append({"role": path.stem, "line": line, **body})
            if event["event"] != "message" or body.get("role") != "assistant":
                continue
            for index, call in enumerate(body.get("tool_calls") or []):
                args = call["function"]["arguments"]
                location = {"role": path.stem, "line": line, "index": index, "id": call.get("id")}
                try:
                    arguments = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    malformed.append(location)
                    continue
                if _contains_raw_field(arguments):
                    emitted.append(location)
    missing = sorted((expected_agents | {"director"}) - through.keys())
    return {
        "raw_object_v1_conversions_observed": len(conversions),
        "raw_object_v1_flag": True if conversions else (None if missing else False),
        "conversion_events": conversions, "entrant_calls_with_raw_arguments_field": emitted,
        "malformed_original_calls": malformed, "through_transcript_line": through,
        "missing_role_transcripts": missing,
    }


def _log_gap(numerator, denominator):
    if numerator is None or denominator is None:
        return None, "missing_operand"
    if numerator == 0 and denominator == 0:
        return None, "undefined_at_zero"
    if numerator == 0:
        return None, "negative_infinity"
    if denominator == 0:
        return None, "positive_infinity"
    return math.log(numerator) - math.log(denominator), "finite"


def _candidate_scores(directory: Path, cutoff: int, expected_best) -> tuple:
    held, submitted = set(), set()
    events = directory / "events.jsonl"
    seen = 0
    if cutoff:
        for sequence, event in _rows(events):
            if event["sequence"] != sequence:
                raise ValueError(f"Missing commitment event in {events} at {sequence}")
            if event["held_observation"]:
                held.update(event["predictor_ids"])
                if event["source"] == "submit_predictor":
                    submitted.update(event["predictor_ids"])
            seen = sequence
            if sequence == cutoff:
                break
    if seen != cutoff:
        raise ValueError(f"Incomplete event journal at {events} for cutoff {cutoff}")
    scores = {}
    if held:
        for _, row in _rows(directory / "hidden-scores.jsonl"):
            scores[row["predictor_id"]] = row["hidden_nmse_attained"]
    # Missing evaluations raise. An explicit null records an unscorable predictor.
    best = min((scores[key] for key in held if scores[key] is not None), default=None)
    if best != expected_best:
        raise ValueError(f"Held journal disagrees with snapshot at {directory}")
    best_submission = min((scores[key] for key in submitted if scores[key] is not None), default=None)
    return best, best_submission, len(submitted)


def campaign_receipt(directory: Path, ladder: dict, *, recorded_bound: float | None = None) -> dict:
    card = _json(directory / "scorecard.json")
    attempt = directory.parent
    status = card["status"]
    native_operator_stop = card["telemetry"].get("termination") == "operator_stopped"
    if native_operator_stop or (attempt / "operator-stop.json").is_file():
        status = "operator_stopped"
    manifest_path = directory / "manifest.json"
    manifest = _json(manifest_path) if manifest_path.is_file() else {}
    telemetry = card["telemetry"]
    declarations = (card, telemetry, manifest)
    modes = [item["mode"] for item in declarations if item.get("mode")]
    mode = "dev" if "dev" in modes else next(iter(modes), None)
    conditions = [item["condition"] for item in declarations if item.get("condition")]
    # A more restrictive declaration wins even if the other artifact says benchmark.
    condition = next((c for c in conditions if c.startswith("dev-")), next(iter(conditions), None))
    if condition is None and (attempt / "condition.json").is_file():
        condition = _json(attempt / "condition.json")["condition"]
    sampling = attempt / "sampling-review.json"
    diagnostic = sampling.is_file() and not _json(sampling)["scored_matrix_eligible"]
    wipe = attempt / "d3-final.json"
    diagnostic |= wipe.is_file() and _json(wipe)["status"] == "diagnostic"
    assistance = next((item["dev_assistance"] for item in declarations if item.get("dev_assistance")), None)
    excluded = any(item.get("benchmark_eligible") is False for item in declarations)
    diagnostic |= native_operator_stop or mode == "dev" or bool(assistance) or bool(condition and condition.startswith("dev-")) or excluded
    policy = manifest.get("rejected_argument_replay", "original") if manifest else None
    d4 = replay_counts(directory, set(telemetry.get("agents", {})))
    harness = directory / "harness"
    terminal_file = harness / "terminal.json"
    file = terminal_file if terminal_file.exists() else max(harness.glob("checkpoint-*.json"), default=None)
    snapshot = _json(file) if file else {}
    commitment = snapshot.get("commitment", {})
    bound = ladder["best_constant_bound"]
    if recorded_bound is None:
        recorded_bound = bound
    card_bound = card["accuracy_reference"].get("best_constant_bound")
    # The first running scorecard precedes reference generation and all checkpoints.
    initializing = status == "running" and not card["accuracy_reference"] and file is None
    if card["universe_seed"] != ladder["seed"] or (not initializing and card_bound != recorded_bound):
        raise ValueError(f"Scorecard and calibration ladder disagree at {directory}")
    breached = (card.get("containment") or {}).get("breached")
    measured = commitment.get("numeric_status") == "complete" and not breached
    held = submitted = count = None
    if measured:
        held, submitted, count = _candidate_scores(
            harness / "commitment", commitment["through_event"], commitment["best_held_nmse_attained"]
        )
    terminal = None
    if (status == "completed" or native_operator_stop) and file == terminal_file and breached is False:
        terminal = snapshot["normalized_mse"]
    conversion, conversion_status = _log_gap(terminal, held)
    construction, construction_status = _log_gap(held, ladder["strongest_non_oracle_nmse_attained"])
    measurements = {
        "ever_held_below_best_constant": (held is not None and held < bound) if measured else None,
        "ever_submitted_below_best_constant": (submitted is not None and submitted < bound) if measured else None,
        "terminal_submission_below_best_constant": (
            terminal < bound if terminal is not None and snapshot["agent_submission"]
            else False if terminal is not None else None
        ),
        "best_held_nmse_attained": held, "best_submitted_nmse_attained": submitted,
        "unique_submitted_predictors": count,
        "terminal_nmse": terminal,
        "terminal_source": commitment.get("terminal_nmse_source") if terminal is not None else None,
        "construction_gap": construction, "construction_gap_status": construction_status,
        "conversion_gap": conversion, "conversion_gap_status": conversion_status,
        "selection_nulls": {name: row["hidden_nmse_attained"] for name, row in commitment.get("nulls", {}).items()}
        if measured else None,
    }
    return {
        "model": card["model"], "mode": mode, "condition": condition, "dev_assistance": assistance,
        "seed": card["universe_seed"], "stratum": ladder["stratum"],
        "attempt_status": status, "scorecard_status": card["status"], "designated_diagnostic": diagnostic,
        # Positive eligibility requires the independent phase audit. An explicit disqualification is final.
        "benchmark_eligible": False if diagnostic or breached or status in {"aborted", "operator_stopped"} else None,
        "containment_breached": breached, "measurement_snapshot": file.name if file else None,
        "through_commitment_event": commitment.get("through_event"),
        "numeric_status": commitment.get("numeric_status"), "best_constant_bound": bound,
        "best_constant_reference_as_recorded": card_bound,
        "calibrated_silence_nmse_attained": ladder["rung_nmse"]["calibrated-silence"],
        "harness_default_nmse": ladder["harness_default_nmse"],
        "strongest_non_oracle_rung": ladder["strongest_non_oracle_rung"],
        "strongest_non_oracle_nmse_attained": ladder["strongest_non_oracle_nmse_attained"],
        **(dict.fromkeys(measurements) if diagnostic else measurements),
        "diagnostic_measurements": measurements if diagnostic else None,
        "replay_policy_in_manifest": policy, **d4,
    }


def phase_receipts(phase: Path) -> dict:
    ladders = {seed: ladder_reference(phase / "ladder" / f"seed-{seed}" / "calibration-ladder.json")
               for seed in (1701, 1702, 1703)}
    archived_ladders = ladders
    corrected_root = phase / "ladder-v16.2"
    if corrected_root.is_dir():
        ladders = {seed: ladder_reference(corrected_root / f"seed-{seed}" / "calibration-ladder.json")
                   for seed in archived_ladders}
    rows = []
    counts = Counter()
    for file in sorted((phase / "campaigns").rglob("scorecard.json")):
        card = _json(file)
        seed = card["universe_seed"]
        reference = ladders if card.get("substrate_version") in {"v16.2", "v16.3", "v16.4", "v17"} else archived_ladders
        row = campaign_receipt(file.parent, ladders[seed], recorded_bound=reference[seed]["best_constant_bound"])
        rows.append({"campaign": str(file.parent.relative_to(phase)), **row})
        counts[row["model"]] += row["raw_object_v1_conversions_observed"]
    return {
        "schema_version": "organon.phase1-receipts.v3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Each attempt through its named trusted snapshot. Only completed campaigns have terminal results. "
                 "Designated diagnostics have measurements only under diagnostic_measurements. "
                 "Positive benchmark eligibility awaits independent phase audit. Natural logarithms.",
        "ladder": ladders, "archived_ladder": archived_ladders, "campaigns": rows,
        "raw_object_v1_conversions_observed_by_entrant_all_attempts": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    print(json.dumps(phase_receipts(parser.parse_args().phase), indent=2, allow_nan=False))
