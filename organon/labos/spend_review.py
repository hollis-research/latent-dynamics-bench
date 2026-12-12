"""Trusted, opt-in O-007 v1 spend reviews. Never part of entrant context.

The ledger and artifact directory must remain outside the entrant filesystem.
Only the operator command reads the private approval key; alert JSON is output,
never authority. No approval is inferred from elapsed time or edited artifacts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from .phase_spend import PhaseSpendError, _connect_ledger, _decimal, _nanodollars


O007_PROGRAM_ID = "o007-v1"
O009_PROGRAM_ID = "o009-ladder"
O010_PROGRAM_ID = "o010-shiftwork"
SUPPORTED_PROGRAM_IDS = frozenset({O007_PROGRAM_ID, O009_PROGRAM_ID, O010_PROGRAM_ID})
O009_PROGRAM_THRESHOLD_USD = "100"
O009_DRAW_THRESHOLD_USD = "12"
O010_PROGRAM_THRESHOLD_USD = "100"
O010_DRAW_THRESHOLD_USD = "15"
LEGACY_COLLISION_TRIGGERS = ("o002_pause", "o002_stop_at_22")


def o009_ledger_path(base_dir: Path | str | None = None) -> Path:
    """Return the isolated SQLite ledger path for O-009 ladder spend tracking."""
    root = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path(__file__).resolve().parents[2] / "results" / "phase1" / "o009-ladder"
    )
    return root / "phase-spend.sqlite3"


def default_o009_spend_config(base_dir: Path | str | None = None) -> dict[str, Any]:
    """Return isolated O-009 ladder spend review defaults ($100 phase / $12 draw)."""
    ledger = o009_ledger_path(base_dir)
    return {
        "program_id": O009_PROGRAM_ID,
        "program_threshold_usd": O009_PROGRAM_THRESHOLD_USD,
        "draw_threshold_usd": O009_DRAW_THRESHOLD_USD,
        "ledger_path": str(ledger),
        "artifact_dir": str(ledger.parent / "o009-ladder-spend-reviews"),
        "cohort_attempt_ids": (),
    }


def o010_ledger_path(base_dir: Path | str | None = None) -> Path:
    """Return the isolated SQLite ledger path for O-010 API spend tracking."""
    root = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path(__file__).resolve().parents[2] / "results" / "o010"
    )
    return root / "phase-spend.sqlite3"


def default_o010_spend_config(base_dir: Path | str | None = None) -> dict[str, Any]:
    """Return isolated O-010 spend review defaults ($100 phase / $15 run, pause-only)."""
    ledger = o010_ledger_path(base_dir)
    return {
        "program_id": O010_PROGRAM_ID,
        "program_threshold_usd": O010_PROGRAM_THRESHOLD_USD,
        "draw_threshold_usd": O010_DRAW_THRESHOLD_USD,
        "ledger_path": str(ledger),
        "artifact_dir": str(ledger.parent / "spend-reviews"),
        "cohort_attempt_ids": (),
    }


def _assert_program_db_isolated(db: sqlite3.Connection, program_id: str) -> None:
    if program_id in {O009_PROGRAM_ID, O010_PROGRAM_ID}:
        legacy_triggers = [
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' "
                "AND (name IN ('o002_pause', 'o002_stop_at_22') "
                "OR name LIKE 'o002\\_%' ESCAPE '\\')"
            ).fetchall()
        ]
        if legacy_triggers:
            raise PhaseSpendError(
                f"{program_id} cannot share a ledger with legacy o002 triggers: "
                + ", ".join(sorted(legacy_triggers))
            )
    has_programs = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='spend_review_programs'"
    ).fetchone()
    if has_programs:
        for other in SUPPORTED_PROGRAM_IDS - {program_id}:
            if db.execute(
                "SELECT 1 FROM spend_review_programs WHERE program=?",
                (other,),
            ).fetchone():
                raise PhaseSpendError(
                    f"{program_id} cannot share a ledger containing {other}"
                )


class SpendReview:
    def __init__(self, phase, *, draw_id: str, draw_threshold_usd=None,
                 cohort_attempt_ids=(), artifact_dir, program_id: str = O007_PROGRAM_ID,
                 program_threshold_usd=None, snapshot=None, poll_seconds=1.0):
        if not draw_id or program_id not in SUPPORTED_PROGRAM_IDS:
            raise PhaseSpendError("spend review requires an explicit supported draw identity")
        if draw_threshold_usd is None:
            if program_id == O009_PROGRAM_ID:
                draw_threshold_usd = O009_DRAW_THRESHOLD_USD
            elif program_id == O010_PROGRAM_ID:
                draw_threshold_usd = O010_DRAW_THRESHOLD_USD
            else:
                raise PhaseSpendError("o007-v1 spend review requires draw_threshold_usd")
        if program_threshold_usd is None:
            if program_id == O009_PROGRAM_ID:
                program_threshold_usd = O009_PROGRAM_THRESHOLD_USD
            elif program_id == O010_PROGRAM_ID:
                program_threshold_usd = O010_PROGRAM_THRESHOLD_USD
            else:
                program_threshold_usd = "100"
        if cohort_attempt_ids is None:
            cohort_attempt_ids = ()
        if not math.isfinite(poll_seconds) or poll_seconds <= 0:
            raise PhaseSpendError("invalid review polling interval")
        self.phase, self.draw_id, self.program_id = phase, draw_id, program_id
        self.artifact_dir = Path(artifact_dir).resolve()
        self.snapshot, self.poll_seconds = snapshot, poll_seconds
        self._pause_seconds, self._paused_at = 0.0, None
        self.key_path = self.artifact_dir / "operator-approval.key"
        cohort = sorted(set(cohort_attempt_ids))
        if any(type(n) is not int or n <= 0 for n in cohort):
            raise PhaseSpendError("review cohort must contain explicit attempt IDs")
        cohort_json = json.dumps(cohort, separators=(",", ":"))
        program_cap = _nanodollars(_decimal(program_threshold_usd), limit=True)
        draw_cap = _nanodollars(_decimal(draw_threshold_usd), limit=True)
        if min(program_cap, draw_cap) <= 0:
            raise PhaseSpendError("review thresholds must be positive")
        with phase._transaction() as db:
            _assert_program_db_isolated(db, program_id)
            self.artifact_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            db.execute("""
                CREATE TABLE IF NOT EXISTS spend_review_programs (
                    program TEXT PRIMARY KEY, initial_threshold INTEGER NOT NULL,
                    threshold INTEGER NOT NULL, cohort_json TEXT NOT NULL,
                    key_hash TEXT NOT NULL, artifact_dir TEXT NOT NULL)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS spend_review_draws (
                    program TEXT NOT NULL, draw TEXT NOT NULL,
                    initial_threshold INTEGER NOT NULL, threshold INTEGER NOT NULL,
                    PRIMARY KEY(program, draw))
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS spend_review_attempts (
                    attempt INTEGER PRIMARY KEY, program TEXT NOT NULL, draw TEXT)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS spend_reviews (
                    id TEXT PRIMARY KEY, program TEXT NOT NULL, scope TEXT NOT NULL,
                    draw TEXT NOT NULL, threshold INTEGER NOT NULL, used INTEGER NOT NULL,
                    created REAL NOT NULL, approved REAL, operator TEXT, reason TEXT,
                    next_threshold INTEGER, projected INTEGER)
            """)
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS spend_review_pending
                    ON spend_reviews(program,scope,draw) WHERE approved IS NULL
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS spend_review_waits (
                    id TEXT PRIMARY KEY, program TEXT NOT NULL, draw TEXT NOT NULL,
                    review_ids TEXT NOT NULL, started REAL NOT NULL, ended REAL,
                    duration REAL)
            """)
            if "projected" not in {r[1] for r in db.execute("PRAGMA table_info(spend_reviews)")}:
                db.execute("ALTER TABLE spend_reviews ADD COLUMN projected INTEGER")
            row = db.execute("SELECT initial_threshold,cohort_json,key_hash,artifact_dir "
                             "FROM spend_review_programs WHERE program=?", (program_id,)).fetchone()
            if row is None:
                key = secrets.token_hex(32)
                try:
                    fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                except FileExistsError as exc:
                    raise PhaseSpendError("unbound review approval key already exists") from exc
                with os.fdopen(fd, "w") as stream:
                    stream.write(key)
                    stream.flush()
                    os.fsync(stream.fileno())
                db.execute("INSERT INTO spend_review_programs VALUES (?,?,?,?,?,?)",
                           (program_id, program_cap, program_cap, cohort_json,
                            hashlib.sha256(key.encode()).hexdigest(), str(self.artifact_dir)))
                for attempt in cohort:
                    if not db.execute("SELECT 1 FROM attempts WHERE id=?", (attempt,)).fetchone():
                        raise PhaseSpendError("review cohort references a missing attempt")
                    db.execute("INSERT INTO spend_review_attempts VALUES (?,?,NULL)", (attempt, program_id))
            elif (row[0], row[1], row[3]) != (program_cap, cohort_json, str(self.artifact_dir)):
                raise PhaseSpendError("review program disagrees with its frozen cohort or policy")
            db.execute("INSERT OR IGNORE INTO spend_review_draws VALUES (?,?,?,?)",
                       (program_id, draw_id, draw_cap, draw_cap))
            if db.execute("SELECT initial_threshold FROM spend_review_draws WHERE program=? AND draw=?",
                          (program_id, draw_id)).fetchone()[0] != draw_cap:
                raise PhaseSpendError("draw review threshold disagrees with durable policy")

    @property
    def pause_seconds(self):
        return self._pause_seconds + (time.monotonic() - self._paused_at if self._paused_at is not None else 0)

    def bind_attempt(self, db, attempt):
        db.execute("INSERT INTO spend_review_attempts VALUES (?,?,?)",
                   (attempt, self.program_id, self.draw_id))
        # Crossing is latched while this reservation is in flight. The admitted
        # request completes normally; the next request boundary waits even if
        # the eventual receipt reduces exposure below the crossed threshold.
        self.check(db)

    def check(self, db):
        """Return pending review IDs in the caller's reservation transaction."""
        program = db.execute("SELECT threshold FROM spend_review_programs WHERE program=?",
                             (self.program_id,)).fetchone()[0]
        draw = db.execute("SELECT threshold FROM spend_review_draws WHERE program=? AND draw=?",
                          (self.program_id, self.draw_id)).fetchone()[0]
        rows = db.execute("SELECT r.draw,COALESCE(a.billed,a.reserved) FROM attempts a "
                          "JOIN spend_review_attempts r ON r.attempt=a.id WHERE r.program=?",
                          (self.program_id,)).fetchall()
        for scope, identity, threshold, used in (
            ("program", "", program, sum(r[1] for r in rows)),
            ("draw", self.draw_id, draw, sum(r[1] for r in rows if r[0] == self.draw_id)),
        ):
            if used >= threshold:
                db.execute("INSERT OR IGNORE INTO spend_reviews "
                           "(id,program,scope,draw,threshold,used,created) VALUES (?,?,?,?,?,?,?)",
                           (secrets.token_hex(16), self.program_id, scope, identity, threshold, used, time.time()))
        return tuple(r[0] for r in db.execute(
            "SELECT id FROM spend_reviews WHERE program=? AND approved IS NULL "
            "AND (scope='program' OR draw=?) ORDER BY created,id", (self.program_id, self.draw_id)))

    def _safe_snapshot(self):
        raw = self.snapshot() if self.snapshot else {}
        result = {}
        # No arbitrary payload, path, prompt, token, score, or hidden-state strings.
        for key in ("requests", "request_allowance", "credits_remaining", "credits_spent"):
            value = raw.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                result[key] = value
        trace = []
        tools = {"run_experiment", "build_instrument", "configure_experiment", "attach_instrument",
                 "register_prediction", "read_predictions", "validate_predictor", "declare_complete",
                 "read_sensors", "read_csv", "read_file", "list_files", "write_file", "campaign_status",
                 "compute", "score_predictor", "submit_predictor",
                 # Shiftwork / O-010 tool names
                 "shell_exec", "edit_file", "delete_file", "place_order", "poll_order", "list_orders",
                 "end_shift", "wake_at", "wake_on", "submit_background_job", "poll_background_jobs",
                 "ledger_statement", "validate_decision", "submit_decision", "declare_finish"}
        for item in raw.get("trace_excerpt", [])[-12:]:
            if not isinstance(item, dict):
                continue
            safe = {k: v for k, v in item.items() if k in {"request", "round", "tool_calls"} and type(v) is int}
            if item.get("tool") in tools:
                safe["tool"] = item["tool"]
            if type(item.get("accepted")) is bool:
                safe["accepted"] = item["accepted"]
            if safe:
                trace.append(safe)
        result["trace_excerpt"] = trace
        return result

    def request_program_review(self, db, *, projected_nanos):
        """Request approval before admitting a projected draw; do not charge it.

        The caller commits this event before raising a pre-admission refusal.
        Actual exposure and the prospective total are separately recorded.
        """
        if type(projected_nanos) is not int or projected_nanos < 0:
            raise PhaseSpendError("invalid program admission projection")
        threshold = db.execute("SELECT threshold FROM spend_review_programs WHERE program=?",
                               (self.program_id,)).fetchone()[0]
        used = db.execute("SELECT COALESCE(SUM(COALESCE(a.billed,a.reserved)),0) "
                          "FROM attempts a JOIN spend_review_attempts r ON r.attempt=a.id "
                          "WHERE r.program=?", (self.program_id,)).fetchone()[0]
        if projected_nanos <= threshold:
            raise PhaseSpendError("program admission projection does not require review")
        db.execute("INSERT OR IGNORE INTO spend_reviews "
                   "(id,program,scope,draw,threshold,used,created,projected) VALUES (?,?,?,?,?,?,?,?)",
                   (secrets.token_hex(16), self.program_id, "program", "", threshold,
                    used, time.time(), projected_nanos))
        return tuple(r[0] for r in db.execute("SELECT id FROM spend_reviews WHERE program=? "
                    "AND scope='program' AND approved IS NULL ORDER BY created,id", (self.program_id,)))

    def write_alerts(self, review_ids):
        """Publish trusted review evidence after the caller commits the event."""
        self._write_alerts(review_ids)

    def _write_alerts(self, review_ids):
        snapshot = self._safe_snapshot()
        with closing(_connect_ledger(self.phase.path)) as db:
            db.row_factory = sqlite3.Row
            for review_id in review_ids:
                row = dict(db.execute("SELECT * FROM spend_reviews WHERE id=?", (review_id,)).fetchone())
                alert = {**row, "kind": "operator_spend_review", "recipients": ["Lead Researcher", "PI"],
                         "paused_draw": self.draw_id, "threshold_usd": row["threshold"] / 1e9,
                         "spend_usd": row["used"] / 1e9, **snapshot}
                if row.get("projected") is not None:
                    alert["projected_exposure_usd"] = row["projected"] / 1e9
                # Each waiter has its own snapshot; the shared program event is unique.
                target = self.artifact_dir / (review_id + "-" + hashlib.sha256(self.draw_id.encode()).hexdigest()[:12] + ".json")
                temporary = target.with_suffix(".tmp-" + secrets.token_hex(4))
                with temporary.open("x") as stream:
                    json.dump(alert, stream, indent=2, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(target)

    def _poll_pending_readonly(self):
        """Poll pending reviews with read-only SELECTs; write only if a threshold newly trips."""
        with closing(_connect_ledger(self.phase.path)) as db:
            program_threshold = db.execute(
                "SELECT threshold FROM spend_review_programs WHERE program=?",
                (self.program_id,),
            ).fetchone()[0]
            draw_threshold = db.execute(
                "SELECT threshold FROM spend_review_draws WHERE program=? AND draw=?",
                (self.program_id, self.draw_id),
            ).fetchone()[0]
            rows = db.execute(
                "SELECT r.draw,COALESCE(a.billed,a.reserved) FROM attempts a "
                "JOIN spend_review_attempts r ON r.attempt=a.id WHERE r.program=?",
                (self.program_id,),
            ).fetchall()
            open_reviews = db.execute(
                "SELECT id,scope FROM spend_reviews WHERE program=? AND approved IS NULL "
                "AND (scope='program' OR draw=?) ORDER BY created,id",
                (self.program_id, self.draw_id),
            ).fetchall()
        program_used = sum(r[1] for r in rows)
        draw_used = sum(r[1] for r in rows if r[0] == self.draw_id)
        pending = tuple(r[0] for r in open_reviews)
        open_scopes = {r[1] for r in open_reviews}
        if (
            (program_used >= program_threshold and "program" not in open_scopes)
            or (draw_used >= draw_threshold and "draw" not in open_scopes)
        ):
            with self.phase._transaction() as db:
                pending = self.check(db)
        return pending

    def wait(self, review_ids):
        """Block this live stack until explicit approval; never impose a timeout."""
        if not review_ids:
            return
        wait_id = secrets.token_hex(16)
        self._paused_at = time.monotonic()
        with self.phase._transaction() as db:
            db.execute("INSERT INTO spend_review_waits VALUES (?,?,?,?,?,NULL,NULL)",
                       (wait_id, self.program_id, self.draw_id, json.dumps(review_ids), time.time()))
        try:
            self._write_alerts(review_ids)
            while True:
                self.phase.check_operation_deadline()
                pending = self._poll_pending_readonly()
                if not pending:
                    return
                if pending != review_ids:
                    review_ids = pending
                    self._write_alerts(review_ids)
                self.phase.check_operation_deadline(self.poll_seconds)
                time.sleep(self.poll_seconds)
        finally:
            duration = time.monotonic() - self._paused_at
            self._pause_seconds += duration
            self._paused_at = None
            with self.phase._transaction() as db:
                db.execute("UPDATE spend_review_waits SET ended=?,duration=? WHERE id=?",
                           (time.time(), duration, wait_id))

    def approve(self, review_id, *, operator, reason, approval_key):
        """Operator-only capability. Approve exactly one pending threshold doubling."""
        if not isinstance(operator, str) or not operator.strip() or not isinstance(reason, str) or not reason.strip():
            raise PhaseSpendError("review approval requires operator and reason")
        with self.phase._transaction() as db:
            expected = db.execute("SELECT key_hash FROM spend_review_programs WHERE program=?", (self.program_id,)).fetchone()[0]
            if not isinstance(approval_key, str) or not hmac.compare_digest(expected, hashlib.sha256(approval_key.encode()).hexdigest()):
                raise PhaseSpendError("invalid operator approval capability")
            row = db.execute("SELECT scope,draw,threshold,approved FROM spend_reviews WHERE id=? AND program=?",
                             (review_id, self.program_id)).fetchone()
            if row is None or row[3] is not None:
                raise PhaseSpendError("review approval is unknown or already consumed")
            scope, draw, threshold, _ = row
            if scope == "program":
                result = db.execute("UPDATE spend_review_programs SET threshold=? WHERE program=? AND threshold=?",
                                    (threshold * 2, self.program_id, threshold))
            else:
                result = db.execute("UPDATE spend_review_draws SET threshold=? WHERE program=? AND draw=? AND threshold=?",
                                    (threshold * 2, self.program_id, draw, threshold))
            if result.rowcount != 1:
                raise PhaseSpendError("stale review approval threshold")
            db.execute("UPDATE spend_reviews SET approved=?,operator=?,reason=?,next_threshold=? WHERE id=?",
                       (time.time(), operator.strip(), reason.strip(), threshold * 2, review_id))
        return threshold * 2

    def report(self):
        with closing(_connect_ledger(self.phase.path)) as db:
            db.row_factory = sqlite3.Row
            reviews = [dict(r) for r in db.execute("SELECT * FROM spend_reviews WHERE program=? AND (scope='program' OR draw=?) ORDER BY created,id",
                                                   (self.program_id, self.draw_id))]
            pauses = [dict(r) for r in db.execute("SELECT * FROM spend_review_waits WHERE program=? AND draw=? ORDER BY started,id",
                                                  (self.program_id, self.draw_id))]
        return {"program": self.program_id, "draw": self.draw_id, "reviews": reviews,
                "pauses": pauses, "pause_seconds": self.pause_seconds}
