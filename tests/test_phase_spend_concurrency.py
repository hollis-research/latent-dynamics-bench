"""Concurrency, WAL mode, and draw-scoped isolation tests for PhaseSpend & SpendReview."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from organon.labos.spend_review import SpendReview
from workcell.spend import (
    DEFAULT_DRAW_THRESHOLD_USD,
    DEFAULT_PROGRAM_THRESHOLD_USD,
    create_phase_spend_and_review,
)

MODEL = "google/gemini-4-neon"
PIN = "google-ai-studio/flex"


def _write_policy(tmp_path: Path, *, limit_usd: str = "200.00") -> Path:
    catalog = {
        "data": {
            "id": MODEL,
            "endpoints": [
                {
                    "tag": PIN,
                    "provider_name": "Google AI Studio",
                    "context_length": 128_000,
                    "pricing": {
                        "prompt": "0.000001",
                        "completion": "0.000004",
                        "internal_reasoning": "0.000004",
                    },
                }
            ],
        }
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "ledger": "phase-spend.sqlite3",
                "limit_usd": limit_usd,
                "routes": {MODEL: {"pin": PIN, "catalog": "catalog.json"}},
            }
        ),
        encoding="utf-8",
    )
    return policy


def test_wal_mode_and_precreated_tables(tmp_path: Path) -> None:
    policy = _write_policy(tmp_path)
    phase = PhaseSpend(str(policy))

    with closing(sqlite3.connect(phase.path, timeout=60.0)) as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    assert str(mode).lower() == "wal"
    assert {"budget", "attempts", "route_cooldowns", "request_bounds", "stream_attempts"} <= tables


def test_eight_concurrent_threads_reserve_and_settle_without_locks(tmp_path: Path) -> None:
    policy = _write_policy(tmp_path)
    artifact_dir = tmp_path / "spend_reviews"
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def worker(idx: int) -> int:
        try:
            barrier.wait(timeout=10.0)
            phase, _review = create_phase_spend_and_review(
                run_id=f"thread-draw-{idx}",
                policy_path=policy,
                artifact_dir=artifact_dir,
                draw_threshold_usd="40.00",
                program_threshold_usd="150.00",
                poll_seconds=0.01,
            )
            for turn in range(5):
                attempt = phase.reserve(
                    MODEL,
                    1_000_000,
                    stream_request_sha256=f"sha-{idx}-{turn}",
                    request_bound={"input_tokens": 100, "output_tokens": 50},
                )
                phase.record_generation_header(attempt, f"gen-{idx}-{turn}")
                phase.record_bound_receipt(attempt, {"prompt_tokens": 90, "completion_tokens": 20})
                phase.settle(
                    attempt,
                    "0.0005",
                    f"gen-{idx}-{turn}",
                    stream_response={"id": f"gen-{idx}-{turn}"},
                )
            return phase.draw_billed_nanos() or 0
        except BaseException as exc:  # pragma: no cover - collected for assertion
            errors.append(exc)
            raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))

    assert not errors
    assert results == [2_500_000] * 8

    with closing(sqlite3.connect(tmp_path / "phase-spend.sqlite3", timeout=60.0)) as db:
        assert str(db.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='settled'").fetchone()[0] == 40
        assert db.execute("SELECT COUNT(*) FROM stream_attempts WHERE status='completed'").fetchone()[0] == 40
        assert db.execute("SELECT COUNT(*) FROM request_bounds").fetchone()[0] == 40


def test_eight_concurrent_processes_startup_and_settle_without_locks(tmp_path: Path) -> None:
    policy = _write_policy(tmp_path)
    artifact_dir = tmp_path / "spend_reviews"
    repo_root = str(Path(__file__).resolve().parents[1])
    start_at = time.time() + 0.4

    worker_code = """
import sys, time
sys.path.insert(0, sys.argv[1])
from workcell.spend import create_phase_spend_and_review

policy, artifact_dir, run_id, start_at = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
wait = start_at - time.time()
if wait > 0:
    time.sleep(wait)

phase, _ = create_phase_spend_and_review(
    run_id=run_id,
    policy_path=policy,
    artifact_dir=artifact_dir,
    draw_threshold_usd="40.00",
    program_threshold_usd="150.00",
)
for turn in range(3):
    attempt = phase.reserve("google/gemini-4-neon", 1_000_000, stream_request_sha256=f"{run_id}-{turn}")
    phase.settle(attempt, "0.0002", f"gen-{run_id}-{turn}", stream_response={"ok": True})
"""

    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker_code,
                repo_root,
                str(policy),
                str(artifact_dir),
                f"proc-draw-{i}",
                str(start_at),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(8)
    ]

    failures = []
    for i, proc in enumerate(procs):
        out, err = proc.communicate(timeout=30)
        if proc.returncode != 0:
            failures.append((i, proc.returncode, out, err))

    assert not failures, f"Subprocess startup/ledger failures: {failures}"
    with closing(sqlite3.connect(tmp_path / "phase-spend.sqlite3", timeout=60.0)) as db:
        assert str(db.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='settled'").fetchone()[0] == 24


def test_unknown_and_dead_pending_are_draw_scoped_while_excess_and_limit_remain_global(
    tmp_path: Path,
) -> None:
    policy = _write_policy(tmp_path, limit_usd="5.00")
    artifact_dir = tmp_path / "spend_reviews"

    # 1. Run A leaves an 'unknown' row: Run A is blocked, Run B is NOT poisoned.
    phase_a, _ = create_phase_spend_and_review(
        run_id="draw-a",
        policy_path=policy,
        artifact_dir=artifact_dir,
        draw_threshold_usd="40.00",
        program_threshold_usd="150.00",
    )
    phase_b, _ = create_phase_spend_and_review(
        run_id="draw-b",
        policy_path=policy,
        artifact_dir=artifact_dir,
        draw_threshold_usd="40.00",
        program_threshold_usd="150.00",
    )

    a_unknown = phase_a.reserve(MODEL, 500_000)
    phase_a.unknown(a_unknown)

    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        phase_a.reserve(MODEL, 100_000)

    b1 = phase_b.reserve(MODEL, 500_000)
    phase_b.settle(b1, "0.0005", "gen-b1")

    # 2. Run C crashes with a dead PID leaving a 'pending' row:
    #    Run B is NOT poisoned, while a resumed Run C (same draw_id, new PID) IS blocked.
    dead_script = (
        f"import sys, os; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
        "from workcell.spend import create_phase_spend_and_review; "
        f"p, _ = create_phase_spend_and_review(run_id='draw-c', policy_path={str(policy)!r}, "
        f"artifact_dir={str(artifact_dir)!r}, draw_threshold_usd='40.00', program_threshold_usd='150.00'); "
        f"p.reserve({MODEL!r}, 250_000); os._exit(19)"
    )
    dead_proc = subprocess.run([sys.executable, "-c", dead_script], check=False)
    assert dead_proc.returncode == 19

    # Run B still reserves & settles cleanly!
    b2 = phase_b.reserve(MODEL, 500_000)
    phase_b.settle(b2, "0.0005", "gen-b2")

    # Resumed Run C (same draw_id) still catches its own dead-PID pending hold.
    phase_c_resumed, _ = create_phase_spend_and_review(
        run_id="draw-c",
        policy_path=policy,
        artifact_dir=artifact_dir,
        draw_threshold_usd="40.00",
        program_threshold_usd="150.00",
    )
    with pytest.raises(PhaseSpendError, match="interrupted request needs billing reconciliation"):
        phase_c_resumed.reserve(MODEL, 100_000)

    # 3. Run B creates a global 'excess' row: BOTH Run B and a fresh Run D fail closed!
    b3 = phase_b.reserve(MODEL, 100_000)
    with pytest.raises(PhaseSpendError, match="exceeded its reservation"):
        phase_b.settle(b3, "0.0002", "gen-b3-excess")

    phase_d, _ = create_phase_spend_and_review(
        run_id="draw-d",
        policy_path=policy,
        artifact_dir=artifact_dir,
        draw_threshold_usd="40.00",
        program_threshold_usd="150.00",
    )
    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        phase_d.reserve(MODEL, 100_000)

    # 4. Global `limit` still enforces hard cap across all rows for non-SpendReview callers.
    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()
    direct_policy = _write_policy(direct_dir, limit_usd="1.00")
    direct_one = PhaseSpend(str(direct_policy))
    direct_two = PhaseSpend(str(direct_policy))
    a_dir = direct_one.reserve(MODEL, 600_000_000)
    direct_one.settle(a_dir, "0.60", "gen-dir-1")
    with pytest.raises(PhaseSpendError, match="phase spend limit"):
        direct_two.reserve(MODEL, 450_000_000)


def test_spend_review_wait_polls_readonly_without_write_transactions(tmp_path: Path) -> None:
    policy = _write_policy(tmp_path)
    phase, review = create_phase_spend_and_review(
        run_id="readonly-poll-draw",
        policy_path=policy,
        artifact_dir=tmp_path / "spend_reviews",
        draw_threshold_usd="1.00",
        program_threshold_usd="100.00",
        poll_seconds=0.01,
    )

    attempt = phase.reserve(MODEL, 1_500_000_000)  # $1.50 >= $1.00 draw threshold
    phase.settle(attempt, "1.50", "gen-trigger")

    tx_count = 0
    orig_tx = phase._transaction

    def counting_tx():
        nonlocal tx_count
        tx_count += 1
        return orig_tx()

    phase._transaction = counting_tx  # type: ignore[method-assign]

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(phase.wait_for_spend_review)

        deadline = time.monotonic() + 3.0
        pending_reviews = []
        while time.monotonic() < deadline:
            pending_reviews = [r for r in review.report()["reviews"] if r["approved"] is None]
            pauses = [p for p in review.report()["pauses"] if p["ended"] is None]
            if pending_reviews and pauses:
                break
            time.sleep(0.005)
        assert pending_reviews

        # Let wait() spin through multiple poll cycles while paused.
        tx_before_sleep = tx_count
        time.sleep(0.08)
        tx_during_wait = tx_count
        # Read-only polling must NOT acquire BEGIN IMMEDIATE write transactions on every poll.
        assert tx_during_wait == tx_before_sleep

        review.approve(
            pending_reviews[0]["id"],
            operator="pi",
            reason="readonly poll verified",
            approval_key=review.key_path.read_text(encoding="utf-8"),
        )
        fut.result(timeout=3.0)


def test_create_phase_spend_and_review_supports_custom_thresholds(tmp_path: Path) -> None:
    assert DEFAULT_PROGRAM_THRESHOLD_USD == "100"
    assert DEFAULT_DRAW_THRESHOLD_USD == "15"

    policy = _write_policy(tmp_path)
    artifact_dir = tmp_path / "spend_reviews"
    phase, review = create_phase_spend_and_review(
        run_id="custom-threshold-draw",
        policy_path=policy,
        artifact_dir=artifact_dir,
        draw_threshold_usd="40.00",
        program_threshold_usd="150.00",
    )

    with closing(sqlite3.connect(phase.path, timeout=60.0)) as db:
        prog_row = db.execute(
            "SELECT initial_threshold, threshold FROM spend_review_programs WHERE program=?",
            (review.program_id,),
        ).fetchone()
        draw_row = db.execute(
            "SELECT initial_threshold, threshold FROM spend_review_draws WHERE program=? AND draw=?",
            (review.program_id, review.draw_id),
        ).fetchone()

    assert prog_row == (150_000_000_000, 150_000_000_000)
    assert draw_row == (40_000_000_000, 40_000_000_000)
