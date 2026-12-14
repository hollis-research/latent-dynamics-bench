"""Regression tests for scripts/export_epoch_eci.py.

Covers:
1. Post-aggregation ECI clipping (no Jensen's inequality upward bias when negative
   and positive seed scores are averaged).
2. Seed-clustered secondary metric means on replicated seeds (`outer_p_norm_mean`,
   `textbook_p_norm_mean`, `batch_rejection_prob_mean`, `api_cost_usd_mean`, and
   `d_net_mean`) while retaining run-summed `api_cost_usd_total`.
3. Consistency check against the certified rev 2 `bootstrap_L{1,2,3}.json` outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.export_epoch_eci import (
    CSV_COLUMNS,
    build_epoch_eci_export,
    get_frozen_bioreactor_physics_sha256,
    to_eci_scale,
    write_epoch_eci_outputs,
)


def _write_run(
    root: Path,
    name: str,
    *,
    tier: str,
    seed: int,
    model: str = "acme/model-x",
    alias: str = "model-x",
    provider_pin: str = "acme/us",
    d_recipe: float,
    d_net: float,
    p_score: float,
    outer_p_norm: float,
    textbook_p_norm: float,
    batch_rejection_prob: float,
    api_cost_usd: float,
) -> Path:
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    phys_sha = get_frozen_bioreactor_physics_sha256()
    summary: dict[str, Any] = {
        "run_id": name,
        "world_id": "bioreactor",
        "tier": tier,
        "seed": seed,
        "model": model,
        "alias": alias,
        "provider_pin": provider_pin,
        "reasoning_effort": "high",
        "world_physics_sha256": phys_sha,
        "tier_revision": "LDB-v2.0",
        "git_commit": "deadbeef",
        "git_dirty": False,
        "containment_passed": True,
        "audit_passed": True,
        "scores_voided": False,
        "total_api_cost_usd_client": api_cost_usd,
        "decision_eval": {
            "d_quoted": True,
            "d_recipe_score": d_recipe,
            "d_net_score": d_net,
            "batch_rejection_prob": batch_rejection_prob,
        },
        "prediction_score": {
            "p_score": p_score,
            "outer_p_norm": outer_p_norm,
            "textbook_p_norm": textbook_p_norm,
        },
    }
    (rdir / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return rdir


def test_eci_clips_after_seed_clustered_averaging_no_jensen_inflation(tmp_path: Path) -> None:
    """Bug A regression: ECI mean & CI must clip the seed-clustered native stats, not per-run values."""
    runs_root = tmp_path / "runs"

    # Case 1: Positive mean with negative seeds (like Hydrogen* L3: +70, -10, -15, -17 -> mean = +7.0)
    # Pre-clipping would give (0.70 + 0 + 0 + 0)/4 = 0.175 (WRONG); post-clipping gives 0.070.
    _write_run(
        runs_root, "h-7001-r1", tier="L3", seed=7001, alias="hydrogen",
        d_recipe=-10.0, d_net=-15.0, p_score=50.0, outer_p_norm=50.0, textbook_p_norm=40.0,
        batch_rejection_prob=0.90, api_cost_usd=2.0,
    )
    _write_run(
        runs_root, "h-7001-r2", tier="L3", seed=7001, alias="hydrogen",
        d_recipe=-10.0, d_net=-15.0, p_score=-30.0, outer_p_norm=-30.0, textbook_p_norm=20.0,
        batch_rejection_prob=0.70, api_cost_usd=2.0,
    )
    _write_run(
        runs_root, "h-7004", tier="L3", seed=7004, alias="hydrogen",
        d_recipe=70.0, d_net=65.0, p_score=20.0, outer_p_norm=10.0, textbook_p_norm=30.0,
        batch_rejection_prob=0.10, api_cost_usd=1.8,
    )
    _write_run(
        runs_root, "h-7007", tier="L3", seed=7007, alias="hydrogen",
        d_recipe=-15.0, d_net=-20.0, p_score=-10.0, outer_p_norm=-10.0, textbook_p_norm=-5.0,
        batch_rejection_prob=1.00, api_cost_usd=1.8,
    )
    _write_run(
        runs_root, "h-7009", tier="L3", seed=7009, alias="hydrogen",
        d_recipe=-17.0, d_net=-22.0, p_score=-20.0, outer_p_norm=-20.0, textbook_p_norm=-15.0,
        batch_rejection_prob=1.00, api_cost_usd=1.8,
    )

    # Case 2: Negative native mean with one positive seed (like Qwen4 L1: +14, -8, -8 -> mean = -0.6667)
    # Pre-clipping would give 0.14/3 = 0.0467 (WRONG); post-clipping MUST give 0.0.
    _write_run(
        runs_root, "q-7001", tier="L1", seed=7001, model="acme/qwen", alias="qwen4",
        d_recipe=14.0, d_net=12.0, p_score=6.0, outer_p_norm=-4.0, textbook_p_norm=10.0,
        batch_rejection_prob=0.01, api_cost_usd=0.07,
    )
    _write_run(
        runs_root, "q-7002", tier="L1", seed=7002, model="acme/qwen", alias="qwen4",
        d_recipe=-8.0, d_net=-10.0, p_score=-5.0, outer_p_norm=-12.0, textbook_p_norm=0.0,
        batch_rejection_prob=0.01, api_cost_usd=0.07,
    )
    _write_run(
        runs_root, "q-7004", tier="L1", seed=7004, model="acme/qwen", alias="qwen4",
        d_recipe=-8.0, d_net=-10.0, p_score=-5.0, outer_p_norm=-14.0, textbook_p_norm=-2.0,
        batch_rejection_prob=0.01, api_cost_usd=0.07,
    )

    payload = build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    by_key = {(e["tier"], e["alias"]): e for e in payload["entries"]}

    h = by_key[("L3", "hydrogen")]
    d_nat = h["D_recipe"]["native"]
    d_eci = h["D_recipe"]["eci"]
    # Seed means: 7001=-10, 7004=70, 7007=-15, 7009=-17 -> mean = 28/4 = 7.0
    assert d_nat["mean"] == pytest.approx(7.0)
    assert d_eci["mean"] == pytest.approx(0.07)
    assert d_eci["se"] == pytest.approx(d_nat["se"] / 100.0)
    assert d_eci["ci95"][0] == pytest.approx(to_eci_scale(d_nat["ci95"][0]))
    assert d_eci["ci95"][1] == pytest.approx(to_eci_scale(d_nat["ci95"][1]))
    assert 0.0 <= d_eci["ci95"][0] <= d_eci["mean"] <= d_eci["ci95"][1] <= 1.0

    # P seed means: 7001=(50-30)/2=10, 7004=20, 7007=-10, 7009=-20 -> mean = 0.0
    p_nat = h["P"]["native"]
    p_eci = h["P"]["eci"]
    assert p_nat["mean"] == pytest.approx(0.0)
    assert p_eci["mean"] == pytest.approx(0.0)
    assert p_eci["ci95"] == pytest.approx([to_eci_scale(p_nat["ci95"][0]), to_eci_scale(p_nat["ci95"][1])])

    q = by_key[("L1", "qwen4")]
    assert q["D_recipe"]["native"]["mean"] == pytest.approx(-2.0 / 3.0)
    assert q["D_recipe"]["eci"]["mean"] == pytest.approx(0.0)
    assert q["D_recipe"]["eci"]["ci95"][0] == pytest.approx(0.0)
    assert q["D_recipe"]["eci"]["ci95"][1] == pytest.approx(to_eci_scale(q["D_recipe"]["native"]["ci95"][1]))
    assert q["P"]["native"]["mean"] == pytest.approx(-4.0 / 3.0)
    assert q["P"]["eci"]["mean"] == pytest.approx(0.0)


def test_secondary_means_are_seed_clustered_and_include_d_net(tmp_path: Path) -> None:
    """Bug B regression: secondary means must cluster by seed on imbalanced replicate panels."""
    runs_root = tmp_path / "runs"

    # Seed 7001 has 2 replicates; seeds 7004, 7007, 7009 have 1 run each.
    # Make seed 7001 starkly different from the other 3 seeds so unclustered != seed-clustered.
    _write_run(
        runs_root, "m-7001-r1", tier="L3", seed=7001,
        d_recipe=80.0, d_net=70.0, p_score=60.0,
        outer_p_norm=100.0, textbook_p_norm=80.0, batch_rejection_prob=0.00, api_cost_usd=10.0,
    )
    _write_run(
        runs_root, "m-7001-r2", tier="L3", seed=7001,
        d_recipe=80.0, d_net=70.0, p_score=60.0,
        outer_p_norm=100.0, textbook_p_norm=80.0, batch_rejection_prob=0.00, api_cost_usd=10.0,
    )
    for seed in (7004, 7007, 7009):
        _write_run(
            runs_root, f"m-{seed}", tier="L3", seed=seed,
            d_recipe=40.0, d_net=30.0, p_score=20.0,
            outer_p_norm=20.0, textbook_p_norm=40.0, batch_rejection_prob=0.40, api_cost_usd=2.0,
        )

    payload = build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    assert len(payload["entries"]) == 1
    e = payload["entries"][0]

    # Seed-clustered expected values: (1*s7001 + 3*other) / 4
    # (Whereas unclustered would be (2*s7001 + 3*other) / 5!)
    assert e["d_net_mean"] == pytest.approx((70.0 + 3 * 30.0) / 4.0)  # 40.0 (unclustered: 46.0)
    assert e["outer_p_norm_mean"] == pytest.approx((100.0 + 3 * 20.0) / 4.0)  # 40.0 (unclustered: 52.0)
    assert e["textbook_p_norm_mean"] == pytest.approx((80.0 + 3 * 40.0) / 4.0)  # 50.0 (unclustered: 56.0)
    assert e["batch_rejection_prob_mean"] == pytest.approx((0.0 + 3 * 0.40) / 4.0)  # 0.30 (unclustered: 0.24)
    assert e["api_cost_usd_mean"] == pytest.approx((10.0 + 3 * 2.0) / 4.0)  # 4.0 (seed-weighted)
    assert e["api_cost_usd_seed_weighted_mean"] == pytest.approx(4.0)
    assert e["api_cost_usd_arithmetic_mean"] == pytest.approx((10.0 + 10.0 + 2.0 + 2.0 + 2.0) / 5.0)  # 5.2
    assert e["api_cost_usd_total"] == pytest.approx(10.0 + 10.0 + 2.0 + 2.0 + 2.0)  # 26.0
    # Single consistent post-aggregation ECI clipping rule: no conflicting per-run clipped ECI keys
    assert all("d_recipe_eci" not in r and "p_eci" not in r for r in e["runs"])

    # Verify CSV includes d_net_mean and both cost means, matching JSON
    out_csv = tmp_path / "out.csv"
    write_epoch_eci_outputs(payload, out_csv=out_csv)
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        assert "d_net_mean" in CSV_COLUMNS
        assert "api_cost_usd_arithmetic_mean" in CSV_COLUMNS
        assert "api_cost_usd_total" in CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert float(rows[0]["d_net_mean"]) == pytest.approx(40.0)
    assert float(rows[0]["outer_p_norm_mean"]) == pytest.approx(40.0)
    assert float(rows[0]["textbook_p_norm_mean"]) == pytest.approx(50.0)
    assert float(rows[0]["batch_rejection_prob_mean"]) == pytest.approx(0.30)
    assert float(rows[0]["api_cost_usd_mean"]) == pytest.approx(4.0)
    assert float(rows[0]["api_cost_usd_arithmetic_mean"]) == pytest.approx(5.2)
    assert float(rows[0]["api_cost_usd_total"]) == pytest.approx(26.0)


def test_rev2_official_eci_matches_bootstrap_reports() -> None:
    """Verify live rev2 export matches bootstrap_L{1,2,3}.json point estimates identically."""
    base = Path("results/phase2/o010-shiftwork/ladder")
    runs_rev2 = base / "runs_rev2"
    stats_dir = base / "official_rev2_stats"
    if not runs_rev2.is_dir() or not stats_dir.is_dir():
        pytest.skip("Official rev2 runs/stats directories not present")

    payload = build_epoch_eci_export([runs_rev2], pools=("sealed_leaderboard",))
    assert payload["ci_method"] == "two_stage_seed_clustered_bootstrap_10000"
    by_key = {(e["tier"], e["alias"]): e for e in payload["entries"]}

    for tier in ("L1", "L2", "L3"):
        b = json.loads((stats_dir / f"bootstrap_{tier}.json").read_text(encoding="utf-8"))
        for alias, mdata in b["model_summary"].items():
            e = by_key[(tier, alias)]
            m = mdata["metrics"]
            assert e["D_recipe"]["native"]["mean"] == pytest.approx(m["D_recipe"]["point_estimate"], abs=1e-5)
            assert e["D_recipe"]["native"]["se"] == pytest.approx(m["D_recipe"]["bootstrap_se"], abs=1e-5)
            assert e["D_recipe"]["native"]["ci95"][0] == pytest.approx(m["D_recipe"]["ci_95_low"], abs=1e-5)
            assert e["D_recipe"]["native"]["ci95"][1] == pytest.approx(m["D_recipe"]["ci_95_high"], abs=1e-5)
            assert e["D_recipe"]["eci"]["mean"] == pytest.approx(to_eci_scale(m["D_recipe"]["point_estimate"]), abs=1e-6)
            assert e["P"]["native"]["mean"] == pytest.approx(m["P"]["point_estimate"], abs=1e-5)
            assert e["P"]["native"]["se"] == pytest.approx(m["P"]["bootstrap_se"], abs=1e-5)
            assert e["P"]["native"]["ci95"][0] == pytest.approx(m["P"]["ci_95_low"], abs=1e-5)
            assert e["P"]["native"]["ci95"][1] == pytest.approx(m["P"]["ci_95_high"], abs=1e-5)
            assert e["P"]["eci"]["mean"] == pytest.approx(to_eci_scale(m["P"]["point_estimate"]), abs=1e-6)
            assert e["outer_p_norm_mean"] == pytest.approx(m["outer_p_norm"]["point_estimate"], abs=1e-5)
            assert e["batch_rejection_prob_mean"] == pytest.approx(m["batch_rejection_prob"]["point_estimate"], abs=1e-5)
            assert e["api_cost_usd_mean"] == pytest.approx(m["api_cost_usd"]["point_estimate"], abs=1e-5)
            assert e["api_cost_usd_arithmetic_mean"] == pytest.approx(m["api_cost_usd"]["raw_run_mean"], abs=1e-5)
            assert e["d_net_mean"] is not None

    # Spot checks against the balanced 8-seed L3 official rev 2 matrix (112 runs total)
    assert by_key[("L3", "astra-6.2")]["batch_rejection_prob_mean"] == pytest.approx(0.1180, abs=1e-3)
    assert by_key[("L3", "hydrogen")]["D_recipe"]["eci"]["mean"] == pytest.approx(0.1476, abs=1e-3)
    assert by_key[("L1", "qwen4-35b")]["D_recipe"]["eci"]["mean"] == pytest.approx(0.0)
    assert by_key[("L3", "hydrogen")]["outer_p_norm_mean"] == pytest.approx(-12.60, abs=0.05)
    assert by_key[("L3", "sonnet-5.5")]["outer_p_norm_mean"] == pytest.approx(-5.23, abs=0.05)

    # Transport HTTP 403 safety-filter accounting under the < 5% completion rule
    assert by_key[("L1", "hydrogen")]["safety_filter_refusal_count"] == 0
    assert by_key[("L2", "hydrogen")]["safety_filter_refusal_count"] == 2
    assert by_key[("L2", "hydrogen")]["safety_filter_triggered"] is False
    assert by_key[("L2", "hydrogen")]["official_eligible"] is True
    assert by_key[("L3", "hydrogen")]["safety_filter_refusal_count"] == 14
    assert by_key[("L3", "hydrogen")]["safety_filter_refusal_rate"] < 0.05
    assert by_key[("L3", "hydrogen")]["safety_filter_triggered"] is False
    assert by_key[("L3", "hydrogen")]["official_eligible"] is True
    assert "recoverable_transport_safety_403_under_5pct" in by_key[("L3", "hydrogen")]["provenance_warnings"]


def test_eci_request_allowance_clean_stop_and_max_refusal_dedup(tmp_path: Path) -> None:
    """request_allowance stop counts as clean; duplicate refusals across trace sources dedup via max()."""
    runs_root = tmp_path / "runs"
    sha = get_frozen_bioreactor_physics_sha256()
    rd = runs_root / "req-allow-run"
    hdir = rd / "harness"
    tdir = hdir / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": "req-allow-run",
        "world_id": "bioreactor",
        "tier": "L3",
        "seed": 7001,
        "model": "google/gemini-4-neon",
        "alias": "neon",
        "provider_pin": "google-ai-studio/flex",
        "reasoning_effort": "high",
        "world_physics_sha256": sha,
        "tier_revision": "LDB-v2.0",
        "git_commit": "abc1234",
        "git_dirty": False,
        "stop_reason": "request_allowance",
        "turns_completed": 100,
        "containment_passed": True,
        "audit_passed": True,
        "scores_voided": False,
        "total_api_cost_usd_client": 2.0,
        "decision_eval": {
            "d_quoted": True,
            "d_recipe_score": 55.0,
            "d_net_score": 50.0,
            "batch_rejection_prob": 0.02,
        },
        "prediction_score": {
            "p_score": 40.0,
            "outer_p_norm": 35.0,
            "textbook_p_norm": 45.0,
        },
    }
    (rd / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    # live_stream.jsonl transport 403 fallback (no supervisor_child.log): 1 / (100+1) < 5%
    line_403 = 'OpenRouterStreamInterrupted: error={"code": 403, "metadata": {"error_type": "content_policy_violation"}}'
    (hdir / "live_stream.jsonl").write_text(line_403 + "\n", encoding="utf-8")

    payload = build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    assert len(payload["entries"]) == 1
    entry = payload["entries"][0]
    assert entry["safety_filter_refusal_count"] == 1
    assert entry["safety_filter_triggered"] is False
    assert entry["official_eligible"] is True
    assert payload["source_dirs"] == ["runs"]

    # Now add 1 refusal replicated across transcript, full_messages_trace, and per_request_receipts -> must dedup to 1, not 3!
    (tdir / "turn_001.jsonl").write_text(
        json.dumps({"event": "assistant_turn", "payload": {"finish_reason": "content_filter"}}) + "\n",
        encoding="utf-8",
    )
    (rd / "full_messages_trace.json").write_text(
        json.dumps([{"role": "assistant", "finish_reason": "content_filter"}]),
        encoding="utf-8",
    )
    (rd / "per_request_receipts.json").write_text(
        json.dumps([{"finish_reason": "content_filter"}]),
        encoding="utf-8",
    )
    payload_refused = build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    e_ref = payload_refused["entries"][0]
    assert e_ref["safety_filter_refusal_count"] == 2  # max(1, 1, 1) transcript + 1 transport 403
    assert e_ref["safety_filter_triggered"] is True


def test_eci_multiworld_filtering_and_tiers(tmp_path: Path) -> None:
    """export_epoch_eci supports --world and L1..L5 while preserving bioreactor defaults."""
    runs_root = tmp_path / "runs"
    bio_sha = get_frozen_bioreactor_physics_sha256()
    custom_sha = "c" * 64

    def _mk(name: str, world_id: str, tier: str, sha: str, d: float) -> None:
        rd = runs_root / name
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "run_summary.json").write_text(
            json.dumps(
                {
                    "run_id": name,
                    "world_id": world_id,
                    "tier": tier,
                    "seed": 7001,
                    "model": "acme/model-x",
                    "alias": "model-x",
                    "provider_pin": "acme/us",
                    "reasoning_effort": "high",
                    "world_physics_sha256": sha,
                    "tier_revision": "LDB-v2.0",
                    "git_commit": "deadbeef",
                    "git_dirty": False,
                    "stop_reason": "declared_finish",
                    "turns_completed": 20,
                    "containment_passed": True,
                    "audit_passed": True,
                    "scores_voided": False,
                    "total_api_cost_usd_client": 1.0,
                    "decision_eval": {"d_quoted": True, "d_recipe_score": d, "d_net_score": d - 5.0},
                    "prediction_score": {"p_score": 50.0, "outer_p_norm": 40.0, "textbook_p_norm": 60.0},
                }
            ),
            encoding="utf-8",
        )

    _mk("bio-l3", "bioreactor", "L3", bio_sha, 65.0)
    _mk("custom-l5", "customworld", "L5", custom_sha, 80.0)

    # Default stays bioreactor-only (L1..L3)
    bio_default = build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    assert bio_default["world_id"] == "bioreactor"
    assert len(bio_default["entries"]) == 1
    assert bio_default["entries"][0]["world_id"] == "bioreactor"

    # Explicit world_id includes L5 and checks against provided/resolved physics sha
    custom_out = build_epoch_eci_export(
        [runs_root],
        world_id="customworld",
        pools=("sealed_leaderboard",),
        frozen_physics_sha256=custom_sha,
    )
    assert custom_out["world_id"] == "customworld"
    assert len(custom_out["entries"]) == 1
    e_c = custom_out["entries"][0]
    assert e_c["tier"] == "L5"
    assert e_c["world_id"] == "customworld"
    assert e_c["official_eligible"] is True
    assert e_c["D_recipe"]["native"]["mean"] == pytest.approx(80.0)

    # Pooled all-worlds export keeps worlds cleanly separated by world_id
    all_out = build_epoch_eci_export([runs_root], world_id="all", pools=("sealed_leaderboard",))
    assert {(e["world_id"], e["tier"]) for e in all_out["entries"]} == {
        ("bioreactor", "L3"),
        ("customworld", "L5"),
    }
