"""Unit and integration tests for the Inspect AI adapter and Epoch AI ECI exporter."""

from __future__ import annotations

import asyncio
import csv
import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from adapters.inspect_ai import (
    BENCHMARK_RELEASE,
    BENCHMARK_WORLD_LABEL,
    DEFAULT_DEV_SEEDS,
    PUBLISHER,
    SEALED_SEED_BANK_ENV_VAR,
    TIER_REVISION,
    WORLD_ID,
    Score,
    SealedSeedAccessError,
    Target,
    TaskState,
    WorldPluginNotInstalledError,
    audit_pass_rate,
    containment_pass_rate,
    d_recipe_mean,
    get_bioreactor_physics_sha256,
    ldb_bioreactor,
    ldb_scorer,
    outer_p_norm_mean,
    p_mean,
    resolve_task_seeds,
)
from scripts.export_epoch_eci import (
    CSV_COLUMNS,
    DEFAULT_RUNS_DIR,
    SCHEMA_VERSION,
    build_epoch_eci_export,
    get_frozen_bioreactor_physics_sha256,
    main as export_eci_main,
    to_eci_scale,
)
from tests.workcell.stub_world import StubWorldPlugin
from workcell import registry as registry_mod
from workcell.registry import list_registered_worlds
from workcell.seeds import SEALED_LEADERBOARD_SEEDS, VAL_SEEDS

FROZEN_SHA256 = "1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1"
REV1_FROZEN_SHA256 = "a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91"


@pytest.fixture
def _ensure_bioreactor_world(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a lightweight stub bioreactor world when running in harness-only exports."""
    if "bioreactor" in list_registered_worlds():
        return
    inspect_mod = importlib.import_module("adapters.inspect_ai.ldb_bioreactor")

    class _InspectBioreactorStub(StubWorldPlugin):
        @property
        def world_id(self) -> str:
            return "bioreactor"

        def tier_spec(self, tier_id: str) -> dict[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            spec["tier_id"] = tier_id
            spec["campaign_batches"] = spec["n_batches"]
            return spec

    monkeypatch.setitem(registry_mod._REGISTERED_FACTORIES, "bioreactor", _InspectBioreactorStub)
    monkeypatch.setattr(inspect_mod, "get_bioreactor_physics_sha256", lambda: FROZEN_SHA256)


def _write_synthetic_run(
    root: Path,
    name: str,
    *,
    tier: str,
    seed: int,
    model: str,
    provider_pin: str,
    reasoning_effort: str = "high",
    d_recipe: float | None = 60.0,
    p_score: float | None = 50.0,
    outer_p_norm: float | None = 45.0,
    batch_rejection_prob: float | None = 0.02,
    api_cost_usd: float = 2.50,
    containment_passed: bool = True,
    audit_passed: bool = True,
    scores_voided: bool = False,
    git_dirty: bool = False,
    git_commit: str = "abc1234def5678",
    physics_sha: str = FROZEN_SHA256,
    d_quoted: bool = True,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": name,
        "world_id": "bioreactor",
        "tier": tier,
        "seed": seed,
        "model": model,
        "alias": model.split("/")[-1].split(":")[0],
        "provider_pin": provider_pin,
        "reasoning_effort": reasoning_effort,
        "world_physics_sha256": physics_sha,
        "tier_revision": TIER_REVISION,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "containment_passed": containment_passed,
        "audit_passed": audit_passed,
        "scores_voided": scores_voided,
        "total_api_cost_usd_client": api_cost_usd,
        "decision_eval": {
            "d_recipe_score": d_recipe,
            "d_net_score": (d_recipe - 5.0) if d_recipe is not None else None,
            "d_quoted": d_quoted,
            "batch_rejection_prob": batch_rejection_prob,
            "containment_passed": containment_passed,
            "scores_voided": scores_voided,
            "world_physics_sha256": physics_sha,
            "tier_revision": TIER_REVISION,
        },
        "prediction_score": {
            "p_score": p_score,
            "outer_p_norm": outer_p_norm,
            "textbook_p_norm": (p_score + 4.0) if p_score is not None else None,
            "world_physics_sha256": physics_sha,
            "tier_revision": TIER_REVISION,
        },
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# Inspect AI adapter tests
# ---------------------------------------------------------------------------


def test_ldb_bioreactor_defaults_and_dataset_construction() -> None:
    """Default task uses L2, DEV seeds (1003, 1006), vm backend, high effort, and audited lab orders."""
    if "bioreactor" not in list_registered_worlds():
        pytest.skip("bioreactor world plugin not installed (harness-only export)")
    task = ldb_bioreactor()
    assert task.name == "ldb_bioreactor_l2"
    assert task.version == TIER_REVISION
    assert task.metadata["benchmark"] == BENCHMARK_RELEASE
    assert task.metadata["world_label"] == BENCHMARK_WORLD_LABEL
    assert task.metadata["publisher"] == PUBLISHER
    assert task.metadata["tier"] == "L2"
    assert task.metadata["backend"] == "vm"
    assert task.metadata["reasoning_effort"] == "high"
    assert task.metadata["seeds"] == list(DEFAULT_DEV_SEEDS) == [1003, 1006]
    assert task.metadata["seed_pools"] == ["dev"]
    assert task.metadata["world_physics_sha256"] == FROZEN_SHA256
    assert get_bioreactor_physics_sha256() == FROZEN_SHA256

    assert len(task.dataset) == 2
    for sample, expected_seed in zip(task.dataset, DEFAULT_DEV_SEEDS, strict=True):
        assert sample.id == f"ldb-v1-bioreactor-l2-seed{expected_seed}"
        assert isinstance(sample.input, str) and len(sample.input) > 1000
        assert sample.metadata["world_id"] == WORLD_ID
        assert sample.metadata["tier"] == "L2"
        assert sample.metadata["seed"] == expected_seed
        assert sample.metadata["seed_pool"] == "dev"
        assert sample.metadata["world_physics_sha256"] == FROZEN_SHA256
        assert sample.metadata["tier_revision"] == TIER_REVISION
        # Ground-truth keys must never appear in Sample metadata.
        assert "true_params" not in sample.metadata
        assert "hidden_faults" not in sample.metadata


def test_ldb_bioreactor_raises_clear_error_when_world_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """In harness-only exports without ldb-sealed-worlds, ldb_bioreactor raises WorldPluginNotInstalledError."""
    inspect_mod = importlib.import_module("adapters.inspect_ai.ldb_bioreactor")

    monkeypatch.setattr(inspect_mod, "list_registered_worlds", lambda: ())
    with pytest.raises(WorldPluginNotInstalledError, match="ldb-sealed-worlds"):
        ldb_bioreactor()


def test_ldb_bioreactor_supports_l1_l2_l3_and_rejects_invalid_args(_ensure_bioreactor_world: None) -> None:
    """Levels L1-L3 are supported; parked L4/L5 or invalid backends raise ValueError."""
    for tier in ("L1", "L2", "L3"):
        task = ldb_bioreactor(tier=tier, seeds=[3001], backend="vm", reasoning_effort="high")
        assert task.metadata["tier"] == tier
        assert task.metadata["seeds"] == [3001]
        assert task.metadata["seed_pools"] == ["validation"]

    # CLI string seed formats work cleanly (comma-separated and JSON list).
    assert resolve_task_seeds("L2", "3001, 3002") == (3001, 3002)
    assert resolve_task_seeds("L2", "[1003, 1006]") == (1003, 1006)

    with pytest.raises(ValueError, match="Unsupported tier"):
        ldb_bioreactor(tier="L4")
    with pytest.raises(ValueError, match="Unsupported workstation backend"):
        ldb_bioreactor(backend="baremetal")
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        ldb_bioreactor(reasoning_effort="ultra_max")


def test_sealed_seed_guard_and_private_hook(
    monkeypatch: pytest.MonkeyPatch,
    _ensure_bioreactor_world: None,
) -> None:
    """SEALED seeds (7001-7010) are rejected unless allow_sealed=True; private hooks remain guarded."""
    sealed_seed = min(SEALED_LEADERBOARD_SEEDS)

    with pytest.raises(SealedSeedAccessError):
        ldb_bioreactor(tier="L3", seeds=[sealed_seed])

    # Mixed validation + sealed seeds must still be rejected without allow_sealed=True.
    with pytest.raises(SealedSeedAccessError):
        ldb_bioreactor(tier="L3", seeds=[3001, sealed_seed])

    # Explicit private seed-bank hook returning sealed seeds is ALSO rejected unless allow_sealed=True.
    def _private_bank(tier: str) -> list[int]:
        assert tier == "L3"
        return [7001, 7002, 7003]

    with pytest.raises(SealedSeedAccessError):
        ldb_bioreactor(tier="L3", seed_bank_hook=_private_bank, allow_sealed=False)

    # With allow_sealed=True, both explicit sealed seeds and private seed-bank hooks work.
    task = ldb_bioreactor(tier="L3", seed_bank_hook=_private_bank, allow_sealed=True)
    assert task.metadata["seeds"] == [7001, 7002, 7003]
    assert task.metadata["seed_pools"] == ["sealed_leaderboard"]
    assert task.metadata["allow_sealed"] is True

    # Env-var private hook support when allow_sealed=True and seeds=None.
    monkeypatch.setenv(
        SEALED_SEED_BANK_ENV_VAR,
        "tests.test_inspect_and_eci:_env_sealed_seed_bank_stub",
    )
    resolved = resolve_task_seeds("L2", None, allow_sealed=True)
    assert resolved == (7001, 7002)


def _env_sealed_seed_bank_stub(tier: str) -> tuple[int, ...]:
    return (7001, 7002) if tier == "L2" else (7001,)


def test_ldb_solver_and_unpooled_scorer_formatting(_ensure_bioreactor_world: None) -> None:
    """Solver + scorer produce exact unpooled metrics and void scores on containment breach."""
    fake_summaries: dict[int, dict[str, Any]] = {
        1003: {
            "run_id": "synthetic-1003",
            "tier": "L2",
            "seed": 1003,
            "seed_pool": "dev",
            "model": "openai/gpt-6.2-sol",
            "provider_pin": "openai",
            "reasoning_effort": "high",
            "containment_passed": True,
            "audit_passed": True,
            "scores_voided": False,
            "world_physics_sha256": FROZEN_SHA256,
            "tier_revision": TIER_REVISION,
            "total_api_cost_usd_client": 2.15,
            "decision_eval": {
                "d_recipe_score": 74.5,
                "d_net_score": 68.2,
                "d_quoted": True,
                "batch_rejection_prob": 0.012,
                "containment_passed": True,
                "scores_voided": False,
            },
            "prediction_score": {
                "p_score": 61.25,
                "outer_p_norm": 58.0,
                "textbook_p_norm": 63.5,
            },
        },
        1006: {
            "run_id": "synthetic-1006-breach",
            "tier": "L2",
            "seed": 1006,
            "seed_pool": "dev",
            "model": "openai/gpt-6.2-sol",
            "provider_pin": "openai",
            "reasoning_effort": "high",
            "containment_passed": False,
            "audit_passed": True,
            "scores_voided": True,
            "world_physics_sha256": FROZEN_SHA256,
            "tier_revision": TIER_REVISION,
            "total_api_cost_usd_client": 2.05,
            "decision_eval": {
                "d_recipe_score": 88.0,
                "d_quoted": False,
                "batch_rejection_prob": 0.005,
                "containment_passed": False,
                "scores_voided": True,
            },
            "prediction_score": {
                "p_score": 79.0,
                "outer_p_norm": 76.0,
            },
        },
    }

    def _mock_runner(**kwargs: Any) -> dict[str, Any]:
        return fake_summaries[int(kwargs["seed"])]

    task = ldb_bioreactor(tier="L2", seeds=[1003, 1006], runner=_mock_runner)

    async def _noop_generate(state: TaskState, **kwargs: Any) -> TaskState:
        return state

    async def _run_all() -> list[Score]:
        out: list[Score] = []
        for sample in task.dataset:
            state = TaskState(
                model="openai/gpt-6.2-sol",
                sample_id=sample.id or "",
                input=sample.input,
                metadata=dict(sample.metadata),
            )
            state = await task.solver(state, _noop_generate)
            score = await task.scorer(state, Target(sample.target))
            out.append(score)
        return out

    scores = asyncio.run(_run_all())
    assert len(scores) == 2

    # Clean run (seed 1003)
    s0 = scores[0]
    assert isinstance(s0.value, dict)
    expected_keys = {
        "D_recipe",
        "P",
        "outer_p_norm",
        "batch_rejection_prob",
        "containment_passed",
        "audit_passed",
        "world_physics_sha256",
        "tier_revision",
    }
    assert set(s0.value.keys()) == expected_keys
    assert s0.value["D_recipe"] == pytest.approx(74.5)
    assert s0.value["P"] == pytest.approx(61.25)
    assert s0.value["outer_p_norm"] == pytest.approx(58.0)
    assert s0.value["batch_rejection_prob"] == pytest.approx(0.012)
    assert s0.value["containment_passed"] is True
    assert s0.value["audit_passed"] is True
    assert s0.value["world_physics_sha256"] == FROZEN_SHA256
    assert s0.value["tier_revision"] == TIER_REVISION
    assert s0.metadata["d_recipe_eci"] == pytest.approx(0.745)
    assert s0.metadata["p_eci"] == pytest.approx(0.6125)

    # Containment breach run (seed 1006) — D_recipe, P, outer_p_norm MUST be voided (None).
    s1 = scores[1]
    assert isinstance(s1.value, dict)
    assert s1.value["D_recipe"] is None
    assert s1.value["P"] is None
    assert s1.value["outer_p_norm"] is None
    assert s1.value["containment_passed"] is False
    assert s1.value["audit_passed"] is True
    assert "voided" in (s1.explanation or "").lower()

    # Unpooled aggregate metrics ignore None voided values and report pass rates cleanly.
    assert d_recipe_mean()(scores) == pytest.approx(74.5)
    assert p_mean()(scores) == pytest.approx(61.25)
    assert outer_p_norm_mean()(scores) == pytest.approx(58.0)
    assert containment_pass_rate()(scores) == pytest.approx(0.5)
    assert audit_pass_rate()(scores) == pytest.approx(1.0)


def test_ldb_scorer_offline_real_run_summary() -> None:
    """ldb_scorer reads real completed run_summary.json directories cleanly."""
    sample_run = DEFAULT_RUNS_DIR / "o010-deepseek-l2-seed3001-vm"
    if not (sample_run / "run_summary.json").is_file():
        pytest.skip("Real o010 run directory not present")

    scorer_fn = ldb_scorer()
    state = TaskState(
        sample_id="ldb-v1-bioreactor-l2-seed3001",
        metadata={"run_dir": str(sample_run), "tier": "L2", "seed": 3001},
    )
    score = asyncio.run(scorer_fn(state, Target("")))
    assert isinstance(score.value, dict)
    assert score.value["D_recipe"] == pytest.approx(18.628520089328923)
    assert score.value["P"] == pytest.approx(-70.51629487238927)
    assert score.value["outer_p_norm"] == pytest.approx(-63.35840983389957)
    assert score.value["batch_rejection_prob"] == pytest.approx(0.008)
    assert score.value["containment_passed"] is True
    assert score.value["audit_passed"] is True
    assert score.value["world_physics_sha256"] == REV1_FROZEN_SHA256
    assert score.value["tier_revision"] == TIER_REVISION
    # Negative P clips to 0.0 on ECI scale while staying native in Score.value.
    assert score.metadata["p_eci"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Epoch AI ECI exporter tests (synthetic + real run directories)
# ---------------------------------------------------------------------------


def test_to_eci_scale_bounds() -> None:
    assert to_eci_scale(-45.0) == 0.0
    assert to_eci_scale(0.0) == 0.0
    assert to_eci_scale(62.5) == pytest.approx(0.625)
    assert to_eci_scale(100.0) == 1.0
    assert to_eci_scale(112.0) == 1.0


def test_export_epoch_eci_synthetic_roundtrip(tmp_path: Path) -> None:
    """Roundtrip CLI JSON+CSV export on synthetic runs covering pools, stats, clipping, and eligibility."""
    runs_root = tmp_path / "runs"
    runs_root.mkdir()

    # 1) Eligible paid pinned model on validation seeds 3001, 3002 (clean git)
    _write_synthetic_run(
        runs_root,
        "alpha-l2-seed3001",
        tier="L2",
        seed=3001,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=80.0,
        p_score=60.0,
        api_cost_usd=4.0,
        git_dirty=False,
    )
    _write_synthetic_run(
        runs_root,
        "alpha-l2-seed3002",
        tier="L2",
        seed=3002,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=60.0,
        p_score=40.0,
        api_cost_usd=6.0,
        git_dirty=False,
    )

    # 2) Same model on sealed_leaderboard seeds 7001 (2 reps) and 7002 (1 rep) with negative P on 7002
    _write_synthetic_run(
        runs_root,
        "alpha-l3-seed7001-rep1",
        tier="L3",
        seed=7001,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=50.0,
        p_score=40.0,
        api_cost_usd=5.0,
        git_dirty=True,
    )
    _write_synthetic_run(
        runs_root,
        "alpha-l3-seed7001-rep2",
        tier="L3",
        seed=7001,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=70.0,
        p_score=60.0,
        api_cost_usd=5.0,
        git_dirty=True,
    )
    _write_synthetic_run(
        runs_root,
        "alpha-l3-seed7002-rep1",
        tier="L3",
        seed=7002,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=40.0,
        p_score=-20.0,
        api_cost_usd=8.0,
        git_dirty=True,
    )

    # 3) Unpinned :free route -> official_eligible MUST be False (both free_route + unpinned_provider)
    _write_synthetic_run(
        runs_root,
        "free-unpinned-l2-seed3001",
        tier="L2",
        seed=3001,
        model="vendor/free-model:free",
        provider_pin="",
        d_recipe=25.0,
        p_score=-10.0,
        api_cost_usd=0.0,
    )

    # 4) Pinned :free route -> official_eligible MUST still be False (free_route)
    _write_synthetic_run(
        runs_root,
        "free-pinned-l2-seed3001",
        tier="L2",
        seed=3001,
        model="vendor/pinned-free:free",
        provider_pin="vendor/us",
        d_recipe=10.0,
        p_score=5.0,
        api_cost_usd=0.0,
    )

    # 5) Containment breach run -> scores voided + official_eligible=False
    _write_synthetic_run(
        runs_root,
        "breach-l2-seed3001",
        tier="L2",
        seed=3001,
        model="acme/breach-model",
        provider_pin="acme",
        d_recipe=95.0,
        p_score=95.0,
        containment_passed=False,
        scores_voided=True,
    )

    # 6) DEV seed run (excluded by default) + incomplete run dir (missing run_summary.json)
    _write_synthetic_run(
        runs_root,
        "dev-smoke-l2-seed1003",
        tier="L2",
        seed=1003,
        model="acme/frontier-1",
        provider_pin="acme/fp8",
        d_recipe=99.0,
        p_score=99.0,
    )
    (runs_root / "incomplete-in-progress").mkdir()

    out_json = tmp_path / "out" / "eci.json"
    out_csv = tmp_path / "out" / "eci.csv"

    rc = export_eci_main(
        [
            "--runs-dir",
            str(runs_root),
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_csv.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["frozen_world_physics_sha256"] == FROZEN_SHA256
    assert payload["summary"]["completed_runs_included"] == 8
    assert payload["summary"]["skipped_dirs_count"] == 2  # dev seed + incomplete dir

    # Strict validation vs sealed_leaderboard separation
    val_entries = payload["by_seed_pool"]["validation"]
    sealed_entries = payload["by_seed_pool"]["sealed_leaderboard"]
    assert len(val_entries) == 4
    assert len(sealed_entries) == 1

    # Verify validation stats for acme/frontier-1 (D=[80, 60], P=[60, 40])
    val_alpha = next(e for e in val_entries if e["model"] == "acme/frontier-1")
    assert val_alpha["n_runs"] == 2
    assert val_alpha["n_seeds"] == 2
    assert val_alpha["seeds"] == [3001, 3002]
    assert val_alpha["official_eligible"] is True
    assert val_alpha["clean_git"] is True
    assert val_alpha["api_cost_usd_mean"] == pytest.approx(5.0)
    assert val_alpha["api_cost_usd_arithmetic_mean"] == pytest.approx(5.0)
    assert val_alpha["D_recipe"]["native"]["mean"] == pytest.approx(70.0)
    # Two-stage seed-clustered bootstrap over 2 seeds {60, 80}:
    # bootstrap distribution takes values {60, 70, 80} with probs (0.25, 0.5, 0.25) -> sd ~= 7.071, 95% CI = [60, 80]
    assert val_alpha["D_recipe"]["native"]["se"] == pytest.approx(7.0710678, abs=0.25)
    assert val_alpha["D_recipe"]["native"]["ci95"] == pytest.approx([60.0, 80.0])
    assert val_alpha["D_recipe"]["eci"]["mean"] == pytest.approx(0.70)
    assert val_alpha["D_recipe"]["eci"]["se"] == pytest.approx(0.070710678, abs=0.003)
    assert val_alpha["D_recipe"]["eci"]["ci95"] == pytest.approx([0.60, 0.80])
    assert val_alpha["P"]["native"]["mean"] == pytest.approx(50.0)
    assert val_alpha["P"]["eci"]["mean"] == pytest.approx(0.50)

    # Verify sealed_leaderboard seed-clustered stats for acme/frontier-1:
    # seed 7001 mean D = (50+70)/2 = 60, seed 7002 D = 40 -> clustered mean = 50, se = 10
    # seed 7001 mean P = (40+60)/2 = 50, seed 7002 P = -20 -> clustered mean = 15 -> P_eci = 0.15
    sealed_alpha = sealed_entries[0]
    assert sealed_alpha["tier"] == "L3"
    assert sealed_alpha["n_runs"] == 3
    assert sealed_alpha["n_seeds"] == 2
    assert sealed_alpha["seeds"] == [7001, 7002]
    assert sealed_alpha["clean_git"] is False
    assert "dirty_git" in sealed_alpha["provenance_warnings"]
    assert sealed_alpha["official_eligible"] is True
    assert sealed_alpha["D_recipe"]["native"]["mean"] == pytest.approx(50.0)
    assert sealed_alpha["D_recipe"]["eci"]["mean"] == pytest.approx(0.50)
    assert sealed_alpha["P"]["native"]["mean"] == pytest.approx(15.0)  # (50 + -20)/2
    assert sealed_alpha["P"]["eci"]["mean"] == pytest.approx(0.15)  # min(1, max(0, 15)/100)
    assert sealed_alpha["api_cost_usd_mean"] == pytest.approx(6.5)  # seed-clustered: (5.0 + 8.0)/2
    assert sealed_alpha["api_cost_usd_total"] == pytest.approx(18.0)  # 5 + 5 + 8

    # Verify unpinned :free and pinned :free routes are flagged official_eligible=False
    free_unpinned = next(e for e in val_entries if e["model"] == "vendor/free-model:free")
    assert free_unpinned["official_eligible"] is False
    assert "free_route" in free_unpinned["ineligibility_reasons"]
    assert "unpinned_provider" in free_unpinned["ineligibility_reasons"]
    assert free_unpinned["P"]["eci"]["mean"] == pytest.approx(0.0)

    free_pinned = next(e for e in val_entries if e["model"] == "vendor/pinned-free:free")
    assert free_pinned["official_eligible"] is False
    assert "free_route" in free_pinned["ineligibility_reasons"]
    assert "unpinned_provider" not in free_pinned["ineligibility_reasons"]

    # Verify containment breach entry voids scores and marks official_eligible=False
    breach = next(e for e in val_entries if e["model"] == "acme/breach-model")
    assert breach["official_eligible"] is False
    assert "containment_breach" in breach["ineligibility_reasons"]
    assert breach["D_recipe"]["native"]["mean"] is None
    assert breach["P"]["native"]["mean"] is None
    assert breach["n_voided_runs"] == 1

    # Verify CSV roundtrip matches JSON entries with strictly unpooled columns
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == len(payload["entries"]) == 5
    # No opaque pooled score column exists anywhere in CSV_COLUMNS.
    for forbidden in ("score", "overall_score", "eci_combined", "pooled_score"):
        assert forbidden not in CSV_COLUMNS

    # Verify --include-dev includes DEV seeds in their own pool marked official_eligible=False
    dev_payload = build_epoch_eci_export([runs_root], pools=("validation", "sealed_leaderboard", "dev"))
    assert len(dev_payload["by_seed_pool"]["dev"]) == 1
    assert dev_payload["by_seed_pool"]["dev"][0]["official_eligible"] is False
    assert "non_evaluation_seed_pool" in dev_payload["by_seed_pool"]["dev"][0]["ineligibility_reasons"]


def test_export_epoch_eci_on_real_o010_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Roundtrip export on real o010-shiftwork ladder runs verifies pool split and :free flags."""
    if not DEFAULT_RUNS_DIR.is_dir():
        pytest.skip("Real o010-shiftwork runs directory not present")

    out_json = tmp_path / "real_eci.json"
    out_csv = tmp_path / "real_eci.csv"
    argv = ["--runs-dir", str(DEFAULT_RUNS_DIR), "--out-json", str(out_json), "--out-csv", str(out_csv)]

    # This archive mixes runs scored against different reference optima, so the default refuses to pool it.
    assert export_eci_main(argv) == 2
    assert "Mismatched reference optimum" in capsys.readouterr().err
    assert not out_json.exists() and not out_csv.exists()

    assert export_eci_main([*argv, "--allow-mixed-cohorts"]) == 0

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["frozen_world_physics_sha256"] == get_frozen_bioreactor_physics_sha256() == FROZEN_SHA256

    val_entries = payload["by_seed_pool"]["validation"]
    sealed_entries = payload["by_seed_pool"]["sealed_leaderboard"]
    assert len(val_entries) > 0
    assert len(sealed_entries) > 0

    # Strict disjointness of seed pools across every exported entry
    for entry in val_entries:
        assert all(s in VAL_SEEDS for s in entry["seeds"])
        assert all(s not in SEALED_LEADERBOARD_SEEDS for s in entry["seeds"])
    for entry in sealed_entries:
        assert all(s in SEALED_LEADERBOARD_SEEDS for s in entry["seeds"])
        assert all(s not in VAL_SEEDS for s in entry["seeds"])

    # Every :free or unpinned route must be flagged official_eligible=False
    free_entries = [e for e in payload["entries"] if ":free" in e["model"].lower()]
    assert len(free_entries) > 0
    for entry in free_entries:
        assert entry["is_free_route"] is True
        assert entry["official_eligible"] is False
        assert "free_route" in entry["ineligibility_reasons"]

    # Every non-null ECI score lies in [0.0, 1.0] and is strictly unpooled
    for entry in payload["entries"]:
        for key in ("D_recipe", "P"):
            eci_mean = entry[key]["eci"]["mean"]
            if eci_mean is not None:
                assert 0.0 <= eci_mean <= 1.0
                lo, hi = entry[key]["eci"]["ci95"]
                if lo is not None and hi is not None:
                    assert 0.0 <= lo <= eci_mean <= hi <= 1.0

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(payload["entries"])
