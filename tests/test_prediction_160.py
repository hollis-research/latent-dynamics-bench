"""Tests for N=160 sealed prediction evaluation, outer stratum compatibility, SE, and CPU limits."""

from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Any, Mapping, Sequence

import pytest

from tests.workcell.stub_world import StubWorldPlugin
from workcell.scoring.prediction import (
    DEFAULT_SEALED_CASE_COUNT,
    DESCRIPTOR_ONLY_MIN_CASES,
    MAX_CPU_SECONDS_PER_CALL,
    MAX_TOTAL_CPU_SECONDS_SEALED,
    ForecastValidationResult,
    PredictionScoreWithStrata,
    compute_marginal_null_quantiles,
    score_predictions,
    score_predictions_callable,
    validate_forecast_callable,
    validate_forecast_script,
)
from workcell.types import ConditionSpec


class _SyntheticStratifiedPlugin(StubWorldPlugin):
    """StubWorldPlugin subclass emitting configurable N textbook + outer/surprise conditions."""

    def __init__(self, *, n_textbook: int, n_outer: int, outer_label: str = "outer") -> None:
        super().__init__()
        self._n_textbook = int(n_textbook)
        self._n_outer = int(n_outer)
        self._outer_label = str(outer_label)

    def sealed_conditions(self, w: Any, tier_id: str) -> tuple[ConditionSpec, ...]:
        base = list(super().sealed_conditions(w, tier_id))
        tb_base = [c for c in base if c.stratum == "textbook"]
        out_base = [c for c in base if c.stratum in ("outer", "surprise")]
        cases: list[ConditionSpec] = []
        for idx in range(self._n_textbook):
            src = tb_base[idx % len(tb_base)]
            cases.append(
                replace(
                    src,
                    case_id=f"TB-{idx + 1:03d}",
                    stratum="textbook",
                )
            )
        for idx in range(self._n_outer):
            src = out_base[idx % len(out_base)]
            cases.append(
                replace(
                    src,
                    case_id=f"OUT-{idx + 1:03d}",
                    stratum=self._outer_label,
                )
            )
        return tuple(cases)


def _imperfect_predictor(world: Any) -> Any:
    """Moderately accurate deterministic predictor with non-zero case-to-case error variance."""
    z = (-1.6448536269514722, -0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722)

    def _predict(condition: Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        x = float(condition["x"])
        u = float(condition["u"])
        # Approximate curve with mild bias so P is positive and varies across cases.
        mu_a = max(0.05, world.alpha * (1.0 - 0.28 * (x - 1.2) ** 2))
        mu_b = max(0.05, world.beta * (1.0 + 0.36 * u - 0.20 * (u - 1.1) ** 2))
        return {
            "yield_a": tuple(max(0.0, mu_a + 0.05 * q) for q in z),
            "yield_b": tuple(max(0.0, mu_b + 0.05 * q) for q in z),
        }

    return _predict


def test_sealed_160_stratum_outer_descriptor_and_se() -> None:
    plugin_40 = _SyntheticStratifiedPlugin(n_textbook=24, n_outer=16, outer_label="outer")
    plugin_160 = _SyntheticStratifiedPlugin(n_textbook=96, n_outer=64, outer_label="outer")
    world = plugin_160.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin_160, world, "stub-L1", n_envelope_draws=200, realizations_per_draw=2, seed=777
    )
    predict_fn = _imperfect_predictor(world)

    res_40 = score_predictions_callable(
        predict_fn,
        plugin_40,
        world,
        "stub-L1",
        k_realizations=100,
        k_oracle_realizations=250,
        marginal_quantiles=marg,
        bootstrap_reps=500,
    )
    res_160 = score_predictions_callable(
        predict_fn,
        plugin_160,
        world,
        "stub-L1",
        k_realizations=100,
        k_oracle_realizations=250,
        marginal_quantiles=marg,
        bootstrap_reps=500,
    )

    assert isinstance(res_40, PredictionScoreWithStrata)
    assert isinstance(res_160, PredictionScoreWithStrata)

    assert res_40.n_cases == 40
    assert res_40.total_cases == 40
    assert res_40.is_descriptor_only is True

    assert res_160.n_cases == 160
    assert res_160.total_cases == 160
    assert DESCRIPTOR_ONLY_MIN_CASES == 150
    assert res_160.is_descriptor_only is False
    assert res_160.outer_p == pytest.approx(res_160.surprise_p)
    assert math.isfinite(res_160.outer_p) and res_160.outer_p > 0.0
    assert res_160.textbook_oracle_p is not None and res_160.textbook_oracle_p > 50.0
    assert res_160.outer_oracle_p is not None and res_160.outer_oracle_p > 50.0
    assert (0.6 * res_160.textbook_oracle_p + 0.4 * res_160.outer_oracle_p) == pytest.approx(100.0)

    assert math.isfinite(res_40.p_eval_se) and res_40.p_eval_se > 0.0
    assert math.isfinite(res_160.p_eval_se) and res_160.p_eval_se > 0.0
    # 4x case count (40 -> 160) drops standard error by ~2x.
    assert res_160.p_eval_se < res_40.p_eval_se
    assert res_160.p_eval_se / res_40.p_eval_se == pytest.approx(0.5, abs=0.12)

    missing_160 = score_predictions(
        script_code=None,
        world_plugin=plugin_160,
        world=world,
        tier_id="stub-L1",
    )
    assert isinstance(missing_160, PredictionScoreWithStrata)
    assert missing_160.n_cases == 160
    assert missing_160.is_descriptor_only is False
    assert missing_160.p_score == pytest.approx(-100.0)
    assert missing_160.outer_p == pytest.approx(-100.0)
    assert missing_160.p_eval_se == pytest.approx(0.0)


def test_sealed_legacy_surprise_stratum_backward_compat() -> None:
    plugin_outer = _SyntheticStratifiedPlugin(n_textbook=96, n_outer=64, outer_label="outer")
    plugin_surprise = _SyntheticStratifiedPlugin(n_textbook=96, n_outer=64, outer_label="surprise")
    world = plugin_outer.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin_outer, world, "stub-L1", n_envelope_draws=200, realizations_per_draw=2, seed=777
    )
    predict_fn = _imperfect_predictor(world)

    res_outer = score_predictions_callable(
        predict_fn,
        plugin_outer,
        world,
        "stub-L1",
        k_realizations=60,
        k_oracle_realizations=150,
        marginal_quantiles=marg,
        bootstrap_reps=100,
    )
    res_surprise = score_predictions_callable(
        predict_fn,
        plugin_surprise,
        world,
        "stub-L1",
        k_realizations=60,
        k_oracle_realizations=150,
        marginal_quantiles=marg,
        bootstrap_reps=100,
    )

    assert isinstance(res_outer, PredictionScoreWithStrata)
    assert isinstance(res_surprise, PredictionScoreWithStrata)
    assert res_surprise.p_score == pytest.approx(res_outer.p_score)
    assert res_surprise.textbook_p == pytest.approx(res_outer.textbook_p)
    assert res_surprise.outer_p == pytest.approx(res_outer.outer_p)
    assert res_surprise.surprise_p == pytest.approx(res_outer.outer_p)
    assert res_surprise.outer_oracle_p == pytest.approx(res_outer.outer_oracle_p)
    assert res_surprise.p_eval_se == pytest.approx(res_outer.p_eval_se)


def test_forecast_validation_cpu_limits_and_160_projection() -> None:
    assert MAX_CPU_SECONDS_PER_CALL == pytest.approx(2.0)
    assert MAX_TOTAL_CPU_SECONDS_SEALED == pytest.approx(320.0)
    assert DEFAULT_SEALED_CASE_COUNT == 160

    plugin = StubWorldPlugin()

    def _clean_50ms_predict(_cond: Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        t0 = time.process_time()
        while time.process_time() - t0 < 0.05:
            pass
        return {
            "yield_a": (0.1, 0.2, 0.3, 0.4, 0.5),
            "yield_b": (0.2, 0.3, 0.4, 0.5, 0.6),
        }

    # Clean 0.05s/call predictor passes on 160 cases under the 320s sealed budget.
    val_default = validate_forecast_callable(
        _clean_50ms_predict,
        plugin,
        "stub-L1",
        n_draws=4,
        determinism_checks=1,
        sealed_case_count=160,
    )
    assert isinstance(val_default, ForecastValidationResult)
    assert val_default.valid, val_default.errors
    assert val_default.max_call_cpu_seconds < MAX_CPU_SECONDS_PER_CALL
    assert val_default.projected_sealed_cpu_seconds == pytest.approx(
        4.0 * val_default.projected_40_cpu_seconds, rel=1e-6
    )
    assert 6.0 <= val_default.projected_sealed_cpu_seconds <= MAX_TOTAL_CPU_SECONDS_SEALED

    # Explicit tight total_cpu_limit=5.0: fails at 160-case projection (~8s > 5s), passes at 40-case (~2s <= 5s).
    val_160_tight = validate_forecast_callable(
        _clean_50ms_predict,
        plugin,
        "stub-L1",
        n_draws=4,
        determinism_checks=1,
        total_cpu_limit=5.0,
        sealed_case_count=160,
    )
    assert not val_160_tight.valid
    assert any("projected 160-case cpu" in err.lower() for err in val_160_tight.errors)

    val_40_compat = validate_forecast_callable(
        _clean_50ms_predict,
        plugin,
        "stub-L1",
        n_draws=4,
        determinism_checks=1,
        total_cpu_limit=5.0,
    )
    assert val_40_compat.valid, val_40_compat.errors
    assert val_40_compat.projected_sealed_cpu_seconds == pytest.approx(
        4.0 * val_40_compat.projected_40_cpu_seconds, rel=1e-6
    )

    # Subprocess validate_forecast_script populates projected_sealed_cpu_seconds and accepts fast script.
    fast_script = """
def predict(condition):
    return {
        "yield_a": [0.1, 0.2, 0.3, 0.4, 0.5],
        "yield_b": [0.2, 0.3, 0.4, 0.5, 0.6],
    }
"""
    script_res = validate_forecast_script(
        fast_script,
        plugin,
        "stub-L1",
        n_draws=20,
        determinism_checks=2,
        sealed_case_count=160,
    )
    assert script_res.valid, script_res.errors
    assert script_res.projected_sealed_cpu_seconds == pytest.approx(
        4.0 * script_res.projected_40_cpu_seconds, rel=1e-6
    )


def test_score_predictions_160_wall_clock_k200_and_k500() -> None:
    plugin_160 = _SyntheticStratifiedPlugin(n_textbook=96, n_outer=64, outer_label="outer")
    world = plugin_160.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin_160, world, "stub-L1", n_envelope_draws=200, realizations_per_draw=2, seed=777
    )
    predict_fn = _imperfect_predictor(world)

    t0_200 = time.perf_counter()
    res_k200 = score_predictions_callable(
        predict_fn,
        plugin_160,
        world,
        "stub-L1",
        k_realizations=200,
        k_oracle_realizations=500,
        marginal_quantiles=marg,
        bootstrap_reps=1_000,
    )
    dt_200 = time.perf_counter() - t0_200

    t0_500 = time.perf_counter()
    res_k500 = score_predictions_callable(
        predict_fn,
        plugin_160,
        world,
        "stub-L1",
        k_realizations=500,
        k_oracle_realizations=2_000,
        marginal_quantiles=marg,
        bootstrap_reps=1_000,
    )
    dt_500 = time.perf_counter() - t0_500

    assert res_k200.n_cases == 160
    assert res_k200.is_descriptor_only is False
    assert res_k500.n_cases == 160
    assert res_k500.is_descriptor_only is False
    assert math.isfinite(res_k200.p_eval_se) and res_k200.p_eval_se > 0.0
    assert math.isfinite(res_k500.p_eval_se) and res_k500.p_eval_se > 0.0
    assert dt_200 < 5.0
    assert dt_500 < 10.0
