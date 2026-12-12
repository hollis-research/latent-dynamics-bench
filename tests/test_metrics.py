from __future__ import annotations

import numpy as np
import pytest

from organon.score import (
    ProbeResult,
    aggregate_rfs,
    baseline_relative_score,
    normalized_mse,
)


def test_normalized_mse_exact_and_mean_predictor() -> None:
    target = np.array([-1.0, 1.0, -1.0, 1.0])
    assert normalized_mse(target, target) == 0.0
    assert normalized_mse(target, np.zeros_like(target)) == 1.0


def test_aggregate_rfs_weights_layer_one_twice() -> None:
    target = np.array([-1.0, 1.0])
    score = aggregate_rfs(
        [
            ProbeResult(target, target, layer=0),
            ProbeResult(target, np.zeros_like(target), layer=1),
        ]
    )
    assert score.normalized_mse == pytest.approx(2 / 3)
    assert score.rfs == pytest.approx(1 / 3)
    assert score.l0_normalized_mse == 0
    assert score.l1_normalized_mse == 1


def test_bad_predictions_floor_at_zero() -> None:
    target = np.array([-1.0, 1.0])
    score = aggregate_rfs([ProbeResult(target, np.array([10.0, 10.0]), layer=0)])
    assert score.rfs == 0.0


def test_baseline_relative_score_preserves_below_floor_spread() -> None:
    assert baseline_relative_score(0.5, 1.0) == 0.5
    assert baseline_relative_score(1.0, 1.0) == 0.0
    assert baseline_relative_score(2.0, 1.0) == -1.0
    with pytest.raises(ValueError):
        baseline_relative_score(1.0, 0.0)


def test_metrics_reject_shape_and_layer_errors() -> None:
    with pytest.raises(ValueError):
        normalized_mse([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        aggregate_rfs([ProbeResult([1.0], [1.0], layer=2)])
