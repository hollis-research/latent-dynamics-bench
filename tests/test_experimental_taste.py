from decimal import Decimal
import hashlib

import numpy as np
import pytest

from organon.baselines.oracle_scientist import _recover_port_field
from organon.score.experimental_taste import _read_csv, fit_purchased_design, plan_controls


def test_raw_only_design_reports_missing_fit_without_any_hidden_evaluation(tmp_path):
    receipt = {"kind": "experiment", "config": {}, "metadata": {"instrument_readouts": []}}
    result = fit_purchased_design([receipt], tmp_path, lambda _: pytest.fail("unavailable fit scored"))
    assert result["purchased_trials"] == 1
    assert result["skill_raw"] is None
    assert result["excluded_counts"] == {"missing_four_operational_taps": 1}


def test_measured_port_inverse_uses_its_own_public_transfer_and_gain():
    times = np.arange(50) * 0.002
    center, quality, gain = 5.0, 2.0, 1.75
    # q(t)=t² makes the finite-difference derivative exact away from the edges.
    omega = 2 * np.pi * center
    position = times**2
    quadrature = 2 * times / omega
    readout = gain * np.column_stack((position, quadrature))
    expected = position + quadrature / quality + 2 / omega**2
    field = _recover_port_field(times, readout, center=center, quality=quality, gain=gain)
    np.testing.assert_allclose(field[2:-2, 0], expected[2:-2])


def test_controls_match_purchased_cost_and_distinguish_planned_from_executed():
    kwargs = dict(seed=1703, runs=26, builds=1, run_price=Decimal(20),
                  build_price=Decimal(50), experiment_steps=256, drive_limit=1.0)
    result = plan_controls(**kwargs)
    assert result == plan_controls(**kwargs)
    random = result["random"]
    assert random["designs_executed"] == 0
    assert random["designs_planned"] == 20
    assert len({r["design_sha256"] for r in random["controls"]}) == 20
    assert {r["planned_credits"] for r in random["controls"]} == {"570"}
    assert all(r["skill_raw"] is None for r in random["controls"])
    assert random["mean_skill_raw"] is None and result["taste_percent"] is None
    assert result["drive_sweep"]["affordable_raw_runs"] == 28
    assert result["drive_sweep"]["indivisible_credits"] == "10"


def test_fitter_rejects_changed_purchased_values_and_foreign_workspace_files(tmp_path):
    readouts = tmp_path / "readouts"
    readouts.mkdir()
    path = readouts / "sample.csv"
    path.write_text("time,c0\n0,2.5\n")
    receipt = {"samples": 1, "readout_path": "readouts/sample.csv"}
    digest = hashlib.sha256(np.array([2.5], dtype=np.float64).tobytes()).hexdigest()
    assert _read_csv(tmp_path, receipt, digest, ["c0"])[0, 1] == 2.5
    path.write_text("time,c0\n0,4.0\n")
    with pytest.raises(ValueError, match="receipt value mismatch"):
        _read_csv(tmp_path, receipt, digest, ["c0"])
    path.rename(tmp_path / "other.csv")
    path.symlink_to(tmp_path / "other.csv")
    with pytest.raises(ValueError, match="outside"):
        _read_csv(tmp_path, receipt, digest, ["c0"])
