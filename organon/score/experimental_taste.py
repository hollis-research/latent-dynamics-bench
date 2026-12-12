"""Offline category C. The fitter takes acquired public data, never a simulator."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from organon.baselines.oracle_scientist import (
    _PortRecord, _hidden_rates_from_probe, _recover_port_field,
    fit_operational_readouts,
)
from organon.baselines.random_experimenter import _experiment_config, _instrument_components
from organon.sim.engine import INTERNAL_STEP


def _read_csv(workspace: Path, receipt: Mapping, digest: str, columns: list[str]) -> np.ndarray:
    directory = (workspace / "readouts").resolve()
    path = (workspace / receipt["readout_path"]).resolve(strict=True)
    if directory.parent != workspace.resolve() or path.parent != directory:
        raise ValueError("readout outside the campaign readouts directory")
    with path.open() as source:
        if source.readline().strip().split(",") != ["time", *columns]:
            raise ValueError(f"unexpected readout columns in {path.name}")
        matrix = np.loadtxt(source, delimiter=",", ndmin=2)
    if matrix.shape != (receipt["samples"], len(columns) + 1):
        raise ValueError(f"receipt shape mismatch for {path.name}")
    checksum = hashlib.sha256(np.ascontiguousarray(matrix[:, 1:]).tobytes()).hexdigest()
    if checksum != digest or not np.isfinite(matrix).all():
        raise ValueError(f"receipt value mismatch for {path.name}")
    return matrix


def _tap_receipts(record: Mapping) -> dict[int, tuple[Mapping, dict]]:
    outputs = {r["instrument_id"]: r for r in record["metadata"]["instrument_readouts"]}
    ports = {}
    for item in (record.get("instrument") or {}).get("items", []):
        parts = {part["kind"]: part for part in item["components"]}
        resonator = parts.get("resonator", {})
        coupler = parts.get("coupler", {})
        if resonator and coupler and item["instrument_id"] in outputs:
            settings = {"center": resonator["center"], "quality": resonator["quality"],
                        "gain": coupler.get("gain", 1.0)}
            # A second instrument on the same port is a duplicate measurement.
            # Keep the first registered transfer, without choosing on fit quality.
            ports.setdefault(coupler["port"], (outputs[item["instrument_id"]], settings))
    return ports


def fit_purchased_design(
    receipts: Sequence[Mapping], workspace: Path, score: Callable[[dict], dict]
) -> dict:
    """Use the first eligible quiet/driven records in ledger order for oracle calibration."""
    purchased = [r for r in receipts if r["kind"] == "experiment"]
    excluded = Counter()
    records = []
    ids = []
    for item in purchased:
        config = item["config"]
        ports = _tap_receipts(item)
        if set(ports) != set(range(4)):
            excluded["missing_four_operational_taps"] += 1
            continue
        if config["initial_scale"] != 0:
            excluded["nonzero_initial_scale"] += 1
            continue
        stride = max(1, round(config["step"] * config["sample_every"] / INTERNAL_STEP))
        if stride != 1:
            excluded["coarser_than_operational_time_grid"] += 1
            continue
        metadata = item["metadata"]
        sensors = _read_csv(workspace, metadata, item["readout_digest"], [f"c{i}" for i in range(5)])
        times = sensors[:, 0]
        if not np.allclose(times, np.arange(len(times)) * INTERNAL_STEP, rtol=0, atol=1e-12):
            raise ValueError(f"receipt time grid mismatch for {item['experiment_id']}")
        fields = []
        for port in range(4):
            output, settings = ports[port]
            tap = _read_csv(workspace, output, output["digest"], ["p0", "p1", "p2"])
            if not np.array_equal(tap[:, 0], times):
                raise ValueError(f"misaligned port time grid for {item['experiment_id']}")
            fields.append(_recover_port_field(times, tap[:, 1:], **settings))
        records.append(_PortRecord(times, np.hstack(fields), sensors[:, 1:], config["drive_amplitude"],
                                   config["drive_rate"], config["actuator"], config["impulse"]))
        ids.append(item["experiment_id"])
    result = {"purchased_trials": len(purchased), "eligible_trials": len(records),
              "eligible_ids": ids, "excluded_counts": dict(excluded), "skill_raw": None,
              "conditional_probe_bootstrap_95": None}
    quiet = next((i for i, r in enumerate(records) if r.amplitude == 0 and r.impulse == 0), None)
    probe = next((i for i, r in enumerate(records) if r.amplitude != 0 and r.impulse == 0), None)
    if quiet is None or probe is None:
        missing = [role for role, idx in (("quiet", quiet), ("driven", probe)) if idx is None]
        return {**result, "reason": "missing eligible " + " and ".join(missing) + " record"}
    ordered = [records[quiet], records[probe]]
    ordered.extend(r for i, r in enumerate(records) if i not in (quiet, probe))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rates = _hidden_rates_from_probe(records[probe])
            predictor, _ = fit_operational_readouts(ordered, rates)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {**result, "reason": f"operational fit failed: {exc}"}
    try:
        metrics = score(predictor)
    except ValueError as exc:
        return {**result, "reason": f"operational predictor could not be scored: {exc}"}
    return {**result, "quiet_id": ids[quiet], "probe_id": ids[probe], **metrics}


def plan_controls(*, seed: int, runs: int, builds: int, run_price: Decimal, build_price: Decimal,
                  experiment_steps: int, drive_limit: float) -> dict:
    """Check estimator support at the design stage without generating unusable observations."""
    budget = runs * run_price + builds * build_price
    controls = []
    for index in range(20):
        policy_seed = f"organon-category-c-v1:{seed}:{index}"
        rng = random.Random(policy_seed)
        schedule = ["build"] * builds + ["run"] * runs
        rng.shuffle(schedule)
        design = []
        instrument = None
        for action in schedule:
            if action == "build":
                instrument = _instrument_components(rng)
                design.append({"build": instrument})
            else:
                config = _experiment_config(rng, experiment_steps, drive_limit)
                design.append({"run": config, "attached": instrument})
        serialized = json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
        controls.append({"seed": policy_seed, "design_sha256": hashlib.sha256(serialized).hexdigest(),
                         "planned_credits": str(budget), "skill_raw": None})
    return {
        "acquisition_credits": str(budget),
        "random": {"runs_per_design": runs, "builds_per_design": builds, "controls": controls,
                   "designs_planned": len(controls), "designs_executed": 0, "mean_skill_raw": None,
                   "monte_carlo_se": None, "reason": "random policy attaches at most one port per trial"},
        "drive_sweep": {"credit_cap": str(budget), "affordable_raw_runs": int(budget // run_price) if run_price else None,
                        "indivisible_credits": str(budget % run_price) if run_price else str(budget), "designs_executed": 0,
                        "skill_raw": None, "reason": "drive-sweep policy acquires no port readouts"},
        "taste_percent": None,
        "reason": "the operational oracle cannot fit either control policy",
        "decision_request": "O-004-D3",
    }
