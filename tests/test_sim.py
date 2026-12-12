from __future__ import annotations

import json
from pathlib import Path
from urllib import error as url_error
from urllib import request as url_request

import numpy as np
import pytest

from organon.sim import (
    SimulationError,
    SimulationUniverse,
    SimulatorClientError,
    SimulatorProcess,
    measure_observability_attainment,
    make_probe_suite,
)
from organon.labos import RestrictedPredictor
from organon.score import evaluate_restricted_predictor, trusted_oracle_payload
from organon.sim.rpc import PUBLIC_METHODS, SimulatorRPC
from organon.sim.observability import _dataset
from organon.sim.engine import _ExperimentConfig


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_VISIBLE_TERMS = {
    "oscillator",
    "coupling",
    "damping",
    "nonlinearity",
    "ground truth",
    "latent",
    "stiffness",
    "sensor_mix",
}


def _config() -> dict[str, int | float]:
    return {
        "duration": 1.6,
        "step": 0.01,
        "sample_every": 4,
        "drive_amplitude": 0.4,
        "drive_rate": 0.75,
        "actuator": 2,
        "impulse": 0.3,
        "initial_scale": 0.25,
        "episode_seed": 19,
    }


def _run(universe: SimulationUniverse) -> tuple[dict[str, object], dict[str, object]]:
    configured = universe.configure_experiment(_config())
    completed = universe.run(configured["experiment_id"])
    observations = universe.read_sensors(configured["experiment_id"])
    return completed, observations


def test_generator_and_rk4_trajectory_are_seed_deterministic() -> None:
    first = SimulationUniverse(1234)
    second = SimulationUniverse(1234)
    third = SimulationUniverse(1235)
    first_run, first_values = _run(first)
    second_run, second_values = _run(second)
    third_run, third_values = _run(third)

    assert 3 <= first._size <= 4
    assert 2 <= first._latent_size <= 3
    assert first._size == second._size
    assert first_run["digest"] == second_run["digest"]
    assert first_values == second_values
    assert first_run["digest"] != third_run["digest"]
    assert first_values != third_values
    assert len(first_values["channels"]) == 5
    assert set(first_values["channels"]) == {"c0", "c1", "c2", "c3", "c4"}


def test_private_episode_stream_changes_purchased_records_only() -> None:
    default = SimulationUniverse(1234)
    first = SimulationUniverse(1234, episode_stream_seed=7001)
    second = SimulationUniverse(1234, episode_stream_seed=9001)
    with SimulatorProcess(1234, cwd=ROOT, episode_stream_seed=7001) as process:
        replay_run, replay_values = _run(process)
    default_run, default_values = _run(default)
    first_run, first_values = _run(first)
    second_run, second_values = _run(second)

    assert (first_run, first_values) == (replay_run, replay_values)
    assert first_run["experiment_id"] == second_run["experiment_id"] == default_run["experiment_id"]
    assert first_values["time"] == second_values["time"] == default_values["time"]
    assert len({run["digest"] for run in (default_run, first_run, second_run)}) == 3
    assert first_values["channels"] != second_values["channels"]
    assert np.array_equal(first._latent_feedback, default._latent_feedback)
    assert np.array_equal(second._latent_feedback, default._latent_feedback)

    default_panel, first_panel, second_panel = (
        make_probe_suite(universe, seed=5201, cases=4) for universe in (default, first, second)
    )
    for original, case_a, case_b in zip(default_panel.cases, first_panel.cases, second_panel.cases, strict=True):
        assert np.array_equal(original.targets, case_a.targets)
        assert np.array_equal(original.targets, case_b.targets)


def test_private_identifier_key_reaches_rpc_without_changing_readouts_or_tap_order() -> None:
    seed = 1234
    private = bytes(range(32))
    other = bytes(reversed(range(32)))

    def annotated_run(universe):
        experiment_id = universe.configure_experiment(_config())["experiment_id"]
        instrument_ids = []
        for port in range(4):
            instrument = universe.build_instrument([
                {"kind": "resonator", "center": 0.8, "quality": 4.0},
                {"kind": "coupler", "port": port, "gain": 1.0},
            ])
            instrument_id = instrument["instrument_id"]
            instrument_ids.append(instrument_id)
            universe.attach_instrument(experiment_id, instrument_id)
        run = universe.run(experiment_id)
        return run, instrument_ids

    legacy, legacy_instruments = annotated_run(SimulationUniverse(seed))
    first, instruments = annotated_run(SimulationUniverse(seed, identifier_key=private))
    rotated, rotated_instruments = annotated_run(SimulationUniverse(seed, identifier_key=other))
    with SimulatorProcess(seed, cwd=ROOT, identifier_key=private) as process:
        assert annotated_run(process) == (first, instruments)
    assert len({result["experiment_id"] for result in (legacy, first, rotated)}) == 3
    assert set(instruments).isdisjoint(legacy_instruments)
    assert set(rotated_instruments).isdisjoint(instruments)
    assert first["digest"] == rotated["digest"] == legacy["digest"]
    assert [row["digest"] for row in first["instruments"]] == [
        row["digest"] for row in legacy["instruments"]
    ]


def test_nuisance_position_and_ar_law_are_universe_specific() -> None:
    universes = [SimulationUniverse(seed) for seed in range(20, 40)]
    assert len({universe._nuisance_index for universe in universes}) > 1
    assert len({universe._nuisance_ar for universe in universes}) == len(universes)
    assert len({universe._nuisance_innovation for universe in universes}) == len(
        universes
    )

    universe = SimulationUniverse(404)
    suite = make_probe_suite(universe, seed=91, cases=8)
    assert suite.target_count == 5
    assert all(
        np.count_nonzero(case.targets[:, universe._nuisance_index]) == 0
        for case in suite.cases
    )


def test_resonator_coupler_composition_is_deterministic_and_selective() -> None:
    universe = SimulationUniverse(77)
    configured = universe.configure_experiment(_config())
    low = universe.build_instrument(
        [
            {"kind": "resonator", "center": 0.55, "quality": 8.0},
            {"kind": "coupler", "port": 0, "gain": 1.0},
        ]
    )
    high = universe.build_instrument(
        [
            {"kind": "resonator", "center": 17.0, "quality": 30.0},
            {"kind": "coupler", "port": 0, "gain": 1.0},
        ]
    )
    pending_low = universe.attach_instrument(
        configured["experiment_id"], low["instrument_id"]
    )
    pending_high = universe.attach_instrument(
        configured["experiment_id"], high["instrument_id"]
    )
    assert pending_low["samples"] == pending_high["samples"] == 0
    completed = universe.run(configured["experiment_id"])
    assert {item["instrument_id"] for item in completed["instruments"]} == {
        low["instrument_id"],
        high["instrument_id"],
    }
    low_result = universe.attach_instrument(
        configured["experiment_id"], low["instrument_id"]
    )
    repeated = universe.attach_instrument(
        configured["experiment_id"], low["instrument_id"]
    )
    high_result = universe.attach_instrument(
        configured["experiment_id"], high["instrument_id"]
    )

    assert low_result == repeated
    assert low_result["channels"] == 3
    assert low_result["digest"] != high_result["digest"]
    values = universe.read_sensors(
        configured["experiment_id"],
        instrument_id=low["instrument_id"],
    )
    assert set(values["channels"]) == {"p0", "p1", "p2"}
    # The band-energy channel is a rectified quantity: never negative, and
    # reported by no sensor.
    assert all(value >= 0.0 for value in values["channels"]["p2"])


def test_attached_instrument_runs_on_shortest_schema_valid_trial() -> None:
    universe = SimulationUniverse(78)
    configured = universe.configure_experiment(
        {
            **_config(),
            "duration": 0.05,
            "sample_every": 100,
        }
    )
    built = universe.build_instrument(
        [
            {"kind": "resonator", "center": 0.8, "quality": 4.0},
            {"kind": "coupler", "port": 0, "gain": 1.0},
        ]
    )
    universe.attach_instrument(configured["experiment_id"], built["instrument_id"])
    completed = universe.run(configured["experiment_id"])
    assert completed["samples"] == 2
    assert completed["instruments"][0]["samples"] == 2


def test_probe_suite_is_held_out_ood_l1_weighted_and_predictor_dsl_runs() -> None:
    universe = SimulationUniverse(404)
    first = make_probe_suite(universe, seed=91, cases=8, campaign_drive_limit=1.0)
    second = make_probe_suite(universe, seed=91, cases=8, campaign_drive_limit=1.0)
    assert first.seed == second.seed
    assert [case.out_of_distribution for case in first.cases] == [False] * 4 + [True] * 4
    assert all(case.drive_amplitude <= 1.0 for case in first.cases[:4])
    assert all(case.drive_amplitude > 1.0 for case in first.cases[4:])
    assert all(case.weight == (2.0 if case.l1_dependent else 1.0) for case in first.cases)
    assert any(case.l1_dependent and not case.out_of_distribution for case in first.cases)
    assert any(case.l1_dependent and case.out_of_distribution for case in first.cases)
    for left, right in zip(first.cases, second.cases, strict=True):
        np.testing.assert_array_equal(left.inputs, right.inputs)
        np.testing.assert_array_equal(left.targets, right.targets)

    fitted = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(trusted_oracle_payload(universe)),
        first,
    )
    assert set(fitted) == {
        "score",
        "normalized_mse",
        "in_distribution_nmse",
        "ood_nmse",
        "surface_nmse",
        "l1_nmse",
    }
    assert fitted["normalized_mse"] < 1e-20


def test_pragmatic_gate_certificate_passes_deterministic_seeds() -> None:
    seeds = [int(seed) for seed in np.random.default_rng(20260814).integers(0, 2**31, size=3)]
    results = [measure_observability_attainment(seed, sample_count=48) for seed in seeds]
    assert all(result.separated for result in results)
    assert all(
        max(result.raw_ridge_r2_attained, result.raw_mlp_r2_attained) < result.raw_attainment_maximum
        for result in results
    )
    assert all(
        min(result.instrument_ridge_r2_attained, result.instrument_mlp_r2_attained)
        > result.instrument_attainment_minimum
        for result in results
    )
    assert results[0].as_dict() == measure_observability_attainment(seeds[0], sample_count=48).as_dict()


def test_gate_certificate_features_use_public_instrument_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"build": 0, "attach": 0, "read": 0}
    original_build = SimulationUniverse.build_instrument
    original_attach = SimulationUniverse.attach_instrument
    original_read = SimulationUniverse.read_sensors

    def counted_build(self: SimulationUniverse, components: object) -> dict[str, object]:
        calls["build"] += 1
        return original_build(self, components)  # type: ignore[arg-type]

    def counted_attach(
        self: SimulationUniverse,
        experiment_id: str,
        instrument_id: str,
    ) -> dict[str, object]:
        calls["attach"] += 1
        return original_attach(self, experiment_id, instrument_id)

    def counted_read(
        self: SimulationUniverse,
        experiment_id: str,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        instrument_id: str | None = None,
    ) -> dict[str, object]:
        calls["read"] += 1
        return original_read(self, experiment_id, start, stop, stride, instrument_id)

    monkeypatch.setattr(SimulationUniverse, "build_instrument", counted_build)
    monkeypatch.setattr(SimulationUniverse, "attach_instrument", counted_attach)
    monkeypatch.setattr(SimulationUniverse, "read_sensors", counted_read)

    raw, instrument, target = _dataset(11, 48)
    assert raw.shape == (48, 6 * 151 * 5)
    assert instrument.shape == target.shape == (48, 24)
    assert calls == {
        "build": 48 * 24,
        "attach": 48 * 24,
        "read": 48 * 30,
    }


def test_rpc_dispatch_allowlist_and_agent_visible_text_do_not_leak() -> None:
    assert PUBLIC_METHODS == {
        "configure_experiment",
        "run",
        "read_sensors",
        "build_instrument",
        "attach_instrument",
    }
    rpc = SimulatorRPC(SimulationUniverse(8))
    rejected = rpc.dispatch(
        {"jsonrpc": "2.0", "id": 1, "method": "inspect", "params": {}}
    )
    assert rejected == {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {"code": -32000, "message": "request rejected"},
    }
    configured = rpc.dispatch(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "configure_experiment",
            "params": {"config": _config()},
        }
    )
    visible_text = json.dumps([rejected, configured]).lower()
    assert not any(term in visible_text for term in FORBIDDEN_VISIBLE_TERMS)
    with pytest.raises(SimulationError, match="^request rejected$"):
        SimulationUniverse(8).configure_experiment({"unknown": 1})


def test_simulator_process_runs_all_five_calls_and_stops_cleanly() -> None:
    process = SimulatorProcess(321, cwd=ROOT, startup_timeout=5.0, request_timeout=5.0)
    with process as client:
        configured = client.configure_experiment(_config())
        completed = client.run(configured["experiment_id"])
        base = client.read_sensors(configured["experiment_id"], stop=6)
        instrument = client.build_instrument(
            [
                {"kind": "resonator", "center": 0.8, "quality": 4.0},
                {"kind": "coupler", "port": 1, "gain": 1.0},
            ]
        )
        attached = client.attach_instrument(
            configured["experiment_id"],
            instrument["instrument_id"],
        )
        filtered = client.read_sensors(
            configured["experiment_id"],
            stop=6,
            instrument_id=instrument["instrument_id"],
        )
        assert completed["channels"] == 5
        assert set(base["channels"]) == {"c0", "c1", "c2", "c3", "c4"}
        assert attached["channels"] == 3
        assert set(filtered["channels"]) == {"p0", "p1", "p2"}
        with pytest.raises(SimulatorClientError, match="^request failed$"):
            client.call("inspect", {})
        with pytest.raises(url_error.HTTPError) as failure:
            url_request.build_opener(url_request.ProxyHandler({})).open(client.endpoint, timeout=2.0)
        assert failure.value.code == 404
        error_body = failure.value.read().decode("utf-8").lower()
        assert not any(term in error_body for term in FORBIDDEN_VISIBLE_TERMS)
    assert process._process is None


def test_sensor_chain_does_not_transduce_the_hidden_layer() -> None:
    """The gate invariant: sensors are a function of the observable state alone.

    Sensor channels do show some content at hidden-band frequencies, but it is
    intermodulation generated inside the saturating transducer from observable
    motion.  It is a deterministic function of the observable state and so
    carries no information about the hidden field.  The port field an instrument
    couples to is the only place the hidden layer actually appears.
    """

    universe = SimulationUniverse(1701)
    universe._ensure_calibrated()
    config = _ExperimentConfig.parse(
        {
            "duration": 3.0,
            "step": 0.002,
            "sample_every": 1,
            "drive_amplitude": 1.0,
            "drive_rate": float(universe._latent_rates[0]),
            "actuator": 0,
            "impulse": 0.0,
            "initial_scale": 0.0,
            "episode_seed": 5,
        }
    )
    _times, sampled, _internal, _chosen, ports, _clean, _visible = universe._simulate_full(
        config, include_noise=False
    )
    disturbed = sampled.copy()
    hidden = slice(2 * universe._size, None)
    disturbed[:, hidden] *= 3.7

    np.testing.assert_array_equal(
        universe._observe(sampled), universe._observe(disturbed)
    )
    # The same perturbation moves the port field, which is what an instrument
    # couples to.
    assert not np.allclose(
        universe._port_fields(sampled), universe._port_fields(disturbed)
    )
    assert np.any(np.abs(ports) > 0.0)


def test_sampling_choice_does_not_change_the_physics() -> None:
    universe = SimulationUniverse(909)
    base = {
        "duration": 2.0,
        "drive_amplitude": 0.6,
        "drive_rate": 1.3,
        "actuator": 1,
        "impulse": 0.0,
        "initial_scale": 0.0,
        "episode_seed": 4,
    }
    fine = universe._simulate_full(
        _ExperimentConfig.parse({**base, "step": 0.002, "sample_every": 1}),
        include_noise=False,
    )
    coarse = universe._simulate_full(
        _ExperimentConfig.parse({**base, "step": 0.01, "sample_every": 1}),
        include_noise=False,
    )
    main = list(universe._main_indices)
    # Transducer noise and the exogenous channel are per-episode draws, so only
    # the deterministic informative channels are comparable.
    np.testing.assert_allclose(
        fine[5][::5][: coarse[0].size, main], coarse[5][:, main], atol=1e-12
    )
    np.testing.assert_allclose(fine[0][::5][: coarse[0].size], coarse[0], atol=1e-12)


def test_every_hidden_mode_is_probed_in_every_universe() -> None:
    """L1 cases must cover the whole hidden band, not one mode of it.

    Selecting the resonance by the raw case index looked right and was not:
    ``index`` is odd for every L1 case, so ``index % mode_count`` was pinned at
    1 whenever a universe had two hidden modes, and the first mode went
    unscored in the majority of universes.
    """

    for seed in range(1701, 1712):
        universe = SimulationUniverse(seed)
        suite = make_probe_suite(universe, seed=seed, cases=32, campaign_drive_limit=1.0)
        probed = [case.drive_rate for case in suite.cases if case.l1_dependent]
        for rate in universe._latent_omega / (2.0 * np.pi):
            assert any(abs(rate - value) < 0.1 * rate for value in probed), (
                f"seed {seed}: no L1 probe drives the hidden mode at {rate:.2f} Hz"
            )


def test_no_hidden_mode_is_invisible_from_any_actuator() -> None:
    """Discovery must not be a lottery over which actuator was tried first."""

    from organon.score import hidden_mode_visibility

    for seed in (1701, 1704, 1709):
        visibility = hidden_mode_visibility(SimulationUniverse(seed))
        assert visibility.minimum > 0.05
        assert visibility.spread <= 25.0


def test_the_experiment_envelope_admits_long_records() -> None:
    """Averaging and drift both need horizons far past a few seconds."""

    universe = SimulationUniverse(1701)
    configured = universe.configure_experiment(
        {
            "duration": 120.0,
            "step": 0.01,
            "sample_every": 10,
            "drive_amplitude": 1.0,
            "drive_rate": 0.9,
            "actuator": 0,
            "impulse": 0.0,
            "initial_scale": 0.0,
            "episode_seed": 3,
        }
    )
    assert configured["status"] == "configured"
    with pytest.raises(SimulationError):
        universe.configure_experiment(
            {
                "duration": 120.5,
                "step": 0.01,
                "sample_every": 10,
                "drive_amplitude": 1.0,
                "drive_rate": 0.9,
                "actuator": 0,
                "impulse": 0.0,
                "initial_scale": 0.0,
                "episode_seed": 3,
            }
        )
