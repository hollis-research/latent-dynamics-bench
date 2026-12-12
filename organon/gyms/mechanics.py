"""Adapter for the frozen oscillator implementation.

All functions here retain the original Mechanics generator, tool protocol and
numerics. The shared harness controls when it may construct or grade a panel.
"""
from dataclasses import replace

from organon.containment import generator_fingerprint
from organon.score import (
    accuracy_reference_ladder,
    hidden_line_identifiability,
    measure_grammar_reachability,
    measure_structural_attainment,
    structure_theory_profile,
    zero_dynamical_payload,
)
from organon.score.ensemble import (
    EnsemblePredictor,
    evaluate_ensemble_predictor,
    fit_constant_ensemble_reference,
    mean_skill,
)
from organon.score.structure import ensemble_structure_f1
from organon.sim import SimulationUniverse, SimulatorProcess, make_probe_suite
from organon.sim.engine import _ExperimentConfig


class MechanicsGym:
    name = "mechanics"
    create_world = staticmethod(SimulationUniverse)
    fingerprint = staticmethod(generator_fingerprint)
    default_predictor = staticmethod(zero_dynamical_payload)
    parse_predictor = staticmethod(EnsemblePredictor.from_payload)
    reference = staticmethod(fit_constant_ensemble_reference)
    predict_score = staticmethod(evaluate_ensemble_predictor)
    grammar_reachability = staticmethod(measure_grammar_reachability)
    reference_ladder = staticmethod(accuracy_reference_ladder)

    @staticmethod
    def probe_suite(world, *, seed=None, cases=32, campaign_drive_limit=1.0, legal_envelope=False):
        suite = make_probe_suite(world, seed=seed, cases=cases, campaign_drive_limit=campaign_drive_limit)
        if not legal_envelope:
            return suite
        probes = []
        for case in suite.cases:
            if case.out_of_distribution:
                fraction = (case.drive_amplitude / campaign_drive_limit - 1.25) / 0.55
                amplitude = float(campaign_drive_limit * (0.9 + 0.1 * fraction))
                config = _ExperimentConfig.parse({
                    "duration": 3.2, "step": 0.01, "sample_every": 1,
                    "actuator": case.actuator, "drive_rate": case.drive_rate,
                    "drive_amplitude": amplitude, "impulse": case.impulse,
                    "initial_scale": 0.0, "episode_seed": 0,
                })
                times, _, targets, _ = world._simulate(config, include_noise=False)
                targets[:, world._nuisance_index] = 0.0
                case = replace(case, drive_amplitude=amplitude, times=times, targets=targets)
            probes.append(case)
        return replace(suite, cases=tuple(probes))

    @staticmethod
    def simulator(seed, *, factory=SimulatorProcess, **kwargs):
        return factory(seed, **kwargs)

    @staticmethod
    def stratum(world):
        return hidden_line_identifiability(world).stratum

    @staticmethod
    def structure(world, predictor, score, *, instrument_centers=(), instrument_bands=()):
        measured = measure_structural_attainment(world, predictor, instrument_centers,
                                                 instrument_bands=instrument_bands)
        return {**measured.as_dict(), **structure_theory_profile(measured.structural_attainment, score),
                "member_weighted_structure": ensemble_structure_f1(world, predictor)}

    def final_skill(self, predictor, suite, reference):
        metrics = self.predict_score(predictor, suite, reference)
        return mean_skill([max(-1.0, skill) for skill in metrics["case_skills"]],
                          [case.weight for case in suite.cases])


MECHANICS = MechanicsGym()
