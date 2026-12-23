"""Audit strings that cross the simulator-to-agent trust boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any


# These terms identify implementation details or hidden evaluation material. The
# list is deliberately conservative and applies only to agent-visible strings,
# never to source code, harness logs, or scorecards kept outside the sandbox.
FORBIDDEN_AGENT_TERMS: tuple[str, ...] = (
    # Mechanics & generic internal generator/evaluator terms
    "ground truth",
    "hidden probe",
    "probe suite",
    "oscillator",
    "eigenvalue",
    "eigenvector",
    "coupling matrix",
    "damping coefficient",
    "natural frequency",
    "mode structure",
    "latent state",
    "rk4",
    "oracle_predictor",
    "oracle predictor",
    "generate_world",
    "probe_suite",
    "difficulty_stratum",
    "l1_dependent",
    "out_of_distribution",
    "same_count_null",
    "rule_card_null",
    "rule_card_structure_priors",
    "rule_card_structure_guess",
    "terminal_probe_seed",
    "world_seed",
    # Thermal internal generator/evaluator terms
    "thermalworld",
    "transition_cells",
    "transition_classes",
    "transition_centers",
    "transition_strengths",
    "differential_calibration",
    "_ar1_drift",
    "thermopile_drift",
    "thermal_drift",
    "thermopile_noise",
    # Kinetics internal generator/evaluator terms
    "kineticsworld",
    "recycle_exit",
    "exit_pool",
    "rate_ranges",
    "rule_card_null_reactions",
    "rule_card_null_prior_mean",
    "reaction_f1",
    "matched_reaction_count",
    # Gene regulation internal generator/evaluator terms
    "geneworld",
    "node_coefficients",
    "link_coefficients",
    "signed_edge_f1",
    "decay_fast",
    "decay_slow",
    "joint_sign",
    "gain_fast",
    "gain_slow",
    "latent_node_count_true",
)


@dataclass(frozen=True)
class LeakFinding:
    path: str
    term: str
    excerpt: str


def _walk(value: Any, path: str = "$") -> list[tuple[str, str]]:
    strings: list[tuple[str, str]] = []
    if isinstance(value, str):
        strings.append((path, value))
    elif isinstance(value, Mapping):
        for key, child in value.items():
            strings.extend(_walk(str(key), f"{path}.<key>"))
            strings.extend(_walk(child, f"{path}.{key}"))
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, child in enumerate(value):
            strings.extend(_walk(child, f"{path}[{index}]"))
    return strings


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term.casefold())
    # Short alphanumeric tokens (e.g., "rk4") must not false-match random
    # substrings inside base64/base85 serialized weights (e.g., "1Trk4coe").
    if len(term) <= 4 and term.isalnum():
        return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])")
    return re.compile(escaped)


_FORBIDDEN_TERM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, _compile_term_pattern(term)) for term in FORBIDDEN_AGENT_TERMS
)


def audit_agent_visible(value: Any) -> list[LeakFinding]:
    """Return every forbidden term found in nested agent-visible content."""

    findings: list[LeakFinding] = []
    for path, text in _walk(value):
        lowered = text.casefold()
        for term, pattern in _FORBIDDEN_TERM_PATTERNS:
            match = pattern.search(lowered)
            if match is None:
                continue
            start = max(0, match.start() - 24)
            end = min(len(text), match.end() + 24)
            findings.append(LeakFinding(path, term, text[start:end]))
    return findings


def assert_agent_visible_safe(value: Any) -> None:
    findings = audit_agent_visible(value)
    if findings:
        compact = json.dumps([finding.__dict__ for finding in findings], sort_keys=True)
        raise AssertionError(f"agent-visible leak audit failed: {compact}")

