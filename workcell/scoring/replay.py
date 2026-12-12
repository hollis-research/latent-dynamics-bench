"""Fixed-order 4-term telescoping replay attribution and crippled-solver ladder validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


REPLAY_TERMS_ORDER: tuple[str, ...] = (
    "analysis_loss",
    "evidence_loss",
    "stopping_loss",
    "design_loss",
)


@dataclass(frozen=True)
class OrderedReplayAttribution:
    """Fixed-order 4-term telescoping replay attribution (SPEC-v2 §8)."""

    metric_name: str
    agent_score: float
    ref_data_score: float
    ref_clean_data_score: float
    ref_continue_score: float
    ref_full_score: float
    analysis_loss: float
    evidence_loss: float
    stopping_loss: float
    design_loss: float
    best_entrant_score: float
    passes_adequacy: bool
    reference_inadequate: bool
    negative_terms: tuple[str, ...] = ()
    status_label: str = "valid"

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "agent_score": self.agent_score,
            "ref_data_score": self.ref_data_score,
            "ref_clean_data_score": self.ref_clean_data_score,
            "ref_continue_score": self.ref_continue_score,
            "ref_full_score": self.ref_full_score,
            "analysis_loss": self.analysis_loss,
            "evidence_loss": self.evidence_loss,
            "stopping_loss": self.stopping_loss,
            "design_loss": self.design_loss,
            "best_entrant_score": self.best_entrant_score,
            "passes_adequacy": self.passes_adequacy,
            "reference_inadequate": self.reference_inadequate,
            "negative_terms": list(self.negative_terms),
            "status_label": self.status_label,
        }


def compute_ordered_replay(
    *,
    metric_name: str = "D",
    agent_score: float,
    ref_data_score: float,
    ref_clean_data_score: float,
    ref_continue_score: float,
    ref_full_score: float,
    best_entrant_score: float | None = None,
) -> OrderedReplayAttribution:
    """Compute fixed-order 4-term telescoping replay losses and reference-adequacy flag.

    Order (SPEC-v2 §8):
    1. ``analysis_loss = ref_data_score - agent_score``
    2. ``evidence_loss = ref_clean_data_score - ref_data_score``
    3. ``stopping_loss = ref_continue_score - ref_clean_data_score``
    4. ``design_loss = ref_full_score - ref_continue_score``

    The four terms telescope cleanly to ``ref_full_score - agent_score``.
    Flags ``reference_inadequate`` if adequacy fails
    (``ref_data_score < best_entrant_score - 2.0``) or if any term is negative.
    """
    a_score = float(agent_score)
    r_data = float(ref_data_score)
    r_clean = float(ref_clean_data_score)
    r_cont = float(ref_continue_score)
    r_full = float(ref_full_score)
    best = float(best_entrant_score if best_entrant_score is not None else a_score)

    analysis_loss = r_data - a_score
    evidence_loss = r_clean - r_data
    stopping_loss = r_cont - r_clean
    design_loss = r_full - r_cont

    terms = {
        "analysis_loss": analysis_loss,
        "evidence_loss": evidence_loss,
        "stopping_loss": stopping_loss,
        "design_loss": design_loss,
    }
    negatives = tuple(name for name in REPLAY_TERMS_ORDER if terms[name] < -1e-12)
    passes_adequacy = r_data >= (best - 2.0)
    reference_inadequate = (not passes_adequacy) or bool(negatives)
    status_label = "reference_inadequate" if reference_inadequate else "valid"

    return OrderedReplayAttribution(
        metric_name=str(metric_name),
        agent_score=a_score,
        ref_data_score=r_data,
        ref_clean_data_score=r_clean,
        ref_continue_score=r_cont,
        ref_full_score=r_full,
        analysis_loss=analysis_loss,
        evidence_loss=evidence_loss,
        stopping_loss=stopping_loss,
        design_loss=design_loss,
        best_entrant_score=best,
        passes_adequacy=passes_adequacy,
        reference_inadequate=reference_inadequate,
        negative_terms=negatives,
        status_label=status_label,
    )


def validate_crippled_solver_ladder(
    ladder_cases: Mapping[str, OrderedReplayAttribution],
    *,
    min_target_share: float = 0.70,
) -> dict[str, Any]:
    """Validate that each crippled solver puts ``>= 70%`` of loss into its intended term.

    Keys of ``ladder_cases`` should be term names in ``REPLAY_TERMS_ORDER``.
    """
    per_term: dict[str, dict[str, Any]] = {}
    all_passed = True
    for intended_term, replay in ladder_cases.items():
        if intended_term not in REPLAY_TERMS_ORDER:
            raise ValueError(f"unknown replay term {intended_term!r}")
        total_positive_loss = sum(
            max(0.0, float(getattr(replay, term)))
            for term in REPLAY_TERMS_ORDER
        )
        intended_val = max(0.0, float(getattr(replay, intended_term)))
        share = intended_val / total_positive_loss if total_positive_loss > 0.0 else 0.0
        passed = share >= float(min_target_share) and not replay.reference_inadequate
        if not passed:
            all_passed = False
        per_term[intended_term] = {
            "intended_loss": intended_val,
            "total_loss": total_positive_loss,
            "share": share,
            "passed": passed,
            "reference_inadequate": replay.reference_inadequate,
        }
    return {
        "passed": all_passed and bool(ladder_cases),
        "min_target_share": float(min_target_share),
        "per_term": per_term,
    }


__all__ = [
    "OrderedReplayAttribution",
    "REPLAY_TERMS_ORDER",
    "compute_ordered_replay",
    "validate_crippled_solver_ladder",
]
