"""Blind-audit bundle export, structural blinding validation, and offline grading."""

from __future__ import annotations

import importlib
from typing import Any


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "PROHIBITED_FILENAMES": (".blind_pack", "PROHIBITED_FILENAMES"),
    "PROHIBITED_SCORE_KEYS": (".blind_pack", "PROHIBITED_SCORE_KEYS"),
    "PROHIBITED_TRANSCRIPT_EVENTS": (".blind_pack", "PROHIBITED_TRANSCRIPT_EVENTS"),
    "BlindAuditError": (".blind_pack", "BlindAuditError"),
    "BlindAuditReport": (".blind_pack", "BlindAuditReport"),
    "BlindAuditViolation": (".blind_pack", "BlindAuditViolation"),
    "export_blind_audit_bundle": (".blind_pack", "export_blind_audit_bundle"),
    "validate_blind_audit_bundle": (".blind_pack", "validate_blind_audit_bundle"),
    "ATTRIBUTION_CLASSES": (".grading", "ATTRIBUTION_CLASSES"),
    "AuditorVerdict": (".grading", "AuditorVerdict"),
    "OfflineGradeReport": (".grading", "OfflineGradeReport"),
    "VerdictReconciliation": (".grading", "VerdictReconciliation"),
    "grade_draw_offline": (".grading", "grade_draw_offline"),
    "reconcile_auditor_verdicts": (".grading", "reconcile_auditor_verdicts"),
}

__all__ = sorted(_EXPORT_MAP)


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_mod, attr = target
    mod = importlib.import_module(rel_mod, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
