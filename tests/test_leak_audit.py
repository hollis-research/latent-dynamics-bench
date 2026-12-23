from __future__ import annotations

import pytest

from organon.leak_audit import assert_agent_visible_safe, audit_agent_visible


def test_clean_agent_surface_passes() -> None:
    assert not audit_agent_visible(
        {
            "description": "Read anonymous channels from a completed trial.",
            "channels": ["c0", "c1", "c2", "c3", "c4"],
        }
    )


def test_nested_hidden_detail_is_detected() -> None:
    payload = {"error": {"detail": "The coupling matrix has the wrong shape."}}
    findings = audit_agent_visible(payload)
    assert [(finding.path, finding.term) for finding in findings] == [
        ("$.error.detail", "coupling matrix")
    ]
    with pytest.raises(AssertionError):
        assert_agent_visible_safe(payload)


def test_short_token_rk4_requires_alnum_boundaries_iss087() -> None:
    # Random base85/base64 substrings containing "rk4" must NOT false-trigger.
    assert not audit_agent_visible({"blob": "s(3DGGSLl&E6<I$<X{8?`?1Trk4coe>bvwpaKTRt|-5{QYCX*V`"})
    assert not audit_agent_visible({"blob": "abcRK4def"})

    # Actual RK4 references (standalone or underscore-delimited) MUST still trigger.
    for text in ("Used RK4 integration.", "call integrate_rk4(y0)", "rk4_step()"):
        findings = audit_agent_visible({"note": text})
        assert [(f.path, f.term) for f in findings] == [("$.note", "rk4")], text
