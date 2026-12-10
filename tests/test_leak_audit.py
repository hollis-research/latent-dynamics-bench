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
