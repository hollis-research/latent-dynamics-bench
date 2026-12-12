from __future__ import annotations

from organon.leak_audit import assert_agent_visible_safe
from organon.tool_schema import agent_tools, tool_names


def test_fixed_tool_surface_is_unique_and_leak_free() -> None:
    common = tool_names(director=False)
    director = tool_names(director=True)
    assert len(common) == len(set(common))
    assert director[:-1] == common
    assert director[-1] == "spawn_agent"
    assert_agent_visible_safe(agent_tools(director=True))


def test_tool_schemas_are_defensive_copies() -> None:
    first = agent_tools(director=True)
    first[0]["function"]["name"] = "changed"
    assert tool_names(director=True)[0] == "configure_experiment"
