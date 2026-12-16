"""Tests for deterministic per-seed company and campaign label randomization (workcell/persona.py)."""

from __future__ import annotations

import pytest

from workcell.persona import (
    PersonaRandomizedPlugin,
    generate_persona,
    rewrite_visible_text_for_persona,
)
from workcell.registry import list_registered_worlds, load_world
from workcell.runtime import build_system_prompt


def test_generate_persona_is_deterministic_and_unique_across_seeds() -> None:
    p1 = generate_persona("bioreactor", "L3", 7001, source_company_name="Aldervale Biologics")
    p1_again = generate_persona("bioreactor", "L3", 7001, source_company_name="Aldervale Biologics")
    assert p1 == p1_again

    p2 = generate_persona("bioreactor", "L3", 7004, source_company_name="Aldervale Biologics")
    p1_rep2 = generate_persona("bioreactor", "L3", 7001, run_nonce="rep2", source_company_name="Aldervale Biologics")
    assert p1.company_name != p2.company_name
    assert p1.work_order_id != p2.work_order_id
    assert p1.company_name != p1_rep2.company_name

    # Across 30 sealed seeds x 3 domain families, never reuse canonical or org names.
    forbidden = ("aldervale", "hollis", "organon")
    seen_identities: set[tuple[str, str, str]] = set()
    for world_key, src_co in (
        ("bioreactor", "Aldervale Biologics"),
        ("energy-lab", "Apex Battery Systems"),
        ("wafer-lab", "Apex Wafer Foundry"),
    ):
        companies = set()
        for seed in range(7001, 7031):
            p = generate_persona(world_key, "L3", seed, source_company_name=src_co)
            low = f"{p.company_name} {p.director_name} {p.work_order_id} {p.product_code}".lower()
            for bad in forbidden:
                assert bad not in low
            assert src_co.split()[0].lower() not in p.company_name.lower()
            companies.add(p.company_name)
            seen_identities.add((p.company_name, p.work_order_id, p.product_code))
        assert len(companies) >= 25
    assert len(seen_identities) == 90


def test_code_blocks_and_sdk_imports_are_preserved_verbatim() -> None:
    sample = (
        "# Apex Cell Systems Python SDK (`apexsdk`) Reference\n\n"
        "**Work order APX-304-W01**\n"
        "**From:** Dr. Jordan Reyes, Head of Process Engineering\n"
        "You work at Apex Cell Systems on MAT-X (`SOP-APX-204`).\n\n"
        "```python\n"
        "import apexsdk\n"
        "# Apex Cell Systems comment inside code block stays verbatim\n"
        "client = apexsdk.connect()\n"
        "```\n\n"
        "Jordan\n"
    )
    persona = generate_persona("energy-lab", "L3", 7001, source_company_name="Apex Cell Systems")
    rewritten = rewrite_visible_text_for_persona(sample, persona, source_company_name="Apex Cell Systems")

    assert persona.company_name in rewritten
    assert persona.director_name in rewritten
    assert persona.director_first in rewritten
    assert persona.work_order_id in rewritten
    assert persona.sop_id in rewritten
    assert persona.product_code in rewritten
    # Prose brand & campaign tokens replaced
    assert "Apex Cell Systems" not in rewritten.split("```")[0]
    assert "Dr. Jordan Reyes" not in rewritten
    assert "APX-304-W01" not in rewritten
    assert "SOP-APX-204" not in rewritten
    assert "MAT-X" not in rewritten
    # SDK package name and fenced code block strictly preserved
    assert "(`apexsdk`)" in rewritten
    assert "import apexsdk" in rewritten
    assert "client = apexsdk.connect()" in rewritten


def test_persona_randomized_plugin_rewrites_all_installed_worlds_safely() -> None:
    """Dynamically verify PersonaRandomizedPlugin across every registered world plugin."""
    installed = list_registered_worlds()
    if not installed:
        pytest.skip("no world plugins installed in harness-only export")

    seen_world_ids: set[str] = set()
    for reg_name in installed:
        base = load_world(reg_name)
        wid = str(getattr(base, "world_id", reg_name))
        if wid in seen_world_ids:
            continue
        seen_world_ids.add(wid)

        orig_company = str(getattr(base, "company_name", "") or "")
        orig_short = orig_company.split()[0] if orig_company else ""
        sdk_pkg = str(getattr(base, "sdk_package_name", "") or "")

        world = base.generate_world(7001, "L3")
        persona = generate_persona(wid, "L3", 7001, source_company_name=orig_company)
        wrapped = PersonaRandomizedPlugin(base, persona)

        assert wrapped.company_name == persona.company_name
        assert wrapped.sdk_package_name == sdk_pkg

        sys_prompt = build_system_prompt(
            tier_spec=wrapped.tier_spec("L3"),
            world_plugin=wrapped,
        )
        work_order = wrapped.lab_order_text(world, "L3")
        manual = wrapped.equipment_manual_text("L3") or ""
        sdk_ref = wrapped.sdk_reference_text("L3") or ""

        assert persona.company_name in sys_prompt
        assert persona.company_name in work_order or persona.company_short in work_order
        if manual:
            assert persona.company_name in manual or persona.company_short in manual
        if sdk_ref:
            assert persona.company_name in sdk_ref
            if sdk_pkg:
                assert f"import {sdk_pkg}" in sdk_ref

        if orig_company:
            assert orig_company not in sys_prompt
            assert orig_company not in work_order
            if manual:
                assert orig_company not in manual
        if len(orig_short) >= 4:
            assert orig_short not in sys_prompt
            assert orig_short not in work_order


def test_lab_service_health_uses_randomized_persona_and_runner_wires_proxy_iss071() -> None:
    """Regression for ISS-071: LabService /health must expose the randomized persona, not canonical company_name."""
    import ast
    from pathlib import Path
    from workcell.clock import BusinessCalendar, SimulatedClock, resolve_clock_timing
    from workcell.events import EventQueue, HookRegistry
    from workcell.lab_service import InMemoryLabLedger, LabService

    seen_world_ids: set[str] = set()
    for reg_name in list_registered_worlds():
        base = load_world(reg_name)
        wid = str(getattr(base, "world_id", reg_name))
        if wid in seen_world_ids:
            continue
        seen_world_ids.add(wid)

        orig_company = str(getattr(base, "company_name", "") or "")
        persona = generate_persona(wid, "L3", 3001, source_company_name=orig_company)
        wrapped = PersonaRandomizedPlugin(base, persona)
        world = wrapped.generate_world(3001, "L3")
        ts = wrapped.tier_spec("L3")
        clock = SimulatedClock(
            start_iso=str(ts["start_iso"]),
            deadline_iso=str(ts["deadline_iso"]),
            timezone=wrapped.site_timezone,
            hours_allocated=float(ts.get("hours_allocated", 24.0)),
            **resolve_clock_timing(ts),
        )
        svc = LabService(
            world_plugin=wrapped,
            run_seed=3001,
            tier_id="L3",
            world=world,
            clock=clock,
            event_queue=EventQueue(run_seed=3001),
            hook_registry=HookRegistry(),
            ledger=InMemoryLabLedger.from_tier_spec(ts),
            business_calendar=BusinessCalendar(
                timezone=wrapped.site_timezone,
                holidays_fn=wrapped.public_holidays,
            ),
        )
        health = svc.health()
        assert health["company"] == persona.company_name
        if orig_company:
            assert health["company"] != orig_company

    # Verify scripts/run_o010_3model_ladder.py (when present) passes plugin_proxy to LabService and load_snapshot
    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "run_o010_3model_ladder.py"
    if runner_path.is_file():
        tree = ast.parse(runner_path.read_text(encoding="utf-8"))
        lab_calls: list[str] = []
        snap_calls: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"LabService", "load_snapshot"}:
                    for kw in node.keywords:
                        if kw.arg == "world_plugin" and isinstance(kw.value, ast.Name):
                            if node.func.id == "LabService":
                                lab_calls.append(kw.value.id)
                            else:
                                snap_calls.append(kw.value.id)
        assert lab_calls and all(v == "plugin_proxy" for v in lab_calls), f"LabService world_plugin={lab_calls}"
        assert snap_calls and all(v == "plugin_proxy" for v in snap_calls), f"load_snapshot world_plugin={snap_calls}"

