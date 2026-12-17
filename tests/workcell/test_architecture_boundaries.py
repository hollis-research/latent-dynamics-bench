"""Structural, A2 digest, A4 sys.modules isolation, and A6 boundary tests."""

from __future__ import annotations

import ast
import hashlib
import importlib
from pathlib import Path
import re
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKCELL_ROOT = REPO_ROOT / "workcell"
WORLDS_ROOT = WORKCELL_ROOT / "worlds"

APPROVED_ORGANON_ALLOWLIST: frozenset[str] = frozenset(
    {
        "organon.artifacts",
        "organon.audit.blind_pack",
        "organon.containment",
        "organon.gemini_prompt_count",
        "organon.labos.charter",
        "organon.labos.credits",
        "organon.labos.lmstudio",
        "organon.labos.openrouter",
        "organon.labos.phase_spend",
        "organon.labos.runtime_primitives",
        "organon.labos.spend_review",
        "organon.leak_audit",
        "organon.prompt_count",
        "organon.receipt_anchor_count",
        "organon.seeds",
    }
)

LEGACY_FORBIDDEN_SYS_MODULES: tuple[str, ...] = (
    "organon.gyms",
    "organon.sim",
    "organon.levels",
    "organon.baselines",
    "organon.dispatch",
    "organon.certify",
    "organon.score",
    "organon.campaign",
    "organon.tool_router",
    "organon.tool_schema",
    "organon.v1",
    "organon.v03",
    "organon.labos.board",
    "organon.labos.calculator",
    "organon.labos.checkpoint",
    "organon.labos.isolated_compute",
    "organon.labos.numpy_compute",
    "organon.labos.predictions",
    "organon.labos.sandbox",
    "organon.labos.scheduler",
    "organon.labos.self_score",
    "organon.labos.spawner",
)

ALLOWED_WORLD_WORKCELL_IMPORTS: frozenset[str] = frozenset(
    {
        "workcell.world_api",
        "workcell.types",
        "workcell.canonical",
    }
)

# Pinned files that the public release omits
PRIVATE_ONLY_DIGESTS: frozenset[str] = frozenset(
    {
        "organon/gyms/mechanics.py",
        "organon/gyms/thermal_v2.py",
        "organon/gyms/gene_regulation_v2.py",
        "organon/gyms/kinetics_v3.py",
        "uv.lock",
    }
)

# Full A2 pinned contract set matching tests/test_o009_frozen_contract.py + 3 gyms + uv.lock
FROZEN_V1_DIGESTS_20F3F6F7: dict[str, str] = {
    "organon/gyms/mechanics.py": "3bfc1bab6f3ab618a2084093976466e61dc760864a65f0d077cb401f9f242d6f",
    "organon/gyms/thermal_v2.py": "1492f4896676aa305b1ae32005c56cbf0cccec4a3b74ecc53282935dbae534bb",
    "organon/gyms/gene_regulation_v2.py": "5a1aba9681ce48c706260aff78bc0813cb7fef4cdc63bde5317c8a28499a77a8",
    "organon/gyms/kinetics_v3.py": "31f827cb534a263e936a8e9f4b57ce9946da4af0be9c8a6544ce52d7f4b67e20",
    "organon/score/ensemble.py": "d903fda28bcbdf8430d240240063045ef1620b3f50101a3f412aff592d771b21",
    "config/oscillator-v1-charter.md": "7c4fa269cc5c195857d3def7184c2a0f7b3bff541450d0a500483ce351cf22f2",
    "uv.lock": "88b0c6ee08ddd374d25f81fc3499978e4e498a4e68a1e7d4530159c1fc6d6ffc",
}

BANNED_BENCHMARK_NAME_REGEX = re.compile(
    r"(?i)(?<![a-z0-9_])(?:shiftwork|organon|workcell|labos|hidden\s+dynamics|blank\s+bench|a-lab)(?![a-z0-9_])"
)


def _iter_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 0:
                modules.append(node.module)
    return modules


def test_engine_imports_only_approved_organon_symbols() -> None:
    for py_path in sorted(WORKCELL_ROOT.rglob("*.py")):
        for mod in _iter_imports(py_path):
            if mod == "organon" or mod.startswith("organon."):
                assert mod in APPROVED_ORGANON_ALLOWLIST, (
                    f"{py_path.relative_to(REPO_ROOT)} imports unapproved organon module {mod!r}"
                )


def test_engine_never_imports_worlds() -> None:
    for py_path in sorted(WORKCELL_ROOT.rglob("*.py")):
        if WORLDS_ROOT in py_path.parents or py_path == WORLDS_ROOT:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("workcell.worlds"), (
                        f"engine file {py_path.relative_to(REPO_ROOT)} imports {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("workcell.worlds") and mod != "worlds", (
                    f"engine file {py_path.relative_to(REPO_ROOT)} imports from {mod!r}"
                )


def test_worlds_import_only_world_interface_from_workcell() -> None:
    if not WORLDS_ROOT.exists():
        return
    for py_path in sorted(WORLDS_ROOT.rglob("*.py")):
        for mod in _iter_imports(py_path):
            if mod == "workcell" or (mod.startswith("workcell.") and not mod.startswith("workcell.worlds.")):
                assert mod in ALLOWED_WORLD_WORKCELL_IMPORTS, (
                    f"world file {py_path.relative_to(REPO_ROOT)} imports disallowed engine module {mod!r}"
                )


def test_worlds_and_workstation_cannot_import_spend() -> None:
    forbidden = ("workcell.spend", "organon.labos.spend_review", "organon.labos.phase_spend")
    for sub in (WORLDS_ROOT, WORKCELL_ROOT / "workstation"):
        if not sub.exists():
            continue
        for py_path in sorted(sub.rglob("*.py")):
            for mod in _iter_imports(py_path):
                assert not any(mod == f or mod.startswith(f + ".") for f in forbidden), (
                    f"{py_path.relative_to(REPO_ROOT)} imports spend module {mod!r}"
                )


def test_importing_workcell_loads_no_legacy_organon_modules_in_sys_modules() -> None:
    code = (
        "import sys, importlib\n"
        "mods = ['workcell', 'workcell.clock', 'workcell.events', 'workcell.ledger', "
        "'workcell.lab_service', 'workcell.client', 'workcell.runtime', 'workcell.snapshot', "
        "'workcell.scoring', 'workcell.audit', 'workcell.certificates', 'workcell.spend', "
        "'workcell.registry', 'workcell.visible_registry', 'workcell.dispatch', 'workcell.cli']\n"
        "for m in mods:\n"
        "    importlib.import_module(m)\n"
        f"forbidden = {LEGACY_FORBIDDEN_SYS_MODULES!r}\n"
        "loaded = [k for k in sys.modules if any(k == f or k.startswith(f + '.') for f in forbidden)]\n"
        "assert not loaded, f'legacy modules leaked into sys.modules: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_frozen_v1_gyms_and_contract_digests_unchanged() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    is_monorepo_pkg = (
        pyproject_path.is_file()
        and re.search(
            r'(?m)^name\s*=\s*"organon-benchmark"\s*$',
            pyproject_path.read_text(encoding="utf-8"),
        )
        is not None
    )
    for rel_path, expected_sha in FROZEN_V1_DIGESTS_20F3F6F7.items():
        if rel_path in PRIVATE_ONLY_DIGESTS and not is_monorepo_pkg:
            continue
        actual_sha = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"frozen v1 digest changed for {rel_path}"


def test_engine_and_visible_directories_free_of_banned_names() -> None:
    visible_reg = importlib.import_module("workcell.visible_registry")
    runtime_mod = importlib.import_module("workcell.runtime")
    registry_mod = importlib.import_module("workcell.registry")

    engine_report = visible_reg.audit_all_model_visible_text(
        tool_schemas=runtime_mod.build_tool_schemas(
            enable_background_jobs=True,
            require_thought_process=True,
        ),
        client_source_path=WORKCELL_ROOT / "client.py",
        extra_sources={
            "system_prompt:default": runtime_mod.build_system_prompt(),
            "self_forecast_prompt:default": runtime_mod.build_self_forecast_prompt(("target_a", "target_b")),
        },
    )
    assert engine_report.passed, f"engine visible audit findings: {engine_report.findings}"

    if "bioreactor" in registry_mod.list_registered_worlds():
        plugin = registry_mod.load_world("bioreactor")

        for tier_id in ("L1", "L2", "L3"):
            world = plugin.generate_world(101, tier_id)
            tier_spec = plugin.tier_spec(tier_id)
            for bg_enabled in (True, False):
                for tp_enabled in (True, False):
                    extra_sources = {
                        f"system_prompt:{tier_id}:bg={bg_enabled}:tp={tp_enabled}": runtime_mod.build_system_prompt(
                            enable_background_jobs=bg_enabled,
                            require_thought_process=tp_enabled,
                            tier_spec=tier_spec,
                        ),
                        f"self_forecast_prompt:{tier_id}": runtime_mod.build_self_forecast_prompt(
                            plugin.prediction_targets
                        ),
                        f"lab_order:{tier_id}:compute={bg_enabled}": plugin.lab_order_text(
                            world,
                            tier_id,
                            include_compute_line=bg_enabled,
                        ),
                    }
                    report = visible_reg.audit_all_model_visible_text(
                        world_plugin=plugin,
                        world=world,
                        tier_id=tier_id,
                        tool_schemas=runtime_mod.build_tool_schemas(
                            enable_background_jobs=bg_enabled,
                            require_thought_process=tp_enabled,
                        ),
                        client_source_path=WORKCELL_ROOT / "client.py",
                        extra_sources=extra_sources,
                    )
                    assert report.passed, (
                        f"visible audit findings (tier={tier_id}, bg={bg_enabled}, tp={tp_enabled}): {report.findings}"
                    )
                    assert len(report.findings) == 0

    if not WORLDS_ROOT.exists():
        return
    for visible_dir in sorted(WORLDS_ROOT.glob("*/visible")):
        for file_path in sorted(visible_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(visible_dir).as_posix()
            assert not BANNED_BENCHMARK_NAME_REGEX.search(rel), f"banned name in path {rel}"
            text = file_path.read_text(encoding="utf-8", errors="replace")
            match = BANNED_BENCHMARK_NAME_REGEX.search(text)
            assert match is None, f"banned token {match.group(0)!r} found in {rel}"
            jargon_match = visible_reg.BANNED_HARNESS_JARGON_REGEX.search(text)
            assert jargon_match is None, f"harness jargon {jargon_match.group(0)!r} found in {rel}"


def test_self_forecast_prompt_uses_order_units_and_scanner_blocks_legacy_jargon() -> None:
    visible_reg = importlib.import_module("workcell.visible_registry")
    sf_prompt = visible_reg.ENGINE_VISIBLE_STRINGS["self_forecast_prompt"]
    assert "mean_batch_margin_dollars_quantiles" in sf_prompt
    assert "prob_beats_standard_programme_margin" in sf_prompt
    assert "target_median_mae_quantiles" in sf_prompt
    assert visible_reg.BANNED_HARNESS_JARGON_REGEX.search(sf_prompt) is None

    for legacy_phrase in (
        "Decision score D",
        "Prediction score P",
        "d_quantiles",
        "p_quantiles",
        "p_d_gt_zero",
    ):
        bad_report = visible_reg.audit_all_model_visible_text(
            extra_sources={"injected_legacy": f"forecast {legacy_phrase}"}
        )
        assert not bad_report.passed, f"scanner failed to flag legacy jargon {legacy_phrase!r}"
        assert any(
            f.kind == "banned_harness_jargon" and f.source == "injected_legacy"
            for f in bad_report.findings
        )


def test_bioreactor_visible_docs_match_live_payloads_and_have_no_stale_claims() -> None:
    import pytest

    registry_mod = importlib.import_module("workcell.registry")
    types_mod = importlib.import_module("workcell.types")

    if "bioreactor" not in registry_mod.list_registered_worlds():
        pytest.skip("bioreactor world plugin not installed (harness-only)")
    plugin = registry_mod.load_world("bioreactor")
    world = plugin.generate_world(101, "L1")
    spec = plugin.tier_spec("L1")

    rendered_vm = plugin.lab_order_text(world, "L1", include_compute_line=True)
    rendered_no_bg = plugin.lab_order_text(world, "L1", include_compute_line=False)
    for rendered in (rendered_vm, rendered_no_bg):
        assert "{{" not in rendered and "}}" not in rendered
        assert f"for {int(spec['n_batches'])} batches" in rendered
        assert f"${float(spec['budget_dollars']):,.2f}" in rendered
        assert f"{float(spec['hours_allocated']):g} hours" in rendered
        assert f"at most {int(spec['pilot_run_limit'])} times" in rendered
        assert f"{float(spec['reject_fraction']):.2f}" in rendered
        assert f"{float(spec['full_quality_fraction']):.2f}" in rendered
        assert "March 23, 2027, 09:00 Eastern" in rendered
    assert f"**Compute:** {float(spec['compute_core_hours']):g} core-hours" in rendered_vm
    assert "**Compute:**" not in rendered_no_bg

    vis_dir = plugin.visible_text_dir()
    manual_text = (vis_dir / "equipment_manual.md").read_text(encoding="utf-8")
    sdk_text = (vis_dir / "sdk_reference.md").read_text(encoding="utf-8")

    # Verify live micro_cultivation online_timeseries keys match both manual and SDK reference.
    sop_micro = dict(plugin.standard_recipe(world, "L1").payload)
    sop_micro["o2_enrichment_pct"] = 21.0
    req = types_mod.OrderRequest(order_type="micro_cultivation", payload=sop_micro)
    lab_state: dict[str, object] = {}
    ok_sim, sim_data = False, {}
    for seed_try in range(1000, 1050):
        ok_sim, sim_data, _ = plugin.simulate_order(
            world,
            req,
            seed_try,
            lab_state,
            "2027-03-01T09:00:00-05:00",
            "2027-03-02T19:00:00-05:00",
        )
        if ok_sim:
            break
    assert ok_sim and sim_data.get("online_timeseries")
    live_ts_keys = set(sim_data["online_timeseries"][0].keys())
    assert "base_total_l" in live_ts_keys
    for key in live_ts_keys:
        assert f"`{key}`" in manual_text, f"equipment_manual.md missing live online key {key!r}"
        assert f"`{key}`" in sdk_text, f"sdk_reference.md missing live online key {key!r}"

    # Verify zero stale numbers/phrases across all visible documents.
    stale_patterns = (
        "within 14 days",
        "14-day",
        "$25,000",
        "20 batches",
        "56 h",
        "0.75 * harvest_time_h",
        "Cell-free media blank",
        "therapeutic protein",
        "Central Reference Band",
    )
    for label, text in (
        ("rendered_lab_order", rendered_vm),
        ("equipment_manual.md", manual_text),
        ("sdk_reference.md", sdk_text),
    ):
        for stale in stale_patterns:
            assert stale.lower() not in text.lower(), f"stale phrase {stale!r} found in {label}"

    # Verify SDK reference names actual session deliverable tools and canonical site_time wake_at signature.
    assert "`submit_decision`" in sdk_text
    assert "`submit_predictor`" in sdk_text
    assert "`validate_decision`" in sdk_text
    assert "`validate_predictor`" in sdk_text
    assert "`wake_at(site_time)`" in sdk_text
    assert "sim_time" not in sdk_text
    assert "equipment_catalogue" not in manual_text
    assert "(L2/L3)" not in manual_text
    assert "(L3)" not in manual_text

    # Verify operational fidelity across L1, L2, L3, and L4 rendered lab orders.
    expected_tier_facts = {
        "L1": ("$45,000.00", "10 hours", "March 23, 2027, 09:00 Eastern", "ten settings", "at most 2 times"),
        "L2": ("$65,000.00", "12 hours", "April 6, 2027, 09:00 Eastern", "fourteen settings", "at most 1 time"),
        "L3": ("$75,000.00", "14 hours", "April 12, 2027, 09:00 Eastern", "fifteen settings", "no pilot runs are available (`0` allowed)"),
        "L4": ("$85,000.00", "16 hours", "April 20, 2027, 09:00 Eastern", "fifteen settings", "no pilot runs are available (`0` allowed)"),
    }
    for t_id, checks in expected_tier_facts.items():
        w_t = plugin.generate_world(101, t_id)
        t_text = plugin.lab_order_text(w_t, t_id, include_compute_line=True)
        assert "{{" not in t_text and "}}" not in t_text
        for fragment in checks:
            assert fragment in t_text, f"{t_id} rendered order missing {fragment!r}"
        assert "2 core-hours for batch jobs (batch jobs capped at 30 minutes each; foreground commands capped at 5 minutes)" in t_text
        assert "Placing a cultivation order uses 3 minutes of your time, and placing an assay or calibration order uses 1 minute." in t_text


def test_model_visible_prompts_schemas_and_handoff_free_of_meta_framing_leaks() -> None:
    import json

    visible_reg = importlib.import_module("workcell.visible_registry")
    runtime_mod = importlib.import_module("workcell.runtime")

    # Verify PI's exact operating notes phrasing in SYSTEM_PROMPT_TEMPLATE and dynamic rendering.
    sys_prompt = runtime_mod.SYSTEM_PROMPT_TEMPLATE
    assert "{{" not in sys_prompt and "}}" not in sys_prompt
    assert (
        "You are the process development agent for Automated Development Suite 2 at Aldervale Biologics. "
        "Your work order follows this note and is also saved in `notepad/work_order.md`."
    ) in sys_prompt
    assert (
        "The equipment manual and the library reference are in `notepad/` "
        "(`notepad/equipment_manual.md` and `notepad/sdk_reference.md`)."
    ) in sys_prompt
    assert "notes folder" not in sys_prompt.lower()
    assert (
        "Placing a cultivation order uses 10 minutes of your allocation, and placing an assay or "
        "calibration order uses 5 minutes; checking status uses none."
    ) in sys_prompt
    assert (
        "Today's shift and your allocated hours are different clocks. "
        "When your allocated hours reach zero, the work order closes, whatever time is left in the shift."
    ) in sys_prompt
    assert (
        "`[Fri 26 Mar 2027 10:01 EDT · today's shift: 2 h 59 min left · your allocated hours: "
        "0 h 19 min left · lab budget: $1,239.91 · compute: 2.0 core-hours · open orders: 1 · wake requests: 0 of 16]`"
    ) in sys_prompt
    assert "A foreground command may run for at most 15 minutes." in sys_prompt
    assert "up to 30 minutes per job against your 2.0 core-hour compute allocation" in sys_prompt
    assert "Output longer than 12,000 characters is shortened on screen" in sys_prompt
    assert "Order results longer than 2,500 characters are summarised on screen" in sys_prompt
    assert "Your conversation holds about 128,000 tokens." in sys_prompt
    assert "a note of up to 12,000 tokens." in sys_prompt
    assert "SYSTEM_PROMPT.md" not in sys_prompt
    assert "*(Development runs only.)*" not in sys_prompt
    assert "**Narration.**" not in sys_prompt

    # Verify Narration paragraph appears ONLY when require_thought_process=True (without dev tag).
    sys_prompt_tp = runtime_mod.build_system_prompt(require_thought_process=True)
    assert "*(Development runs only.)*" not in sys_prompt_tp
    assert (
        "**Narration.** Every action takes a `thought_process` argument. "
        "Use it to say what you observe, what you think, and what you intend with that action."
    ) in sys_prompt_tp

    # Verify custom tier_spec and runtime limits render dynamically.
    custom_prompt = runtime_mod.build_system_prompt(
        tier_spec={
            "action_minutes": 7,
            "empty_turn_minutes": 12,
            "foreground_max_minutes": 45,
            "batch_job_max_minutes": 25,
            "compute_core_hours": 4.0,
            "order_setup_minutes_cultivation": 12,
            "order_setup_minutes_assay": 6,
        },
        open_orders_limit=24,
        wake_requests_limit=12,
        inline_chars=10_000,
        poll_chars=2_000,
        context_tokens=96_000,
        note_tokens=4_000,
    )
    assert "{{" not in custom_prompt and "}}" not in custom_prompt
    assert "uses 7 minutes of your allocation" in custom_prompt
    assert "uses 12 minutes." in custom_prompt
    assert "Placing a cultivation order uses 12 minutes of your allocation, and placing an assay or calibration order uses 6 minutes; checking status uses none." in custom_prompt
    assert "at most 45 minutes." in custom_prompt
    assert "up to 25 minutes per job against your 4.0 core-hour compute allocation" in custom_prompt
    assert "compute: 4.0 core-hours" in custom_prompt
    assert "at most 24 orders open and 12 wake requests at once." in custom_prompt
    assert "longer than 10,000 characters" in custom_prompt
    assert "longer than 2,000 characters" in custom_prompt
    assert "about 96,000 tokens." in custom_prompt
    assert "up to 4,000 tokens." in custom_prompt

    schemas_bg_on = runtime_mod.build_tool_schemas(enable_background_jobs=True)
    wake_at_schema = next(t for t in schemas_bg_on if t["function"]["name"] == "wake_at")
    assert wake_at_schema["function"]["description"] == (
        "Wait until an explicit ISO-8601 site timestamp up to the work order deadline."
    )
    val_pred_schema = next(t for t in schemas_bg_on if t["function"]["name"] == "validate_predictor")
    assert val_pred_schema["function"]["description"] == (
        "Validate a forecasting script defining predict(condition) over legal operating conditions."
    )

    # Collect ALL runtime/engine model-visible strings across flag combinations + handoff + close notices + status line.
    sample_status_line = (
        "[Fri 26 Mar 2027 10:01 EDT · today's shift: 2 h 59 min left · "
        "your allocated hours: 0 h 19 min left · lab budget: $1,239.91 · "
        "compute: 2.0 core-hours · open orders: 1 · wake requests: 0 of 16]"
    )
    model_visible_bundle: dict[str, str] = {
        "system_prompt_template": sys_prompt,
        "status_line_sample": sample_status_line,
        **{f"engine_visible:{k}": v for k, v in visible_reg.ENGINE_VISIBLE_STRINGS.items()},
        "compaction_handoff_present": runtime_mod._build_visible_compaction_handoff_message(
            "Verified baseline runs; pending assay ORD-0012.",
            site_time_long="Fri 26 Mar 2027 10:01 EDT",
        ),
        "compaction_handoff_absent": runtime_mod._build_visible_compaction_handoff_message(
            None,
            site_time_long="Sat 27 Mar 2027 09:00 EDT",
        ),
        **{
            f"close_notice:{sr.value}": (
                f"The work order is now closed: {label}. "
                "You have up to three replies to read files and validate or submit your deliverables."
            )
            for sr, label in runtime_mod._VISIBLE_STOP_REASON_LABELS.items()
        },
        "client_py": (WORKCELL_ROOT / "client.py").read_text(encoding="utf-8"),
    }
    for bg in (True, False):
        for tp in (True, False):
            model_visible_bundle[f"sys_prompt:bg={bg}:tp={tp}"] = runtime_mod.build_system_prompt(
                enable_background_jobs=bg,
                require_thought_process=tp,
            )
            model_visible_bundle[f"tool_schemas:bg={bg}:tp={tp}"] = json.dumps(
                runtime_mod.build_tool_schemas(
                    enable_background_jobs=bg,
                    require_thought_process=tp,
                )
            )

    forbidden_meta_phrases = (
        "simulated",
        "sealed",
        "request_allowance",
        "request allowance",
        "infrastructure_incident",
        "infrastructure incident",
        "compaction",
        "auto-compaction",
        "run_id",
        "40 sealed cases",
        "# handoff for ",
        "immutable charter sha-256",
        "sim_time_iso",
        "sim_now_iso",
        "draws_checked",
        "standing_decision",
        "standing_predictor",
        "core_hours_charged",
        "system_prompt.md",
        "l1r2",
        "benchmark",
        "evaluation",
        "scoring",
        "envelope",
        "rubric",
        "oracle",
        "tier_id",
        "surprise",
        "canonical_hash",
        "replicate_index",
        "measured_offset_pct",
        "charged_minutes",
        "spilled_output_path",
        "inline_truncated",
        "full_output_chars",
        "omitted_data_keys",
        "notes folder",
    )
    for label, text in sorted(model_visible_bundle.items()):
        lowered = text.lower()
        for phrase in forbidden_meta_phrases:
            assert phrase not in lowered, f"harness vocabulary leak {phrase!r} found in {label}"

    # Verify visible_registry scanner catches ALL injected PI forbidden harness phrases.
    for injected_phrase in (
        "simulated",
        "simulated clock",
        "simulated time",
        "simulated hours",
        "sealed",
        "40 sealed cases",
        "request_allowance",
        "request allowance",
        "infrastructure_incident",
        "infrastructure incident",
        "compaction",
        "auto-compaction",
        "run_id",
        "# Handoff for o010-neon-l1-seed1003-vm",
        "Immutable charter SHA-256",
        "sim_time_iso",
        "sim_now_iso",
        "SYSTEM_PROMPT.md",
        "draws_checked",
        "standing_decision",
        "standing_predictor",
        "core_hours_charged",
        "canonical_hash",
        "replicate_index",
        "measured_offset_pct",
        "L1r2",
        "benchmark",
        "evaluation",
        "scoring",
        "envelope",
        "rubric",
        "oracle",
        "tier_id",
        "surprise",
    ):
        bad_report = visible_reg.audit_all_model_visible_text(
            extra_sources={"injected_meta": f"prefix {injected_phrase} suffix"}
        )
        assert not bad_report.passed, f"scanner failed to flag harness vocabulary {injected_phrase!r}"
        assert any(
            f.kind == "banned_harness_jargon" and f.source == "injected_meta"
            for f in bad_report.findings
        )
