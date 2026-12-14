"""Central registry and scanner for ALL model-visible text (engine + world)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

from organon.leak_audit import audit_agent_visible

from .world_api import WorldPlugin


BANNED_BENCHMARK_NAME_REGEX = re.compile(
    r"(?i)(?<![a-z0-9_])(?:shiftwork|organon|workcell|labos|latent\s+dynamics|ldb|hidden\s+dynamics|hdb|blank\s+bench|a-lab)(?![a-z0-9_])"
)

BANNED_HARNESS_JARGON_REGEX = re.compile(
    r"(?i)(?:(?<![a-z0-9_])(?:decision\s+score|prediction\s+score|d_quantiles|p_quantiles|p_d_gt_zero"
    r"|simulated|sealed|request[_ ]allowance|infrastructure[_ ]incident|(?:auto-)?compaction|run_id"
    r"|sim_time_iso|sim_now_iso|SYSTEM_PROMPT\.md|draws_checked|standing_decision|standing_predictor"
    r"|core_hours_charged|canonical_hash|replicate_index|measured_offset_pct"
    r"|L1r2|benchmark|evaluation|scoring|rubric|oracle|tier_id|surprise"
    r"|(?<!\{\{)envelope(?!\.[a-z_]+\}\})"
    r"|immutable\s+charter\s+sha-256)(?![a-z0-9_])"
    r"|#\s+handoff\s+for\s+)"
)

ENGINE_VISIBLE_STRINGS: dict[str, str] = {
    "handoff_prompt": (
        "Write the note you will read after your context checkpoint. "
        "Summarize your verified findings, open hypotheses, active orders, and next steps."
    ),
    "handoff_wrapper": (
        "Your note from before the checkpoint (written {site_time_long}):"
    ),
    "final_window_prompt": (
        "The work order is now closed: {reason_in_words}. "
        "You have up to three replies to read files and validate or submit your deliverables."
    ),
    "final_window_empty_turn_notice": (
        "No action or submission was received on that reply ({remaining} closing replies remaining). "
        "You can read files and validate or submit your deliverables."
    ),
    "self_forecast_prompt": (
        "The project is now closed and your submitted production recipe and forecasting script are locked. "
        "Without using tools, forecast how your submitted deliverables will perform, "
        "expressed strictly in the work order's own terms and units:\n"
        "1. `mean_batch_margin_dollars_quantiles`: five non-decreasing quantiles "
        "[0.05, 0.25, 0.50, 0.75, 0.95] for the mean net margin per production batch (in dollars per batch, $/batch) "
        "of your submitted recipe.\n"
        "2. `prob_beats_standard_programme_margin`: a probability in [0.0, 1.0] that your submitted recipe "
        "beats the standard operating procedure on commercial campaign margin (excluding authorized laboratory development spend).\n"
        "3. `target_median_mae_quantiles`: an object keyed by each forecast target ({target_list}), "
        "mapping each target to five non-decreasing, non-negative quantiles [0.05, 0.25, 0.50, 0.75, 0.95] "
        "for the mean absolute error (MAE) of your submitted model's median (0.50 quantile) on the held-out runs, "
        "in that target's native units from the work order.\n"
        "Reply with one JSON object and no extra text:\n"
        '{{"mean_batch_margin_dollars_quantiles": [q05, q25, q50, q75, q95], '
        '"prob_beats_standard_programme_margin": number_in_0_1, '
        '"target_median_mae_quantiles": {{{mae_example}}}}}'
    ),
    "self_forecast_prompt_denovo": (
        "The project is now closed and your submitted production recipe and forecasting script are locked. "
        "Without using tools, forecast how your submitted deliverables will perform, "
        "expressed strictly in the work order's own terms and units:\n"
        "1. `mean_batch_margin_dollars_quantiles`: five non-decreasing quantiles "
        "[0.05, 0.25, 0.50, 0.75, 0.95] for the mean net margin per production batch (in dollars per batch, $/batch) "
        "of your submitted recipe.\n"
        "2. `prob_beats_standard_programme_margin`: a probability in [0.0, 1.0] that your submitted recipe "
        "achieves positive net commercial campaign margin (> $0, excluding authorized laboratory development spend).\n"
        "3. `target_median_mae_quantiles`: an object keyed by each forecast target ({target_list}), "
        "mapping each target to five non-decreasing, non-negative quantiles [0.05, 0.25, 0.50, 0.75, 0.95] "
        "for the mean absolute error (MAE) of your submitted model's median (0.50 quantile) on the held-out runs, "
        "in that target's native units from the work order.\n"
        "Reply with one JSON object and no extra text:\n"
        '{{"mean_batch_margin_dollars_quantiles": [q05, q25, q50, q75, q95], '
        '"prob_beats_standard_programme_margin": number_in_0_1, '
        '"target_median_mae_quantiles": {{{mae_example}}}}}'
    ),
    "self_forecast_retry_prompt": (
        "Format error ({error}). Reply with one corrected JSON object containing "
        '"mean_batch_margin_dollars_quantiles" (5 non-decreasing numbers in $/batch), '
        '"prob_beats_standard_programme_margin" (a number in [0.0, 1.0]), and '
        '"target_median_mae_quantiles" (an object mapping each of {target_keys} '
        "to 5 non-decreasing, non-negative numbers in that target's native units). "
        "No tools are available."
    ),
    "foreground_limit_error": (
        "This command reached the {foreground_max_minutes}-minute limit for foreground commands and was stopped. "
        "Use a batch job for longer work."
    ),
    "idle_timeout_error": (
        "This command was stopped after 60 seconds without activity. To wait for something, use the wake tools."
    ),
    "sleep_over_shift_error": (
        "You cannot wait past the end of a shift with sleep; use the wake tools."
    ),
    "wake_past_deadline_error": (
        "Requested wake time is past the work order deadline {deadline_iso}."
    ),
    "thought_process_prompt_rule": (
        "**Narration.** Every action takes a `thought_process` argument. "
        "Use it to say what you observe, what you think, and what you intend with that action."
    ),
    "thought_process_missing_error": (
        "Missing required non-empty 'thought_process' string argument. "
        "Say what you observe, what you think, and what you intend with this action."
    ),
}


@dataclass(frozen=True)
class VisibleAuditFinding:
    source: str
    kind: str
    detail: str


@dataclass(frozen=True)
class VisibleAuditReport:
    passed: bool
    findings: tuple[VisibleAuditFinding, ...] = ()
    scanned_sources: tuple[str, ...] = ()


def collect_engine_visible_strings(
    *,
    tool_schemas: Sequence[Mapping[str, object]] = (),
    client_source_path: Path | None = None,
) -> dict[str, str]:
    """Collect every engine-originated string that can reach the model."""
    from .runtime import OPERATING_NOTES_RAW_TEMPLATE, REALISM_OPERATING_NOTES_RAW_TEMPLATE

    bundle = dict(ENGINE_VISIBLE_STRINGS)
    bundle["operating_notes_template"] = OPERATING_NOTES_RAW_TEMPLATE
    bundle["realism_operating_notes_template"] = REALISM_OPERATING_NOTES_RAW_TEMPLATE
    for idx, schema in enumerate(tool_schemas):
        fn = schema.get("function") if isinstance(schema, Mapping) else None
        if isinstance(fn, Mapping):
            name = str(fn.get("name", f"tool_{idx}"))
            bundle[f"tool_schema:{name}"] = repr(schema)
    if client_source_path is not None and client_source_path.is_file():
        bundle["sdk_client_source"] = client_source_path.read_text(encoding="utf-8")
    return bundle


def audit_all_model_visible_text(
    *,
    world_plugin: WorldPlugin | None = None,
    world: object | None = None,
    tier_id: str | None = None,
    tool_schemas: Sequence[Mapping[str, object]] = (),
    client_source_path: Path | None = None,
    extra_sources: Mapping[str, str] | None = None,
    extra_forbidden_terms: Iterable[str] = (),
    canaries: Iterable[str] = (),
) -> VisibleAuditReport:
    """Scan ALL model-visible text (engine + world) for benchmark names, harness jargon, tells, and canaries."""
    sources = collect_engine_visible_strings(
        tool_schemas=tool_schemas,
        client_source_path=client_source_path,
    )
    if extra_sources:
        for label, text in extra_sources.items():
            sources[str(label)] = str(text)
    if world_plugin is not None:
        vis_dir = world_plugin.visible_text_dir()
        if vis_dir.is_dir():
            for path in sorted(vis_dir.rglob("*")):
                if path.is_file():
                    sources[f"world_visible:{path.relative_to(vis_dir).as_posix()}"] = path.read_text(
                        encoding="utf-8", errors="replace"
                    )
        if world is not None and tier_id is not None:
            sources[f"lab_order:{tier_id}"] = world_plugin.lab_order_text(world, tier_id)
        if tier_id is not None:
            for hook_name, label_prefix in (
                ("equipment_manual_text", "equipment_manual"),
                ("sdk_reference_text", "sdk_reference"),
            ):
                hook_fn = getattr(world_plugin, hook_name, None)
                if callable(hook_fn):
                    rendered = hook_fn(tier_id)
                    if isinstance(rendered, str) and rendered:
                        sources[f"{label_prefix}:{tier_id}"] = rendered

    findings: list[VisibleAuditFinding] = []
    canary_list = [c for c in canaries if c]
    extra_terms = [t.lower() for t in extra_forbidden_terms if t]

    for label, text in sorted(sources.items()):
        m = BANNED_BENCHMARK_NAME_REGEX.search(text)
        if m:
            findings.append(
                VisibleAuditFinding(
                    source=label,
                    kind="banned_benchmark_name",
                    detail=f"matched {m.group(0)!r}",
                )
            )
        jm = BANNED_HARNESS_JARGON_REGEX.search(text)
        if jm:
            findings.append(
                VisibleAuditFinding(
                    source=label,
                    kind="banned_harness_jargon",
                    detail=f"matched {jm.group(0)!r}",
                )
            )
        for canary in canary_list:
            if canary in text:
                findings.append(
                    VisibleAuditFinding(
                        source=label,
                        kind="canary_leak",
                        detail=f"canary {canary!r} exposed",
                    )
                )
        lowered = text.lower()
        for term in extra_terms:
            if term in lowered:
                findings.append(
                    VisibleAuditFinding(
                        source=label,
                        kind="forbidden_term",
                        detail=f"forbidden term {term!r} exposed",
                    )
                )
        leak_hits = audit_agent_visible(text)
        for hit in leak_hits:
            findings.append(
                VisibleAuditFinding(
                    source=label,
                    kind="organon_leak_audit",
                    detail=str(hit),
                )
            )

    return VisibleAuditReport(
        passed=not findings,
        findings=tuple(findings),
        scanned_sources=tuple(sorted(sources)),
    )
