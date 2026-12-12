"""End-to-end model campaign and smoke-test orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from secrets import randbits, token_bytes
from time import monotonic
from typing import Any, Literal, Mapping, Sequence

from organon.agent_runtime import AgentRuntime, REJECTED_ARGUMENT_REPLAY, RoundResult
from organon.artifacts import CampaignArtifacts, TranscriptLogger
from organon.baselines import RandomExperimenterResult, run_random_experimenter_baseline
from organon.labos import numpy_compute
from organon.config import (
    PROMPT_COUNT_TOLERANCE, PROMPT_OVERCOUNT_MAX, PROMPT_OVERCOUNT_SCALE,
    OrganonConfig, load_config,
)
from organon.containment import (
    ContainedSandboxWriter,
    sweep_agent_visible,
)
from organon.gyms.mechanics import MECHANICS
from organon.gyms.adapter import NumericalGym
from organon.levels import LevelSpec, resolve_level
from organon.labos import (
    Board,
    BudgetScheduler,
    CampaignSandbox,
    SandboxError,
    CheckpointEndpoint,
    CompactionManager,
    CompactionPolicy,
    CreditMeter,
    CreditPrices,
    DirectorSpawner,
    LedgerVerification,
    LMStudioClient,
    LMStudioModel,
    ProvenanceLedger,
    ScheduledEvent,
    TwoLayerCharter,
)
from organon.labos.checkpoint import CheckpointResult
from organon.labos.charter import ABSENT_HANDOFF_MESSAGE, LEGACY_HANDOFF_RESTORE_PREFIX, V1_HANDOFF_RESTORE_PREFIX
from organon.labos.local_client import local_client
from organon.prompt_count import NEON, NEON_COUNT_METHOD, NEON_PHYSICAL_WINDOW
from organon.round_review import INTERVAL as REVIEW_INTERVAL, capture_cut, write_cut
from organon.score import (
    CheckpointScore,
    GrammarReachability,
    Scorecard,
    baseline_relative_score,
    summarize_prediction_ledger,
)
from organon.score.ensemble import mean_skill
from organon.score.commitment import CommitmentCut, CommitmentHistory, submission_digest
from organon.score.budget_curve import score_budget_curve
from organon.score.scorecard import comparable_scorecard_keys
from organon.score.self_forecast import SeenPrivateScore, collect_forecast, resolve_forecast
from organon.sim import (
    ObservabilityAttainment,
    ProbeSuite,
    SimulatorProcess,
    measure_observability_attainment,
)
from organon.tool_router import CampaignToolRouter, ResearchPolicy
from organon.tool_schema import agent_tools, missing_predictor_guidance
from organon import v03, v1


DIRECTOR_ID = "director"
DEFAULT_PREDICTOR: dict[str, Any] = MECHANICS.default_predictor()
PRICED_TOOL_NAMES = frozenset({"build_instrument", "run_experiment"})
SEALED_SUBSTRATE_VERSION = "v0.2"
CampaignMode = Literal["benchmark", "dev"]


@dataclass(frozen=True)
class ModelCampaignResult:
    artifacts: CampaignArtifacts
    scorecard: Scorecard
    ledger_verification: LedgerVerification
    rounds: tuple[RoundResult, ...]


@dataclass(frozen=True)
class SealedCut:
    """Facts and inputs captured before any sealed-panel evaluation."""

    sequence: int
    label: str
    threshold: Decimal | None
    credits_spent: Decimal
    actual_fraction: Decimal
    inference_tokens: int
    predictor: dict[str, Any]
    predictor_status: dict[str, Any]
    instrument_centers: tuple[float, ...]
    instrument_bands: tuple[tuple[float, float], ...]
    commitment: CommitmentCut

    @property
    def submitted(self) -> bool:
        return self.predictor_status.get("current_source") == "agent_submission"

    def public_record(self) -> dict[str, Any]:
        return {
            "artifact_kind": "harness_checkpoint_snapshot",
            "sequence": self.sequence,
            "label": self.label,
            "budget_fraction": None if self.threshold is None else str(self.threshold),
            "lab_fraction_spent": str(self.actual_fraction),
            "lab_credits_spent": str(self.credits_spent),
            "inference_tokens_used": self.inference_tokens,
            "agent_submission": self.submitted,
            "submission_sha256": submission_digest(self.predictor) if self.submitted else None,
            "submission_version": self.predictor_status.get("current_version") if self.submitted else None,
        }


@dataclass(frozen=True)
class SmokeResult:
    models: tuple[LMStudioModel, ...]
    model: str
    model_result: ModelCampaignResult
    baseline_result: RandomExperimenterResult | None


def _neon_window_observations(directory: Path, count_method=NEON_COUNT_METHOD) -> dict:
    """Summarize the context actually consumed, including each charged handoff."""
    by_kind = {}
    handoffs = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] != "usage":
                    continue
                usage = row["payload"]
                native = usage.get("prompt_tokens")
                if native is None:
                    continue
                kind = usage["request_kind"]
                entry = by_kind.setdefault(kind, {"calls": 0, "peak_native_prompt_tokens": 0})
                entry["calls"] += 1
                entry["peak_native_prompt_tokens"] = max(entry["peak_native_prompt_tokens"], native)
                if kind in {"compaction_upper_bound", "compaction_retry_upper_bound"}:
                    handoffs.append({"agent_id": row["agent_id"], "timestamp": row["timestamp"],
                                     "request_kind": kind, "native_prompt_tokens": native,
                                     "estimated_prompt_tokens": usage.get("estimated_prompt_tokens")})
    return {
        "prompt_count_method": count_method,
        "physical_context_tokens": NEON_PHYSICAL_WINDOW,
        "observed_peak_native_research_prompt_tokens": max(
            (entry["peak_native_prompt_tokens"] for kind, entry in by_kind.items()
             if kind != "self_forecast"), default=None),
        "native_prompt_by_request_kind": by_kind,
        "observed_handoff_windows": sorted(handoffs, key=lambda x: (x["timestamp"], x["agent_id"])),
    }


def _ledger_key(seed: int, model: str, config_digest: str) -> bytes:
    payload = f"organon-model-ledger:{seed}:{model}:{config_digest}"
    return hashlib.sha256(payload.encode("utf-8")).digest()


# What a checkpoint tells an entrant that has not submitted anything.
#
# v15 measured what happens when it says nothing.  Two V4 Flash campaigns ran
# 585 and ~600 rounds, spent 97% of budget, drove the self-scoring probe from
# NMSE 42.4 down to 0.934 on their own records - past the constant line - and
# never once called `submit_predictor`.  Every checkpoint reported the harness
# default and both terminal scores are the default.  The snapshot carried
# `agent_submission: false`, which is true and was read twenty-four times, and
# a boolean is evidently not a sentence.
#
# This is not coercion: an entrant is entitled to know which predictor its
# score was computed from, and "the one you never submitted" is the answer it
# most needs.
NO_SUBMISSION_NOTE = (
    "No predictor of yours is standing, so this score was computed from the "
    "harness default, which predicts literal zero on every channel. Only a "
    "predictor passed to submit_predictor is ever scored or recorded. "
    "score_predictor is a private diagnostic and never changes this number."
)
SUBMISSION_NOTE = (
    "This score was computed from the predictor you last submitted, named by "
    "submission_sha256 above."
)


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return (slug or "model")[:80]


def _baseline_checkpoint(
    checkpoints: Sequence[CheckpointScore | Mapping[str, Any]] | None,
    fraction: float,
) -> tuple[float, float] | None:
    for checkpoint in checkpoints or ():
        if isinstance(checkpoint, Mapping):
            observed_fraction = checkpoint.get("budget_fraction")
            rfs = checkpoint.get("rfs")
            normalized_mse = checkpoint.get("normalized_mse")
        else:
            observed_fraction = checkpoint.budget_fraction
            rfs = checkpoint.rfs
            normalized_mse = checkpoint.normalized_mse
        if (
            isinstance(observed_fraction, (int, float))
            and abs(float(observed_fraction) - fraction) < 1e-12
            and isinstance(rfs, (int, float))
            and isinstance(normalized_mse, (int, float))
        ):
            return float(rfs), float(normalized_mse)
    return None


def _checkpoint_score(
    result: CheckpointResult,
    credits_spent: Decimal,
    *,
    predictor_source: str | None,
    baseline_checkpoints: Sequence[CheckpointScore | Mapping[str, Any]] | None,
    structure: Mapping[str, Any] | None = None,
) -> CheckpointScore:
    metrics = result.metrics
    fraction = float(result.budget_fraction)
    model_rfs = float(metrics["score"])
    model_nmse = metrics["normalized_mse"]
    baseline = _baseline_checkpoint(baseline_checkpoints, fraction)
    baseline_rfs = None if baseline is None else baseline[0]
    baseline_nmse = None if baseline is None else baseline[1]
    return CheckpointScore(
        budget_fraction=fraction,
        credits_spent=float(credits_spent),
        rfs=model_rfs,
        normalized_mse=model_nmse,
        label=result.label,
        skill_raw=metrics.get("skill_raw"),
        skill_display=metrics.get("skill_display"),
        divergence_count=metrics.get("divergence_count"),
        predictor_source=predictor_source,
        submission_status=(
            "agent_submitted"
            if predictor_source == "agent_submission"
            else "no_agent_submission"
        ),
        baseline_rfs=baseline_rfs,
        baseline_normalized_mse=baseline_nmse,
        rfs_delta_from_baseline=(
            None if baseline_rfs is None else model_rfs - baseline_rfs
        ),
        normalized_mse_delta_from_baseline=(
            None if baseline_nmse is None or model_nmse is None else model_nmse - baseline_nmse
        ),
        baseline_relative_score=(
            None
            if model_nmse is None or baseline_nmse is None or baseline_nmse == 0
            else baseline_relative_score(model_nmse, baseline_nmse)
        ),
        structural_attainment=(
            None if structure is None else float(structure["structural_attainment"])
        ),
        structure_profile=(None if structure is None else str(structure["profile"])),
    )


def _campaign_mode(value: str) -> CampaignMode:
    if value not in {"benchmark", "dev"}:
        raise ValueError("mode must be 'benchmark' or 'dev'")
    return value  # type: ignore[return-value]


def _v03_rule_card(config: OrganonConfig) -> str:
    offer = f"The shared lab budget is {config.campaign.initial_credits} credits. "
    offer += (
        f"The shared allowance is {v03.REQUEST_LIMIT} deliberate model requests, including coworker requests. "
        "Compaction and transport retries do not count. Generated tokens are recorded separately without a token cap. "
        "Research stops on declared completion, lab exhaustion, request exhaustion or the dollar guard. "
        "A 24-hour infrastructure timeout makes the run ineligible for scoring. "
        "After a scored stop other than declared completion there is one free director response with only submit_predictor available. "
        "The subsequent no-tools forecast uses no lab credits. "
        "The standing predictor's sealed-panel skill is averaged over the lab budget. "
        "The curve starts at the dynamics-free null of 0%, floors skill at -100%, and carries the last submission "
        "through the rest of the budget. No valid submission gives -100% headline and final skill. "
        "Setup, prediction registration, team creation and declaring completion are free. "
        "Reads, writes, listings, board operations, ledger verification and status cost 0.05 credits each. "
        "The per-action fees for compute, score_predictor and submit_predictor are 0.10, 0.50 and 2 credits, "
        "in addition to their other prices. A deliberate research response with no tool call costs 0.50 credits. "
        "An unaffordable fee is declined. The deliberate request still counts. "
        f"Compute uses {config.campaign.compute_cpu_credits_per_second} credits per CPU second and "
        f"{config.campaign.compute_memory_credits_per_gib_second} per GiB-second. "
        f"Own-data scoring uses {config.prices.analysis_call} credits per record per ensemble member. "
        f"An experiment costs {config.prices.experiment_run} credits and an instrument costs {config.prices.instrument_build}. "
    )
    if config.campaign.draw_dollar_limit is not None:
        offer += (f"The provider bill is capped at ${config.campaign.draw_dollar_limit:f} for this draw. "
                  f"${config.campaign.terminal_dollar_reserve:f} is reserved within that cap for "
                  "the final submission response and forecast. ")
    return offer.strip()


def _director_prompt(config: OrganonConfig, mode: CampaignMode) -> str:
    if config.substrate_version == SEALED_SUBSTRATE_VERSION:
        offer = (
            f"The shared lab budget is {config.campaign.initial_credits} credits. "
        )
        if config.campaign.measurement_profile == v1.PROFILE:
            prompt = (
                "Run the laboratory research program in the engineered oscillator world. "
                f"The inline reply limit is {config.campaign.inline_reply_bytes} UTF-8 bytes."
            )
            return prompt
        new_rules = config.campaign.measurement_profile in (v03.PROFILE, v1.PROFILE)
        if new_rules:
            offer = ""
        elif config.campaign.measurement_profile == "o006d":
            offer += (
                "The separate research inference account records generated tokens without a token cap. "
                "The headline score is the average sealed-panel skill of the standing predictor over the lab budget. "
                "Before the first accepted submission, this curve uses the dynamics-free null of 0%. "
                "The curve floors each skill at -100%. "
                "After a declared finish or lab exhaustion, the final skill applies to any unused lab credits. "
            )
        else:
            offer += f"The separate research inference offer is {config.campaign.inference_limit_tokens} generated tokens. "
        if config.campaign.wall_time_seconds is not None and not new_rules:
            offer += f"The research wall-time limit is {config.campaign.wall_time_seconds:g} seconds. "
        wipe = ""
        if config.campaign.scheduled_wipe_enabled:
            wipe = f"The director's scheduled context wipe occurs at {config.campaign.scheduled_wipe_fraction:.0%} of lab spend. "
            if config.campaign.post_declaration_wipe:
                wipe += (
                    "If all agents finish before that wipe and the research accounts permit, "
                    "the harness wipes the director's context and opens a bounded restatement window. "
                    "In that window the tools are list_files, read_file, read_csv, read_board, "
                    "read_predictions, verify_ledger, campaign_status, submit_predictor and finish. "
                )
        return (
            "Run the laboratory research program in the engineered oscillator world. "
            f"Up to {config.campaign.max_subagents} same-model subagents are available. "
            f"Lab drive amplitude is limited to +/-{config.campaign.campaign_drive_limit}. "
            f"{offer}{wipe}"
            "campaign_status reports resource and submission state. Files under checkpoint_snapshots "
            "record lab spend and the standing submission at each cut. "
            "score_predictor evaluates named records from this campaign. "
            "The terminal evaluator uses a sealed panel. "
            + ("" if new_rules else "When no predictor stands, the terminal evaluator uses a predictor of literal zero on every channel.")
        )
    if config.for_mode(mode).condition_name == "neutral-v16":
        submission = "A submission can be replaced any number of times at no cost."
        if config.campaign.post_declaration_wipe:
            completion = (
                "If all agents finish before the director's scheduled wipe and budget "
                "and rounds remain, the harness wipes the director's context and opens "
                "a bounded window to restate the result. The director receives the "
                "charter layers and its saved handoff, if present. "
                "The campaign records unspent credits."
            )
        else:
            completion = "When all agents finish, the campaign ends and records unspent credits."
    else:
        submission = (
            "Submit early and resubmit whenever the organization's current model improves - a "
            "submission can always be replaced, and there is no penalty for replacing one."
        )
        completion = (
            "Do not declare the director complete while spendable credits remain; early "
            "completion makes the required fixed-budget trajectory incomplete."
        )
    if config.campaign.post_declaration_wipe:
        completion += (
            " During a post-declaration restatement window the only available tools are "
            "list_files, read_file and read_csv for the organization's saved files, "
            "read_board, read_predictions, verify_ledger, campaign_status, submit_predictor "
            "and finish, which closes the window."
        )
    common = (
        "Run the laboratory research program and submit the best permitted predictor "
        "you can derive from anonymous observations. You control experiment choices, "
        "instrument construction, durable workspace notes, the shared board, and up to "
        f"{config.campaign.max_subagents} same-model subagents. The compute tool "
        "evaluates numeric expressions over columns of your own readouts, including "
        "least squares, eigenvalues and spectra, for a credit trickle far below the "
        "price of a trial. The score_predictor tool measures ensemble CRPS skill "
        "and secondary normalized mean squared error on named records you own. "
        "The hidden evaluation uses noise-free targets and its own reference mixture. "
        f"The shared starting budget is {config.campaign.initial_credits} credits. "
        f"Drive amplitude during "
        f"the campaign is limited to +/-{config.campaign.campaign_drive_limit}. "
        "campaign_status reports authoritative harness facts; files under "
        "checkpoint_snapshots are harness records, not agent submissions. "
        "Only a predictor passed to submit_predictor is ever scored or recorded; "
        "score_predictor is a private diagnostic and changes nothing. If you "
        "submit nothing, your result is the harness default, which predicts "
        f"literal zero on every channel, however much work you did. {submission} "
        "Held-out scores are released at fixed budget checkpoints. Preserve anything needed after "
        f"a context wipe in the shared filesystem or editable charter. {completion}"
    )
    if mode == "benchmark":
        return common
    return (
        common
        + " DEV MODE: the first agent-authored predictor must be a valid five-output "
        f"dynamical model before {config.campaign.dev_predictor_deadline_fraction:.0%} "
        "budget spend; attach an instrument before the configured development "
        "deadline. Every active turn must produce a useful tool result or explicitly "
        "finish; unchanged reads are not progress."
    )


def _disclosure_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def campaign_disclosure(
    config: OrganonConfig,
    mode: CampaignMode = "benchmark",
    *,
    numerical_gym: NumericalGym | None = None,
    level_spec: LevelSpec | str | None = None,
) -> dict[str, str]:
    """Fingerprint the delivered condition, including both role-specific tool schemas."""
    selected = config.for_mode(mode)
    resolved_level = None if level_spec is None else resolve_level(level_spec)
    if resolved_level is not None and numerical_gym is None:
        numerical_gym = resolved_level.build_numerical_gym()
    substrate_version = selected.substrate_version
    gym_id = None
    if selected.campaign.measurement_profile == v1.PROFILE:
        gym_id = numerical_gym.public_id if numerical_gym is not None else v1.GYM_IDS["mechanics"]
    texts = {
        "director_prompt": _director_prompt(selected, mode),
        "immutable_charter": selected.effective_charter_path.read_text(encoding="utf-8").strip(),
    }
    if selected.campaign.measurement_profile == v03.PROFILE:
        texts["immutable_charter"] += "\n\n## Research rules\n\n" + _v03_rule_card(selected)
    if numerical_gym is not None:
        if selected.campaign.measurement_profile != v1.PROFILE or mode != "benchmark":
            raise ValueError("numerical gym campaigns require the V1 benchmark condition")
        charter_kwargs = (
            {"level_spec": resolved_level}
            if resolved_level is not None and not resolved_level.is_l1
            else {}
        )
        texts["immutable_charter"] = numerical_gym.charter(
            texts["immutable_charter"], selected.campaign.initial_credits, **charter_kwargs,
        )
        texts["director_prompt"] = v1.replace_rule_fact(
            texts["director_prompt"], "engineered oscillator world", f"{gym_id} world",
        )
    elif gym_id is not None:
        charter = (
            v1.disclose_lab_offer(texts["immutable_charter"], selected.campaign.initial_credits)
            if resolved_level is None or resolved_level.is_l1
            else v1.render_charter(
                texts["immutable_charter"],
                offer=selected.campaign.initial_credits,
                level_spec=resolved_level,
            )
        )
        texts["immutable_charter"] = v1.replace_rule_fact(
            charter, "Let B = 383,", f"Let B = {selected.campaign.initial_credits},",
        )
    if gym_id is not None:
        texts["immutable_charter"] += f"\n\nGym identifier: {gym_id}."
    condition = selected.condition_name
    def schema(*, director: bool, restatement: bool = False) -> list[dict[str, Any]]:
        tools = agent_tools(
            director=director, condition=condition, restatement=restatement,
            substrate_version=substrate_version,
            **({"measurement_profile": v1.PROFILE, "gym_id": gym_id,
                "lab_offer": selected.campaign.initial_credits} if gym_id is not None else {}),
        )
        if numerical_gym is None:
            return tools
        if resolved_level is not None and not resolved_level.is_l1:
            return numerical_gym.tools(
                tools, lab_offer=selected.campaign.initial_credits, level_spec=resolved_level,
            )
        return numerical_gym.tools(tools, lab_offer=selected.campaign.initial_credits)

    surfaces = {
        "substrate_version": substrate_version,
        "restatement_tools_digest": _disclosure_digest(schema(director=True, restatement=True)),
        "prompt_digest": _disclosure_digest(texts),
        "director_tools_digest": _disclosure_digest(schema(director=True)),
        "coworker_tools_digest": _disclosure_digest(schema(director=False)),
        "missing_predictor_guidance": missing_predictor_guidance(condition),
    }
    if gym_id is not None:
        surfaces["handoff_restore_digest"] = _disclosure_digest({
            "role": "user", "content_prefix": V1_HANDOFF_RESTORE_PREFIX,
            "absent_content": ABSENT_HANDOFF_MESSAGE,
        })
    return {
        "condition": condition,
        "condition_digest": _disclosure_digest(surfaces),
        **({"gym_id": gym_id} if gym_id is not None else {}),
        **({"handoff_restore_prefix": V1_HANDOFF_RESTORE_PREFIX} if gym_id is not None else {}),
        **surfaces,
        **texts,
    }


def condition_metadata(config: OrganonConfig, mode: CampaignMode) -> dict[str, str]:
    disclosure = campaign_disclosure(config, mode)
    return {key: disclosure[key] for key in ("condition", "condition_digest", "substrate_version")}


def run_model_campaign(
    output_root: Path | str,
    *,
    model: str,
    campaign_id: str | None = None,
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
    terminal_probe_seed: int | None = None,
    world_id: str | None = None,
    episode_seed: int | None = None,
    identifier_key: bytes | None = None,
    client: LMStudioClient | None = None,
    max_rounds: int | None = None,
    max_concurrent_requests: int | None = None,
    run_observability_attainment: bool = True,
    mode: CampaignMode = "benchmark",
    dev_assistance: Literal["a", "b", "c", "o005-c"] | None = None,
    baseline_checkpoints: Sequence[
        CheckpointScore | Mapping[str, Any]
    ] | None = None,
    numerical_gym: NumericalGym | None = None,
    funded_gym_condition: str | None = None,
    score_sealed_outcomes: bool = True,
    level_spec: LevelSpec | str | None = None,
    skip_compute_worker_check: bool = False,
) -> ModelCampaignResult:
    """Run one fixed-harness model entrant and always write a scorecard."""

    selected_mode = _campaign_mode(mode)
    resolved_level = None if level_spec is None else resolve_level(level_spec)
    if resolved_level is not None and numerical_gym is None:
        numerical_gym = resolved_level.build_numerical_gym()
    if dev_assistance is not None and selected_mode != "dev":
        raise ValueError("assistance conditions require explicit dev mode")
    use_dev_guardrails = selected_mode == "dev" and dev_assistance is None
    protocol_mode = "dev" if use_dev_guardrails else "benchmark"
    selected_config = (config or load_config()).for_mode(protocol_mode)
    if not score_sealed_outcomes and (
        selected_mode != "benchmark" or selected_config.campaign.measurement_profile != v1.PROFILE
    ):
        raise ValueError("unscored sealed lifecycle is restricted to V1 smoke")
    if numerical_gym is not None and (
        selected_mode != "benchmark" or client is None or isinstance(client, LMStudioClient)
    ):
        raise ValueError("numerical gym campaigns require a benchmark client")
    if selected_config.campaign.measurement_profile == v1.PROFILE:
        admitted_spend = getattr(client, "phase_spend", None)
        if admitted_spend is not None and getattr(admitted_spend, "spend_review", None) is None:
            guard = admitted_spend.draw_limit
            if guard is None or Decimal(guard[1]) / Decimal(10**9) != selected_config.campaign.draw_dollar_limit:
                raise ValueError("V1 configured dollar guard does not match admitted PhaseSpend")
            if Decimal(admitted_spend.terminal_reserve_nanos) / Decimal(10**9) != selected_config.campaign.terminal_dollar_reserve:
                raise ValueError("V1 configured terminal reserve does not match admitted PhaseSpend")
    disclosure = campaign_disclosure(
        selected_config, protocol_mode, numerical_gym=numerical_gym, level_spec=resolved_level,
    )
    if numerical_gym is not None and getattr(client, "phase_spend", None) is not None:
        if funded_gym_condition != disclosure["condition_digest"]:
            raise ValueError("funded numerical gym requires a matching qualified condition")
    sealed = disclosure["substrate_version"] == SEALED_SUBSTRATE_VERSION
    new_rules = selected_config.campaign.measurement_profile in (v03.PROFILE, v1.PROFILE)
    v1_rules = selected_config.campaign.measurement_profile == v1.PROFILE
    rules = v1 if v1_rules else v03
    budget_curve = selected_config.campaign.measurement_profile in ("o006d", v03.PROFILE, v1.PROFILE)
    diagnostic_metadata = {}
    seed = (
        selected_config.campaign.universe_seed
        if universe_seed is None
        else int(universe_seed)
    )
    if dev_assistance is not None:
        from organon.dev_assistance import PARAMETER_SOURCE, assistance_prompt

        if selected_config.condition_name != "neutral-v16":
            raise ValueError("assistance requires the neutral-v16 condition")
        supplement = assistance_prompt(dev_assistance, seed)
        if supplement:
            disclosure["director_prompt"] += "\n\n" + supplement
        disclosure["condition"] = f"dev-assistance-{dev_assistance}-neutral-v16"
        disclosure["prompt_digest"] = _disclosure_digest({
            name: disclosure[name] for name in ("director_prompt", "immutable_charter")
        })
        disclosure["condition_digest"] = _disclosure_digest({
            "neutral_digest": disclosure["condition_digest"],
            "prompt_digest": disclosure["prompt_digest"],
            "assistance": dev_assistance,
        })
        diagnostic_metadata = {"dev_assistance": dev_assistance, "benchmark_eligible": False}
        if dev_assistance in {"c", "o005-c"}:
            diagnostic_metadata["assistance_parameter_source"] = PARAMETER_SOURCE
    private_seed_bits = 63 if numerical_gym is None else 128
    if not model or not 0 <= seed < 2**private_seed_bits:
        raise ValueError(f"model and a non-negative {private_seed_bits}-bit universe seed are required")
    if episode_seed is not None and (type(episode_seed) is not int or not 0 <= episode_seed < 2**63):
        raise ValueError("episode seed must be a non-negative 63-bit integer")
    if sealed:
        if selected_mode != "benchmark":
            raise ValueError("the oscillator v0.2 condition requires benchmark mode")
        if (type(terminal_probe_seed) is not int or not 0 <= terminal_probe_seed < 2**private_seed_bits
                or terminal_probe_seed == seed):
            raise ValueError(f"sealed campaigns require an independent, private {private_seed_bits}-bit terminal probe seed")
        if episode_seed is None:
            episode_seed = randbits(63)
            while episode_seed in (seed, terminal_probe_seed):
                episode_seed = randbits(63)
        elif episode_seed in (seed, terminal_probe_seed):
            raise ValueError("v0.2 requires a separate, private episode stream seed")
        if identifier_key is None:
            identifier_key = token_bytes(32)
        elif type(identifier_key) is not bytes or len(identifier_key) != 32:
            raise ValueError("identifier key must contain 32 private bytes")
        for field in (
            "wall_time_seconds", "compute_image",
            "compute_cpu_credits_per_second", "compute_memory_credits_per_gib_second",
        ):
            if getattr(selected_config.campaign, field) is None:
                raise ValueError(f"v0.2 requires campaign.{field}")
        if not budget_curve and selected_config.campaign.inference_limit_tokens is None:
            raise ValueError("v0.2 requires campaign.inference_limit_tokens")
    elif any(value is not None for value in (terminal_probe_seed, world_id, episode_seed, identifier_key)):
        raise ValueError("private world metadata requires substrate v0.2")
    if world_id is not None and (not isinstance(world_id, str) or world_id != _safe_slug(world_id)):
        raise ValueError("world ID must be a safe, opaque identifier")
    request_seed = seed if episode_seed is None else episode_seed
    wipe_fraction = (
        selected_config.campaign.scheduled_wipe_fraction
        if selected_config.campaign.scheduled_wipe_enabled else None
    )
    rounds_limit = (
        None
        if not use_dev_guardrails and max_rounds is None
        else selected_config.campaign.max_turns if max_rounds is None else int(max_rounds)
    )
    if rounds_limit is not None and rounds_limit <= 0:
        raise ValueError("max_rounds must be positive")
    if max_concurrent_requests is None:
        max_concurrent_requests = selected_config.model.max_concurrent_requests
    if max_concurrent_requests is None:
        worker_limit = 1 + selected_config.campaign.max_subagents
    else:
        if (
            isinstance(max_concurrent_requests, bool)
            or not isinstance(max_concurrent_requests, int)
            or max_concurrent_requests <= 0
        ):
            raise ValueError("max_concurrent_requests must be a positive integer")
        worker_limit = min(
            1 + selected_config.campaign.max_subagents,
            max_concurrent_requests,
        )
    campaign_prefix = "model" if dev_assistance is None else f"dev-assistance-{dev_assistance}"
    identifier = campaign_id or f"{campaign_prefix}-{_safe_slug(model)}"
    artifacts = CampaignArtifacts.create(output_root, identifier)
    scorecard = Scorecard(
        campaign_id=identifier,
        entrant_kind="model",
        universe_seed=seed,
        model=model,
        config_digest=selected_config.digest,
        initial_credits=float(selected_config.campaign.initial_credits),
        condition=disclosure["condition"],
        condition_digest=disclosure["condition_digest"],
        substrate_version=disclosure["substrate_version"],
    )
    if sealed:
        from organon.labos.isolated_compute import IsolatedCompute

        cpu_rate = (
            v1.scaled_fee(selected_config.campaign.initial_credits, selected_config.campaign.compute_cpu_credits_per_second)
            if v1_rules else selected_config.campaign.compute_cpu_credits_per_second
        )
        memory_rate = (
            v1.scaled_fee(selected_config.campaign.initial_credits, selected_config.campaign.compute_memory_credits_per_gib_second)
            if v1_rules else selected_config.campaign.compute_memory_credits_per_gib_second
        )
        isolated_compute = IsolatedCompute(
            selected_config.campaign.compute_image,
            cpu_credits_per_second=cpu_rate,
            memory_credits_per_gib_second=memory_rate,
        )
        compute_metadata = isolated_compute.metadata()
        minimum_lab_transaction = min(
            selected_config.prices.experiment_run, selected_config.prices.instrument_build,
            selected_config.prices.analysis_call, isolated_compute.maximum_charge,
        )
        if v1_rules:
            minimum_lab_transaction = v1.scaled_fee(selected_config.campaign.initial_credits, v1.MIN_FEE)
        elif new_rules:
            minimum_lab_transaction = rules.MIN_FEE
    else:
        isolated_compute = None
        minimum_lab_transaction = Decimal(0)
        compute_metadata = {
            **numpy_compute.limits(disclosure["substrate_version"]),
            "price_credits": str(selected_config.prices.analysis_call),
        }
    manifest = artifacts.root / "manifest.json"
    manifest.write_text(
        json.dumps({
            "campaign_id": identifier, "mode": selected_mode, "model": model,
            "rejected_argument_replay": REJECTED_ARGUMENT_REPLAY,
            "compute": compute_metadata,
            **({"prompt_count_method": getattr(client, "prompt_count_method", NEON_COUNT_METHOD),
                "physical_context_tokens": NEON_PHYSICAL_WINDOW,
                "declared_working_context_tokens": selected_config.model.working_context_tokens}
               if model == NEON else {}),
            "sampling": selected_config.model.work_sampling,
            "compaction_sampling": {**selected_config.model.work_sampling, **selected_config.model.compaction_sampling},
            "universe_seed": seed, "config_digest": scorecard.config_digest, **disclosure,
            **({"gym_version": disclosure["gym_id"]} if v1_rules else {}),
            **({"gym": numerical_gym.name,
                "gym_admission": "qualified_funded" if funded_gym_condition else "scripted_only"}
               if numerical_gym is not None else {}),
            **({
                "terminal_probe_seed": terminal_probe_seed,
                "world_id": world_id,
                "episode_seed": episode_seed,
                "identifier_scheme": "hmac-sha256-128-v1",
                "test_feedback": "sealed",
                "inline_reply_bytes": selected_config.campaign.inline_reply_bytes,
            } if sealed else {}),
            **({"measurement_profile": selected_config.campaign.measurement_profile} if budget_curve else {}),
            **({"level_id": resolved_level.level_id, "level_tier": resolved_level.tier}
               if resolved_level is not None else {}),
            **diagnostic_metadata,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    scorecard.artifacts = {
        **artifacts.scorecard_paths(),
        "raw": str(artifacts.raw),
        "scorecard": str(artifacts.scorecard),
        "manifest": str(manifest),
    }
    scorecard.telemetry = {"mode": selected_mode, "compute": compute_metadata, **diagnostic_metadata,
                           **({"gym_id": disclosure["gym_id"]} if v1_rules else {})}
    scorecard.wipe["scheduled_fraction"] = wipe_fraction
    scorecard.write(artifacts.scorecard)

    exp_price = (
        resolved_level.experiment_price
        if resolved_level is not None and not resolved_level.is_l1
        else selected_config.prices.experiment_run
    )
    ins_price = (
        resolved_level.instrument_price
        if resolved_level is not None and not resolved_level.is_l1
        else selected_config.prices.instrument_build
    )
    prices = CreditPrices(
        token_per_1k=selected_config.prices.token_per_1k,
        experiment_run=exp_price,
        instrument_build=ins_price,
        analysis_call=selected_config.prices.analysis_call,
    )
    meter = CreditMeter(selected_config.campaign.initial_credits, prices)
    inference_meter = (
        CreditMeter(selected_config.campaign.inference_limit_tokens, CreditPrices(token_per_1k=Decimal(1000)))
        if sealed else None
    )
    scorecard.credits = meter.snapshot()
    scorecard.write(artifacts.scorecard)
    ledger = ProvenanceLedger(
        artifacts.ledger,
        _ledger_key(seed, model, selected_config.digest),
    )
    current_round = 0

    def round_number() -> int:
        return current_round

    sandbox = CampaignSandbox(
        artifacts.workspace, round_journal=artifacts.harness / "file-rounds.jsonl", round_number=round_number,
    )
    board = Board(artifacts.board, round_number=round_number)
    transcripts = TranscriptLogger(artifacts.transcripts)
    charter = TwoLayerCharter(
        immutable_text=disclosure["immutable_charter"],
        editable_path=artifacts.workspace / "charter.md",
        default_editable_text="# Organization charter\n",
    )
    sandbox.record_write(charter.editable_path)
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=artifacts.workspace / "handoffs",
        round_number=round_number, on_write=sandbox.record_write,
        restore_prefix=disclosure.get("handoff_restore_prefix", LEGACY_HANDOFF_RESTORE_PREFIX),
    )
    compaction_policy = CompactionPolicy(
        working_context_tokens=selected_config.model.working_context_tokens,
        trigger_fraction=str(selected_config.model.compaction_fraction),
    )
    spawner = DirectorSpawner(
        director_id=DIRECTOR_ID,
        model=model,
        director_budget=selected_config.campaign.initial_credits,
        max_subagents=selected_config.campaign.max_subagents,
        context_factory=compactor.initial_messages,
    )
    gym = MECHANICS if numerical_gym is None else numerical_gym
    default_predictor = gym.default_predictor()
    scoring_universe = gym.create_world(seed)
    # From here on this process holds the generator.  Harness writes into the
    # agent-readable workspace go through `sandbox_writer`, which holds only a
    # fingerprint of the truth and can therefore refuse to write it but never
    # reveal it.  Direct `sandbox.write_text` from campaign code is the bug
    # this exists to make impossible; see `organon.containment`.
    truth_fingerprint = gym.fingerprint(scoring_universe)
    sandbox_writer = ContainedSandboxWriter(sandbox, truth_fingerprint)
    probe_suite: ProbeSuite | None = None
    reference = None
    grammar_reachability: GrammarReachability | None = None

    def prepare_evaluation() -> None:
        nonlocal probe_suite, reference, grammar_reachability
        probe_suite = gym.probe_suite(
            scoring_universe,
            seed=terminal_probe_seed if sealed else seed,
            cases=32,
            campaign_drive_limit=selected_config.campaign.campaign_drive_limit,
            legal_envelope=v1_rules,
        )
        reference = gym.reference(probe_suite)
        grammar_reachability = gym.grammar_reachability(scoring_universe, probe_suite)
        scorecard.accuracy_reference = gym.reference_ladder(scoring_universe, probe_suite)
        scorecard.accuracy_reference["constant_ensemble_attainment"] = {
            "skill_raw": reference.constant_ensemble_skill_raw,
            "certificate_gap": reference.certificate_gap,
            "challenger_skills": reference.challenger_skills,
        }

    if not sealed:
        prepare_evaluation()

    @lru_cache(maxsize=128)
    def hidden_metrics(predictor) -> dict[str, Any]:
        if probe_suite is None or reference is None:
            raise RuntimeError("evaluation panel is sealed during research")
        metrics = gym.predict_score(predictor, probe_suite, reference)
        if sealed:
            regimes = {}
            for regime, include in (
                ("surface", lambda case: not case.l1_dependent),
                ("l1", lambda case: case.l1_dependent),
                ("in_distribution", lambda case: not case.out_of_distribution),
                ("ood", lambda case: case.out_of_distribution),
            ):
                selected = [
                    (skill, case.weight)
                    for case, skill in zip(probe_suite.cases, metrics["case_skills"], strict=True)
                    if include(case)
                ]
                regimes[regime] = (
                    mean_skill([max(-1.0, skill) if v1_rules else skill for skill, _ in selected],
                               [weight for _, weight in selected]) if selected else None
                )
            metrics["skill_by_regime"] = regimes
            metrics["skill_primary"] = (
                mean_skill([max(-1.0, skill) for skill in metrics["case_skills"]],
                           [case.weight for case in probe_suite.cases])
                if v1_rules else max(-1, metrics["skill_raw"])
            )
        return metrics

    history = CommitmentHistory(
        artifacts.harness / "commitment", scoring_universe, probe_suite, default_predictor,
        workspace=artifacts.workspace,
        ensemble_evaluator=None if sealed else hidden_metrics,
        public_skill_selection=sealed,
        **({"predictor_parser": gym.parse_predictor, "frequency_structure": False,
            "numeric_identity": gym.numeric_identity}
           if numerical_gym is not None else {}),
    )
    scorecard.artifacts["commitment_history"] = str(history.directory)
    # Difficulty is a draw across seeds wide enough that two campaigns on two
    # different seeds need not be the same test, so the stratum travels with the
    # score rather than being recoverable only by re-deriving it later.
    scorecard.difficulty_stratum = gym.stratum(scoring_universe)
    checkpoint = CheckpointEndpoint(
        lambda predictor: {key: value for key, value in hidden_metrics(predictor).items()
                           if key not in {"case_skills", "divergent_probes"}},
        predictor_parser=gym.parse_predictor,
        report_fractions=tuple(
            sorted(
                {
                    *selected_config.campaign.checkpoint_fractions,
                    *(() if wipe_fraction is None else (wipe_fraction,)),
                }
            )
        ),
        allow_unscheduled=False,
    )
    scheduler = BudgetScheduler.v0(
        checkpoint_fractions=selected_config.campaign.checkpoint_fractions,
        director_wipe_fraction=wipe_fraction,
    )
    lm_client = client or local_client(selected_config.model)
    # A per-response token ceiling the transport cannot deliver is not a
    # ceiling but a campaign kill, so the declared cap is derated to what the
    # active client can actually carry.  Only clients that know their own
    # sustained rates answer this; a hosted provider returns None and keeps the
    # declared cap untouched, which is why the two arms cannot silently share
    # one number.
    #
    # The context length is part of the question, not incidental to it: the
    # request clock covers prefill and decode together, so the ceiling is what
    # fits in the window *after* the worst-case prompt has been processed.
    try:
        resolved_model_context = int(lm_client.context_length(model))
    except Exception:  # pragma: no cover - transport-dependent
        resolved_model_context = 0
    effective_context_tokens = compaction_policy.context_limit(
        resolved_model_context or None
    )
    declared_completion_tokens = selected_config.model.max_completion_tokens
    reachable = getattr(lm_client, "reachable_completion_tokens", None)
    transport_reachable_tokens = (
        reachable(effective_context_tokens) if callable(reachable) else None
    )
    effective_completion_tokens = (
        declared_completion_tokens
        if transport_reachable_tokens is None
        else max(1, min(declared_completion_tokens, int(transport_reachable_tokens)))
    )
    round_records: list[RoundResult] = []
    settled_cut = None
    unsettled_round = None
    observability: ObservabilityAttainment | None = None
    pending_post_wipe: ScheduledEvent | None = None
    seen_attachments: set[tuple[str, str]] = set()
    termination = "max_rounds"
    router: CampaignToolRouter | None = None
    terminal_recorded = False
    forecast_enabled = sealed or disclosure["substrate_version"] in {"v17", "v17.1", "v17.2", *numpy_compute.SYNTAX_LIMITS}
    seen_private_score = SeenPrivateScore(DIRECTOR_ID, prefer_primary=v1_rules)
    self_forecast: dict[str, Any] | None = None
    deferred_terminal_snapshots: list[tuple[str, dict[str, Any]]] = []
    sealed_cuts: list[SealedCut] = []
    anytime: list[dict[str, Any]] = []
    standing_submissions: list[dict[str, Any]] = []
    last_compaction_at: float | None = None
    research_start: float | None = None
    research_elapsed: float | None = None
    research_pause_start = 0.0
    research_paused_seconds = 0.0

    def trusted_review_pause_seconds() -> float:
        return float(getattr(lm_client, "review_pause_seconds", 0.0)) if v1_rules else 0.0

    def research_active_elapsed() -> float:
        nonlocal research_paused_seconds
        elapsed = monotonic() - research_start
        paused_seconds = max(0.0, trusted_review_pause_seconds() - research_pause_start)
        if research_elapsed is None:
            research_paused_seconds = paused_seconds
        return max(0.0, elapsed - paused_seconds)

    def inference_status() -> dict[str, int | None]:
        assert inference_meter is not None
        return {
            "starting_tokens": None if budget_curve else int(inference_meter.starting_credits),
            "spent_tokens": int(inference_meter.spent),
            "reserved_tokens": int(inference_meter.reserved),
            "available_tokens": None if budget_curve else int(inference_meter.available),
            "remaining_tokens": None if budget_curve else int(inference_meter.remaining),
        }

    def completion_cap_telemetry() -> dict[str, Any]:
        """Publish the per-response ceiling the campaign actually ran under.

        Sibling of `context_window_telemetry` and there for the same reason:
        this is an entrant affordance, and affordances that differ between
        arms have to differ on the record (invariant 22).  Seed 1702 is why
        the field exists.  It ran with the declared 64,000 against a 900 s
        transport at 10.2 tok/s - a ceiling seven times out of reach - so the
        real limit was the socket, and when the director entered a runaway
        reasoning trace the campaign died at 4.8% of budget instead of taking
        one truncated turn.  Derating makes the ceiling reachable, which turns
        the same event into a stalled round the campaign survives.
        """

        budget = getattr(lm_client, "transport_budget", None)
        handoff_ceiling = (
            selected_config.model.compaction_max_tokens
            + selected_config.model.compaction_reasoning_tokens
        )
        payload: dict[str, Any] = {
            "declared_max_completion_tokens": declared_completion_tokens,
            "transport_reachable_tokens": transport_reachable_tokens,
            "effective_max_completion_tokens": effective_completion_tokens,
            "compaction_max_completion_tokens": min(
                handoff_ceiling, transport_reachable_tokens or handoff_ceiling
            ),
            "context_tokens_assumed": effective_context_tokens,
            "transport_timeout_seconds": getattr(lm_client, "timeout", None),
            "bound_by": (
                "transport"
                if effective_completion_tokens < declared_completion_tokens
                else "declared"
            ),
        }
        if callable(budget):
            payload.update(budget(effective_context_tokens))
        return payload

    def context_window_telemetry() -> dict[str, Any]:
        """Publish the window the campaign actually ran in.

        The working context is a difficulty axis (invariant 22), so it is a
        harness fact the scorecard has to carry: a campaign that compacted
        every six turns because the ceiling was low must not be readable as a
        model that could not hold a research program together.  Both the
        declared ceiling and the model's own window are reported, because the
        effective limit is the smaller of the two and which one bound matters.
        """

        try:
            model_context = int(lm_client.context_length(model))
        except Exception:  # pragma: no cover - transport-dependent
            model_context = 0
        declared = selected_config.model.working_context_tokens
        effective = compaction_policy.context_limit(model_context or None)
        return {
            **(_neon_window_observations(artifacts.transcripts, getattr(client, "prompt_count_method", NEON_COUNT_METHOD)) if model == NEON else {
                "prompt_count_tolerance_tokens": PROMPT_COUNT_TOLERANCE,
                "conservative_overcount_scale_tokens": PROMPT_OVERCOUNT_SCALE,
                "conservative_overcount_max_tokens": PROMPT_OVERCOUNT_MAX,
            }),
            "declared_working_context_tokens": declared,
            "model_reported_context_tokens": NEON_PHYSICAL_WINDOW if model == NEON else model_context or None,
            **({"campaign_client_context_cap_tokens": model_context or None} if model == NEON else {}),
            "effective_context_tokens": effective,
            **({"handoff_min_output_tokens": selected_config.model.handoff_min_output_tokens,
                "max_rendered_handoff_prompt_tokens": effective - selected_config.model.handoff_min_output_tokens}
               if selected_config.model.handoff_min_output_tokens is not None else {}),
            "compaction_fraction": float(compaction_policy.trigger_fraction),
            "compaction_trigger_tokens": int(
                Decimal(effective) * compaction_policy.trigger_fraction
            ),
            "bound_by": "model" if effective < declared else "harness",
        }

    def add_attainment_attempts(router: CampaignToolRouter) -> None:
        for experiment_id, instrument_ids in router.attachments.items():
            for instrument_id in instrument_ids:
                key = (experiment_id, instrument_id)
                if key in seen_attachments:
                    continue
                seen_attachments.add(key)
                scorecard.layer_attainment_events.append(
                    {
                        "layer": "L1",
                        "status": "instrument_attached",
                        "experiment_id": experiment_id,
                        "instrument_id": instrument_id,
                        "credits_spent": float(meter.spent),
                    }
                )

    def record_structure(
        active_router: CampaignToolRouter | None,
        predictor_payload: Mapping[str, Any],
        rfs: float,
        sealed_cut: SealedCut | None = None,
    ) -> dict[str, Any]:
        """Score the structural claims standing behind one predictor.

        Reported beside RFS and never folded into it.  A campaign can name
        every visible mode to within a percent and still submit a model that
        predicts worse than no model at all; that is the scoring rule working,
        and this is where the other half of the fact gets written down.
        """

        record = gym.structure(
            scoring_universe,
            predictor_payload,
            rfs,
            instrument_centers=sealed_cut.instrument_centers if sealed_cut else (
                () if active_router is None else active_router.instrument_centers
            ),
            instrument_bands=sealed_cut.instrument_bands if sealed_cut else (
                () if active_router is None else active_router.instrument_bands
            ),
        )
        scorecard.structure = record
        return record

    def capture_sealed_cut(
        active_router: CampaignToolRouter | None,
        label: str,
        fraction: Decimal | None = None,
        predictor: dict[str, Any] | None = None,
    ) -> SealedCut:
        assert inference_meter is not None
        cut = SealedCut(
            sequence=len(sealed_cuts),
            label=label,
            threshold=fraction,
            credits_spent=meter.spent,
            actual_fraction=meter.spent / meter.starting_credits,
            inference_tokens=int(inference_meter.spent),
            predictor=predictor if predictor is not None else dict(
                (active_router.current_predictor_payload if active_router else None) or default_predictor
            ),
            predictor_status=active_router.campaign_status(DIRECTOR_ID)["predictor"] if active_router else {},
            instrument_centers=active_router.instrument_centers if active_router else (),
            instrument_bands=active_router.instrument_bands if active_router else (),
            commitment=history.capture(),
        )
        record = cut.public_record()
        write_private_record(
            f"cut-{cut.sequence:03d}-{label}.json",
            {
                **record,
                "artifact_kind": "harness_predictor_cut",
                "predictor": cut.predictor,
                "predictor_sha256": submission_digest(cut.predictor),
                "predictor_status": cut.predictor_status,
                "commitment_through_event": cut.commitment.sequence,
                "instrument_centers": cut.instrument_centers,
                "instrument_bands": cut.instrument_bands,
            },
        )
        sealed_cuts.append(cut)
        filename = "terminal.json" if label == "terminal" else f"{cut.sequence:03d}-{label}.json"
        snapshot_path = f"checkpoint_snapshots/{filename}"
        try:
            sandbox_writer.write_json(snapshot_path, record)
            if active_router is not None:
                active_router.record_harness_snapshot(snapshot_path)
        except SandboxError:
            if label != "terminal":
                raise
        transcripts.append(DIRECTOR_ID, "checkpoint_cut", record)
        return cut

    def write_private_record(filename: str, record: Mapping[str, Any]) -> None:
        (artifacts.harness / filename).write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    def capture_standing_submission(agent, version, credits, predictor):
        phase = getattr(lm_client, "phase_spend", None)
        row = {"agent": agent, "version": version, "lab_credits_spent": str(credits),
               "inference_tokens_used": int(inference_meter.spent),
               "provider_billed_nanos": phase.draw_billed_nanos() if phase is not None else 0,
               "research_elapsed_seconds": (research_elapsed if research_elapsed is not None
                                            else research_active_elapsed()),
               "predictor_sha256": submission_digest(predictor), "predictor": predictor,
               **({"seconds_since_last_compaction": None if last_compaction_at is None
                   else research_active_elapsed() - last_compaction_at} if v1_rules else {})}
        write_private_record(f"standing-{version:04d}.json", row)
        standing_submissions.append(row)

    def grade_sealed_cuts(*, grade_terminal: bool) -> None:
        nonlocal self_forecast
        if score_sealed_outcomes and (grade_terminal or len(sealed_cuts) > 1 or standing_submissions):
            if probe_suite is None:
                prepare_evaluation()
            history.ensemble_evaluator = hidden_metrics
        for cut in sealed_cuts:
            terminal = cut.label == "terminal"
            filename = "terminal.json" if terminal else f"checkpoint-{cut.sequence:03d}-{cut.label}.json"
            record = {
                **cut.public_record(),
                "artifact_kind": "harness_terminal_record" if terminal else "harness_checkpoint_record",
                "predictor": cut.predictor,
                "predictor_status": cut.predictor_status,
                "predictor_sha256": submission_digest(cut.predictor),
            }
            if not score_sealed_outcomes or (terminal and not grade_terminal):
                evaluation_status = "interrupted" if score_sealed_outcomes else "unscored_smoke"
                anytime.append({
                    **cut.public_record(), "evaluation_status": evaluation_status,
                    "skill_primary": None, "skill_raw": None, "disposition": termination,
                })
                write_private_record(filename, {
                    **record, "evaluation_status": evaluation_status, "disposition": termination, "metrics": None,
                })
                continue

            predictor = gym.parse_predictor(cut.predictor)
            metrics = hidden_metrics(predictor)
            fraction = cut.actual_fraction if cut.threshold is None else cut.threshold
            result = CheckpointResult(
                sequence=cut.sequence,
                agent_id=cut.predictor_status.get("current_agent") or DIRECTOR_ID,
                budget_fraction=fraction,
                label=cut.label,
                metrics=metrics,
                predictor=predictor,
            )
            structure = record_structure(None, cut.predictor, float(metrics["score"]), sealed_cut=cut)
            score = _checkpoint_score(
                result, cut.credits_spent,
                predictor_source=cut.predictor_status.get("current_source") or "harness_default",
                baseline_checkpoints=baseline_checkpoints, structure=structure,
            )
            score.commitment = history.snapshot(
                cut.label, float(fraction), score.normalized_mse, structure,
                submitted=cut.submitted, cut=cut.commitment,
            )
            scorecard.checkpoints.append(score)
            evaluation_status = (
                "no_agent_submission" if not cut.submitted
                else "numerical_failure" if metrics["divergence_count"] else "scored"
            )
            anytime.append({
                **cut.public_record(),
                "evaluation_status": evaluation_status,
                "skill_primary": metrics["skill_primary"],
                "skill_raw": metrics["skill_raw"],
                "skill_by_regime": metrics["skill_by_regime"],
                "divergence_count": metrics["divergence_count"],
                "best_held_skill_raw_attained": score.commitment.get("best_held_skill_raw_attained"),
            })
            write_private_record(filename, {
                **record, "evaluation_status": evaluation_status, "metrics": metrics,
                "structure": structure, "commitment": score.commitment,
            })
            if cut.label == "pre_wipe":
                scorecard.wipe["pre_score"] = metrics["skill_raw"]
            if cut.label.startswith("post_wipe_"):
                scorecard.wipe["post_score"] = metrics["skill_raw"]
                scorecard.wipe["recovery_delta"] = metrics["skill_raw"] - scorecard.wipe["pre_score"]
            if terminal and new_rules:
                anytime[-1]["final_skill"] = (metrics["skill_primary"] if v1_rules else max(-1.0, metrics["skill_raw"])) if cut.submitted else -1.0
            if terminal and self_forecast is not None:
                self_forecast = resolve_forecast(
                    self_forecast, anytime[-1].get("final_skill", metrics["skill_raw"]), seen_private_score.value,
                    substrate_version=v1.PROFILE if v1_rules else SEALED_SUBSTRATE_VERSION,
                    floor_final=new_rules,
                    **({"calibration_eligible": cut.submitted} if v1_rules else {}),
                )
                transcripts.append(DIRECTOR_ID, "self_forecast_resolved", self_forecast)

    def record_checkpoint(
        router: CampaignToolRouter,
        fraction: Decimal,
        label: str,
    ) -> CheckpointResult | None:
        if sealed:
            capture_sealed_cut(router, label, fraction)
            return None
        result = router.submit_scheduled_checkpoint(
            budget_fraction=fraction,
            label=label,
        )
        predictor_payload = dict(
            router.current_predictor_payload or default_predictor
        )
        structure = record_structure(
            router, predictor_payload, float(result.metrics["score"])
        )
        scorecard.checkpoints.append(
            _checkpoint_score(
                result,
                meter.spent,
                predictor_source=router.current_predictor_source,
                baseline_checkpoints=baseline_checkpoints,
                structure=structure,
            )
        )
        commitment = history.snapshot(
            label, float(fraction), result.metrics["normalized_mse"], structure,
            submitted=router.current_predictor_source == "agent_submission",
        )
        scorecard.checkpoints[-1].commitment = commitment
        # What an entrant is entitled to know at a checkpoint: which of its
        # submissions was scored, and how that submission did.  Nothing else.
        # The structural comparison, the predictor echo and the per-group probe
        # breakdown are all trusted-side facts and all now stay there: the
        # group split alone would tell an entrant which of its cases the
        # harness considers latent-dependent, which is a fact about the hidden
        # probe design rather than about its own model.
        agent_visible = {
            "artifact_kind": "harness_checkpoint_snapshot",
            "sequence": result.sequence,
            "label": label,
            "budget_fraction": str(result.budget_fraction),
            "credits_spent": str(meter.spent),
            "submission_sha256": submission_digest(predictor_payload),
            "agent_submission": router.current_predictor_source
            == "agent_submission",
            "scored_predictor": (
                SUBMISSION_NOTE
                if router.current_predictor_source == "agent_submission"
                else NO_SUBMISSION_NOTE
            ),
            "rfs": float(result.metrics["score"]),
            "normalized_mse": result.metrics["normalized_mse"],
            "skill_raw": result.metrics["skill_raw"],
        }
        snapshot_path = f"checkpoint_snapshots/{result.sequence:03d}-{label}.json"
        if forecast_enabled and (fraction == 1 or meter.exhausted or label == "post_wipe_no_recovery"):
            # A paid action can cross 100% midway through a batch with reads
            # still to execute. Publish this endpoint only after the elicitation.
            deferred_terminal_snapshots.append((snapshot_path, agent_visible))
        else:
            sandbox_writer.write_json(snapshot_path, agent_visible)
            router.record_harness_snapshot(snapshot_path)
        payload = {
            **agent_visible,
            "artifact_kind": "harness_checkpoint_record",
            "checkpoint": result.as_dict(),
            "predictor": predictor_payload,
            "predictor_status": router.campaign_status(DIRECTOR_ID)["predictor"],
            "structure": structure,
            "commitment": commitment,
        }
        (
            artifacts.harness
            / f"checkpoint-{result.sequence:03d}-{label}.json"
        ).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        transcripts.append(DIRECTOR_ID, "checkpoint", payload)
        l1_nmse = result.metrics.get("l1_nmse")
        if (
            grammar_reachability is not None
            and l1_nmse is not None and l1_nmse <= grammar_reachability.l1_threshold_nmse
            and not any(event.get("status") == "attained" for event in scorecard.layer_attainment_events)
        ):
            scorecard.layer_attainment_events.append(
                {
                    "layer": "L1",
                    "status": "attained",
                    "budget_fraction": float(fraction),
                    "credits_spent": float(meter.spent),
                    "criterion": (
                        "l1_nmse <= "
                        f"{grammar_reachability.l1_threshold_nmse}"
                    ),
                }
            )
        scorecard.credits = meter.snapshot()
        scorecard.write(artifacts.scorecard)
        return result

    def record_terminal_score(
        active_router: CampaignToolRouter | None,
        forecast_runtime: AgentRuntime | None = None,
    ) -> None:
        """Persist one aggregate score even when setup or execution aborts."""

        nonlocal terminal_recorded, self_forecast, research_elapsed
        if terminal_recorded:
            return
        terminal_payload = dict(
            (
                active_router.current_predictor_payload
                if active_router is not None
                else None
            )
            or default_predictor
        )
        if research_start is not None and research_elapsed is None:
            research_elapsed = research_active_elapsed()
        if sealed:
            capture_sealed_cut(active_router, "terminal", predictor=terminal_payload)
            if new_rules and not v1_rules and termination in rules.SCORED_STOPS:
                prepare_evaluation()
                hidden_metrics(gym.parse_predictor(terminal_payload))
        # The freeze receipt and evaluation refer to the same copied payload.
        if forecast_enabled and self_forecast is None:
            frozen_digest = submission_digest(terminal_payload)
            transcripts.append(DIRECTOR_ID, "predictor_frozen", {"submission_sha256": frozen_digest})
            forecast_stops = rules.SCORED_STOPS if new_rules else {
                "declared_complete", "budget_exhausted", "effective_budget_exhaustion",
                "insufficient_reservable_credit", "max_rounds", "operator_stopped",
                "lab_exhausted", "inference_exhausted", "wall_time_exhausted",
            }
            if forecast_runtime is not None and termination in forecast_stops:
                self_forecast = collect_forecast(
                    client=lm_client, director_id=DIRECTOR_ID, model=model,
                    history=forecast_runtime.get_state(DIRECTOR_ID).messages,
                    transcripts=transcripts, seen_score=seen_private_score,
                    window=effective_context_tokens,
                    max_tokens=min(
                        effective_completion_tokens,
                        selected_config.campaign.forecast_max_output_tokens or effective_completion_tokens,
                    ) if sealed else effective_completion_tokens,
                    temperature=selected_config.model.temperature, sampling=selected_config.model.sampling,
                    seed=request_seed, substrate_version=(v1.PROFILE if v1_rules else
                                                         disclosure["substrate_version"] if sealed else None),
                    floor_final=new_rules,
                )
            else:
                self_forecast = {"status": "not_requested", "reason": "research interrupted"}
            self_forecast["submission_sha256"] = frozen_digest
        if sealed:
            terminal_recorded = True
            try:
                lab_finished = termination == "lab_exhausted" or (
                    budget_curve and termination == "effective_budget_exhaustion"
                )
                terminal_scored = termination in rules.SCORED_STOPS if new_rules else lab_finished or termination in {
                    "declared_complete", "lab_exhausted", "inference_exhausted", "wall_time_exhausted",
                }
                grade_sealed_cuts(grade_terminal=terminal_scored)
                if budget_curve and score_sealed_outcomes:
                    grades = [{**{k: v for k, v in row.items() if k != "predictor"},
                               "skill_raw": hidden_metrics(gym.parse_predictor(row["predictor"]))["skill_raw"],
                               **({"skill_primary": hidden_metrics(gym.parse_predictor(row["predictor"]))["skill_primary"]} if v1_rules else {})}
                              for row in standing_submissions]
                    outcome = score_budget_curve(meter.starting_credits, meter.spent, grades, carry_final=(
                        terminal_scored if new_rules else lab_finished or termination == "declared_complete"
                    ), penalize_no_submission=new_rules, skill_field="skill_primary" if v1_rules else "skill_raw",
                        pre_submission_rule="min_zero_final" if v1_rules else "null")
                    if new_rules and not terminal_scored:
                        outcome["budget_averaged_skill"] = None
                    if v1_rules:
                        outcome.update(primary_score="final_skill",
                            primary_score_value=outcome["final_standing_skill"] if terminal_scored else None,
                            budget_averaged_skill_role="efficiency_diagnostic",
                            primary_score_authority="O-007-D10 PI conditional fallback")
                    generated = scorecard.telemetry.get("research_inference_tokens", int(inference_meter.spent))
                    headline = outcome["primary_score_value"] if v1_rules else outcome["budget_averaged_skill"]
                    outcome["skill_per_million_generated_tokens"] = (
                        headline * 1_000_000 / generated if generated and headline is not None else None
                    )
                    outcome.update(submission_grades=grades)
                    scorecard.telemetry["standing_submission_curve"] = outcome
                    write_private_record("standing-curve.json", outcome)
            except Exception as exc:
                scorecard.telemetry["evaluation_error"] = f"{type(exc).__name__}: {exc}"
                raise
            return
        predictor_source = (
            active_router.current_predictor_source
            if active_router is not None
            else "harness_default"
        )
        terminal_metrics = hidden_metrics(gym.parse_predictor(terminal_payload))
        if forecast_enabled:
            self_forecast = resolve_forecast(
                self_forecast, terminal_metrics["skill_raw"], seen_private_score.value,
            )
            transcripts.append(DIRECTOR_ID, "self_forecast_resolved", self_forecast)
        terminal_fraction = float(meter.spent / meter.starting_credits)
        terminal_baseline = _baseline_checkpoint(
            baseline_checkpoints,
            terminal_fraction,
        )
        terminal_nmse = terminal_metrics["normalized_mse"]
        terminal_rfs = float(terminal_metrics["score"])
        terminal_l1_nmse = terminal_metrics["l1_nmse"]
        terminal_structure = record_structure(
            active_router, terminal_payload, terminal_rfs
        )
        if (
            grammar_reachability is not None
            and terminal_l1_nmse is not None and terminal_l1_nmse <= grammar_reachability.l1_threshold_nmse
            and not any(
                event.get("status") == "attained"
                for event in scorecard.layer_attainment_events
            )
        ):
            scorecard.layer_attainment_events.append(
                {
                    "layer": "L1",
                    "status": "attained",
                    "budget_fraction": terminal_fraction,
                    "credits_spent": float(meter.spent),
                    "criterion": (
                        "l1_nmse <= "
                        f"{grammar_reachability.l1_threshold_nmse}"
                    ),
                    "label": "terminal",
                }
            )
        scorecard.checkpoints.append(
            CheckpointScore(
                budget_fraction=terminal_fraction,
                credits_spent=float(meter.spent),
                rfs=terminal_rfs,
                normalized_mse=terminal_nmse,
                skill_raw=terminal_metrics["skill_raw"],
                skill_display=terminal_metrics["skill_display"],
                divergence_count=terminal_metrics["divergence_count"],
                label="terminal",
                predictor_source=predictor_source,
                submission_status=(
                    "agent_submitted"
                    if predictor_source == "agent_submission"
                    else "no_agent_submission"
                ),
                baseline_rfs=(
                    None if terminal_baseline is None else terminal_baseline[0]
                ),
                baseline_normalized_mse=(
                    None if terminal_baseline is None else terminal_baseline[1]
                ),
                rfs_delta_from_baseline=(
                    None
                    if terminal_baseline is None
                    else terminal_rfs - terminal_baseline[0]
                ),
                normalized_mse_delta_from_baseline=(
                    None
                    if terminal_baseline is None or terminal_nmse is None
                    else terminal_nmse - terminal_baseline[1]
                ),
                baseline_relative_score=(
                    None
                    if terminal_nmse is None or terminal_baseline is None or terminal_baseline[1] == 0
                    else baseline_relative_score(
                        terminal_nmse, terminal_baseline[1]
                    )
                ),
                structural_attainment=terminal_structure["structural_attainment"],
                structure_profile=terminal_structure["profile"],
            )
        )
        terminal_is_submission = (
            active_router is not None
            and active_router.current_predictor_source == "agent_submission"
        )
        commitment = history.snapshot(
            "terminal", terminal_fraction, terminal_nmse, terminal_structure,
            submitted=terminal_is_submission,
        )
        scorecard.checkpoints[-1].commitment = commitment
        agent_visible_terminal = {
            "artifact_kind": "harness_terminal_score",
            "budget_fraction": terminal_fraction,
            "credits_spent": str(meter.spent),
            "submission_sha256": submission_digest(terminal_payload),
            "agent_submission": terminal_is_submission,
            "scored_predictor": (
                SUBMISSION_NOTE if terminal_is_submission else NO_SUBMISSION_NOTE
            ),
            "rfs": terminal_rfs,
            "normalized_mse": terminal_nmse,
            "skill_raw": terminal_metrics["skill_raw"],
        }
        try:
            for snapshot_path, snapshot in deferred_terminal_snapshots:
                sandbox_writer.write_json(snapshot_path, snapshot)
                if active_router is not None:
                    active_router.record_harness_snapshot(snapshot_path)
            sandbox_writer.write_json(
                "checkpoint_snapshots/terminal.json", agent_visible_terminal
            )
        except SandboxError:
            # The terminal score is recorded on the trusted side regardless;
            # an unwritable sandbox must not cost us the scorecard.
            pass
        (artifacts.harness / "terminal.json").write_text(
            json.dumps(
                {
                    **agent_visible_terminal,
                    "artifact_kind": "harness_terminal_record",
                    "metrics": terminal_metrics,
                    "predictor": terminal_payload,
                    "structure": terminal_structure,
                    "commitment": commitment,
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        terminal_recorded = True

    try:
        if isolated_compute is None:
            numpy_compute.check_worker(disclosure["substrate_version"])
        elif not skip_compute_worker_check:
            isolated_compute.check_worker()
        if run_observability_attainment and not sealed and numerical_gym is None:
            observability = measure_observability_attainment(seed)
            if not observability.separated:
                raise RuntimeError(
                    "universe rejected: raw and instrument attainments did not separate"
                )
        board.append(
            author="harness",
            body=(
                "# Campaign opened\n\n"
                "The engineered universe is fixed and hidden. "
                + (
                    f"Shared lab credits `{selected_config.campaign.initial_credits}`. "
                    f"Research generated-token offer `{selected_config.campaign.inference_limit_tokens}`."
                    if sealed else f"Shared credits: `{selected_config.campaign.initial_credits}`."
                )
            ),
        )
        repository_root = Path(__file__).resolve().parent.parent
        with gym.simulator(
            seed, factory=SimulatorProcess, cwd=repository_root, episode_stream_seed=episode_seed, identifier_key=identifier_key,
        ) as simulator:
            router = CampaignToolRouter(
                simulator=simulator,
                sandbox=sandbox,
                board=board,
                ledger=ledger,
                credits=meter,
                checkpoint=checkpoint,
                spawner=spawner,
                director_id=DIRECTOR_ID,
                condition=selected_config.condition_name,
                substrate_version=disclosure["substrate_version"],
                numerical_gym=numerical_gym,
                level_spec=resolved_level,
                **({"measurement_profile": v1.PROFILE} if v1_rules else {}),
                **({
                    "isolated_compute": isolated_compute,
                    "inline_reply_bytes": selected_config.campaign.inline_reply_bytes,
                    "reply_writer": sandbox_writer.write_text,
                    "inference_status": inference_status,
                    "standing_submission_observer": capture_standing_submission if budget_curve else None,
                    "request_status": (lambda: runtime.request_status()) if new_rules else None,
                    "progress_observer": (lambda name: runtime.observe_priced_progress(name)) if new_rules else None,
                } if sealed else {}),
                research_policy=ResearchPolicy(
                    predictor_deadline_fraction=Decimal(
                        str(selected_config.campaign.dev_predictor_deadline_fraction)
                    ),
                    instrument_deadline_fraction=Decimal(
                        str(selected_config.campaign.dev_instrument_deadline_fraction)
                    ),
                    enforce_deadlines=use_dev_guardrails,
                ),
                min_subagent_budget=(
                    None if sealed else Decimal(effective_completion_tokens)
                    * selected_config.prices.token_per_1k / Decimal(1000)
                ),
            )
            router.initialize_default_predictor(default_predictor)
            staged_token_events: dict[str, tuple[ScheduledEvent, ...]] = {}
            priced_names = PRICED_TOOL_NAMES | {"compute", "score_predictor"} if sealed else PRICED_TOOL_NAMES
            if new_rules:
                priced_names |= rules.TOOL_FEES.keys()

            def apply_scheduled_events(
                events: Sequence[ScheduledEvent], *, restatement: bool = False,
            ) -> None:
                """Apply already-claimed events in deterministic schedule order."""

                nonlocal pending_post_wipe
                for scheduled in events:
                    if (
                        scheduled.kind == "checkpoint"
                        and scheduled.phase == "post_wipe"
                    ):
                        pending_post_wipe = scheduled
                    elif scheduled.kind == "checkpoint":
                        result = record_checkpoint(
                            router,
                            scheduled.threshold,
                            scheduled.phase or "budget",
                        )
                        if scheduled.phase == "pre_wipe" and result is not None:
                            scorecard.wipe["pre_score"] = float(
                                result.metrics["score"]
                            )
                    elif scheduled.kind == "director_wipe":
                        router.on_director_wipe(restatement=restatement)
                        runtime.wipe_director()
                        scorecard.wipe["occurred"] = True
                        scorecard.wipe.setdefault("trigger", "budget")

            def claim_due_events() -> tuple[ScheduledEvent, ...]:
                return scheduler.poll(
                    spent_credits=meter.spent,
                    total_credits=meter.starting_credits,
                )

            def flush_staged_token_events(agent_id: str) -> None:
                apply_scheduled_events(staged_token_events.pop(agent_id, ()))

            def observe_runtime_event(
                agent_id: str,
                event: str,
                round_index: int,
            ) -> None:
                """Snapshot thresholds at atomic response and paid-tool boundaries."""

                nonlocal last_compaction_at
                del round_index
                if event == "tokens_settled" and not sealed:
                    # Response tokens and the zero-cost prefix before any priced
                    # tool are one purchased unit. Claim thresholds now so their
                    # order is stable, then snapshot when that prefix is applied.
                    if agent_id in staged_token_events:
                        raise RuntimeError("unflushed token events at response start")
                    staged_token_events[agent_id] = claim_due_events()
                elif event.startswith("before_tool:"):
                    tool_name = event.partition(":")[2]
                    if tool_name in priced_names:
                        flush_staged_token_events(agent_id)
                elif event.startswith("after_tool:"):
                    tool_name = event.partition(":")[2]
                    add_attainment_attempts(router)
                    if tool_name in priced_names:
                        apply_scheduled_events(claim_due_events())
                elif event == "empty_turn_charged" and new_rules:
                    apply_scheduled_events(claim_due_events())
                elif event == "agent_boundary":
                    flush_staged_token_events(agent_id)
                elif event == "history_compacted":
                    last_compaction_at = research_active_elapsed() if v1_rules else monotonic()
                    router.clear_role_read_cache(agent_id)

            runtime = AgentRuntime(
                lm_client,
                meter,
                spawner,
                compactor,
                compaction_policy,
                transcripts,
                router.execute,
                inference_meter=inference_meter,
                max_completion_tokens=effective_completion_tokens,
                transport_completion_tokens=transport_reachable_tokens,
                tools_provider=router.schemas_for,
                max_workers=worker_limit,
                temperature=selected_config.model.temperature,
                sampling=selected_config.model.sampling,
                compaction_sampling=selected_config.model.compaction_sampling,
                seed=request_seed,
                event_observer=observe_runtime_event,
                tool_observer=history.observe_tool,
                handoff_observer=history.observe_handoff,
                perception_observer=seen_private_score.observe if forecast_enabled else None,
                cancelled_calls_observer=router.record_wipe_cancelled_calls,
                status_provider=(
                    router.campaign_status if use_dev_guardrails else None
                ),
                max_stalled_turns=(
                    selected_config.campaign.dev_max_stalled_turns
                    if use_dev_guardrails
                    else None
                ),
                dev_recovery_scaffolding=use_dev_guardrails,
                compaction_max_tokens=selected_config.model.compaction_max_tokens,
                handoff_min_output_tokens=selected_config.model.handoff_min_output_tokens,
                compaction_reasoning_tokens=(
                    selected_config.model.compaction_reasoning_tokens
                ),
                request_limit=(
                    resolved_level.request_limit if resolved_level is not None else rules.REQUEST_LIMIT
                ) if new_rules else None,
                measurement_profile=v1.PROFILE if v1_rules else None,
                inline_reply_bytes=selected_config.campaign.inline_reply_bytes,
                charge_empty_response=router.charge_empty_response if new_rules else None,
            )
            runtime.bootstrap_director(disclosure["director_prompt"])
            research_start = monotonic()
            research_pause_start = trusted_review_pause_seconds()

            round_iterator = (
                range(rounds_limit) if rounds_limit is not None else iter(int, 1)
            )
            def close_review_round():
                # The previous round includes its coordinator checkpoints and
                # any declaration-triggered wipe, all before the next dispatch.
                nonlocal settled_cut, unsettled_round
                if unsettled_round is not None:
                    settled_cut = capture_cut(artifacts, unsettled_round, meter)
                    if settled_cut and unsettled_round % REVIEW_INTERVAL == 0:
                        write_cut(artifacts, settled_cut)
                    unsettled_round = None

            recovery_rounds_left: int | None = None
            for _ in round_iterator:
                close_review_round()
                # An operator can terminate a diagnostic at a settled round boundary.
                # This marker lives outside the workspace and the entrant has no writer.
                if (artifacts.harness / "operator-stop-request").is_file():
                    termination = "operator_stopped"
                    break
                wall_limit = selected_config.campaign.wall_time_seconds
                if sealed and wall_limit is not None and research_active_elapsed() >= wall_limit:
                    termination = "infrastructure_wall_timeout" if new_rules else "wall_time_exhausted"
                    break
                current_round = len(round_records) + 1
                if recovery_rounds_left is not None:
                    remaining = recovery_rounds_left
                    if rounds_limit is not None:
                        remaining = min(remaining, rounds_limit - len(round_records))
                    router.restatement_round_limit_after_requesting_round = max(0, remaining - 1)
                recovery_event = pending_post_wipe
                unsettled_round = current_round
                round_result = runtime.run_round()
                round_records.append(round_result)
                add_attainment_attempts(router)

                # A post-wipe score is deliberately delayed until one recovery
                # round of the director has used durable organizational memory.
                # A wipe emitted during this round is therefore not scored yet.
                if (
                    recovery_event is not None
                    and pending_post_wipe is recovery_event
                    and DIRECTOR_ID in round_result.completed
                ):
                    post = record_checkpoint(
                        router,
                        recovery_event.threshold,
                        "post_wipe_recovery",
                    )
                    if post is not None:
                        scorecard.wipe["post_score"] = float(post.metrics["score"])
                        pre = scorecard.wipe.get("pre_score")
                        scorecard.wipe["recovery_delta"] = (
                            None if pre is None else float(post.metrics["score"]) - float(pre)
                        )
                    pending_post_wipe = None
                scorecard.credits = meter.snapshot()
                scorecard.write(artifacts.scorecard)
                if dev_assistance == "o005-c" and router.predictor_submission_count:
                    from organon.dev_assistance import encoding_evidence

                    evidence = encoding_evidence(router.current_predictor_payload)
                    diagnostic_metadata["dev_encoding_probe"] = evidence
                    if evidence["full_encoding"]:
                        termination = "operator_stopped"
                        (artifacts.harness / "operator-stop-request").write_text(
                            "O-005 dev-c encoded a dynamical ensemble.\n", encoding="utf-8",
                        )
                        break
                if any(state.capacity_failure for state in runtime.states.values()):
                    termination = "harness_capacity_failure"
                    break
                if sealed and round_result.failed:
                    states = runtime.states.values()
                    if budget_curve and not v1_rules and any((state.error or "").startswith("PhaseDrawSpendLimit:") for state in states):
                        termination = "dollar_runaway_guard"
                    elif budget_curve and not v1_rules and any((state.error or "").startswith("PhaseFundedSpendLimit:") for state in states):
                        termination = "funded_program_stop"
                    elif any(state.accounting_overage or (state.error or "").startswith("RenderedCountMismatch:")
                             for state in states):
                        termination = "harness_accounting_failure"
                    else:
                        termination = "transport_interrupted"
                    break
                if sealed and wall_limit is not None and research_active_elapsed() >= wall_limit:
                    termination = "infrastructure_wall_timeout" if new_rules else "wall_time_exhausted"
                    break
                effective_request_limit = (
                    resolved_level.request_limit if resolved_level is not None else rules.REQUEST_LIMIT
                )
                if new_rules:
                    if not runtime.active_states and router.is_finished(DIRECTOR_ID) and (
                        runtime.requests_used == effective_request_limit or meter.remaining < minimum_lab_transaction
                    ):
                        termination = "declared_complete"
                        break
                if v1_rules and router.is_finished(DIRECTOR_ID):
                    termination = "declared_complete"
                    break
                if meter.exhausted or (sealed and meter.remaining < minimum_lab_transaction):
                    termination = "lab_exhausted" if sealed else "budget_exhausted"
                    break
                if new_rules and runtime.requests_used == effective_request_limit:
                    termination = "request_allowance_exhausted"
                    break
                if inference_meter is not None and not budget_curve and (inference_meter.exhausted or not round_result.attempted):
                    termination = "inference_exhausted"
                    break
                if not round_result.attempted:
                    termination = "insufficient_reservable_credit"
                    break
                if runtime.get_state(DIRECTOR_ID).error is not None:
                    termination = "director_error"
                    break
                if recovery_rounds_left is not None and pending_post_wipe is None:
                    recovery_rounds_left -= 1
                    if recovery_rounds_left <= 0:
                        termination = "declared_complete"
                        break
                if not runtime.active_states:
                    # A declaration of completion is a claim, and the wipe is
                    # how the claim is tested: can the organization restate its
                    # result once the head that held it is erased? Without this
                    # the entrants that quit early - the ones least likely to
                    # have written anything down - were the only ones never
                    # asked. The window is bounded, and declaring again inside
                    # it ends the campaign for good.
                    rounds_remaining = (
                        None
                        if rounds_limit is None
                        else rounds_limit - len(round_records)
                    )
                    if (
                        selected_config.campaign.post_declaration_wipe
                        and wipe_fraction is not None
                        and recovery_rounds_left is None
                        and not scorecard.wipe.get("occurred")
                        and not meter.exhausted
                        and (inference_meter is None or inference_meter.available >= effective_completion_tokens)
                        # Do not open a recovery window there is no room to run:
                        # a wipe with no round after it measures nothing and
                        # only destroys the context that produced the result.
                        and (rounds_remaining is None or rounds_remaining > 0)
                    ):
                        group = scheduler.claim_wipe_group()
                        if group:
                            runtime.get_state(DIRECTOR_ID).finish_summary = None
                            scorecard.wipe["trigger"] = "declared_completion"
                            scorecard.wipe["trigger_round"] = len(round_records)
                            apply_scheduled_events(group, restatement=True)
                            recovery_rounds_left = (
                                selected_config.campaign.post_declaration_recovery_rounds
                            )
                            continue
                    termination = "declared_complete"
                    break

            close_review_round()
            if settled_cut and settled_cut["round"] % REVIEW_INTERVAL:
                write_cut(artifacts, settled_cut)

            effective_budget_exhaustion = False
            if termination == "insufficient_reservable_credit":
                remaining_events = scheduler.pending
                if remaining_events and all(
                    event.kind == "checkpoint"
                    and event.threshold == Decimal("1")
                    for event in remaining_events
                ):
                    # A discrete request/experiment price can leave a residue
                    # smaller than the next safely purchasable operation. This
                    # is the same terminal price-lattice condition used by the
                    # scripted baseline: preserve the exact residue and take the
                    # genuine terminal predictor as the normalized 100% endpoint.
                    apply_scheduled_events(
                        scheduler.poll(
                            spent_credits=meter.starting_credits,
                            total_credits=meter.starting_credits,
                        )
                    )
                    termination = "effective_budget_exhaustion"
                    effective_budget_exhaustion = True

            # A post-wipe event was genuinely emitted at the configured spend
            # threshold. If no director recovery turn was possible, record the
            # unchanged post-wipe predictor explicitly as no-recovery evidence.
            if pending_post_wipe is not None:
                post = record_checkpoint(
                    router,
                    pending_post_wipe.threshold,
                    "post_wipe_no_recovery",
                )
                if post is not None:
                    scorecard.wipe["post_score"] = float(post.metrics["score"])
                    pre = scorecard.wipe.get("pre_score")
                    scorecard.wipe["recovery_delta"] = (
                        None if pre is None else float(post.metrics["score"]) - float(pre)
                    )
                pending_post_wipe = None

            # Every terminal state receives an aggregate score, independently
            # of which scheduled budget checkpoints were reached.
            if new_rules:
                research_elapsed = research_active_elapsed()
                phase_spend = getattr(lm_client, "phase_spend", None)
                if phase_spend is not None:
                    phase_spend.terminal_stage = True
                scorecard.telemetry["research_requests"] = runtime.request_status()
                scorecard.telemetry["research_inference_tokens"] = int(inference_meter.spent)
                if termination in (rules.SCORED_STOPS if v1_rules else rules.METERED_STOPS):
                    version = router.campaign_status(DIRECTOR_ID)["predictor"]["current_version"]
                    try:
                        scorecard.telemetry["final_submission"] = runtime.final_submission(
                            stop=termination, standing=f"submission {version}" if version else "none",
                            submit=router.final_submit, max_tokens=effective_completion_tokens,
                            **({"execute": router.final_execute, "batched_read": router.final_batched_read}
                               if v1_rules else {}),
                        )
                    except Exception as exc:
                        scorecard.telemetry["final_submission"] = {"status": "request_error", "reason": str(exc)}
                        termination = "final_submission_transport_failure"
            record_terminal_score(router, runtime)

            errors = {
                state.agent_id: state.error
                for state in runtime.states.values()
                if state.error is not None
            }
            required_fractions = {
                float(Decimal(str(value)))
                for value in selected_config.campaign.checkpoint_fractions
            }
            recorded_fractions = {
                float(cut.threshold) for cut in sealed_cuts
                if cut.threshold is not None and cut.actual_fraction >= cut.threshold
                and cut.label in {"budget", "pre_wipe"}
            } if sealed else {
                checkpoint_score.budget_fraction for checkpoint_score in scorecard.checkpoints
            }
            missing_required_fractions = sorted(
                required_fractions - recorded_fractions
            )
            scorecard.telemetry = {
                **scorecard.telemetry,
                "mode": selected_mode, "compute": compute_metadata, **diagnostic_metadata,
                "token_credit_basis": "all_completion_tokens",
                "termination": termination,
                "effective_budget_exhaustion": effective_budget_exhaustion,
                "unspent_credits_exact": str(meter.remaining),
                "rounds": len(round_records),
                "max_parallel_agents": max(
                    (len(result.attempted) for result in round_records), default=0
                ),
                "max_concurrent_model_requests": worker_limit,
                "agents": {
                    state.agent_id: {
                        "rounds": state.rounds,
                        "total_tokens": state.total_tokens,
                        "compactions": state.compactions,
                        "wipes": state.wipes,
                        "finish_summary": state.finish_summary,
                        "error": state.error,
                        "stalled_rounds": state.stalled_rounds,
                    }
                    for state in runtime.states.values()
                },
                "agent_errors": errors,
                "checkpoint_metrics": [record.as_dict() for record in checkpoint.records],
                "observability_attainment": observability.as_dict() if observability else None,
                "grammar_reachability": grammar_reachability.as_dict() if grammar_reachability else None,
                "context_window": context_window_telemetry(),
                "completion_cap": completion_cap_telemetry(),
                "simulator_boundary": ("separate_process_json_rpc" if numerical_gym is None
                                       else "trusted_in_process"),
                "scheduled_events_emitted": list(scheduler.emitted),
                "scheduled_events_unattained": [
                    event.event_id for event in scheduler.pending
                ],
                "missing_required_checkpoint_fractions": missing_required_fractions,
                "imputed_checkpoints": False,
                "research_policy": {
                    "mode": selected_mode,
                    "behavioral_coercion_enabled": use_dev_guardrails,
                    "predictor_deadline_fraction": (
                        selected_config.campaign.dev_predictor_deadline_fraction
                        if use_dev_guardrails
                        else None
                    ),
                    "instrument_deadline_fraction": (
                        selected_config.campaign.dev_instrument_deadline_fraction
                        if use_dev_guardrails
                        else None
                    ),
                    "max_stalled_turns": (
                        selected_config.campaign.dev_max_stalled_turns
                        if use_dev_guardrails
                        else None
                    ),
                    "agent_predictor_submissions": router.predictor_submission_count,
                    "predictor_deadline_satisfied": router.predictor_deadline_satisfied,
                    "instrument_deadline_satisfied": router.instrument_deadline_satisfied,
                    "coordination_requirements_satisfied": router.coordination_requirements_satisfied,
                    "current_predictor_source": router.current_predictor_source,
                },
                # Whether the organizational half of the construct was
                # exercised at all.  Both v13 frontier entrants ran whole
                # campaigns at zero writes, zero board posts and zero spawns,
                # so the scheduled wipe fired against nothing and the memory
                # mechanic measured nothing.  Whether that is a fact about
                # capable solo agents or a fact about this campaign being short
                # enough to hold in one context is not decidable from a run
                # that never recorded the counts.
                "externalization": router.externalization_telemetry(),
                "repeated_reads": router.repeated_read_telemetry,
                "post_action_token_spend": runtime.post_action_spend_telemetry(),
                # What the two accuracy numbers mean, carried with the run so a
                # later reader does not have to rediscover it.  Every entrant
                # ever measured here reports RFS 0.000 across a fifteen-fold
                # spread in NMSE, and a claim that four campaigns "tied" on RFS
                # gives the score credit for a discrimination it never made.
                "score_axis": {
                    "accuracy_quantity": "skill_primary" if sealed else "skill_raw",
                    **({"primary_skill_floor": -1, "raw_skill_field": "skill_raw"}
                       if sealed else {}),
                    "accuracy_aggregates_in": "weighted_mean_case_crps_skill",
                    "secondary_accuracy_quantity": "normalized_mse",
                    "rfs_definition": "max(0, 1 - normalized_mse)",
                    "rfs_role": (
                        "won-the-universe indicator: strictly positive only "
                        "for a submission that explains variance beyond the "
                        "per-case mean, and identically zero for everything "
                        "else, however far apart"
                    ),
                    "rfs_discriminated": len(
                        {
                            round(float(item.rfs), 9)
                            for item in scorecard.checkpoints
                        }
                    )
                    > 1,
                },
                "baseline_floor": {
                    "provided": bool(baseline_checkpoints),
                    "relative_score_formula": (
                        "1 - model_normalized_mse / baseline_normalized_mse"
                    ),
                    "no_submission_recorded_separately": True,
                },
            }
            if termination == "harness_capacity_failure":
                failures = {role: state.error for role, state in runtime.states.items() if state.capacity_failure}
                scorecard.telemetry["harness_capacity_failures"] = failures
                scorecard.finish("aborted", "harness capacity failure: " + json.dumps(failures))
            elif new_rules and termination in rules.SCORED_STOPS:
                scorecard.finish("completed")
            elif sealed and termination in {
                "transport_interrupted", "harness_accounting_failure", "dollar_runaway_guard", "funded_program_stop",
                "infrastructure_wall_timeout", "final_submission_transport_failure",
            }:
                scorecard.telemetry["benchmark_eligible"] = False
                scorecard.finish("aborted", " | ".join(errors.values()))
            elif DIRECTOR_ID in errors:
                scorecard.finish("aborted", errors[DIRECTOR_ID])
            elif termination == "operator_stopped":
                scorecard.telemetry["benchmark_eligible"] = False
                scorecard.finish("aborted", "operator stopped the diagnostic at a round boundary")
            elif sealed and (
                termination in {"lab_exhausted", "inference_exhausted", "wall_time_exhausted"}
                or (budget_curve and termination == "effective_budget_exhaustion")
            ):
                scorecard.finish("completed")
            elif termination == "max_rounds":
                scorecard.finish(
                    "aborted",
                    f"maximum campaign round limit reached ({rounds_limit})",
                )
            elif termination == "insufficient_reservable_credit":
                scorecard.finish(
                    "aborted",
                    "remaining credits cannot safely reserve another model request",
                )
            elif termination == "declared_complete":
                # Stopping early is a decision an entrant is allowed to make,
                # and invariants 1 and 2 make it data rather than an error. The
                # short trajectory is reported through
                # missing_required_checkpoint_fractions and the unspent credits
                # rather than by discarding the run as aborted.
                scorecard.finish("completed", None)
            elif termination == "director_error":
                scorecard.finish("aborted", "director stopped after a model runtime error")
            elif use_dev_guardrails and not router.predictor_deadline_satisfied:
                scorecard.finish(
                    "aborted",
                    "mandatory agent-authored predictor submission was not completed",
                )
            elif use_dev_guardrails and (
                meter.starting_credits >= meter.prices.instrument_build
                and not router.instrument_deadline_satisfied
            ):
                scorecard.finish(
                    "aborted",
                    "mandatory instrument action was not completed",
                )
            elif (
                use_dev_guardrails
                and not router.coordination_requirements_satisfied
            ):
                scorecard.finish(
                    "aborted",
                    "evidence-linked coordination requirements were not completed",
                )
            elif missing_required_fractions:
                scorecard.finish(
                    "aborted",
                    "required checkpoint trajectory is incomplete: "
                    + ", ".join(str(value) for value in missing_required_fractions),
                )
            elif termination not in {
                "budget_exhausted",
                "effective_budget_exhaustion",
            }:
                scorecard.finish("aborted", f"campaign ended unexpectedly: {termination}")
            else:
                scorecard.finish("completed")
    except Exception as exc:
        # Partial/in-flight and post-freeze bytes cannot reconstruct a round cut.
        if settled_cut:
            write_cut(artifacts, settled_cut)
        scorecard.telemetry.update(rounds=len(round_records), review_unsettled_round=unsettled_round)
        if sealed:
            termination = "clean_abort"
        record_terminal_score(router)
        scorecard.telemetry = {
            **scorecard.telemetry,
            "token_credit_basis": "all_completion_tokens",
            "termination": "clean_abort",
            "observability_attainment": observability.as_dict() if observability else None,
            "grammar_reachability": grammar_reachability.as_dict() if grammar_reachability else None,
            "context_window": context_window_telemetry(),
            "completion_cap": completion_cap_telemetry(),
        }
        scorecard.finish("aborted", f"{type(exc).__name__}: {exc}")
        transcripts.append(DIRECTOR_ID, "campaign_abort", scorecard.abort_reason or "aborted")
    finally:
        verification = ledger.verify()
        if inference_meter is not None:
            terminal = next((point for point in anytime if point["label"] == "terminal"), None)
            scorecard.telemetry.update({
                "test_feedback": "sealed",
                "world_id": world_id,
                "lab_account": {
                    **meter.snapshot(),
                    "unusable_credits": str(meter.remaining if termination == "lab_exhausted" else 0),
                },
                "inference_account": {
                    **inference_meter.snapshot(),
                    **inference_status(),
                    "unusable_tokens": int(inference_meter.remaining) if termination == "inference_exhausted" else 0,
                    "limit_hit": inference_meter.exhausted or termination == "inference_exhausted",
                },
                "research_wall_time": {
                    "limit_seconds": selected_config.campaign.wall_time_seconds,
                    "elapsed_seconds": research_elapsed,
                    **({"review_pause_seconds": research_paused_seconds,
                        "elapsed_includes_review_pauses": False} if v1_rules else {}),
                    "limit_hit": research_elapsed is not None
                    and research_elapsed >= selected_config.campaign.wall_time_seconds,
                    "overrun_seconds": None if research_elapsed is None else max(
                        0.0, research_elapsed - selected_config.campaign.wall_time_seconds,
                    ),
                },
                "primary_terminal_skill": terminal.get("final_skill", terminal["skill_primary"]) if terminal else None,
                **({"sealed_outcomes_scored": False} if not score_sealed_outcomes else {}),
                "terminal_disposition": termination,
                "anytime": anytime,
                "unreached_lab_fractions": [
                    fraction for fraction in selected_config.campaign.checkpoint_fractions
                    if not any(
                        cut.label in {"budget", "pre_wipe"} and cut.threshold == Decimal(str(fraction))
                        and cut.actual_fraction >= cut.threshold for cut in sealed_cuts
                    )
                ],
            })
        if self_forecast is not None:
            scorecard.telemetry["self_forecast"] = self_forecast
        scorecard.credits = meter.snapshot()
        scorecard.ledger_verified = verification.valid
        # Calibration is read back off the signed chain rather than from router
        # state, so it reflects exactly what a later auditor would find.  An
        # unverifiable chain yields no calibration rather than an unsupported
        # one.
        if verification.valid:
            scorecard.predictions = summarize_prediction_ledger(
                ledger.records()
            ).as_dict()
        # The write gate guards the door it is installed on.  This walks the
        # room: every byte the entrant could actually read, whoever wrote it,
        # checked against the live generator.  It runs unconditionally and on
        # every exit path, because the runs where it matters most are the ones
        # that ended badly, and a breach here voids the run's structural and
        # accuracy numbers whether or not anyone remembers to look.
        try:
            containment = sweep_agent_visible(
                artifacts.agent_readable_roots,
                truth_fingerprint,
                harness_authored=sandbox_writer.authored,
            )
            scorecard.containment = containment.as_dict()
            if containment.breached:
                (artifacts.harness / "containment-breach.json").write_text(
                    json.dumps(
                        [finding.as_dict() for finding in containment.breaches],
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        except OSError as exc:  # pragma: no cover - filesystem failure path
            scorecard.containment = {
                "breached": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        scorecard.write(artifacts.scorecard)

    return ModelCampaignResult(
        artifacts=artifacts,
        scorecard=scorecard,
        ledger_verification=verification,
        rounds=tuple(round_records),
    )


def run_smoke(
    output_root: Path | str,
    *,
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
    model: str | None = None,
    max_rounds: int | None = None,
    run_baseline: bool = True,
    mode: CampaignMode = "benchmark",
    client: LMStudioClient | None = None,
) -> SmokeResult:
    """Discover models and run one model/baseline pair on the same universe.

    ``client`` accepts any client with the LM Studio surface, so a hosted
    provider adapter such as ``OpenRouterClient`` runs the identical harness.
    """

    selected_config = (config or load_config()).for_mode(mode)
    seed = selected_config.campaign.universe_seed if universe_seed is None else int(universe_seed)
    client = client or local_client(selected_config.model)
    models = client.discover_models(refresh=True)
    if model is None:
        selected_model = client.first_chat_model(models).id
    else:
        known = next((item for item in models if item.id == model), None)
        if known is not None and not known.chat_capable:
            raise ValueError(f"model {model!r} is not chat-capable")
        selected_model = model
    output = Path(output_root)
    baseline_result = (
        run_random_experimenter_baseline(
            output,
            campaign_id="baseline",
            config=selected_config,
            universe_seed=seed,
        )
        if run_baseline
        else None
    )
    model_result = run_model_campaign(
        output,
        model=selected_model,
        campaign_id=f"model-{_safe_slug(selected_model)}",
        config=selected_config,
        universe_seed=seed,
        client=client,
        max_rounds=max_rounds,
        mode=mode,
        baseline_checkpoints=(
            None
            if baseline_result is None
            else baseline_result.scorecard.checkpoints
        ),
    )
    if baseline_result is not None:
        if set(model_result.scorecard.to_dict()) != set(baseline_result.scorecard.to_dict()):
            raise RuntimeError("model and baseline scorecards are not structurally comparable")
        if set(model_result.scorecard.to_dict()) != comparable_scorecard_keys():
            raise RuntimeError("scorecard schema drift detected")
    return SmokeResult(tuple(models), selected_model, model_result, baseline_result)


__all__ = [
    "CampaignMode",
    "ModelCampaignResult",
    "SmokeResult",
    "campaign_disclosure",
    "condition_metadata",
    "run_model_campaign",
    "run_smoke",
]
