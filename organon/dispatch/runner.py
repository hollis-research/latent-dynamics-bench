"""Level-driven campaign dispatch and C5 scripted lifecycle certification."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from organon import v1
from organon.campaign import CampaignMode, ModelCampaignResult, run_model_campaign
from organon.config import CampaignConfig, ModelConfig, OrganonConfig, PriceConfig
from organon.gyms.mechanics import MECHANICS
from organon.labos import ChatResult, TokenUsage, ToolCall
from organon.levels import LevelSpec, resolve_level


_DEFAULT_IMAGE = "sha256:8a7e5aadac36d46ac633be60449a27caefa513caa00c8e788ebb60932a098625"


@dataclass(frozen=True)
class DispatchConfig:
    """Configuration for dispatching a single campaign draw against a registered level."""

    level_id: str
    seed: int
    model: str = "scripted-c5"
    episode_seed: int | None = None
    terminal_probe_seed: int | None = None
    mode: CampaignMode = "benchmark"
    max_rounds: int | None = None
    score_sealed_outcomes: bool = True
    output_root: Path | None = None
    skip_compute_worker_check: bool = False


@dataclass(frozen=True)
class C5Result:
    """Verification summary from a scripted C5 full-lifecycle router run."""

    level_id: str
    seed: int
    passed: bool
    faults: int
    status: str
    termination: str
    compactions: int
    final_window_requests: int
    final_window_accepted: int
    requests_used: int
    credits_spent: Decimal
    offer: Decimal
    containment_breached: bool
    primary_terminal_skill: float | None = None
    campaign_dir: Path | None = None
    details: dict[str, Any] = field(default_factory=dict)


def build_v1_organon_config(
    level_spec: LevelSpec,
    *,
    max_completion_tokens: int = 16_384,
) -> OrganonConfig:
    """Construct an OrganonConfig honoring frozen V1 rules and level tariffs."""
    return OrganonConfig(
        prices=PriceConfig(
            experiment_run=level_spec.experiment_price,
            instrument_build=level_spec.instrument_price,
        ),
        model=ModelConfig(
            working_context_tokens=v1.WORKING_CONTEXT_TOKENS,
            compaction_max_tokens=v1.HANDOFF_TOKENS,
            max_completion_tokens=max_completion_tokens,
        ),
        campaign=CampaignConfig(
            protocol_version="v0.2",
            measurement_profile=v1.PROFILE,
            max_subagents=0,
            initial_credits=level_spec.offer,
            scheduled_wipe_enabled=False,
            post_declaration_wipe=False,
            wall_time_seconds=v1.INFRASTRUCTURE_WALL_SECONDS,
            forecast_max_output_tokens=min(256, max_completion_tokens),
            compute_image=_DEFAULT_IMAGE,
            compute_cpu_credits_per_second=v1.COMPUTE_CPU_SECOND,
            compute_memory_credits_per_gib_second=v1.COMPUTE_GIB_SECOND,
        ),
    )


def _derive_seeds(level_id: str, seed: int) -> tuple[int, int, bytes]:
    probe_digest = hashlib.sha256(f"probe:{level_id}:{seed}".encode("utf-8")).digest()
    episode_digest = hashlib.sha256(f"episode:{level_id}:{seed}".encode("utf-8")).digest()
    key = hashlib.sha256(f"idkey:{level_id}:{seed}".encode("utf-8")).digest()
    probe_seed = int.from_bytes(probe_digest[:8], "big") & ((1 << 63) - 1)
    episode_seed = int.from_bytes(episode_digest[:8], "big") & ((1 << 63) - 1)
    if probe_seed == seed:
        probe_seed = (probe_seed + 1) & ((1 << 63) - 1)
    if episode_seed in (seed, probe_seed):
        episode_seed = (episode_seed + 2) & ((1 << 63) - 1)
    return probe_seed, episode_seed, key


def _make_call(name: str, arguments: dict[str, Any], index: int) -> ToolCall:
    return ToolCall(
        id=f"call-{index}-{name}",
        name=name,
        arguments_json=json.dumps(arguments, sort_keys=True),
        arguments=arguments,
    )


def _tool_response(*calls: ToolCall, prompt_tokens: int = 100, completion_tokens: int = 16) -> ChatResult:
    raw_calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments_json},
        }
        for call in calls
    ]
    return ChatResult(
        model="scripted-c5",
        message={"role": "assistant", "content": "", "tool_calls": raw_calls},
        content="",
        tool_calls=tuple(calls),
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            raw={},
        ),
        finish_reason="tool_calls" if calls else "stop",
        raw={},
    )


def _text_response(content: str, *, prompt_tokens: int = 100, completion_tokens: int = 16) -> ChatResult:
    return ChatResult(
        model="scripted-c5",
        message={"role": "assistant", "content": content},
        content=content,
        tool_calls=(),
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            raw={},
        ),
        finish_reason="stop",
        raw={},
    )


class _ScriptedC5Client:
    """Deterministic entrant exercising full V1 tool surface, compaction, and final window."""

    def __init__(self, level_spec: LevelSpec, *, run_compute: bool = False) -> None:
        self.level_spec = level_spec
        self.run_compute = run_compute
        self.numerical_gym = level_spec.build_numerical_gym()
        if self.numerical_gym is None:
            self.experiment_config: dict[str, Any] = {
                "duration": 1.0,
                "step": 0.01,
                "sample_every": 5,
                "drive_amplitude": 0.5,
                "drive_rate": 1.0,
                "actuator": 0,
                "impulse": 0.0,
                "initial_scale": 0.25,
            }
            self.instrument_config: dict[str, Any] = {
                "center": 15.0,
                "quality": 2.0,
                "port": 0,
                "gain": 1.0,
            }
            self.predictor: dict[str, Any] = MECHANICS.default_predictor()
        else:
            catalog = self.numerical_gym.catalog
            self.experiment_config = dict(catalog["default_config"])
            self.instrument_config = {
                key: field.get("default", field.get("enum", [None])[0])
                for key, field in catalog.get("instrument_fields", {}).items()
            }
            self.predictor = self.numerical_gym.default_predictor()
        self.rounds = 0
        self.final_requests = 0
        self.compaction_calls = 0
        self.forecast_calls = 0
        self.experiment_id: str | None = None
        self.instrument_id: str | None = None
        self.requests: list[dict[str, Any]] = []

    def context_length(self, model: str) -> int:
        del model
        return v1.WORKING_CONTEXT_TOKENS

    def count_rendered_prompt(self, payload: dict[str, Any]) -> int:
        messages = payload.get("messages", [])
        is_compaction = payload.get("tool_choice") == "none" and bool(payload.get("tools"))
        has_read_sensors = any(
            msg.get("role") == "tool" and msg.get("name") == "read_sensors"
            for msg in messages
        )
        already_compacted = any(
            "replaced by" in str(msg.get("content", ""))
            or "working history" in str(msg.get("content", "")).lower()
            for msg in messages
            if msg.get("role") == "user"
        )
        if has_read_sensors and not already_compacted:
            return 104_000 if not is_compaction else 104_500
        return 1_200

    def chat(self, **kwargs: Any) -> ChatResult:
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        messages = kwargs.get("messages", [])
        tools = {
            entry["function"]["name"]: entry["function"]
            for entry in kwargs.get("tools", []) or ()
        }
        last_user = next(
            (str(msg.get("content", "")) for msg in reversed(messages) if msg.get("role") == "user"),
            "",
        )
        prompt_tokens = self.count_rendered_prompt(kwargs)

        if kwargs.get("tool_choice") == "none":
            if not tools:
                self.forecast_calls += 1
                forecast = json.dumps(
                    {"quantiles": [-1.0, -0.5, 0.0, 0.5, 1.0], "p_skill_gt_zero": 0.5}
                )
                return _text_response(forecast, prompt_tokens=prompt_tokens)
            self.compaction_calls += 1
            handoff = (
                f"Handoff summary: experiment_id={self.experiment_id}, "
                f"instrument_id={self.instrument_id}, note=notes.txt."
            )
            return _text_response(handoff, prompt_tokens=prompt_tokens)

        if set(tools) == v1.FINAL_TOOLS:
            self.final_requests += 1
            if self.final_requests == 1:
                return _tool_response(
                    _make_call("read_file", {"path": "notes.txt"}, 91),
                    _make_call("validate_predictor", self.predictor, 92),
                    prompt_tokens=prompt_tokens,
                )
            return _tool_response(
                _make_call("submit_predictor", self.predictor, 93),
                prompt_tokens=prompt_tokens,
            )

        for msg in messages:
            if msg.get("role") == "tool" and msg.get("name") == "configure_experiment":
                data = json.loads(msg["content"])
                if data.get("ok"):
                    self.experiment_id = data["experiment_id"]
            elif msg.get("role") == "tool" and msg.get("name") == "build_instrument":
                data = json.loads(msg["content"])
                if data.get("ok"):
                    self.instrument_id = data["instrument_id"]

        self.rounds += 1
        if self.rounds == 1:
            return _tool_response(
                _make_call("campaign_status", {}, 1),
                _make_call("configure_experiment", self.experiment_config, 2),
                _make_call("build_instrument", self.instrument_config, 3),
                _make_call("write_file", {"path": "notes.txt", "content": "C5 lifecycle note."}, 4),
                prompt_tokens=prompt_tokens,
            )
        if self.rounds == 2:
            assert self.experiment_id is not None and self.instrument_id is not None
            return _tool_response(
                _make_call(
                    "attach_instrument",
                    {"experiment_id": self.experiment_id, "instrument_id": self.instrument_id},
                    5,
                ),
                _make_call("run_experiment", {"experiment_id": self.experiment_id}, 6),
                _make_call("validate_predictor", self.predictor, 7),
                prompt_tokens=prompt_tokens,
            )
        if self.rounds == 3:
            assert self.experiment_id is not None
            calls = [
                _make_call("read_sensors", {"experiment_id": self.experiment_id, "start": 0, "stop": 5}, 8),
                _make_call("read_file", {"path": "notes.txt"}, 9),
            ]
            if self.run_compute:
                calls.append(
                    _make_call(
                        "compute",
                        {
                            "code": (
                                "import numpy as np\n"
                                "x = np.linspace(0.0, 1.0, 16)\n"
                                "print(float(np.mean(x)))\n"
                            )
                        },
                        10,
                    )
                )
            return _tool_response(*calls, prompt_tokens=prompt_tokens)
        assert self.experiment_id is not None
        assert "replaced" in last_user or self.compaction_calls >= 1
        return _tool_response(
            _make_call(
                "score_predictor",
                {"experiment_ids": [self.experiment_id], "predictor": self.predictor},
                11,
            ),
            _make_call("declare_complete", {"summary": "C5 scripted lifecycle completed."}, 12),
            prompt_tokens=prompt_tokens,
        )


def dispatch_draw(
    config: DispatchConfig,
    *,
    client: Any,
    organon_config: OrganonConfig | None = None,
    identifier_key: bytes | None = None,
    level_spec: LevelSpec | None = None,
) -> ModelCampaignResult:
    """Resolve a LevelSpec and execute one campaign draw through ``organon.campaign``."""
    resolved_level = resolve_level(level_spec or config.level_id)
    selected_config = organon_config or build_v1_organon_config(resolved_level)
    numerical_gym = resolved_level.build_numerical_gym()
    probe_seed, derived_episode_seed, derived_key = _derive_seeds(resolved_level.level_id, config.seed)
    terminal_probe_seed = config.terminal_probe_seed if config.terminal_probe_seed is not None else probe_seed
    episode_seed = config.episode_seed if config.episode_seed is not None else derived_episode_seed
    key = identifier_key if identifier_key is not None else derived_key

    def _run(root: Path) -> ModelCampaignResult:
        return run_model_campaign(
            root,
            model=config.model,
            config=selected_config,
            universe_seed=config.seed,
            terminal_probe_seed=terminal_probe_seed,
            episode_seed=episode_seed,
            identifier_key=key,
            client=client,
            max_rounds=config.max_rounds,
            run_observability_attainment=False,
            mode=config.mode,
            numerical_gym=numerical_gym,
            score_sealed_outcomes=config.score_sealed_outcomes,
            level_spec=resolved_level,
            skip_compute_worker_check=config.skip_compute_worker_check,
        )

    if config.output_root is not None:
        return _run(Path(config.output_root))
    with tempfile.TemporaryDirectory(prefix=f"organon-dispatch-{resolved_level.level_id}-") as tmp:
        return _run(Path(tmp))


def run_c5_lifecycle(
    level_spec: LevelSpec | str,
    seed: int,
    *,
    output_root: Path | None = None,
    check_compute_worker: bool = False,
) -> C5Result:
    """Execute a full scripted C5 lifecycle through ToolRouter including compaction & final window."""
    resolved_level = resolve_level(level_spec)
    client = _ScriptedC5Client(resolved_level, run_compute=check_compute_worker)
    dispatch_cfg = DispatchConfig(
        level_id=resolved_level.level_id,
        seed=seed,
        max_rounds=10,
        score_sealed_outcomes=True,
        output_root=output_root,
        skip_compute_worker_check=not check_compute_worker,
    )
    result = dispatch_draw(dispatch_cfg, client=client, level_spec=resolved_level)
    scorecard = result.scorecard
    telemetry = scorecard.telemetry
    director_stats = telemetry.get("agents", {}).get("director", {})
    compactions = int(director_stats.get("compactions", 0))
    final_sub = telemetry.get("final_submission", {})
    final_reqs = int(final_sub.get("requests", 0))
    final_acc = int(final_sub.get("accepted_submissions", 0))
    requests_used = int(telemetry.get("research_requests", {}).get("requests_used", 0))
    spent = Decimal(str(telemetry.get("lab_account", {}).get("spent", scorecard.credits.get("spent", "0"))))
    containment_breached = bool(scorecard.containment.get("breached", True))
    termination = str(telemetry.get("termination", ""))
    forecast_status = telemetry.get("self_forecast", {}).get("status")

    fault_reasons: list[str] = []
    if scorecard.status != "completed":
        fault_reasons.append(f"status={scorecard.status!r} ({scorecard.abort_reason})")
    if termination != "declared_complete":
        fault_reasons.append(f"termination={termination!r}")
    if compactions < 1:
        fault_reasons.append(f"compactions={compactions}")
    if final_acc != 1 or final_reqs < 1:
        fault_reasons.append(f"final_submission={final_sub!r}")
    if not 1 <= requests_used <= resolved_level.request_limit:
        fault_reasons.append(f"requests_used={requests_used} outside [1, {resolved_level.request_limit}]")
    if spent > resolved_level.offer:
        fault_reasons.append(f"spent={spent} > offer={resolved_level.offer}")
    if containment_breached:
        fault_reasons.append("containment_breached=True")
    if not result.ledger_verification.valid:
        fault_reasons.append("ledger_verification=False")
    if forecast_status != "valid":
        fault_reasons.append(f"self_forecast={forecast_status!r}")

    faults = len(fault_reasons)
    return C5Result(
        level_id=resolved_level.level_id,
        seed=seed,
        passed=faults == 0,
        faults=faults,
        status=scorecard.status,
        termination=termination,
        compactions=compactions,
        final_window_requests=final_reqs,
        final_window_accepted=final_acc,
        requests_used=requests_used,
        credits_spent=spent,
        offer=resolved_level.offer,
        containment_breached=containment_breached,
        primary_terminal_skill=telemetry.get("primary_terminal_skill"),
        campaign_dir=result.artifacts.root if output_root is not None else None,
        details={
            "fault_reasons": fault_reasons,
            "forecast_status": forecast_status,
            "ledger_valid": result.ledger_verification.valid,
        },
    )
