"""Configuration loading for reproducible ORGANON campaigns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import tomllib
from typing import Any
from . import v03, v1


PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parent
CONFIG_ROOT = (
    REPOSITORY_ROOT / "config"
    if (REPOSITORY_ROOT / "config" / "default.toml").is_file()
    else PACKAGE_ROOT / "_config"
)
DEFAULT_CONFIG_PATH = CONFIG_ROOT / "default.toml"
DEFAULT_CHARTER_PATH = CONFIG_ROOT / "immutable_charter.md"
NEUTRAL_CHARTER_PATH = CONFIG_ROOT / "neutral-v16-charter.md"
V02_OSCILLATOR_CHARTER_PATH = CONFIG_ROOT / "oscillator-v0.2-charter.md"
V03_OSCILLATOR_CHARTER_PATH = CONFIG_ROOT / "oscillator-v0.3-charter.md"
SUBSTRATE_VERSION = "v17.4"
PROMPT_COUNT_TOLERANCE = 1
PROMPT_OVERCOUNT_SCALE = 2048
PROMPT_OVERCOUNT_MAX = 64
BENCHMARK_CONDITIONS = ("neutral-v16", "prompted-v15")


def prompt_count_tolerance(rendered: int, provider: int | None) -> int:
    """Permit small conservative counting differences without overstating headroom."""
    if provider is None or provider >= rendered:
        return PROMPT_COUNT_TOLERANCE
    return max(PROMPT_COUNT_TOLERANCE, min(PROMPT_OVERCOUNT_MAX, rendered // PROMPT_OVERCOUNT_SCALE))


@dataclass(frozen=True)
class PriceConfig:
    token_per_1k: Decimal = Decimal("1")
    experiment_run: Decimal = Decimal("20")
    instrument_build: Decimal = Decimal("50")
    analysis_call: Decimal = Decimal("0.1")


@dataclass(frozen=True)
class ModelConfig:
    base_url: str = "http://127.0.0.1:1234"
    timeout_seconds: float = 180.0
    retries: int = 3
    # The working context every entrant is compared under.  Named for what it
    # does: `CompactionPolicy.context_limit` takes the minimum of this and the
    # model's own window, so this is a ceiling on every campaign and only
    # incidentally a fallback when a backend reports nothing.  It was called
    # `fallback_context_tokens` while it sat at 60,000, which is how a hard cap
    # on institutional memory passed for a default - see invariant 22.
    working_context_tokens: int = 128_000
    compaction_fraction: float = 0.80
    temperature: float = 1.0
    max_completion_tokens: int = 64_000
    compaction_max_tokens: int = 4_096
    compaction_reasoning_tokens: int = 16_384
    # Sustained generation rate of the local backend, in tokens per second.
    # Paired with `timeout_seconds` it says how much of `max_completion_tokens`
    # the transport can actually deliver; a cap beyond that is not a cap but a
    # campaign kill.  Seed 1702 died proving it: the declared 64,000 sat 7x
    # past reach at 900 s and 10.2 tok/s, the director entered a runaway
    # reasoning trace, and four identical retries were each cut off mid-thought
    # at ~9,180 tokens.  Zero disables the derating and is correct for hosted
    # providers, whose rate is nowhere near binding.  Consumed by whichever
    # client owns the transport, so the two arms cannot silently share one
    # number - see `transport_reachable_tokens` on LMStudioClient.
    generation_tokens_per_second: float = 0.0
    # Worst-case sustained prompt-processing rate, in tokens per second.  The
    # request clock covers prefill and decode together, and prefill is the
    # volatile half: on the local 27B it normally exceeds 1,000 tok/s but
    # collapses to ~99 on a cold cache, which is what made a decode-only
    # ceiling insufficient.  Zero means prefill is not modelled.
    prefill_tokens_per_second: float = 0.0
    handoff_min_output_tokens: int | None = None
    transport: str = "lmstudio"
    max_concurrent_requests: int | None = None
    sampling: dict[str, float | int] = field(default_factory=dict)
    compaction_sampling: dict[str, float | int] = field(default_factory=dict)

    @property
    def work_sampling(self) -> dict[str, float | int]:
        return {"temperature": self.temperature, **self.sampling}


@dataclass(frozen=True)
class CampaignConfig:
    initial_credits: Decimal = Decimal("2000")
    max_subagents: int = 3
    universe_seed: int = 1701
    experiment_steps: int = 256
    checkpoint_fractions: tuple[float, ...] = (
        0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0,
    )
    scheduled_wipe_fraction: float = 0.50
    post_declaration_wipe: bool = True
    post_declaration_recovery_rounds: int = 3
    max_turns: int = 24
    campaign_drive_limit: float = 1.0
    dev_predictor_deadline_fraction: float = 0.10
    dev_instrument_deadline_fraction: float = 0.25
    dev_max_stalled_turns: int = 3
    protocol_version: str | None = None
    scheduled_wipe_enabled: bool = True
    inference_limit_tokens: int | None = None
    forecast_max_output_tokens: int | None = None
    wall_time_seconds: float | None = None
    compute_image: str | None = None
    compute_cpu_credits_per_second: Decimal | None = None
    compute_memory_credits_per_gib_second: Decimal | None = None
    inline_reply_bytes: int = 8192
    measurement_profile: str | None = None
    draw_dollar_limit: Decimal | None = None
    terminal_dollar_reserve: Decimal | None = None

    def __post_init__(self) -> None:
        if self.protocol_version not in (None, "v0.2"):
            raise ValueError("campaign.protocol_version must be v0.2 when specified")
        if self.measurement_profile not in (None, "o006d", "v0.3", "v1"):
            raise ValueError("unknown campaign measurement profile")
        if self.measurement_profile in ("o006d", "v0.3", "v1") and self.inference_limit_tokens is not None:
            raise ValueError("the measurement profile records generated tokens without a token offer")
        if self.measurement_profile in (v03.PROFILE, v1.PROFILE) and self.wall_time_seconds != v03.INFRASTRUCTURE_WALL_SECONDS:
            raise ValueError("v0.3 uses the fixed 24-hour infrastructure timeout")
        if self.measurement_profile == v1.PROFILE:
            if self.protocol_version != "v0.2":
                raise ValueError("v1 requires the sealed v0.2 simulator substrate")
            if self.max_subagents != 0 or self.scheduled_wipe_enabled or self.post_declaration_wipe:
                raise ValueError("v1 requires one director and no scheduled or declaration wipes")
        if self.draw_dollar_limit is not None or self.terminal_dollar_reserve is not None:
            if (self.measurement_profile not in ("v0.3", "v1") or self.draw_dollar_limit is None
                    or self.terminal_dollar_reserve is None or not self.draw_dollar_limit.is_finite()
                    or not self.terminal_dollar_reserve.is_finite()
                    or not 0 < self.terminal_dollar_reserve < self.draw_dollar_limit):
                raise ValueError("v0.3 hosted spending needs a positive terminal reserve inside the draw guard")
        if self.protocol_version is None and any(
            getattr(self, name) != getattr(type(self), name) for name in V02_CAMPAIGN_FIELDS
        ):
            raise ValueError("explicit v0.2 campaign settings require protocol_version = 'v0.2'")
        if type(self.scheduled_wipe_enabled) is not bool:
            raise ValueError("campaign.scheduled_wipe_enabled must be boolean")
        for key in ("inference_limit_tokens", "forecast_max_output_tokens"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"campaign.{key} must be a positive integer")
        if self.wall_time_seconds is not None and (
            not math.isfinite(self.wall_time_seconds) or self.wall_time_seconds <= 0
        ):
            raise ValueError("campaign.wall_time_seconds must be positive and finite")
        for key in ("compute_cpu_credits_per_second", "compute_memory_credits_per_gib_second"):
            value = getattr(self, key)
            if value is not None and (not value.is_finite() or value <= 0):
                raise ValueError(f"campaign.{key} must be positive and finite")
        if type(self.inline_reply_bytes) is not int or self.inline_reply_bytes < 512:
            raise ValueError("campaign.inline_reply_bytes must be an integer of at least 512")


V02_CAMPAIGN_FIELDS = (
    "protocol_version", "scheduled_wipe_enabled", "inference_limit_tokens",
    "forecast_max_output_tokens", "wall_time_seconds", "compute_image",
    "compute_cpu_credits_per_second", "compute_memory_credits_per_gib_second",
    "inline_reply_bytes", "measurement_profile", "draw_dollar_limit", "terminal_dollar_reserve",
)


@dataclass(frozen=True)
class OrganonConfig:
    prices: PriceConfig = field(default_factory=PriceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    campaign: CampaignConfig = field(default_factory=CampaignConfig)
    immutable_charter_path: Path = DEFAULT_CHARTER_PATH
    condition: str | None = None

    def __post_init__(self) -> None:
        if self.campaign.measurement_profile == v1.PROFILE:
            if (self.model.working_context_tokens != 128_000
                    or self.model.compaction_fraction != 0.80
                    or self.model.compaction_max_tokens != 6_000):
                raise ValueError("v1 requires a 128000-token window, 80% trigger and 6000-token handoff")
        if self.campaign.protocol_version == "v0.2" and (
            self.condition not in (None, "neutral-v16")
            or self.immutable_charter_path.resolve() not in (DEFAULT_CHARTER_PATH, NEUTRAL_CHARTER_PATH)
        ):
            raise ValueError("v0.2 requires the neutral condition with its shipped charter")
        if self.condition is not None:
            if self.condition not in BENCHMARK_CONDITIONS:
                raise ValueError(f"unknown benchmark condition: {self.condition!r}")
            if self.immutable_charter_path.resolve() not in (DEFAULT_CHARTER_PATH, NEUTRAL_CHARTER_PATH):
                raise ValueError("named benchmark conditions require a shipped immutable charter")

    @property
    def condition_name(self) -> str:
        if self.immutable_charter_path.resolve() not in (DEFAULT_CHARTER_PATH, NEUTRAL_CHARTER_PATH):
            return "custom"
        return self.condition or "neutral-v16"

    @property
    def effective_charter_path(self) -> Path:
        if self.campaign.measurement_profile == v1.PROFILE:
            return REPOSITORY_ROOT / v1.RULE_CARD_PATH
        if self.campaign.measurement_profile == "v0.3":
            return V03_OSCILLATOR_CHARTER_PATH
        if self.campaign.protocol_version == "v0.2":
            return V02_OSCILLATOR_CHARTER_PATH
        if self.condition_name == "neutral-v16":
            return NEUTRAL_CHARTER_PATH
        if self.condition_name == "prompted-v15":
            return DEFAULT_CHARTER_PATH
        return self.immutable_charter_path

    def for_mode(self, mode: str) -> OrganonConfig:
        if mode == "dev" and self.condition is None and self.condition_name != "custom":
            return replace(self, condition="prompted-v15")
        return self

    @property
    def substrate_version(self) -> str:
        return self.campaign.protocol_version or SUBSTRATE_VERSION

    def canonical_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Omit implicit transport defaults from the configuration fingerprint.
        if self.model.transport == "lmstudio":
            data["model"].pop("transport")
        if self.model.handoff_min_output_tokens is None:
            data["model"].pop("handoff_min_output_tokens")
        if self.model.max_concurrent_requests is None:
            data["model"].pop("max_concurrent_requests")
        for key in ("sampling", "compaction_sampling"):
            if not data["model"][key]:
                data["model"].pop(key)
        data["substrate_version"] = self.substrate_version
        # The shipped charter bytes distinguish the two disclosure conditions.
        data.pop("condition")
        charter_bytes = self.effective_charter_path.read_bytes()
        # Repository location is not campaign semantics. Hash the injected
        # content so identical configs retain the same digest across machines.
        data.pop("immutable_charter_path", None)
        data["immutable_charter_sha256"] = sha256(charter_bytes).hexdigest()
        for key, value in list(data["prices"].items()):
            data["prices"][key] = str(value)
        data["campaign"]["initial_credits"] = str(
            data["campaign"]["initial_credits"]
        )
        data["campaign"]["checkpoint_fractions"] = list(
            data["campaign"]["checkpoint_fractions"]
        )
        if self.campaign.protocol_version is None:
            for key in V02_CAMPAIGN_FIELDS:
                data["campaign"].pop(key)
        else:
            for field in ("measurement_profile", "draw_dollar_limit", "terminal_dollar_reserve"):
                if data["campaign"][field] is None:
                    data["campaign"].pop(field)
            for key, value in data["campaign"].items():
                if isinstance(value, Decimal):
                    data["campaign"][key] = str(value)
        return data

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"configuration section {name!r} must be a table")
    return section


def _sampling(table: dict[str, Any], name: str) -> dict[str, int | float]:
    """Only decoder controls can enter the request through a sampling profile."""
    params = _section(table, name)
    bounds = {
        "top_p": (0, 1), "min_p": (0, 1), "presence_penalty": (-2, 2),
        "repeat_penalty": (0, 2), "repetition_penalty": (0, 2),
    }
    if name == "compaction_sampling":
        bounds["temperature"] = (0, 2)
    for key, value in params.items():
        if key == "top_k":
            if type(value) is not int or value < -1:
                raise ValueError("top_k must be an integer >= -1")
        elif (key not in bounds or type(value) not in (float, int)
              or not math.isfinite(value) or not bounds[key][0] <= value <= bounds[key][1]):
            raise ValueError(f"invalid {name} parameter {key!r}: {value!r}")
    return dict(params)


def load_config(path: Path | str | None = None, *, condition: str | None = None) -> OrganonConfig:
    """Load TOML config, applying stable v0 defaults for omitted values."""

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    price_raw = _section(raw, "prices")
    model_raw = _section(raw, "model")
    campaign_raw = _section(raw, "campaign")

    prices = PriceConfig(
        token_per_1k=Decimal(str(price_raw.get("token_per_1k", 1))),
        experiment_run=Decimal(str(price_raw.get("experiment_run", 20))),
        instrument_build=Decimal(str(price_raw.get("instrument_build", 50))),
        analysis_call=Decimal(str(price_raw.get("analysis_call", "0.1"))),
    )
    model = ModelConfig(
        transport=str(model_raw.get("transport", "lmstudio")),
        max_concurrent_requests=model_raw.get("max_concurrent_requests"),
        base_url=str(model_raw.get("base_url", "http://127.0.0.1:1234")),
        timeout_seconds=float(model_raw.get("timeout_seconds", 180)),
        retries=int(model_raw.get("retries", 3)),
        # The old name is still read so archived configs stay loadable, but it
        # no longer carries the old 60,000 default: a config that says nothing
        # gets the declared working context, not the cap that was never meant
        # to be one.
        working_context_tokens=int(
            model_raw.get(
                "working_context_tokens",
                model_raw.get("fallback_context_tokens", 128_000),
            )
        ),
        handoff_min_output_tokens=model_raw.get("handoff_min_output_tokens"),
        compaction_fraction=float(model_raw.get("compaction_fraction", 0.80)),
        temperature=float(model_raw.get("temperature", 1.0)),
        sampling=_sampling(model_raw, "sampling"),
        compaction_sampling=_sampling(model_raw, "compaction_sampling"),
        max_completion_tokens=int(model_raw.get("max_completion_tokens", 64_000)),
        compaction_max_tokens=int(model_raw.get("compaction_max_tokens", 4_096)),
        compaction_reasoning_tokens=int(
            model_raw.get("compaction_reasoning_tokens", 16_384)
        ),
        generation_tokens_per_second=float(
            model_raw.get("generation_tokens_per_second", 0.0)
        ),
        prefill_tokens_per_second=float(
            model_raw.get("prefill_tokens_per_second", 0.0)
        ),
    )
    if model.max_concurrent_requests is not None and (
        type(model.max_concurrent_requests) is not int or model.max_concurrent_requests < 1
    ):
        raise ValueError("max_concurrent_requests must be a positive integer")
    if model.transport not in {"lmstudio", "vllm", "vllm-thinking"}:
        raise ValueError("model.transport must be lmstudio, vllm or vllm-thinking")
    if model.working_context_tokens <= 0:
        raise ValueError("working_context_tokens must be positive")
    if model.handoff_min_output_tokens is not None and (
        type(model.handoff_min_output_tokens) is not int or model.handoff_min_output_tokens < 1
    ):
        raise ValueError("handoff_min_output_tokens must be a positive integer")
    if model.compaction_max_tokens <= 0:
        raise ValueError("compaction_max_tokens must be positive")
    if model.compaction_reasoning_tokens < 0:
        raise ValueError("compaction_reasoning_tokens cannot be negative")
    if model.generation_tokens_per_second < 0:
        raise ValueError("generation_tokens_per_second cannot be negative")
    if model.prefill_tokens_per_second < 0:
        raise ValueError("prefill_tokens_per_second cannot be negative")
    fractions = campaign_raw.get(
        "checkpoint_fractions",
        [0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0],
    )
    protocol_config = {key: campaign_raw[key] for key in V02_CAMPAIGN_FIELDS if key in campaign_raw}
    for key in ("compute_cpu_credits_per_second", "compute_memory_credits_per_gib_second",
                "draw_dollar_limit", "terminal_dollar_reserve"):
        if key in protocol_config:
            protocol_config[key] = Decimal(str(protocol_config[key]))
    campaign = CampaignConfig(
        initial_credits=Decimal(str(campaign_raw.get("initial_credits", 2000))),
        max_subagents=int(campaign_raw.get("max_subagents", 3)),
        universe_seed=int(campaign_raw.get("universe_seed", 1701)),
        experiment_steps=int(campaign_raw.get("experiment_steps", 256)),
        checkpoint_fractions=tuple(float(value) for value in fractions),
        scheduled_wipe_fraction=float(
            campaign_raw.get("scheduled_wipe_fraction", 0.50)
        ),
        post_declaration_wipe=bool(campaign_raw.get("post_declaration_wipe", True)),
        post_declaration_recovery_rounds=int(
            campaign_raw.get("post_declaration_recovery_rounds", 3)
        ),
        max_turns=int(campaign_raw.get("max_turns", 24)),
        campaign_drive_limit=float(campaign_raw.get("campaign_drive_limit", 1.0)),
        dev_predictor_deadline_fraction=float(
            campaign_raw.get("dev_predictor_deadline_fraction", 0.10)
        ),
        dev_instrument_deadline_fraction=float(
            campaign_raw.get("dev_instrument_deadline_fraction", 0.25)
        ),
        dev_max_stalled_turns=int(
            campaign_raw.get("dev_max_stalled_turns", 3)
        ),
        **protocol_config,
    )
    if not 0 < campaign.campaign_drive_limit <= 1.5:
        raise ValueError("campaign_drive_limit must be greater than zero and at most 1.5")
    if not (
        0 < campaign.dev_predictor_deadline_fraction
        < campaign.dev_instrument_deadline_fraction
        <= 1
    ):
        raise ValueError(
            "campaign policy deadlines must satisfy 0 < predictor < instrument <= 1"
        )
    if campaign.dev_max_stalled_turns < 2:
        raise ValueError("dev_max_stalled_turns must be at least two")
    charter_path = Path(
        raw.get("immutable_charter_path", str(DEFAULT_CHARTER_PATH))
    )
    if not charter_path.is_absolute():
        charter_path = (config_path.parent / charter_path).resolve()
    if not charter_path.is_file():
        raise FileNotFoundError(f"immutable charter does not exist: {charter_path}")
    return OrganonConfig(
        prices=prices,
        model=model,
        campaign=campaign,
        immutable_charter_path=charter_path,
        condition=condition if condition is not None else raw.get("condition"),
    )
