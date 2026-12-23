"""OpenRouter client for ORGANON campaigns, with aggressive cost controls.

The class is a drop-in replacement for :class:`~organon.labos.lmstudio.LMStudioClient`:
it exposes ``discover_models``, ``first_chat_model``, ``context_length`` and
``chat`` with identical signatures and returns the same result dataclasses, so
``run_model_campaign`` and ``AgentRuntime`` need no provider-specific branches.

Four independent layers reduce spend, cheapest first:

1. **Local response cache** (``cache_dir``). A repeated request replays from disk
   at zero dollars while still charging the harness credit meter from the stored
   usage counters, so accounting is unchanged. Note that entrants now run at
   lab-recommended sampling rather than temperature 0, so a replay reproduces one
   sampled trajectory rather than re-deriving it; within a campaign this layer
   rarely fires anyway, because an append-only transcript makes every request
   unique. Layer 4 is what actually pays for itself here.
2. **In-flight deduplication.** Concurrent identical requests — common when
   sibling subagents share a freshly reinjected charter — collapse to one
   upstream call.
3. **OpenRouter response caching** (``X-OpenRouter-Cache``). Identical requests
   from the same API key return billed-at-zero for up to 24 hours.
4. **Provider prompt caching.** Cache breakpoints are placed on the longest
   stable message prefix for providers that require explicit ones, and sticky
   session routing keeps a conversation on the endpoint holding its cache.
   Cache reads bill at 0.1x-0.5x of input, which dominates savings on the long
   append-only transcripts ORGANON produces. Measured on DeepSeek V4 Flash with
   the full tool schema attached: 0% cached on the cold turn, 54% on the second,
   99.4% by the third, for a 3.9x drop in per-turn cost. The cache warms over the
   first two or three turns, so a short run pays close to list price and a long
   campaign pays close to the cache-read rate.

Nothing here changes agent-visible text. Cache breakpoints are transport
annotations on unmodified message content, so the measured substrate stays
identical across entrants (see ``MEASUREMENT_INVARIANTS.md``).
"""

from __future__ import annotations

import http.client
import json
import math
import os
import random
import socket
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from datetime import timezone
from email.utils import parsedate_to_datetime
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Event, RLock
from typing import Any, Callable, Iterator, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from .credits import CreditMeter
from .phase_spend import PhaseDispatchPaused, PhaseSpend, PhaseSpendError
from .lmstudio import (
    ChatResult,
    LMStudioClient,
    LMStudioError,
    LMStudioModel,
    LMStudioProtocolError,
    LMStudioUnavailable,
    ModelDiscoveryError,
    TokenUsage,
    TransportCeiling,
)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENVIRONMENT_VARIABLE = "OPENROUTER_API_KEY"

# The LM Studio suite pins a 60,000-token campaign ceiling so every entrant is
# compared on the same context budget. Hosted models advertise up to 2M tokens;
# without the same cap a single entrant could spend orders of magnitude more
# money for reasons unrelated to research skill.
DEFAULT_CONTEXT_CAP = 128_000
PRE_GENERATION_THROTTLE = "provider rejected HTTP 429 before generation"
PRE_GENERATION_TRANSIENT_402 = "router rejected transient HTTP 402 before generation"
TRANSIENT_402_BACKOFF_SECONDS: tuple[float, ...] = (5.0, 10.0, 20.0)
PRE_GENERATION_TRANSIENT_5XX = "upstream returned transient HTTP 5xx before generation"
TRANSIENT_5XX_BACKOFF_SECONDS: tuple[float, ...] = (5.0, 10.0, 20.0)


class OpenRouterError(LMStudioError):
    """Base class for OpenRouter integration failures."""


class OpenRouterHTTPError(OpenRouterError):
    def __init__(
        self,
        status: int,
        url: str,
        body: str = "",
        *,
        retry_after: float | None = None,
        generation_id: str | None = None,
    ) -> None:
        self.generation_id = generation_id
        self.status = status
        self.url = url
        self.body = body
        self.retry_after = retry_after
        super().__init__(f"OpenRouter returned HTTP {status} for {url}: {body[:300]}")


class OpenRouterProtocolError(OpenRouterError, LMStudioProtocolError):
    """Raised when a successful response has an invalid shape."""


class _PreGenerationRateLimit(OpenRouterError):
    """A verified zero-charge rejection that may be retried on the same route."""


class _PreGenerationTransient402(OpenRouterError):
    """A verified zero-charge transient HTTP 402 rejection eligible for bounded backoff."""


class _PreGenerationTransient5xx(OpenRouterError):
    """A verified zero-charge pre-generation HTTP 5xx rejection eligible for bounded backoff."""


class OpenRouterStreamInterrupted(OpenRouterProtocolError):
    """An accepted stream did not deliver one verifiable response."""

    def __init__(self, message: str, *, uncertain_receipt: bool = False) -> None:
        self.uncertain_receipt = uncertain_receipt
        self.verified_usage: OpenRouterUsage | None = None
        super().__init__(message)


class OpenRouterUnavailable(OpenRouterError, LMStudioUnavailable):
    """Raised after retryable transport failures are exhausted."""


class OpenRouterSpendLimitExceeded(OpenRouterError):
    """Raised before a request that would exceed the configured dollar ceiling."""


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def _price_per_million(pricing: Mapping[str, Any], key: str) -> float | None:
    raw = pricing.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    return value * 1_000_000.0


@dataclass(frozen=True)
class OpenRouterModel(LMStudioModel):
    """An OpenRouter catalogue entry, with prices normalised to USD/1M tokens."""

    prompt_usd_per_million: float | None = None
    completion_usd_per_million: float | None = None
    cache_read_usd_per_million: float | None = None
    cache_write_usd_per_million: float | None = None
    request_usd: float | None = None
    supported_parameters: tuple[str, ...] = ()
    canonical_slug: str | None = None

    @property
    def is_free(self) -> bool:
        # Unpriced entries such as the auto-router are unknown, not free.
        # Reporting them as free would recommend a model of unbounded cost.
        if (
            self.prompt_usd_per_million is None
            or self.completion_usd_per_million is None
        ):
            return False
        return (
            self.prompt_usd_per_million == 0.0
            and self.completion_usd_per_million == 0.0
        )

    @property
    def supports_tools(self) -> bool:
        return "tools" in self.supported_parameters

    @property
    def supports_seed(self) -> bool:
        return "seed" in self.supported_parameters

    def as_dict(self) -> dict[str, Any]:
        data = super().as_dict()
        data.update(
            {
                "canonical_slug": self.canonical_slug,
                "prompt_usd_per_million": self.prompt_usd_per_million,
                "completion_usd_per_million": self.completion_usd_per_million,
                "cache_read_usd_per_million": self.cache_read_usd_per_million,
                "cache_write_usd_per_million": self.cache_write_usd_per_million,
                "request_usd": self.request_usd,
                "supported_parameters": list(self.supported_parameters),
                "is_free": self.is_free,
                "supports_tools": self.supports_tools,
            }
        )
        return data


@dataclass(frozen=True)
class OpenRouterUsage(TokenUsage):
    """Token counters plus the cache and dollar detail OpenRouter reports."""

    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    upstream_cost_usd: float = 0.0

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        allow_reasoning_gt_completion: bool = False,
    ) -> "OpenRouterUsage":
        try:
            base = TokenUsage.from_payload(payload)
        except LMStudioProtocolError as exc:
            if (
                allow_reasoning_gt_completion
                and "reasoning_tokens exceeds completion_tokens" in str(exc)
            ):
                patched = dict(payload)
                raw_comp = patched.get("completion_tokens_details")
                if isinstance(raw_comp, Mapping):
                    patched["completion_tokens_details"] = {
                        k: v for k, v in raw_comp.items() if k != "reasoning_tokens"
                    }
                patched.pop("reasoning_tokens", None)
                try:
                    base_no_r = TokenUsage.from_payload(patched)
                except LMStudioProtocolError as exc2:
                    raise OpenRouterProtocolError(str(exc2)) from exc2
                raw_r = (
                    raw_comp.get("reasoning_tokens")
                    if isinstance(raw_comp, Mapping) and "reasoning_tokens" in raw_comp
                    else payload.get("reasoning_tokens")
                )
                base = TokenUsage(
                    base_no_r.prompt_tokens,
                    base_no_r.completion_tokens,
                    base_no_r.total_tokens,
                    dict(payload),
                    _non_negative_int(raw_r),
                )
            else:
                raise OpenRouterProtocolError(str(exc)) from exc
        prompt_details = payload.get("prompt_tokens_details")
        prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
        cost_details = payload.get("cost_details")
        cost_details = cost_details if isinstance(cost_details, dict) else {}
        return cls(
            base.prompt_tokens,
            base.completion_tokens,
            base.total_tokens,
            dict(payload),
            cached_tokens=_non_negative_int(prompt_details.get("cached_tokens")),
            cache_write_tokens=_non_negative_int(
                prompt_details.get("cache_write_tokens")
            ),
            reasoning_tokens=base.reasoning_tokens,
            cost_usd=_non_negative_float(payload.get("cost")),
            upstream_cost_usd=_non_negative_float(
                cost_details.get("upstream_inference_cost")
            ),
        )

    @property
    def uncached_prompt_tokens(self) -> int:
        return max((self.prompt_tokens or 0) - self.cached_tokens, 0)


@dataclass(frozen=True)
class OpenRouterChatResult(ChatResult):
    """A chat result annotated with provider, cache origin, and dollar cost."""

    provider: str | None = None
    cost_usd: float = 0.0
    cache_origin: str = "upstream"
    response_cache_status: str | None = None
    native_finish_reason: str | None = None
    latency_seconds: float = 0.0
    batched: bool = False

    @property
    def billed(self) -> bool:
        return self.cache_origin == "upstream"


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _non_negative_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0.0
    return float(value)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


# --------------------------------------------------------------------------- #
# Prompt-cache policy
# --------------------------------------------------------------------------- #

# Providers that cache automatically. Adding breakpoints for them is at best a
# no-op and at worst a rejected parameter, so they are left alone.
IMPLICIT_CACHE_FAMILIES = frozenset(
    {"deepseek", "x-ai", "groq", "moonshotai", "z-ai", "inflection", "perplexity"}
)

# Providers whose caches are only populated at explicit breakpoints.
ANTHROPIC_STYLE_FAMILIES = frozenset({"anthropic", "qwen", "google"})
OPENAI_STYLE_FAMILIES = frozenset({"openai"})

# Minimum cacheable prefix length. Marking a shorter prefix is silently ignored
# upstream, and on some providers still costs a cache-write multiplier, so the
# breakpoint is withheld until the prefix is provably large enough.
_MINIMUM_CACHEABLE_TOKENS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("haiku-3.5", "haiku-3-5"), 2_048),
    (("sonnet", "opus-4", "opus-4.1"), 1_024),
    (("opus", "haiku"), 4_096),
    (("gemini", "gemma"), 4_096),
    (("flash",), 1_024),
)
_DEFAULT_MINIMUM_CACHEABLE_TOKENS = 1_024

# Anthropic accepts at most four cache breakpoints per request.
_MAX_BREAKPOINTS = 4


@dataclass(frozen=True)
class CachePolicy:
    """How aggressively to annotate requests for provider prompt caching."""

    enabled: bool = True
    ttl: str | None = None
    max_breakpoints: int = 2
    minimum_tokens_override: int | None = None
    anchor_capacity: int = 512
    anchor_ttl_seconds: float | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.max_breakpoints <= _MAX_BREAKPOINTS:
            raise ValueError(f"max_breakpoints must be in 1..{_MAX_BREAKPOINTS}")
        if self.ttl is not None and self.ttl not in {"5m", "1h"}:
            raise ValueError("cache ttl must be None, '5m', or '1h'")
        if self.anchor_capacity <= 0:
            raise ValueError("anchor capacity must be positive")
        if self.anchor_ttl_seconds is not None and self.anchor_ttl_seconds <= 0:
            raise ValueError("anchor ttl must be positive when set")

    @property
    def effective_anchor_ttl_seconds(self) -> float:
        """How long a written breakpoint is assumed to stay warm upstream.

        Defaults to the provider's own cache lifetime, so the client never
        re-marks a prefix that has already expired and would silently cost a
        fresh cache write.
        """

        if self.anchor_ttl_seconds is not None:
            return self.anchor_ttl_seconds
        return 3_600.0 if self.ttl == "1h" else 300.0


def cache_family(model_id: str) -> str:
    """Return the OpenRouter author prefix that decides caching behaviour."""

    author, _, _ = model_id.partition("/")
    return author.lower()


def minimum_cacheable_tokens(model_id: str, policy: CachePolicy) -> int:
    if policy.minimum_tokens_override is not None:
        return policy.minimum_tokens_override
    lowered = model_id.lower()
    for needles, minimum in _MINIMUM_CACHEABLE_TOKENS:
        if any(needle in lowered for needle in needles):
            return minimum
    return _DEFAULT_MINIMUM_CACHEABLE_TOKENS


def _estimate_tokens(text: str) -> int:
    # Four bytes per token is the conventional English approximation. It is used
    # only to decide whether a prefix clears a provider minimum; every credit
    # charge still comes from the returned usage counters.
    return len(text.encode("utf-8")) // 4


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(parts)
    if content is None and message.get("tool_calls"):
        return json.dumps(message["tool_calls"], sort_keys=True)
    return ""


def _is_markable(message: Mapping[str, Any]) -> bool:
    """A breakpoint must land on a block that actually carries text."""

    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            and part["text"].strip()
            for part in content
        )
    return False


class _AnchorRegistry:
    """Prefix hashes already written to a provider cache.

    Keyed by the hash of the serialized message prefix rather than by any agent
    or session identity, so two agents that share a reinjected charter are
    recognised as sharing a cached prefix — which upstream they genuinely do.
    """

    def __init__(self, *, capacity: int, ttl_seconds: float, clock=time.monotonic):
        self._entries: "OrderedDict[str, float]" = OrderedDict()
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = RLock()

    def contains(self, digest: str) -> bool:
        now = self._clock()
        with self._lock:
            stamped = self._entries.get(digest)
            if stamped is None:
                return False
            if now - stamped > self._ttl:
                del self._entries[digest]
                return False
            self._entries.move_to_end(digest)
            return True

    def add(self, digest: str) -> None:
        now = self._clock()
        with self._lock:
            self._entries[digest] = now
            self._entries.move_to_end(digest)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)


def _prefix_digests(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Rolling digest of ``messages[:i + 1]`` for every index ``i``."""

    digests: list[str] = []
    running = sha256()
    for message in messages:
        running.update(
            json.dumps(message, sort_keys=True, separators=(",", ":"), default=str).encode(
                "utf-8"
            )
        )
        digests.append(running.hexdigest())
    return digests


def _leading_system_block_end(messages: Sequence[Mapping[str, Any]]) -> int | None:
    end: int | None = None
    for index, message in enumerate(messages):
        if str(message.get("role", "")) not in {"system", "developer"}:
            break
        if _is_markable(message):
            end = index
    return end


def _mark_message(
    message: Mapping[str, Any], marker_key: str, marker_value: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach a cache marker to a message's final text block.

    A plain string body is promoted to a single-element content array. The text
    is copied verbatim, so the tokens the model sees are unchanged.
    """

    updated = dict(message)
    content = updated.get("content")
    if isinstance(content, str):
        updated["content"] = [
            {"type": "text", "text": content, marker_key: dict(marker_value)}
        ]
        return updated
    parts = [dict(part) if isinstance(part, dict) else part for part in content]
    for index in range(len(parts) - 1, -1, -1):
        part = parts[index]
        if isinstance(part, dict) and part.get("type") == "text":
            part[marker_key] = dict(marker_value)
            break
    updated["content"] = parts
    return updated


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OpenRouterSettings:
    """Reproducible OpenRouter transport settings.

    Deliberately separate from :class:`~organon.config.OrganonConfig` so that
    adding a provider does not perturb ``config.digest`` and therefore does not
    invalidate comparison with campaigns already recorded under LM Studio. The
    settings are hashed independently and recorded in the run report.
    """

    base_url: str = DEFAULT_BASE_URL
    default_model: str | None = None
    context_cap: int | None = DEFAULT_CONTEXT_CAP
    timeout_seconds: float = 180.0
    generation_tokens_per_second: float = 0.0
    prefill_tokens_per_second: float = 0.0
    retries: int = 3
    backoff_seconds: float = 1.0
    fallback_context_tokens: int = 128_000

    prompt_cache: bool = True
    prompt_cache_ttl: str | None = None
    prompt_cache_breakpoints: int = 2

    response_cache: bool = True
    response_cache_ttl_seconds: int = 86_400

    local_cache_dir: str | None = None

    sticky_sessions: bool = True
    # Sending `seed` is not free: combined with require_parameters it removes
    # every endpoint that does not implement it, which on V4 Flash is 22 of 27
    # and includes DeepSeek's own. ORGANON runs at the sampling settings each
    # lab recommends and has already forfeited bit-reproducibility, so the seed
    # buys nothing it can spend an endpoint on. Enable it only for a campaign
    # that is genuinely trying to reproduce a trajectory.
    sampling_seed: bool = False
    # Apply the selected effort consistently to work, handoffs and the forecast.
    # 'provider' leaves the reasoning decision to the endpoint on every call.
    reasoning_effort: str | None = None
    require_parameters: bool = True
    allow_fallbacks: bool = True
    provider_order: tuple[str, ...] = ()
    provider_only: tuple[str, ...] = ()
    provider_ignore: tuple[str, ...] = ()
    provider_sort: str | None = None
    max_price_prompt: float | None = None
    max_price_completion: float | None = None
    data_collection: str | None = None

    max_spend_usd: float | None = None
    phase_spend_policy: str | None = None

    app_url: str | None = None
    app_title: str = "ORGANON benchmark"

    # Enable streaming on the journaled phase path. This is the socket's
    # inactivity bound. The ordinary request timeout still bounds the stream.
    stream_liveness_seconds: float | None = None
    stream_rate_limit_retries: int = 0
    prompt_based_reservation: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "OpenRouterSettings":
        def text(key: str, default: Any = None) -> Any:
            value = raw.get(key, default)
            return None if value is None else str(value)

        def tuple_of(key: str) -> tuple[str, ...]:
            value = raw.get(key, ())
            if isinstance(value, str):
                return (value,)
            if not isinstance(value, (list, tuple)):
                return ()
            return tuple(str(item) for item in value)

        def optional_float(key: str) -> float | None:
            value = raw.get(key)
            return None if value is None else float(value)

        context_cap = raw.get("context_cap", DEFAULT_CONTEXT_CAP)
        return cls(
            base_url=str(raw.get("base_url", DEFAULT_BASE_URL)),
            default_model=text("default_model"),
            context_cap=None if context_cap in (None, 0) else int(context_cap),
            timeout_seconds=float(raw.get("timeout_seconds", 180.0)),
            generation_tokens_per_second=float(raw.get("generation_tokens_per_second", 0.0)),
            prefill_tokens_per_second=float(raw.get("prefill_tokens_per_second", 0.0)),
            retries=int(raw.get("retries", 3)),
            backoff_seconds=float(raw.get("backoff_seconds", 1.0)),
            fallback_context_tokens=int(raw.get("fallback_context_tokens", 128_000)),
            prompt_cache=bool(raw.get("prompt_cache", True)),
            prompt_cache_ttl=text("prompt_cache_ttl"),
            prompt_cache_breakpoints=int(raw.get("prompt_cache_breakpoints", 2)),
            response_cache=bool(raw.get("response_cache", True)),
            response_cache_ttl_seconds=int(
                raw.get("response_cache_ttl_seconds", 86_400)
            ),
            local_cache_dir=text("local_cache_dir"),
            sticky_sessions=bool(raw.get("sticky_sessions", True)),
            sampling_seed=bool(raw.get("sampling_seed", False)),
            reasoning_effort=text("reasoning_effort"),
            require_parameters=bool(raw.get("require_parameters", True)),
            allow_fallbacks=bool(raw.get("allow_fallbacks", True)),
            provider_order=tuple_of("provider_order"),
            provider_only=tuple_of("provider_only"),
            provider_ignore=tuple_of("provider_ignore"),
            provider_sort=text("provider_sort"),
            max_price_prompt=optional_float("max_price_prompt"),
            max_price_completion=optional_float("max_price_completion"),
            data_collection=text("data_collection"),
            max_spend_usd=optional_float("max_spend_usd"),
            phase_spend_policy=text("phase_spend_policy"),
            app_url=text("app_url"),
            app_title=str(raw.get("app_title", "ORGANON benchmark")),
            stream_liveness_seconds=optional_float("stream_liveness_seconds"),
            stream_rate_limit_retries=int(raw.get("stream_rate_limit_retries", 0)),
            prompt_based_reservation=bool(raw.get("prompt_based_reservation", False)),
        )

    @classmethod
    def from_config_file(cls, path: Path | str | None) -> "OpenRouterSettings":
        """Read the optional ``[openrouter]`` table from an ORGANON TOML config."""

        if path is None:
            return cls()
        config_path = Path(path)
        if not config_path.is_file():
            return cls()
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        section = raw.get("openrouter", {})
        if not isinstance(section, dict):
            raise ValueError("configuration section 'openrouter' must be a table")
        if section.get("phase_spend_policy"):
            section["phase_spend_policy"] = str(
                (config_path.parent / section["phase_spend_policy"]).resolve()
            )
        return cls.from_mapping(section)

    def canonical_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in {"generation_tokens_per_second", "prefill_tokens_per_second", "stream_rate_limit_retries"} and value == 0:
                continue  # Preserve the recorded digest of unmeasured historical profiles.
            if value is None and key in {
                "phase_spend_policy", "reasoning_effort", "stream_liveness_seconds"
            }:
                continue
            data[key] = list(value) if isinstance(value, tuple) else value
        return data

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: Mapping[str, Any]
    headers: Mapping[str, str]

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())


HTTPTransport = Callable[
    [str, str, Mapping[str, Any] | None, Mapping[str, str], float],
    HTTPResponse,
]


def _parse_retry_after_value(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        if not isinstance(raw, str):
            return None
        try:
            deadline = parsedate_to_datetime(raw)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            delta = deadline.timestamp() - time.time()
            if delta <= 0:
                return 0.0
            value = delta
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    if not math.isfinite(value) or value < 0:
        return None
    return min(180.0, max(0.5, value))


def _parse_ratelimit_reset_value(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    reset_seconds = value / 1000.0 if value > 1e11 else value
    delta = max(0.0, reset_seconds - time.time())
    return min(180.0, max(0.5, delta))


def _parse_error_mapping(body: Mapping[str, Any] | str | None) -> Mapping[str, Any] | None:
    if isinstance(body, Mapping):
        return body
    if isinstance(body, str) and body.strip():
        try:
            loaded = json.loads(body)
        except (TypeError, ValueError):
            return None
        if isinstance(loaded, Mapping):
            return loaded
    return None


def _extract_error_metadata(body: Mapping[str, Any] | str | None) -> Mapping[str, Any] | None:
    parsed = _parse_error_mapping(body)
    if parsed is None:
        return None
    err = parsed.get("error")
    err_map = err if isinstance(err, Mapping) else parsed
    metadata = err_map.get("metadata")
    return metadata if isinstance(metadata, Mapping) else None


def _extract_error_provider_name(body: Mapping[str, Any] | str | None) -> str | None:
    metadata = _extract_error_metadata(body)
    if metadata is None:
        return None
    provider_name = metadata.get("provider_name")
    if isinstance(provider_name, str) and provider_name.strip():
        return provider_name.strip()
    return None


def _retry_after_seconds(
    headers: Mapping[str, str],
    body: Mapping[str, Any] | str | None = None,
) -> float | None:
    norm = {str(k).lower(): v for k, v in headers.items()}
    if (delay := _parse_retry_after_value(norm.get("retry-after"))) is not None:
        return delay
    if (delay := _parse_ratelimit_reset_value(norm.get("x-ratelimit-reset"))) is not None:
        return delay
    metadata = _extract_error_metadata(body)
    if metadata is not None:
        raw_meta_headers = metadata.get("headers")
        if isinstance(raw_meta_headers, Mapping):
            meta_headers = {
                str(k).lower(): str(v)
                for k, v in raw_meta_headers.items()
                if v is not None
            }
            if (delay := _parse_retry_after_value(meta_headers.get("retry-after"))) is not None:
                return delay
            if (delay := _parse_ratelimit_reset_value(meta_headers.get("x-ratelimit-reset"))) is not None:
                return delay
    return None


class OpenRouterConnectTimeout(TimeoutError):
    """The first HTTPS connection timed out before an inference request was sent."""


class _TimedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        request_timeout = self.timeout
        self.timeout = min(30.0, request_timeout)
        try:
            super().connect()
        except TimeoutError as exc:
            raise OpenRouterConnectTimeout("HTTPS connection timed out before sending the request") from exc
        finally:
            self.timeout = request_timeout
        self.sock.settimeout(request_timeout)


class _TimedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_TimedHTTPSConnection, request, context=self._context)


class _DirectInferenceRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.get_method() == "POST":
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _sse_data(response: http.client.HTTPResponse, deadline: float) -> Iterator[bytes]:
    """Yield complete SSE events, ignoring keepalive comments."""
    partial = b""
    lines: list[bytes] = []
    while True:
        if time.monotonic() >= deadline:
            raise OpenRouterStreamInterrupted("OpenRouter stream exceeded its request deadline")
        # read1 returns once the socket supplies data. A large or incomplete line
        # must not hide progress from the request deadline.
        chunk = response.read1(16_384)
        if not chunk:
            return
        if time.monotonic() >= deadline:
            raise OpenRouterStreamInterrupted("OpenRouter stream exceeded its request deadline")
        *complete, partial = (partial + chunk).split(b"\n")
        for line in complete:
            line = line.removesuffix(b"\r")
            if not line:
                if lines:
                    yield b"\n".join(lines)
                    lines.clear()
            elif line == b"data" or line.startswith(b"data:"):
                lines.append(line.partition(b":")[2].removeprefix(b" "))


def _merge_stream_fields(
    target: dict[str, Any], fields: Mapping[str, Any], *, append: frozenset[str]
) -> None:
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, dict):
            if target.get(key) is None:
                target[key] = {}
            if not isinstance(target[key], dict):
                raise OpenRouterStreamInterrupted(f"Conflicting streamed {key} field")
            _merge_stream_fields(target[key], value, append=append)
        elif isinstance(value, str) and key in append:
            previous = target.get(key)
            if previous is not None and not isinstance(previous, str):
                raise OpenRouterStreamInterrupted(f"Invalid streamed {key} fragments")
            target[key] = (previous or "") + value
        elif target.get(key) is None or target[key] == value:
            target[key] = value
        else:
            raise OpenRouterStreamInterrupted(f"Conflicting streamed {key} field")


def _read_chat_stream(
    response: http.client.HTTPResponse,
    *,
    deadline: float,
    generation: str | None,
    on_generation: Callable[[str], None] | None,
    on_usage: Callable[[Mapping[str, Any]], None] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"id": generation} if generation else {}
    message: dict[str, Any] = {"content": None}
    choice: dict[str, Any] = {"index": 0, "message": message}
    tools: dict[int, dict[str, Any]] = {}
    details: dict[tuple[str, Any, str | None], dict[str, Any]] = {}
    done = False
    terminal_error = False
    stream_error_payload: Any = None
    try:
        for event in _sse_data(response, deadline):
            if event == b"[DONE]":
                done = True
                break
            chunk = json.loads(event)
            if not isinstance(chunk, dict):
                raise OpenRouterStreamInterrupted("OpenRouter stream event is not an object")
            chunk_id = chunk.get("id")
            if chunk_id is not None:
                if not isinstance(chunk_id, str) or not chunk_id:
                    raise OpenRouterStreamInterrupted("OpenRouter stream supplied an invalid generation ID")
                if generation is None:
                    generation = body["id"] = chunk_id
                    if on_generation is not None:
                        on_generation(generation)
                elif generation != chunk_id:
                    raise OpenRouterStreamInterrupted(
                        "OpenRouter stream generation IDs disagree", uncertain_receipt=True
                    )
            envelope = {
                key: chunk[key]
                for key in ("model", "provider", "service_tier")
                if chunk.get(key) is not None
            }
            for key, value in envelope.items():
                if body.setdefault(key, value) != value:
                    raise OpenRouterStreamInterrupted(
                        f"Conflicting streamed {key} field", uncertain_receipt=True
                    )
            if chunk.get("error") is not None:
                terminal_error = True
                stream_error_payload = chunk.get("error")
            choices = chunk.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise OpenRouterStreamInterrupted("OpenRouter stream expected at most one choice")
            if choices:
                item = choices[0]
                if (
                    not isinstance(item, dict)
                    or type(item.get("index")) is not int
                    or item["index"] != 0
                ):
                    raise OpenRouterStreamInterrupted("OpenRouter stream choice had an invalid index")
                delta = item.get("delta")
                if delta is not None:
                    if not isinstance(delta, dict):
                        raise OpenRouterStreamInterrupted("OpenRouter stream delta is not an object")
                    _merge_chat_delta(message, tools, details, delta)
                finish = {
                    key: item[key]
                    for key in ("finish_reason", "native_finish_reason")
                    if item.get(key) is not None
                }
                _merge_stream_fields(choice, finish, append=frozenset())
                terminal_error |= choice.get("finish_reason") == "error"
            usage = chunk.get("usage")
            if usage is not None:
                if not isinstance(usage, dict):
                    raise OpenRouterStreamInterrupted("OpenRouter stream usage is not an object")
                # Some providers send placeholders on early chunks. Retain only
                # a terminal receipt, and reject conflicting terminal receipts.
                if choice.get("finish_reason") is not None or terminal_error:
                    if "usage" in body and body["usage"] != usage:
                        raise OpenRouterStreamInterrupted(
                            "OpenRouter stream usage receipts disagree", uncertain_receipt=True
                        )
                    if "usage" not in body:
                        body["usage"] = usage
                        if on_usage is not None:
                            on_usage(body)
    except TimeoutError as exc:
        raise OpenRouterStreamInterrupted("OpenRouter stream liveness timeout") from exc
    except (ValueError, OSError, http.client.HTTPException) as exc:
        raise OpenRouterStreamInterrupted("Could not read OpenRouter stream") from exc
    if terminal_error:
        detail_parts: list[str] = []
        if stream_error_payload is not None:
            try:
                err_txt = json.dumps(stream_error_payload, ensure_ascii=True)
            except (TypeError, ValueError):
                err_txt = str(stream_error_payload)
            detail_parts.append(f"error={err_txt[:500]}")
        nfr = choice.get("native_finish_reason")
        if nfr:
            detail_parts.append(f"native_finish_reason={nfr}")
        detail = f" ({'; '.join(detail_parts)})" if detail_parts else ""
        raise OpenRouterStreamInterrupted(
            f"OpenRouter reported an error after starting the stream{detail}"
        )
    if not done:
        raise OpenRouterStreamInterrupted("OpenRouter stream ended without [DONE]")
    finish_reason = choice.get("finish_reason")
    if not generation or not isinstance(finish_reason, str) or not finish_reason:
        raise OpenRouterStreamInterrupted("OpenRouter stream omitted its generation ID or finish reason")
    if message.get("role") not in (None, "assistant"):
        raise OpenRouterStreamInterrupted("OpenRouter stream did not return an assistant message")
    message["role"] = "assistant"
    if tools:
        if sorted(tools) != list(range(len(tools))):
            raise OpenRouterStreamInterrupted("OpenRouter stream omitted a tool-call index")
        message["tool_calls"] = [tools[index] for index in range(len(tools))]
    if details:
        message["reasoning_details"] = list(details.values())
    body["choices"] = [choice]
    return body


def _merge_chat_delta(
    message: dict[str, Any],
    tools: dict[int, dict[str, Any]],
    details: dict[tuple[str, Any, str | None], dict[str, Any]],
    delta: Mapping[str, Any],
) -> None:
    fragments = {
        key: value for key, value in delta.items()
        if key not in {"tool_calls", "reasoning_details"}
    }
    _merge_stream_fields(message, fragments, append=frozenset({"content", "reasoning", "refusal"}))
    for section in ("tool_calls", "reasoning_details"):
        parts = delta.get(section)
        if parts is None:
            continue
        if not isinstance(parts, list):
            raise OpenRouterStreamInterrupted(f"OpenRouter stream {section} is not an array")
        for part in parts:
            if not isinstance(part, dict):
                raise OpenRouterStreamInterrupted(f"OpenRouter stream {section} entry is not an object")
            index = part.get("index")
            if index is not None and (type(index) is not int or index < 0):
                raise OpenRouterStreamInterrupted(f"OpenRouter stream {section} index is invalid")
            if section == "tool_calls":
                if index is None:
                    raise OpenRouterStreamInterrupted("OpenRouter stream omitted a tool-call index")
                call = tools.setdefault(index, {})
                call_fields = {key: value for key, value in part.items() if key != "index"}
                _merge_stream_fields(call, call_fields, append=frozenset({"arguments", "name"}))
            else:
                identifier = part.get("id")
                if index is not None:
                    coordinate = ("index", index)
                elif isinstance(identifier, str) and identifier:
                    coordinate = ("id", identifier)
                else:
                    coordinate = ("arrival", len(details))
                kind = part.get("type")
                if kind is not None and not isinstance(kind, str):
                    raise OpenRouterStreamInterrupted("OpenRouter stream reasoning detail type is invalid")
                if kind is None:
                    payload_kinds = {"text": "reasoning.text", "summary": "reasoning.summary",
                                     "data": "reasoning.encrypted"}
                    candidates = [value for field, value in payload_kinds.items() if part.get(field) is not None]
                    if len(candidates) == 1:
                        kind = candidates[0]
                    else:
                        existing = [key[2] for key in details if key[:2] == coordinate]
                        if len(existing) > 1:
                            raise OpenRouterStreamInterrupted("Ambiguous untyped reasoning detail fragment")
                        if existing:
                            kind = existing[0]
                # A reasoning block can carry both text and a signed/encrypted
                # detail at the same ordinal. Preserve each record for replay.
                detail = details.setdefault((*coordinate, kind), {})
                _merge_stream_fields(detail, part, append=frozenset({"text", "summary", "data"}))


def _default_transport(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str],
    timeout: float,
    *,
    on_generation_header: Callable[[str], None] | None = None,
    stream_liveness_seconds: float | None = None,
    on_stream_usage: Callable[[HTTPResponse], None] | None = None,
) -> HTTPResponse:
    body = None
    request_headers = dict(headers)
    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=body, headers=request_headers, method=method
    )
    request_timeout = timeout
    deadline = time.monotonic() + timeout
    if stream_liveness_seconds is not None:
        request.add_header("Accept", "text/event-stream")
        request_timeout = min(timeout, stream_liveness_seconds)
    try:
        opener = urllib.request.build_opener(_TimedHTTPSHandler(), _DirectInferenceRedirects())
        with opener.open(request, timeout=request_timeout) as response:
            response_headers = {
                key.lower(): value for key, value in response.headers.items()
            }
            status = int(response.status)
            accepted_post = method == "POST" and 200 <= status < 300
            generation = response_headers.get("x-generation-id", "").strip()
            if accepted_post and generation and on_generation_header is not None:
                on_generation_header(generation)
            if stream_liveness_seconds is not None:
                media_type = response_headers.get("content-type", "").partition(";")[0].strip()
                if media_type.lower() != "text/event-stream":
                    raise OpenRouterStreamInterrupted("OpenRouter returned a non-SSE response to streamed chat")
                def report_usage(body: Mapping[str, Any]) -> None:
                    if on_stream_usage is not None:
                        on_stream_usage(HTTPResponse(status, body, response_headers))

                streamed = _read_chat_stream(
                    response, deadline=deadline, generation=generation or None,
                    on_generation=on_generation_header, on_usage=report_usage,
                )
                return HTTPResponse(status=status, body=streamed, headers=response_headers)
            try:
                raw = response.read().decode("utf-8")
            except (OSError, http.client.HTTPException) as exc:
                if accepted_post:
                    # The provider may already have run inference. Retrying could bill it twice.
                    raise OpenRouterProtocolError(f"Could not read OpenRouter response body: {exc}") from exc
                raise
    except urllib.error.HTTPError as exc:
        error_headers = {
            key.lower(): value for key, value in (exc.headers or {}).items()
        }
        generation = error_headers.get("x-generation-id", "").strip()
        if stream_liveness_seconds is not None and generation and on_generation_header is not None:
            on_generation_header(generation)
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        raise OpenRouterHTTPError(
            exc.code,
            url,
            error_body,
            retry_after=_retry_after_seconds(error_headers, error_body),
            generation_id=error_headers.get("x-generation-id"),
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, OpenRouterConnectTimeout):
            raise exc.reason from exc
        raise
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OpenRouterProtocolError(
            f"OpenRouter returned invalid JSON for {url}"
        ) from exc
    if not isinstance(decoded, dict):
        raise OpenRouterProtocolError(f"OpenRouter response for {url} is not an object")
    return HTTPResponse(status=status, body=decoded, headers=response_headers)


# --------------------------------------------------------------------------- #
# Local response cache
# --------------------------------------------------------------------------- #


class LocalResponseCache:
    """Content-addressed on-disk cache of complete chat responses.

    The key is the canonical request payload, taken *before* cache annotation so
    that changing breakpoint placement never invalidates a stored answer.
    """

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()

    @staticmethod
    def digest_for(payload: Mapping[str, Any]) -> str:
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        )
        return sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, digest: str) -> Path:
        return self.directory / digest[:2] / f"{digest}.json"

    def get(self, digest: str) -> Mapping[str, Any] | None:
        path = self._path(digest)
        try:
            raw = path.read_text(encoding="utf-8")
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError:
            return None
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(entry, dict):
            return None
        response = entry.get("response")
        return response if isinstance(response, dict) else None

    def put(self, digest: str, response: Mapping[str, Any]) -> None:
        path = self._path(digest)
        entry = {
            "digest": digest,
            "response": dict(response),
            "stored_at": time.time(),
        }
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary = Path(handle.name)
                    json.dump(entry, handle, sort_keys=True)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                temporary = None
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink(missing_ok=True)


class _Pending:
    __slots__ = ("event", "response", "error")

    def __init__(self) -> None:
        self.event = Event()
        self.response: Mapping[str, Any] | None = None
        self.error: BaseException | None = None


# --------------------------------------------------------------------------- #
# Cost report
# --------------------------------------------------------------------------- #


@dataclass
class CostReport:
    """Running spend and savings, aggregated across every request."""

    requests: int = 0
    upstream_requests: int = 0
    batched_requests: int = 0
    local_cache_hits: int = 0
    inflight_dedupe_hits: int = 0
    response_cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # Sum over requests with a known split.
    unattributed_completion_tokens: int = 0
    requests_without_reasoning_split: int = 0
    cost_usd: float = 0.0
    avoided_usd: float = 0.0
    retries: int = 0

    def as_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        billable = self.prompt_tokens + self.completion_tokens
        data["cache_hit_rate"] = (
            self.cached_prompt_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
        )
        data["free_request_rate"] = (
            (self.requests - self.upstream_requests) / self.requests
            if self.requests
            else 0.0
        )
        data["total_tokens"] = billable
        data["cost_usd_without_caching"] = self.cost_usd + self.avoided_usd
        return data


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class OpenRouterClient(TransportCeiling):
    """Drop-in replacement for :class:`LMStudioClient` backed by OpenRouter."""

    RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 524})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        settings: OpenRouterSettings | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        fallback_context_length: int | None = None,
        cache_policy: CachePolicy | None = None,
        cache_dir: Path | str | None = None,
        discovery_timeout: float = 30.0,
        transport: HTTPTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_rate_limit_wait: Callable[[float, int, str], None] | None = None,
    ) -> None:
        resolved = settings or OpenRouterSettings()
        if base_url is not None:
            resolved = _replace(resolved, base_url=base_url)
        if timeout is not None:
            resolved = _replace(resolved, timeout_seconds=float(timeout))
        if max_retries is not None:
            resolved = _replace(resolved, retries=int(max_retries))
        if fallback_context_length is not None:
            resolved = _replace(
                resolved, fallback_context_tokens=int(fallback_context_length)
            )
        if cache_dir is not None:
            resolved = _replace(resolved, local_cache_dir=str(cache_dir))

        if resolved.timeout_seconds <= 0 or discovery_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if resolved.retries < 0 or resolved.backoff_seconds < 0:
            raise ValueError("retry settings cannot be negative")
        if resolved.fallback_context_tokens <= 0:
            raise ValueError("fallback_context_tokens must be positive")
        if resolved.context_cap is not None and resolved.context_cap <= 0:
            raise ValueError("context_cap must be positive when set")
        if not 1 <= resolved.response_cache_ttl_seconds <= 86_400:
            raise ValueError("response_cache_ttl_seconds must be in 1..86400")

        liveness = resolved.stream_liveness_seconds
        if not 0 <= resolved.stream_rate_limit_retries <= 24 or (resolved.stream_rate_limit_retries and liveness is None):
            raise ValueError("stream_rate_limit_retries must be in 0..24 and requires streaming")
        if liveness is not None:
            if not math.isfinite(liveness) or liveness <= 0:
                raise ValueError("stream_liveness_seconds must be finite and positive")
            if not resolved.phase_spend_policy:
                raise ValueError("OpenRouter streaming requires a phase spend policy")
            if transport is not None and transport is not _default_transport:
                raise ValueError("OpenRouter streaming requires the built-in transport")
        self.phase_spend = PhaseSpend(resolved.phase_spend_policy) if resolved.phase_spend_policy else None
        if self.phase_spend is not None:
            has_unpinned_free = bool(self.phase_spend.allow_fallbacks_routes) or (
                resolved.allow_fallbacks
                and bool(self.phase_spend.free_models)
                and (
                    resolved.default_model in self.phase_spend.free_models
                    if resolved.default_model is not None
                    else set(self.phase_spend.routes) <= set(self.phase_spend.free_models)
                )
            )
            if len(resolved.provider_only) != 1 and not has_unpinned_free:
                raise PhaseSpendError("a phase requires one exact provider pin")
            resolved = _replace(
                resolved,
                response_cache=False,
                local_cache_dir=None,
                allow_fallbacks=resolved.allow_fallbacks if has_unpinned_free else False,
            )
        parsed = urlsplit(resolved.base_url.rstrip("/"))
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP URL")
        path = parsed.path.rstrip("/") or "/api/v1"
        self.base_url = urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip(
            "/"
        )
        # The half-price Batch API lives under /api/beta rather than /api/v1.
        batch_path = path[: -len("/v1")] + "/beta" if path.endswith("/v1") else path
        self.batch_base_url = urlunsplit(
            (parsed.scheme, parsed.netloc, batch_path, "", "")
        ).rstrip("/")
        self.settings = resolved

        key = api_key if api_key is not None else os.environ.get(
            API_KEY_ENVIRONMENT_VARIABLE
        )
        if not key:
            raise OpenRouterError(
                "an OpenRouter API key is required; set "
                f"{API_KEY_ENVIRONMENT_VARIABLE} or pass api_key"
            )
        self.api_key = key

        rates = (resolved.generation_tokens_per_second, resolved.prefill_tokens_per_second)
        if any(not math.isfinite(rate) or rate < 0 for rate in rates):
            raise ValueError("transport rates must be finite and nonnegative")
        self.generation_tokens_per_second, self.prefill_tokens_per_second = rates
        self.timeout = resolved.timeout_seconds
        self.discovery_timeout = discovery_timeout
        self.max_retries = resolved.retries
        self.backoff_seconds = resolved.backoff_seconds
        self.fallback_context_length = resolved.fallback_context_tokens
        self.context_cap = resolved.context_cap

        self.cache_policy = cache_policy or CachePolicy(
            enabled=resolved.prompt_cache,
            ttl=resolved.prompt_cache_ttl,
            max_breakpoints=resolved.prompt_cache_breakpoints,
        )
        self.local_cache = (
            LocalResponseCache(resolved.local_cache_dir)
            if resolved.local_cache_dir
            else None
        )
        self.cost = CostReport()

        self._transport = transport or _default_transport
        self._sleep = sleep
        self.on_rate_limit_wait: Callable[[float, int, str], None] | None = on_rate_limit_wait
        self._provider_cooldowns: dict[str, float] = {}
        self._adaptive_pace_seconds: float = 0.0
        self._last_request_monotonic: float = 0.0
        self._consecutive_rate_limits: int = 0
        self._batch: Any = None
        self._models: tuple[OpenRouterModel, ...] | None = None
        self._by_id: dict[str, OpenRouterModel] = {}
        self._lock = RLock()
        self._cost_lock = RLock()
        self._inflight: dict[str, _Pending] = {}
        self._anchors = _AnchorRegistry(
            capacity=self.cache_policy.anchor_capacity,
            ttl_seconds=self.cache_policy.effective_anchor_ttl_seconds,
        )

    # ------------------------------------------------------------------ #
    # HTTP plumbing
    # ------------------------------------------------------------------ #

    def _headers(self, *, response_cache: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-Title": self.settings.app_title,
        }
        if self.settings.app_url:
            headers["HTTP-Referer"] = self.settings.app_url
        if response_cache:
            headers["X-OpenRouter-Cache"] = "true"
            headers["X-OpenRouter-Cache-TTL"] = str(
                self.settings.response_cache_ttl_seconds
            )
        if self.phase_spend is not None:
            headers["X-OpenRouter-Cache"] = "false"
        return headers

    def _sleep_with_heartbeat(self, seconds: float, retry: int, reason: str) -> None:
        if seconds <= 0:
            return
        callback = self.on_rate_limit_wait
        if callback is None:
            self._sleep(seconds)
            return
        remaining = seconds
        while remaining > 0:
            chunk = min(remaining, 10.0)
            callback(chunk, retry, reason)
            self._sleep(chunk)
            remaining -= chunk

    def _wait_for_adaptive_pace(self, model: str) -> None:
        with self._lock:
            pace = self._adaptive_pace_seconds
            last_req = self._last_request_monotonic
            consec = self._consecutive_rate_limits
        if pace <= 0.0 or last_req <= 0.0:
            return
        remaining = (last_req + pace) - time.monotonic()
        if remaining > 0.0:
            self._sleep_with_heartbeat(remaining, consec, f"adaptive_pace:{model}")

    def _record_rate_limit_success(self) -> None:
        with self._lock:
            self._consecutive_rate_limits = 0
            if self._adaptive_pace_seconds < 1.5:
                self._adaptive_pace_seconds = 0.0
            else:
                self._adaptive_pace_seconds *= 0.80

    def _is_multi_provider_free(
        self, model: str, provider_prefs: Mapping[str, Any] | None = None
    ) -> bool:
        if self.phase_spend is not None:
            return model in self.phase_spend.allow_fallbacks_routes
        order = (provider_prefs or {}).get("order") or self.settings.provider_order
        allow_fb = bool((provider_prefs or {}).get("allow_fallbacks", self.settings.allow_fallbacks))
        return model.endswith(":free") and (len(order) > 1 or allow_fb)

    def _resolve_throttled_tag(
        self,
        model: str,
        raw_provider: str | None,
        order: Sequence[str],
    ) -> str | None:
        if self.phase_spend is not None and raw_provider:
            return self.phase_spend.resolve_provider_tag(model, raw_provider)
        if raw_provider:
            raw_lower = raw_provider.strip().lower()
            for tag in order:
                if tag.lower() == raw_lower:
                    return tag
            slug = raw_lower.replace(" ", "-")
            prefix_matches = [tag for tag in order if tag.lower() == slug or tag.lower().startswith(slug + "/")]
            if len(prefix_matches) == 1:
                return prefix_matches[0]
            return raw_provider.strip()
        if order:
            now = time.monotonic()
            with self._lock:
                for tag in order:
                    if self._provider_cooldowns.get(tag, 0.0) <= now:
                        return tag
            return order[0]
        return None

    def _refresh_provider_preferences(
        self, model: str, provider_prefs: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        if not self._is_multi_provider_free(model, provider_prefs):
            return dict(provider_prefs) if provider_prefs is not None else None
        prefs = dict(provider_prefs or {})
        base_order = list(
            prefs.get("order")
            or self.settings.provider_order
            or (self.phase_spend.provider_orders.get(model, ()) if self.phase_spend is not None else ())
        )
        now = time.monotonic()
        with self._lock:
            self._provider_cooldowns = {
                k: exp for k, exp in self._provider_cooldowns.items() if exp > now
            }
            cooldowns = dict(self._provider_cooldowns)
        if base_order:
            active = [p for p in base_order if cooldowns.get(p, 0.0) <= now]
            cooled = [p for p in base_order if cooldowns.get(p, 0.0) > now]
            if active and cooled:
                prefs["order"] = active + cooled
                prefs["ignore"] = list(dict.fromkeys([*self.settings.provider_ignore, *cooled]))
            else:
                prefs["order"] = base_order
                if self.settings.provider_ignore:
                    prefs["ignore"] = list(self.settings.provider_ignore)
                else:
                    prefs.pop("ignore", None)
        else:
            known_tags = (
                self.phase_spend.allowed_provider_tags.get(model, ())
                if self.phase_spend is not None
                else ()
            )
            cooled_tags = [k for k, exp in cooldowns.items() if exp > now]
            if cooled_tags and (not known_tags or any(t not in cooled_tags for t in known_tags)):
                prefs["ignore"] = list(dict.fromkeys([*self.settings.provider_ignore, *cooled_tags]))
            elif self.settings.provider_ignore:
                prefs["ignore"] = list(self.settings.provider_ignore)
            else:
                prefs.pop("ignore", None)
        return prefs or None

    def _record_rate_limit_429(
        self,
        model: str,
        provider_prefs: Mapping[str, Any] | None,
        error_body: Mapping[str, Any] | str | None,
    ) -> bool:
        now = time.monotonic()
        with self._lock:
            self._consecutive_rate_limits += 1
            self._adaptive_pace_seconds = min(
                45.0,
                max(
                    4.0,
                    self._adaptive_pace_seconds * 1.75
                    if self._adaptive_pace_seconds > 0.0
                    else 4.0,
                ),
            )
        if not self._is_multi_provider_free(model, provider_prefs):
            return False
        order = list(
            (provider_prefs or {}).get("order")
            or self.settings.provider_order
            or (self.phase_spend.provider_orders.get(model, ()) if self.phase_spend is not None else ())
        )
        raw_provider = _extract_error_provider_name(error_body)
        if not order and not raw_provider:
            return False
        throttled_tag = self._resolve_throttled_tag(model, raw_provider, order)
        if not throttled_tag:
            return False
        with self._lock:
            self._provider_cooldowns[throttled_tag] = now + 60.0
            self._provider_cooldowns = {
                k: exp for k, exp in self._provider_cooldowns.items() if exp > now
            }
            cooldowns = dict(self._provider_cooldowns)
        if order:
            return any(cooldowns.get(p, 0.0) <= now for p in order)
        known_tags = (
            self.phase_spend.allowed_provider_tags.get(model, ())
            if self.phase_spend is not None
            else ()
        )
        if known_tags:
            return any(cooldowns.get(t, 0.0) <= now for t in known_tags)
        return len(cooldowns) <= 1 or raw_provider is not None

    def _request(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> HTTPResponse:
        attempts = self.max_retries if retries is None else retries
        request_timeout = self.timeout if timeout is None else timeout
        request_headers = headers or self._headers(response_cache=False)
        last_error: BaseException | None = None
        model_name = str(payload.get("model") or "") if isinstance(payload, Mapping) else ""
        uses_phase_stream = self.phase_spend is not None and self.settings.stream_liveness_seconds is not None
        if method == "POST" and not uses_phase_stream:
            self._wait_for_adaptive_pace(model_name)
        for attempt in range(attempts + 1):
            delay: float | None = None
            switched_provider = False
            attempt_payload = payload
            if (
                attempt > 0
                and method == "POST"
                and isinstance(payload, Mapping)
                and self.phase_spend is None
                and model_name
            ):
                refreshed = self._refresh_provider_preferences(model_name, payload.get("provider"))
                if refreshed is not None:
                    attempt_payload = {**payload, "provider": refreshed}
            try:
                if self.phase_spend is not None and method == "POST":
                    if url != f"{self.base_url}/chat/completions" or attempt_payload is None:
                        raise PhaseSpendError("phase ledger supports synchronous chat only")
                    response = self._phase_request(url, attempt_payload, request_headers, request_timeout)
                else:
                    if method == "POST":
                        with self._lock:
                            self._last_request_monotonic = time.monotonic()
                    response = self._transport(method, url, attempt_payload, request_headers, request_timeout)
                self._raise_for_body_error(response)
                if method == "POST" and not uses_phase_stream:
                    self._record_rate_limit_success()
                return response
            except OpenRouterHTTPError as exc:
                if exc.status not in self.RETRYABLE_STATUS and not 500 <= exc.status < 600:
                    raise
                last_error = exc
                delay = exc.retry_after
                if exc.status == 429 and method == "POST":
                    switched_provider = self._record_rate_limit_429(
                        model_name,
                        attempt_payload.get("provider") if isinstance(attempt_payload, Mapping) else None,
                        exc.body,
                    )
                    if delay is None:
                        delay = _retry_after_seconds({}, exc.body)
                    if switched_provider:
                        delay = 1.5
                    else:
                        base_wait = min(
                            120.0, self.backoff_seconds * (1.8 ** attempt)
                        ) * random.uniform(0.85, 1.15)
                        delay = min(180.0, max(base_wait, delay or 0.0))
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ConnectionError,
                OSError,
            ) as exc:
                last_error = exc
            if attempt < attempts:
                with self._cost_lock:
                    self.cost.retries += 1
                sleep_seconds = (
                    delay
                    if delay is not None
                    else self.backoff_seconds * (2**attempt)
                )
                self._sleep_with_heartbeat(
                    sleep_seconds,
                    attempt,
                    f"retry_wait:{model_name or url}",
                )
        raise OpenRouterUnavailable(
            f"OpenRouter request failed after {attempts + 1} attempts: {last_error}"
        ) from last_error

    def _phase_request(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
    ) -> HTTPResponse:
        phase = self.phase_spend
        assert phase is not None
        if self.settings.stream_liveness_seconds is not None:
            retry_limit = self.settings.stream_rate_limit_retries
            rate_limit_retry = 0
            budget_402_retry = 0
            max_402_retries = len(TRANSIENT_402_BACKOFF_SECONDS)
            transient_5xx_retry = 0
            max_5xx_retries = len(TRANSIENT_5XX_BACKOFF_SECONDS)
            while True:
                try:
                    return self._phase_stream_request(
                        url,
                        payload,
                        headers,
                        timeout,
                        rate_limit_retry=rate_limit_retry,
                        budget_402_retry=budget_402_retry,
                        transient_5xx_retry=transient_5xx_retry,
                    )
                except _PreGenerationRateLimit as exc:
                    if rate_limit_retry >= retry_limit:
                        raise OpenRouterStreamInterrupted("pinned provider rate-limit backoff exhausted") from exc
                    rate_limit_retry += 1
                    with self._cost_lock:
                        self.cost.retries += 1
                except _PreGenerationTransient402 as exc:
                    if budget_402_retry >= max_402_retries:
                        raise OpenRouterStreamInterrupted(
                            "OpenRouter transient HTTP 402 backoff exhausted"
                        ) from exc
                    budget_402_retry += 1
                    with self._cost_lock:
                        self.cost.retries += 1
                except _PreGenerationTransient5xx as exc:
                    if transient_5xx_retry >= max_5xx_retries:
                        raise OpenRouterStreamInterrupted(
                            "OpenRouter transient HTTP 5xx backoff exhausted"
                        ) from exc
                    transient_5xx_retry += 1
                    with self._cost_lock:
                        self.cost.retries += 1
        priced, amount, bound = self._price_phase_request(payload)
        while delay := phase.dispatch_delay(priced["model"], timeout):
            phase.check_operation_deadline(delay)
            self._sleep(delay)
        attempt = phase.reserve(priced["model"], amount, request_bound=bound)
        generation = None
        try:
            with self._lock:
                self._last_request_monotonic = time.monotonic()
            if self._transport is _default_transport:
                response = _default_transport(
                    "POST", url, priced, headers, timeout,
                    on_generation_header=lambda value: phase.record_generation_header(attempt, value),
                )
            else:
                response = self._transport("POST", url, priced, headers, timeout)
            generation = response.body.get("id") or response.header("x-generation-id")
            usage = response.body.get("usage")
            charge = usage.get("cost") if isinstance(usage, dict) else None
            if charge is None and priced["model"] in phase.free_models:
                charge = 0
            error = response.body.get("error")
            status = error.get("code") if isinstance(error, dict) else None
            if isinstance(status, int) and 500 <= status < 600 and not response.body.get("choices") and charge is None:
                phase.hold_failed_request(attempt, generation)
            else:
                phase.settle(attempt, charge, generation)
        except OpenRouterConnectTimeout:
            phase.settle(attempt, 0, None)
            raise
        except OpenRouterHTTPError as exc:
            # A structured pre-generation rejection incurred no token charge.
            # This policy admits only text and client-side tools (no paid plugins).
            try:
                error_body = json.loads(exc.body)
            except (TypeError, ValueError):
                error_body = None
            is_free_429 = (
                exc.status == 429
                and amount == 0
                and priced["model"] in phase.free_models
                and not (isinstance(error_body, dict) and error_body.get("choices"))
            )
            if is_free_429 or (
                exc.status in {400, 401, 402, 403, 404, 429}
                and isinstance(error_body, dict)
                and isinstance(error_body.get("error"), dict)
                and error_body["error"].get("code") == exc.status
                and not any(key in error_body for key in ("choices", "usage", "id"))
            ):
                phase.settle(attempt, 0, None)
                raise
            if 500 <= exc.status < 600 and (
                not isinstance(error_body, dict) or not error_body.get("choices")
            ):
                # A retry is separately reserved. An error alone is never evidence of zero cost.
                generation = (error_body.get("id") if isinstance(error_body, dict) else None) or exc.generation_id
                usage = error_body.get("usage") if isinstance(error_body, dict) else None
                if isinstance(usage, dict) and usage.get("cost") is not None:
                    try:
                        phase.settle(attempt, usage["cost"], generation)
                    except PhaseSpendError:
                        phase.unknown(attempt, generation)
                        raise
                else:
                    phase.hold_failed_request(attempt, generation)
                raise
            phase.unknown(attempt, generation)
            raise PhaseSpendError(
                f"phase attempt {attempt} requires billing review: {exc}"
            ) from exc
        except BaseException as exc:
            phase.unknown(attempt, generation)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise PhaseSpendError(
                f"phase attempt {attempt} requires billing review: {exc}"
            ) from exc
        self._validate_phase_response(response, priced)
        self._observe_bounded_response(response, priced, attempt)
        return response

    def _price_phase_request(self, payload, *, streamed=False):
        """Last mutation before dispatch: qualify the exact priced wire, not an earlier prompt."""
        phase = self.phase_spend
        assert phase is not None
        candidate = dict(payload)
        model = candidate.get("model")
        if isinstance(model, str):
            refreshed = self._refresh_provider_preferences(model, candidate.get("provider"))
            if refreshed is not None:
                candidate["provider"] = refreshed
        priced, amount = phase.price_request(candidate, streamed=streamed)
        limits = getattr(self, "phase_request_bounds", None)
        if limits is None:
            counter = getattr(self, "prompt_reservation_counter", None)
            if not (self.settings.prompt_based_reservation or callable(counter)):
                return priced, amount, None
            if callable(counter):
                est_tokens = int(counter(priced))
                counter_method = "custom_prompt_reservation_counter"
            else:
                wire_fields = {
                    k: priced[k]
                    for k in ("messages", "tools", "tool_choice")
                    if k in priced
                }
                wire_bytes = json.dumps(
                    wire_fields,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                est_tokens = max(1, (len(wire_bytes) * 10 + 28) // 29)
                counter_method = "wire_utf8_bytes_2.9_plus_margin_v1"
            margin = max(1024, (est_tokens * 20 + 99) // 100)
            _, native, _, _, _ = phase.routes[priced["model"]]
            bounded_input = min(native, max(1, est_tokens) + margin)
            amount = phase.request_reservation(
                priced["model"], bounded_input, priced["max_tokens"]
            )
            bound = {
                "input_tokens_estimate": est_tokens,
                "reserved_input_tokens": bounded_input,
                "requested_output_tokens": priced["max_tokens"],
                "counter_method": counter_method,
            }
            return priced, amount, bound
        counter = getattr(self, "wire_prompt_counter", None)
        if not callable(counter):
            raise PhaseSpendError("bounded transport requires a qualified exact-wire counter")
        count = counter(priced)
        input_limit, output_limit = limits
        if (type(count) is not int or not 0 < count <= input_limit
                or type(priced.get("max_tokens")) is not int or not 0 < priced["max_tokens"] <= output_limit):
            raise PhaseSpendError("request exceeds declared input or output bound")
        count_method = getattr(self, "prompt_count_method", "qualified_exact_wire")
        requested = priced["max_tokens"]
        margin = getattr(self, "working_window_output_margin", 0)
        headroom = input_limit - count - margin
        if headroom < 1:
            raise PhaseSpendError("request exceeds declared input or output bound: no completion headroom")
        priced["max_tokens"] = min(requested, headroom)
        amount = phase.request_reservation(priced["model"], input_limit, priced["max_tokens"])
        bound = {"input_tokens": count, "input_limit": input_limit, "output_limit": output_limit,
                 "requested_output_tokens": priced["max_tokens"],
                 "output_tokens_before_clamp": requested, "output_headroom_margin_tokens": margin,
                 "counter_method": count_method,
                 "request_sha256": sha256(json.dumps(priced, allow_nan=False).encode("utf-8")).hexdigest()}
        details = getattr(self, "wire_count_evidence", None)
        if details is not None:
            evidence = details()
            if not isinstance(evidence, dict):
                raise PhaseSpendError("wire counter evidence must be a JSON object")
            if "native_tokens" in evidence and (type(evidence["native_tokens"]) is not int or evidence["native_tokens"] <= 0):
                raise PhaseSpendError("wire counter native token evidence is invalid")
            bound["count_evidence"] = evidence
        return priced, amount, bound

    def _observe_bounded_response(self, response, priced, attempt):
        """Billing is settled before checking delivered bounds or advancing an anchor."""
        limits = getattr(self, "phase_request_bounds", None)
        if limits is None or response.body.get("error"):
            return
        usage = response.body.get("usage") or {}
        self.phase_spend.record_bound_receipt(attempt, usage)
        prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if (type(prompt) is not int or not 0 <= prompt <= limits[0]
                or type(output) is not int or not 0 <= output <= priced["max_tokens"]
                or prompt + output > limits[0]):
            raise PhaseSpendError("settled receipt exceeds declared input or output bound")
        observer = getattr(self, "wire_receipt_observer", None)
        if observer is not None:
            observer(priced, response.body)

    def _validate_phase_response(self, response: HTTPResponse, priced: Mapping[str, Any]) -> None:
        phase = self.phase_spend
        assert phase is not None
        if not response.body.get("error"):
            req_model = priced["model"]
            resp_model = response.body.get("model")
            resp_provider = response.body.get("provider")
            if req_model in phase.free_models:
                model_ok = resp_model in {req_model, req_model.removesuffix(":free")}
            else:
                model_ok = resp_model == req_model
            if req_model in phase.allow_fallbacks_routes:
                allowed = phase.allowed_providers.get(req_model, ())
                provider_ok = isinstance(resp_provider, str) and bool(resp_provider.strip()) and (
                    not allowed or allowed == ("*",) or resp_provider in allowed
                )
            else:
                provider_ok = resp_provider == phase.provider_names[req_model]
            if not model_ok or not provider_ok:
                raise PhaseSpendError(
                    "phase response did not confirm the requested model and provider"
                )
        if (
            not response.body.get("error")
            and "service_tier" in priced
            and response.body.get("service_tier") != priced["service_tier"]
        ):
            raise PhaseSpendError("phase response did not confirm the requested service tier")
        if (response.header("x-openrouter-cache-status") or "").upper() == "HIT":
            raise PhaseSpendError("provider replayed a response in an independent phase run")


    def _phase_stream_request(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float,
        *, rate_limit_retry: int = 0, budget_402_retry: int = 0, transient_5xx_retry: int = 0,
    ) -> HTTPResponse:
        phase = self.phase_spend
        liveness = self.settings.stream_liveness_seconds
        assert phase is not None and liveness is not None
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("stream request timeout must be finite and positive")
        priced, amount, bound = self._price_phase_request(
            {**payload, "stream": True, "stream_options": {"include_usage": True}},
            streamed=True,
        )
        if rate_limit_retry == 0 and budget_402_retry == 0 and transient_5xx_retry == 0:
            self._wait_for_adaptive_pace(priced["model"])
        digest = sha256(json.dumps(priced, allow_nan=False).encode("utf-8")).hexdigest()
        # Allow for the last socket read to consume its full idle budget.
        while delay := phase.dispatch_delay(priced["model"], timeout + min(timeout, liveness)):
            phase.check_operation_deadline(delay)
            self._sleep(delay)
        wait_budget = max(timeout, 900.0) if self.settings.stream_rate_limit_retries > 0 else timeout
        admission_deadline = time.monotonic() + wait_budget
        initial_review_pause = self.review_pause_seconds
        while True:
            try:
                attempt = phase.reserve(priced["model"], amount, stream_request_sha256=digest, request_bound=bound)
                break
            except PhaseDispatchPaused as exc:
                phase.check_operation_deadline(exc.seconds)
                effective_deadline = admission_deadline + self.review_pause_seconds - initial_review_pause
                if phase.operation_deadline is None and time.monotonic() + exc.seconds > effective_deadline:
                    raise OpenRouterStreamInterrupted("provider backoff exceeds the admission wait budget") from exc
                self._sleep_with_heartbeat(
                    exc.seconds,
                    rate_limit_retry,
                    f"dispatch_paused:{priced['model']}",
                )
        receipt: Mapping[str, Any] | None = None
        verified_usage: OpenRouterUsage | None = None
        seen_generation_header = False

        allow_sep_reasoning = priced["model"] in phase.free_models

        def record_generation(value: str) -> None:
            nonlocal seen_generation_header
            if str(value).strip():
                seen_generation_header = True
            phase.record_generation_header(attempt, value)

        def record_usage(event: HTTPResponse) -> None:
            nonlocal receipt, verified_usage
            raw_usage = event.body["usage"]
            phase.record_stream_usage(attempt, raw_usage)
            receipt = raw_usage
            if event.body.get("id"):
                try:
                    self._validate_phase_response(event, priced)
                    usage = OpenRouterUsage.from_payload(
                        receipt,
                        allow_reasoning_gt_completion=allow_sep_reasoning,
                    )
                except (OpenRouterProtocolError, PhaseSpendError):
                    return
                if usage.completion_tokens is not None:
                    verified_usage = usage

        try:
            with self._lock:
                self._last_request_monotonic = time.monotonic()
            response = _default_transport(
                "POST", url, priced, headers, timeout,
                on_generation_header=record_generation,
                stream_liveness_seconds=liveness,
                on_stream_usage=record_usage,
            )
            self._validate_phase_response(response, priced)
            if receipt is None:
                raise OpenRouterStreamInterrupted("OpenRouter stream omitted terminal usage")
            if OpenRouterUsage.from_payload(
                receipt,
                allow_reasoning_gt_completion=allow_sep_reasoning,
            ).completion_tokens is None:
                raise OpenRouterStreamInterrupted("OpenRouter stream omitted completion usage counters")
            charge = receipt.get("cost")
            if charge is None and priced["model"] in phase.free_models:
                charge = 0
            phase.settle(attempt, charge, None, stream_response=response.body)
            self._record_rate_limit_success()
        except OpenRouterConnectTimeout as exc:
            phase.settle(attempt, 0, None, stream_error=str(exc))
            raise
        except OpenRouterHTTPError as exc:
            try:
                error_body = json.loads(exc.body)
            except ValueError:
                error_body = None
            is_free_zero = amount == 0 and priced["model"] in phase.free_models
            err_obj = error_body.get("error") if isinstance(error_body, dict) else None
            err_meta = err_obj.get("metadata") if isinstance(err_obj, dict) else None
            router_only_routing_404 = (
                exc.status == 404
                and isinstance(error_body, dict)
                and isinstance(err_obj, dict)
                and err_obj.get("code") == 404
                and isinstance(err_meta, dict)
                and isinstance(err_meta.get("routing_funnel"), list)
                and not err_meta.get("provider_name")
                and not {"choices", "usage", "id"} & error_body.keys()
            )
            router_only_validation_reject = (
                (
                    exc.status in {400, 404}
                    and isinstance(err_obj, dict)
                    and err_obj.get("code") == exc.status
                    and isinstance(err_meta, dict)
                    and "provider_name" in err_meta
                    and err_meta.get("provider_name") is None
                    and not {"choices", "usage", "id"} & error_body.keys()
                )
                or router_only_routing_404
            )
            router_only_transient_402 = (
                exc.status == 402
                and isinstance(error_body, dict)
                and isinstance(err_obj, dict)
                and not {"choices", "usage", "id"} & error_body.keys()
                and (
                    (
                        not exc.generation_id
                        and "in_flight_budget_exhausted" in (exc.body or "").lower()
                    )
                    or (
                        isinstance(err_meta, dict)
                        and "provider_name" in err_meta
                        and err_meta.get("provider_name") is None
                        and err_obj.get("code") in {402, "in_flight_budget_exhausted", None}
                    )
                )
            )
            rejected_before_generation = (
                exc.status in {400, 404, 429}
                and is_free_zero
                and not (isinstance(error_body, dict) and error_body.get("choices"))
            ) or router_only_validation_reject or (
                not exc.generation_id
                and exc.status in {400, 401, 402, 403, 404, 429}
                and isinstance(error_body, dict)
                and isinstance(err_obj, dict)
                and err_obj.get("code") == exc.status
                and not {"choices", "usage", "id"} & error_body.keys()
            )
            error_dict = error_body if isinstance(error_body, dict) else {}
            pre_generation_transient_5xx = (
                exc.status in {500, 502, 503, 504}
                and not (exc.generation_id and str(exc.generation_id).strip())
                and not seen_generation_header
                and receipt is None
                and not ({"choices", "usage", "id"} & error_dict.keys())
            )
            if pre_generation_transient_5xx:
                phase.settle(attempt, 0, None, stream_error=PRE_GENERATION_TRANSIENT_5XX)
                if transient_5xx_retry < len(TRANSIENT_5XX_BACKOFF_SECONDS):
                    base_delay = TRANSIENT_5XX_BACKOFF_SECONDS[transient_5xx_retry]
                    delay = (
                        min(180.0, max(base_delay, float(exc.retry_after)))
                        if exc.retry_after is not None
                        else base_delay
                    )
                    phase.check_operation_deadline(delay)
                    self._sleep_with_heartbeat(
                        delay,
                        transient_5xx_retry,
                        f"transient_5xx:{priced['model']}",
                    )
                    raise _PreGenerationTransient5xx(PRE_GENERATION_TRANSIENT_5XX) from exc
                raise OpenRouterStreamInterrupted(
                    f"OpenRouter transient HTTP {exc.status} persisted after {transient_5xx_retry + 1} attempts"
                ) from exc
            if router_only_transient_402:
                phase.settle(attempt, 0, None, stream_error=PRE_GENERATION_TRANSIENT_402)
                if budget_402_retry < len(TRANSIENT_402_BACKOFF_SECONDS):
                    delay = TRANSIENT_402_BACKOFF_SECONDS[budget_402_retry]
                    phase.check_operation_deadline(delay)
                    self._sleep_with_heartbeat(
                        delay,
                        budget_402_retry,
                        f"transient_402:{priced['model']}",
                    )
                    raise _PreGenerationTransient402(PRE_GENERATION_TRANSIENT_402) from exc
                raise OpenRouterStreamInterrupted(
                    f"OpenRouter transient HTTP 402 persisted after {budget_402_retry + 1} attempts"
                ) from exc
            if exc.status == 429 and self.settings.stream_rate_limit_retries:
                switched_provider = self._record_rate_limit_429(
                    priced["model"],
                    priced.get("provider"),
                    error_body if isinstance(error_body, dict) else exc.body,
                )
                retry_after = exc.retry_after
                if retry_after is None:
                    retry_after = _retry_after_seconds(
                        {},
                        error_body if isinstance(error_body, dict) else exc.body,
                    )
                if switched_provider:
                    delay = 1.5
                else:
                    base_wait = min(
                        120.0, self.backoff_seconds * (1.8 ** rate_limit_retry)
                    ) * random.uniform(0.85, 1.15)
                    delay = min(180.0, max(base_wait, retry_after or 0.0))
                    phase.pause_dispatch(priced["model"], delay)
                if rejected_before_generation:
                    phase.settle(attempt, 0, None, stream_error=PRE_GENERATION_THROTTLE)
                    if switched_provider:
                        self._sleep_with_heartbeat(
                            delay,
                            rate_limit_retry,
                            f"provider_switch:{priced['model']}",
                        )
                    raise _PreGenerationRateLimit(PRE_GENERATION_THROTTLE) from exc
            if rejected_before_generation:
                phase.settle(attempt, 0, None, stream_error=str(exc))
                raise
            phase.unknown(attempt, stream_error=str(exc))
            raise OpenRouterStreamInterrupted(
                f"OpenRouter stream attempt {attempt} needs billing review after HTTP {exc.status}",
                uncertain_receipt=True,
            ) from exc
        except BaseException as exc:
            # A usage receipt can establish provider spend even without [DONE].
            # It cannot authorize delivery of a partial assistant message.
            reason = str(exc) or type(exc).__name__
            trusted_receipt = not isinstance(exc, OpenRouterStreamInterrupted) or not exc.uncertain_receipt
            charge = receipt.get("cost") if receipt is not None and trusted_receipt else None
            reconciled = False
            try:
                phase.settle(attempt, charge, None, stream_error=reason)
                reconciled = True
            except PhaseSpendError:
                phase.unknown(attempt, stream_error=reason)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, OpenRouterStreamInterrupted):
                if reconciled:
                    exc.verified_usage = verified_usage
                else:
                    exc.uncertain_receipt = True
                raise
            raise OpenRouterStreamInterrupted(
                f"OpenRouter stream attempt {attempt}: {exc}",
                uncertain_receipt=not reconciled,
            ) from exc
        self._observe_bounded_response(response, priced, attempt)
        return response

    @staticmethod
    def _raise_for_body_error(response: HTTPResponse) -> None:
        """OpenRouter reports some upstream failures in a 200 body."""

        error = response.body.get("error")
        if not isinstance(error, dict):
            return
        code = error.get("code")
        status = code if isinstance(code, int) and not isinstance(code, bool) else 502
        raise OpenRouterHTTPError(
            status,
            "openrouter",
            json.dumps(error, sort_keys=True),
            retry_after=_retry_after_seconds(response.headers, response.body),
        )

    # ------------------------------------------------------------------ #
    # Batch API (half-price, asynchronous)
    # ------------------------------------------------------------------ #

    def attach_batch_coordinator(self, coordinator: Any) -> None:
        """Route this client's chat turns through a shared batch barrier.

        Set by a seed sweep, which is the only ORGANON shape that batches: a
        campaign's own turns are sequential and cannot be submitted together.
        """

        if coordinator is not None and self.phase_spend is not None:
            raise PhaseSpendError("use a synchronous sweep with the shared phase ledger")
        self._batch = coordinator

    def create_batch(
        self,
        *,
        endpoint: str,
        model: str,
        requests: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        if not requests:
            raise ValueError("a batch needs at least one request")
        # `endpoint` must be serialized before `requests`; dict order is
        # preserved by json.dumps, so build the body in the required order.
        payload: dict[str, Any] = {
            "endpoint": endpoint,
            "model": model,
            "completion_window": "24h",
            "requests": [dict(request) for request in requests],
        }
        response = self._request(
            "POST", f"{self.batch_base_url}/batches", payload
        )
        return response.body

    def get_batch(self, batch_id: str) -> Mapping[str, Any]:
        response = self._request(
            "GET", f"{self.batch_base_url}/batches/{batch_id}"
        )
        return response.body

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_models(payload: Mapping[str, Any]) -> tuple[OpenRouterModel, ...]:
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            raise OpenRouterProtocolError("model response has no data array")
        models: list[OpenRouterModel] = []
        for raw in raw_models:
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                continue
            architecture = raw.get("architecture")
            architecture = architecture if isinstance(architecture, dict) else {}
            output_modalities = architecture.get("output_modalities")
            output_modalities = (
                [str(item) for item in output_modalities]
                if isinstance(output_modalities, list)
                else []
            )
            input_modalities = architecture.get("input_modalities")
            input_modalities = (
                [str(item) for item in input_modalities]
                if isinstance(input_modalities, list)
                else []
            )
            # A chat entrant must accept and emit text. Embedding and
            # image-only endpoints cannot run a campaign.
            emits_text = "text" in output_modalities or not output_modalities
            accepts_text = "text" in input_modalities or not input_modalities
            chat_capable = emits_text and accepts_text
            top_provider = raw.get("top_provider")
            top_provider = top_provider if isinstance(top_provider, dict) else {}
            pricing = raw.get("pricing")
            pricing = pricing if isinstance(pricing, dict) else {}
            supported = raw.get("supported_parameters")
            supported = (
                tuple(str(item) for item in supported)
                if isinstance(supported, list)
                else ()
            )
            models.append(
                OpenRouterModel(
                    id=raw["id"],
                    display_name=str(raw.get("name") or raw["id"]),
                    kind="chat" if chat_capable else "unknown",
                    chat_capable=chat_capable,
                    context_length=_positive_int(raw.get("context_length")),
                    max_context_length=_positive_int(
                        top_provider.get("context_length")
                    )
                    or _positive_int(raw.get("context_length")),
                    loaded=True,
                    max_parallel=None,
                    quantization=None,
                    parameters=None,
                    trained_for_tool_use=("tools" in supported) or None,
                    source="openrouter",
                    raw=dict(raw),
                    prompt_usd_per_million=_price_per_million(pricing, "prompt"),
                    completion_usd_per_million=_price_per_million(
                        pricing, "completion"
                    ),
                    cache_read_usd_per_million=_price_per_million(
                        pricing, "input_cache_read"
                    ),
                    cache_write_usd_per_million=_price_per_million(
                        pricing, "input_cache_write"
                    ),
                    request_usd=(
                        float(pricing["request"])
                        if isinstance(pricing.get("request"), (str, int, float))
                        else None
                    ),
                    supported_parameters=supported,
                    canonical_slug=(
                        str(raw["canonical_slug"])
                        if isinstance(raw.get("canonical_slug"), str)
                        else None
                    ),
                )
            )
        return tuple(models)

    def discover_models(self, *, refresh: bool = False) -> tuple[OpenRouterModel, ...]:
        with self._lock:
            if self._models is not None and not refresh:
                return self._models
            try:
                response = self._request(
                    "GET",
                    f"{self.base_url}/models",
                    timeout=self.discovery_timeout,
                )
                models = self._parse_models(response.body)
            except OpenRouterError as exc:
                raise ModelDiscoveryError(f"openrouter: {exc}") from exc
            if not models:
                raise ModelDiscoveryError("OpenRouter returned an empty catalogue")
            self._models = models
            self._by_id = {model.id: model for model in models}
            return models

    def first_chat_model(
        self, models: Sequence[LMStudioModel] | None = None
    ) -> OpenRouterModel:
        """Return the configured default model.

        OpenRouter lists hundreds of models, so there is no meaningful "first"
        one. An entrant must be named explicitly, either through
        ``settings.default_model`` or the ``--model`` flag.
        """

        default = self.settings.default_model
        if not default:
            raise ModelDiscoveryError(
                "OpenRouter has no implicit default model; pass --model with an "
                "exact catalogue ID (see `organon models --provider openrouter`)"
            )
        candidates = models if models is not None else self.discover_models()
        for model in candidates:
            if model.id == default:
                if not model.chat_capable:
                    raise ModelDiscoveryError(f"model {default!r} is not chat-capable")
                return model  # type: ignore[return-value]
        raise ModelDiscoveryError(f"model {default!r} is not in the OpenRouter catalogue")

    def model_info(self, model_id: str) -> OpenRouterModel | None:
        if not self._by_id:
            try:
                self.discover_models()
            except ModelDiscoveryError:
                return None
        return self._by_id.get(model_id)

    def context_length(self, model_id: str) -> int:
        """Return the campaign context ceiling for a model.

        Capped at ``settings.context_cap`` so every entrant is compared under
        one compaction budget rather than one determined by how large a context
        each vendor happens to sell.
        """

        model = self.model_info(model_id)
        if model is not None:
            length = model.context_length or model.max_context_length
        else:
            length = None
        resolved = length or self.fallback_context_length
        if self.context_cap is not None:
            resolved = min(resolved, self.context_cap)
        return resolved

    get_context_length = context_length

    # ------------------------------------------------------------------ #
    # Cache annotation
    # ------------------------------------------------------------------ #

    def _annotate_prompt_cache(
        self, payload: dict[str, Any], model: str
    ) -> tuple[dict[str, Any], list[int]]:
        """Place provider cache breakpoints on the longest stable prefix."""
        from organon.qwen_next_prompt_count import MODEL as QWEN_NEXT, PIN as QWEN_NEXT_PIN

        policy = self.cache_policy
        if not policy.enabled:
            return payload, []
        family = cache_family(model)
        if (family in IMPLICIT_CACHE_FAMILIES or model in {"google/gemini-4-neon", "google/gemini-4-hydrogen", "google/gemini-4-carbon", "google/gemini-3.8-flash"}
                or (model == QWEN_NEXT and self.settings.provider_only == (QWEN_NEXT_PIN,))):
            return payload, []
        anthropic_style = family in ANTHROPIC_STYLE_FAMILIES
        openai_style = family in OPENAI_STYLE_FAMILIES
        if not anthropic_style and not openai_style:
            return payload, []

        messages: list[Mapping[str, Any]] = list(payload["messages"])
        if len(messages) < 2:
            return payload, []
        minimum = minimum_cacheable_tokens(model, policy)
        digests = _prefix_digests(messages)
        markable = [index for index, message in enumerate(messages) if _is_markable(message)]
        if not markable:
            return payload, []

        # Tool definitions sit ahead of the messages in the cached prefix, so
        # they count toward the provider minimum. In ORGANON they are both the
        # largest and the most stable part of every request, which is what makes
        # the charter breakpoint worth placing from the very first turn.
        cumulative: list[int] = []
        running = _estimate_tokens(
            json.dumps(payload.get("tools") or [], separators=(",", ":"), default=str)
        )
        for message in messages:
            running += _estimate_tokens(_message_text(message))
            cumulative.append(running)

        anchors: list[int] = []

        # 1. The immutable charter block. It is identical across every turn and
        #    every agent, so it is the highest-value breakpoint in the run.
        system_end = _leading_system_block_end(messages)
        if system_end is not None and cumulative[system_end] >= minimum:
            anchors.append(system_end)

        # 2. The deepest prefix already written to a provider cache. Re-marking
        #    it is a pure read: no new cache-write multiplier is incurred.
        last_stable = max((index for index in markable if index <= len(messages) - 2), default=None)
        known_anchor: int | None = None
        if last_stable is not None:
            for index in reversed([i for i in markable if i <= last_stable]):
                if index in anchors:
                    break
                if self._anchors.contains(digests[index]):
                    known_anchor = index
                    break
        if known_anchor is not None and known_anchor not in anchors:
            anchors.append(known_anchor)

        # 3. A new rolling breakpoint, but only once enough uncached text has
        #    accumulated to clear the provider minimum. Writing a breakpoint per
        #    turn would pay the write multiplier on every small delta.
        if last_stable is not None and last_stable not in anchors:
            baseline = max(anchors, default=None)
            grown = cumulative[last_stable] - (
                cumulative[baseline] if baseline is not None else 0
            )
            if grown >= minimum:
                anchors.append(last_stable)
                self._anchors.add(digests[last_stable])

        if not anchors:
            return payload, []
        anchors = sorted(set(anchors))[-policy.max_breakpoints :]

        if anthropic_style:
            marker_key = "cache_control"
            marker: dict[str, Any] = {"type": "ephemeral"}
            if policy.ttl:
                marker["ttl"] = policy.ttl
        else:
            marker_key = "prompt_cache_breakpoint"
            marker = {"mode": "explicit"}

        annotated = list(messages)
        for index in anchors:
            annotated[index] = _mark_message(annotated[index], marker_key, marker)
        payload["messages"] = annotated

        if openai_style:
            options: dict[str, Any] = {"mode": "explicit"}
            if policy.ttl:
                options["ttl"] = policy.ttl
            payload["prompt_cache_options"] = options
        return payload, anchors

    def _provider_preferences(self, model: str) -> dict[str, Any] | None:
        settings = self.settings
        preferences: dict[str, Any] = {}
        order = list(settings.provider_order)
        if not order and self.phase_spend is not None:
            order = list(self.phase_spend.provider_orders.get(model, ()))
        if order:
            preferences["order"] = order
        if settings.provider_only:
            preferences["only"] = list(settings.provider_only)
        if settings.provider_ignore:
            preferences["ignore"] = list(settings.provider_ignore)
        if settings.provider_sort:
            preferences["sort"] = settings.provider_sort
        if settings.data_collection:
            preferences["data_collection"] = settings.data_collection
        if not settings.allow_fallbacks or order:
            preferences["allow_fallbacks"] = settings.allow_fallbacks
        if settings.require_parameters:
            # Without this a provider that silently drops `seed` or `tools` can
            # be selected, which would break both determinism and tool calling.
            preferences["require_parameters"] = True
        max_price: dict[str, float] = {}
        if settings.max_price_prompt is not None:
            max_price["prompt"] = settings.max_price_prompt
        if settings.max_price_completion is not None:
            max_price["completion"] = settings.max_price_completion
        if max_price:
            preferences["max_price"] = max_price
        return self._refresh_provider_preferences(model, preferences) if preferences or self._is_multi_provider_free(model) else None

    @staticmethod
    def _session_id(messages: Sequence[Mapping[str, Any]]) -> str:
        """Stable per-conversation key for provider cache affinity."""

        seed_text = _message_text(messages[0]) if messages else ""
        return "organon-" + sha256(seed_text.encode("utf-8")).hexdigest()[:32]

    # ------------------------------------------------------------------ #
    # Spend accounting
    # ------------------------------------------------------------------ #

    def _check_spend_limit(self) -> None:
        limit = self.settings.max_spend_usd
        if self.phase_spend is not None and self.phase_spend.spend_review is not None:
            return
        if limit is None:
            return
        with self._cost_lock:
            spent = self.cost.cost_usd
        if spent >= limit:
            raise OpenRouterSpendLimitExceeded(
                f"OpenRouter spend limit reached: ${spent:.4f} of ${limit:.4f}"
            )

    def wait_for_spend_review(self) -> None:
        """Trusted between-request gate; does not modify request state or counters."""
        if self.phase_spend is not None:
            self.phase_spend.wait_for_spend_review()

    @property
    def review_pause_seconds(self) -> float:
        phase = self.phase_spend
        return phase.spend_review.pause_seconds if phase is not None and phase.spend_review is not None else 0.0

    def _estimated_cost(self, model: str, usage: OpenRouterUsage) -> float:
        """Price a usage record locally, for cache-hit savings attribution."""

        info = self.model_info(model)
        if info is None:
            return 0.0
        prompt_rate = (info.prompt_usd_per_million or 0.0) / 1_000_000.0
        completion_rate = (info.completion_usd_per_million or 0.0) / 1_000_000.0
        return (usage.prompt_tokens or 0) * prompt_rate + (
            usage.completion_tokens or 0
        ) * completion_rate

    def _record(
        self,
        model: str,
        usage: OpenRouterUsage | None,
        *,
        origin: str,
        response_cache_hit: bool,
        batched: bool = False,
    ) -> None:
        with self._cost_lock:
            self.cost.requests += 1
            if origin == "upstream":
                self.cost.upstream_requests += 1
                if batched:
                    self.cost.batched_requests += 1
            elif origin == "local_cache":
                self.cost.local_cache_hits += 1
            elif origin == "inflight_dedupe":
                self.cost.inflight_dedupe_hits += 1
            if response_cache_hit:
                self.cost.response_cache_hits += 1
            if usage is None:
                return
            self.cost.prompt_tokens += usage.prompt_tokens or 0
            self.cost.completion_tokens += usage.completion_tokens or 0
            self.cost.cached_prompt_tokens += usage.cached_tokens
            self.cost.cache_write_tokens += usage.cache_write_tokens
            if usage.reasoning_tokens is None:
                self.cost.requests_without_reasoning_split += 1
                self.cost.unattributed_completion_tokens += usage.completion_tokens or 0
            else:
                self.cost.reasoning_tokens += usage.reasoning_tokens
            if origin == "upstream" and not response_cache_hit:
                self.cost.cost_usd += usage.cost_usd
                if batched:
                    # Batch tokens bill at half the standard rate, so the
                    # billed amount is also exactly the amount avoided.
                    self.cost.avoided_usd += usage.cost_usd
                # A prompt-cache read is billed at a fraction of input price;
                # attribute the difference between the two to savings.
                info = self.model_info(model)
                if info is not None and usage.cached_tokens:
                    prompt_rate = (info.prompt_usd_per_million or 0.0) / 1_000_000.0
                    read_rate = (
                        info.cache_read_usd_per_million
                        if info.cache_read_usd_per_million is not None
                        else (info.prompt_usd_per_million or 0.0) * 0.1
                    ) / 1_000_000.0
                    self.cost.avoided_usd += max(
                        usage.cached_tokens * (prompt_rate - read_rate), 0.0
                    )
            else:
                self.cost.avoided_usd += self._estimated_cost(model, usage)

    def cost_report(self) -> dict[str, Any]:
        with self._cost_lock:
            report = self.cost.as_dict()
        if self.phase_spend is not None:
            report["phase_spend"] = self.phase_spend.report()
        return report

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #

    def count_rendered_prompt(self, payload: dict[str, Any]) -> int:
        from organon.prompt_count import count_rendered_prompt
        wire = self._chat_wire_payload(payload, payload["model"])
        return count_rendered_prompt(wire, backend="openrouter", base_url=self.base_url)

    def _chat_wire_payload(self, payload, model):
        wire, _ = self._annotate_prompt_cache(dict(payload), model)
        if model in {"google/gemini-4-neon", "google/gemini-4-hydrogen", "google/gemini-4-carbon", "google/gemini-3.8-flash"}:
            # Google's native sampler owns these values for Neon.
            for key in ("temperature", "top_p", "top_k"):
                wire.pop(key, None)
        effort = self.settings.reasoning_effort
        if effort is not None:
            if effort not in {"provider", "medium", "high"}:
                raise ValueError(f"Unsupported campaign reasoning effort {effort!r}")
            wire.pop("reasoning_effort", None)
            existing_reasoning = wire.get("reasoning")
            # Preserve explicit per-call reasoning overrides (e.g. {"effort": "none"}
            # or {"exclude": True} for compaction), while still normalizing the
            # legacy v1 handoff override {"effort": "low", "max_tokens": 16384}.
            has_explicit_override = (
                isinstance(existing_reasoning, Mapping)
                and existing_reasoning != {"effort": "low", "max_tokens": 16384}
            )
            if not has_explicit_override:
                if effort == "provider":
                    wire.pop("reasoning", None)
                else:
                    wire["reasoning"] = {"effort": effort}
        preferences = self._provider_preferences(model)
        if preferences is not None:
            wire.setdefault("provider", preferences)
        if not self.settings.sampling_seed:
            wire.pop("seed", None)
        return wire

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        extra: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        require_usage: bool = True,
        credit_meter: CreditMeter | None = None,
        agent_id: str | None = None,
    ) -> OpenRouterChatResult:
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        # Validate metering prerequisites before inference, matching the LM
        # Studio client: a malformed caller must not spend real money on tokens
        # that can never reach the ledger.
        if credit_meter is not None and (
            not isinstance(agent_id, str) or not agent_id
        ):
            raise ValueError("agent_id is required when metering chat usage")
        if credit_meter is not None and credit_meter.exhausted:
            raise ValueError("cannot request metered inference with zero credits")

        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(message) for message in messages],
        }
        if tools is not None:
            payload["tools"] = [dict(tool) for tool in tools]
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if extra:
            if self.phase_spend is not None and "provider" in extra:
                raise PhaseSpendError("phase routing is controlled by its verified policy")
            overlap = set(payload).intersection(extra)
            if overlap:
                raise ValueError(f"extra cannot override fields: {sorted(overlap)}")
            if self.settings.stream_liveness_seconds is not None and (
                {"stream", "stream_options", "debug"} & extra.keys()
            ):
                raise ValueError("stream options are controlled by the OpenRouter settings")
            payload.update(extra)

        # Hashed before annotation so breakpoint placement never invalidates a
        # stored answer, and before routing so cache entries stay portable. The
        # seed is part of the digest even when it is not sent: two turns the
        # caller meant to sample differently must stay distinct requests here,
        # whatever the transport is allowed to forward.
        # Independent phase repeats must reach the provider even when their first
        # prompt, tools, temperature and universe seed are identical.
        digest = os.urandom(16).hex() if self.phase_spend is not None else LocalResponseCache.digest_for(payload)
        if seed is not None and not self.settings.sampling_seed:
            payload.pop("seed", None)

        started = time.monotonic()
        response, origin = self._fetch(payload, model, digest, timeout)
        elapsed = time.monotonic() - started

        result = self._build_result(
            response,
            model=model,
            origin=origin,
            require_usage=require_usage or credit_meter is not None,
            latency_seconds=elapsed,
        )
        self._record(
            model,
            result.usage if isinstance(result.usage, OpenRouterUsage) else None,
            origin=origin,
            response_cache_hit=result.response_cache_status == "HIT",
            batched=result.batched,
        )
        if credit_meter is not None:
            assert result.usage is not None
            assert agent_id is not None
            credit_meter.charge_tokens(
                agent_id=agent_id,
                total_tokens=result.usage.total_tokens,
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                reasoning_tokens=result.usage.reasoning_tokens,
            )
        return result

    def _fetch(
        self,
        payload: dict[str, Any],
        model: str,
        digest: str,
        timeout: float | None,
    ) -> tuple[Mapping[str, Any], str]:
        if self.local_cache is not None:
            cached = self.local_cache.get(digest)
            if cached is not None:
                return cached, "local_cache"

        pending: _Pending | None = None
        owner = False
        with self._lock:
            existing = self._inflight.get(digest)
            if existing is None:
                pending = _Pending()
                self._inflight[digest] = pending
                owner = True
            else:
                pending = existing
        assert pending is not None

        if not owner:
            pending.event.wait()
            if pending.error is not None:
                raise pending.error
            assert pending.response is not None
            return pending.response, "inflight_dedupe"

        try:
            self._check_spend_limit()
            request_payload = self._chat_wire_payload(payload, model)
            if self._batch is not None:
                # Batched turns are answered asynchronously, so neither the
                # response cache nor sticky session routing applies to them.
                body = dict(self._batch.submit_request(request_payload))
                body["_organon_batched"] = True
            else:
                headers = self._headers(response_cache=self.settings.response_cache)
                if self.settings.sticky_sessions:
                    headers["x-session-id"] = self._session_id(payload["messages"])
                response = self._request(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    request_payload,
                    headers=headers,
                    timeout=timeout,
                )
                body = dict(response.body)
                status = response.header("x-openrouter-cache-status")
                if status:
                    body["_organon_response_cache_status"] = status
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(digest, None)
            pending.error = exc
            pending.event.set()
            raise
        if self.local_cache is not None:
            self.local_cache.put(digest, body)
        with self._lock:
            self._inflight.pop(digest, None)
        pending.response = body
        pending.event.set()
        return body, "upstream"

    def _build_result(
        self,
        response: Mapping[str, Any],
        *,
        model: str,
        origin: str,
        require_usage: bool,
        latency_seconds: float,
    ) -> OpenRouterChatResult:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenRouterProtocolError("chat response has no first choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise OpenRouterProtocolError("chat response choice has no message")
        raw_usage = response.get("usage")
        allow_sep_reasoning = bool(
            self.phase_spend is not None and model in self.phase_spend.free_models
        )
        usage = (
            OpenRouterUsage.from_payload(
                raw_usage,
                allow_reasoning_gt_completion=allow_sep_reasoning,
            )
            if isinstance(raw_usage, dict)
            else None
        )
        if require_usage and (usage is None or usage.completion_tokens is None):
            raise OpenRouterProtocolError(
                "chat response omitted required completion usage counters"
            )
        cache_status = response.get("_organon_response_cache_status")
        return OpenRouterChatResult(
            model=str(response.get("model") or model),
            message=dict(message),
            content=message.get("content"),
            tool_calls=LMStudioClient._parse_tool_calls(message),
            finish_reason=(
                str(choice["finish_reason"])
                if choice.get("finish_reason") is not None
                else None
            ),
            usage=usage,
            raw=dict(response),
            provider=(
                str(response["provider"])
                if isinstance(response.get("provider"), str)
                else None
            ),
            cost_usd=usage.cost_usd if usage is not None else 0.0,
            cache_origin=origin,
            response_cache_status=(
                str(cache_status) if isinstance(cache_status, str) else None
            ),
            native_finish_reason=(
                str(choice["native_finish_reason"])
                if choice.get("native_finish_reason") is not None
                else None
            ),
            latency_seconds=latency_seconds,
            batched=bool(response.get("_organon_batched")),
        )

    # ------------------------------------------------------------------ #
    # Batching
    # ------------------------------------------------------------------ #

    def chat_many(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        concurrency: int = 4,
        raise_on_error: bool = False,
    ) -> list[OpenRouterChatResult | BaseException]:
        """Issue several chat requests concurrently.

        OpenRouter has no discounted offline batch endpoint, so "batching" here
        means bounded concurrent dispatch. Local caching and in-flight
        deduplication still apply, so duplicate requests inside one batch cost
        a single upstream call.
        """

        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if not requests:
            return []

        def call(request: Mapping[str, Any]) -> OpenRouterChatResult | BaseException:
            try:
                return self.chat(**request)
            except Exception as exc:  # recorded per request, never lost
                return exc

        with ThreadPoolExecutor(max_workers=min(concurrency, len(requests))) as pool:
            results = list(pool.map(call, requests))

        if raise_on_error:
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        return results


def _replace(settings: OpenRouterSettings, **changes: Any) -> OpenRouterSettings:
    data = dict(settings.__dict__)
    data.update(changes)
    return OpenRouterSettings(**data)


# How many tokens a campaign actually moves per credit it spends.
#
# The estimator used to assume this was 1,000: charge one credit per thousand
# tokens, so a 2,000-credit budget buys two million tokens.  That assumption is
# wrong by one to two orders of magnitude, and v14 is where it was measured.
# Only *billed* tokens are charged, every read tool was free, and every free
# round trip re-sends the whole conversation prefix, so the tokens a provider
# meters are dominated by traffic the credit meter never sees:
#
#     V4 Flash    8.89 M tokens / 1536 credits =  5,787 per credit
#     V4 Pro     25.30 M tokens / 1533 credits = 16,504 per credit
#     Qwen3.8-27B 0.95 M tokens /  535 credits =  1,770 per credit
#
# The expected case takes the middle of that range and the upper bound takes
# the worst observed, so "worst case" is now something a campaign has actually
# come in under rather than a figure the first paid run exceeded by 3.6x.
# Neither is a guarantee: the guarantee is `--max-spend-usd`, which refuses
# requests at a hard ceiling, and it is the only thing that should be trusted
# to stop a runaway.
# The spread is the point.  A single multiplier cannot fit a range this wide,
# and pretending otherwise is how the old estimator came in 5.5x under on the
# talkative arm while landing within 30% on the quiet one.  Callers should
# quote the interval, not the midpoint.
MIN_OBSERVED_TOKENS_PER_CREDIT = 1_800.0
MEASURED_TOKENS_PER_CREDIT = 5_800.0
WORST_OBSERVED_TOKENS_PER_CREDIT = 16_600.0


def estimate_campaign_cost_usd(
    model: OpenRouterModel,
    *,
    credits: float,
    token_price_per_1k: float = 1.0,
    completion_share: float = 0.25,
    cache_hit_rate: float = 0.0,
    tokens_per_credit: float = MEASURED_TOKENS_PER_CREDIT,
) -> float:
    """Estimate the dollar cost of one campaign from its credit budget.

    The campaign charges for generated completions, including reasoning. Provider
    charges also cover the input sent on each request. The default throughput
    multipliers were measured on v14 under its visible-only credit policy.
    """

    if credits <= 0 or token_price_per_1k <= 0:
        return 0.0
    if not 0.0 <= completion_share <= 1.0 or not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError("completion_share and cache_hit_rate must be in 0..1")
    if tokens_per_credit <= 0:
        raise ValueError("tokens_per_credit must be positive")
    total_tokens = (credits / token_price_per_1k) * tokens_per_credit
    completion_tokens = total_tokens * completion_share
    prompt_tokens = total_tokens - completion_tokens
    prompt_rate = (model.prompt_usd_per_million or 0.0) / 1_000_000.0
    completion_rate = (model.completion_usd_per_million or 0.0) / 1_000_000.0
    read_rate = (
        model.cache_read_usd_per_million
        if model.cache_read_usd_per_million is not None
        else (model.prompt_usd_per_million or 0.0) * 0.1
    ) / 1_000_000.0
    cached = prompt_tokens * cache_hit_rate
    uncached = prompt_tokens - cached
    return uncached * prompt_rate + cached * read_rate + completion_tokens * completion_rate
