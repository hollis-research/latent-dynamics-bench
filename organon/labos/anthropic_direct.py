"""Direct Anthropic Messages API client for ORGANON / LDB campaigns.

Speaks directly to ``https://api.anthropic.com/v1/messages`` (``anthropic-version: 2023-06-01``)
with zero OpenRouter routing or spend, while presenting a drop-in interface compatible
with :class:`~organon.labos.openrouter.OpenRouterClient`, :class:`~workcell.runtime.WorkcellRuntime`,
and ``scripts/run_o010_3model_ladder.py``.

Key features:
- Full OpenAI-style chat/tool-calling translation to Anthropic Messages API
  (``system``, alternating ``user``/``assistant`` turns, parallel ``tool_use``/``tool_result``
  merging, image content blocks, and verbatim ``thinking``/``redacted_thinking`` +
  ``signature`` round-tripping across turns).
- Explicit prompt caching (``cache_control: {"type": "ephemeral"}``) placed across
  tools, system prompt, prior anchor, and trailing conversation history while strictly
  enforcing Anthropic's hard maximum of 4 breakpoints per request.
- Model-aware adaptive thinking & effort mapping (``thinking`` + ``output_config.effort``)
  for ``claude-haiku-5-5``, ``claude-sonnet-5-5``, ``claude-opus-5-5``, and
  ``claude-fable-5-2``, including clean thinking disable/minimization for bounded
  compaction handoff calls.
- Native SSE streaming parser (supporting large ``max_tokens`` up to 128k without
  Anthropic non-streaming timeout rejections) alongside synchronous JSON responses.
- Exact ``Decimal`` USD cost calculation from Anthropic's ``usage`` counters
  (``input_tokens``, ``cache_creation_input_tokens``, ``cache_read_input_tokens``,
  ``cache_creation.ephemeral_{5m,1h}_input_tokens``, ``output_tokens``), including
  Haiku 5.5's >=100k long-context tier, tagged with ``provider="anthropic_direct"``.
- Isolated SQLite spend ledger (:class:`AnthropicDirectLedger`) budgeting strictly
  against a configurable Anthropic credit limit without ever touching
  OpenRouter's ``phase-spend*.sqlite3`` ledgers or caps.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from email.utils import parsedate_to_datetime
from hashlib import sha256
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import sqlite3
from threading import RLock
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

from .credits import CreditMeter
from .lmstudio import (
    LMStudioClient,
    LMStudioModel,
    ModelDiscoveryError,
    TransportCeiling,
)
from .openrouter import (
    CachePolicy,
    CostReport,
    HTTPResponse,
    HTTPTransport,
    OpenRouterChatResult,
    OpenRouterConnectTimeout,
    OpenRouterError,
    OpenRouterHTTPError,
    OpenRouterModel,
    OpenRouterProtocolError,
    OpenRouterSpendLimitExceeded,
    OpenRouterStreamInterrupted,
    OpenRouterUnavailable,
    OpenRouterUsage,
    _AnchorRegistry,
    _DirectInferenceRedirects,
    _TimedHTTPSHandler,
)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
API_KEY_ENVIRONMENT_VARIABLE = "ANTHROPIC_API_KEY"
PROVIDER_NAME = "anthropic_direct"
DEFAULT_CONTEXT_CAP = 128_000
DEFAULT_POOL_LIMIT_USD = Decimal("100.00")
MAX_CACHE_BREAKPOINTS = 4

_SQLITE_TIMEOUT_SECONDS = 60.0
_SQLITE_BUSY_TIMEOUT_MS = 60_000

_VALID_EFFORTS = frozenset({"provider", "none", "low", "medium", "high", "xhigh", "max"})
_ACTIVE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_CACHEABLE_BLOCK_TYPES = frozenset({"text", "tool_use", "tool_result", "image", "document"})
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)
_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")

# --------------------------------------------------------------------------- #
# Exceptions (subclass OpenRouterError hierarchy for seamless WorkcellRuntime
# compaction fallback, retry, and recoverable-snapshot compatibility)
# --------------------------------------------------------------------------- #


class AnthropicDirectError(OpenRouterError):
    """Base error for direct Anthropic Messages API calls."""


class AnthropicDirectHTTPError(OpenRouterHTTPError, AnthropicDirectError):
    """HTTP error returned by the Anthropic Messages API."""

    def __init__(
        self,
        status: int,
        url: str,
        body: str = "",
        *,
        retry_after: float | None = None,
        request_id: str | None = None,
        error_type: str | None = None,
    ) -> None:
        self.request_id = request_id
        self.error_type = error_type
        super().__init__(
            status,
            url,
            body,
            retry_after=retry_after,
            generation_id=request_id,
        )
        self.args = (
            f"Anthropic Messages API returned HTTP {status} for {url}: {body[:300]}",
        )


class AnthropicDirectProtocolError(OpenRouterProtocolError, AnthropicDirectError):
    """Raised when an Anthropic Messages API response has an invalid shape."""


class AnthropicDirectStreamInterrupted(OpenRouterStreamInterrupted, AnthropicDirectError):
    """Raised when an Anthropic SSE stream fails before delivering a complete message."""


class AnthropicDirectUnavailable(OpenRouterUnavailable, AnthropicDirectError):
    """Raised after retryable Anthropic transport failures are exhausted."""


class AnthropicDirectConnectTimeout(OpenRouterConnectTimeout):
    """Raised when the initial HTTPS connection to Anthropic times out before send."""


class AnthropicDirectSpendLimitExceeded(OpenRouterSpendLimitExceeded, AnthropicDirectError):
    """Raised before dispatching a request that would exceed the Anthropic credit pool or draw cap."""


# --------------------------------------------------------------------------- #
# Official Anthropic direct pricing & model registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AnthropicPricingTier:
    """Anthropic direct pricing rates in USD per 1,000,000 tokens."""

    min_prompt_tokens: int
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    cache_read_usd_per_million: Decimal
    cache_write_5m_usd_per_million: Decimal
    cache_write_1h_usd_per_million: Decimal


@dataclass(frozen=True)
class AnthropicModelSpec:
    """Model metadata, thinking policy, and official Anthropic direct pricing."""

    api_model_id: str
    display_name: str
    openrouter_id: str
    dated_snapshot: str
    context_length: int = 1_000_000
    max_output_tokens: int = 128_000
    default_effort: str = "high"
    minimum_cacheable_tokens: int = 1_024
    # How to honor an explicit disable-thinking request (e.g. compaction effort="none"):
    # - "disabled": send {"type": "disabled"} and strip prior thinking blocks
    # - "between_tools": send {"type": "between_tools"} (turns off up-front thinking on Sonnet 5.5)
    # - "adaptive_low_omitted": send {"type": "adaptive", "display": "omitted"} + effort="low"
    #   (Opus 5.5 and Fable 5.2 enforce mandatory adaptive thinking and reject "disabled" with HTTP 400)
    thinking_disable_mode: str = "disabled"
    pricing_tiers: tuple[AnthropicPricingTier, ...] = ()

    @property
    def base_pricing(self) -> AnthropicPricingTier:
        return self.pricing_tiers[0]

    def pricing_for_prompt_tokens(self, total_prompt_tokens: int) -> AnthropicPricingTier:
        selected = self.pricing_tiers[0]
        for tier in self.pricing_tiers:
            if total_prompt_tokens >= tier.min_prompt_tokens:
                selected = tier
        return selected

    def worst_case_rates_per_token(self, total_prompt_tokens: int) -> tuple[Decimal, Decimal]:
        """Upper-bound (input_per_token, output_per_token) for conservative pre-dispatch reservation."""
        tier = self.pricing_for_prompt_tokens(total_prompt_tokens)
        max_in = max(
            tier.input_usd_per_million,
            tier.cache_read_usd_per_million,
            tier.cache_write_5m_usd_per_million,
            tier.cache_write_1h_usd_per_million,
        )
        return max_in / Decimal("1000000"), tier.output_usd_per_million / Decimal("1000000")

    def to_openrouter_model(self) -> OpenRouterModel:
        base = self.base_pricing
        return OpenRouterModel(
            id=self.api_model_id,
            display_name=self.display_name,
            kind="chat",
            chat_capable=True,
            context_length=self.context_length,
            max_context_length=self.context_length,
            loaded=True,
            max_parallel=None,
            quantization=None,
            parameters=None,
            trained_for_tool_use=True,
            source=PROVIDER_NAME,
            raw={
                "id": self.api_model_id,
                "display_name": self.display_name,
                "dated_snapshot": self.dated_snapshot,
                "openrouter_id": self.openrouter_id,
                "provider": PROVIDER_NAME,
                "max_output_tokens": self.max_output_tokens,
            },
            prompt_usd_per_million=float(base.input_usd_per_million),
            completion_usd_per_million=float(base.output_usd_per_million),
            cache_read_usd_per_million=float(base.cache_read_usd_per_million),
            cache_write_usd_per_million=float(base.cache_write_5m_usd_per_million),
            request_usd=0.0,
            supported_parameters=("tools", "tool_choice", "max_tokens", "thinking", "output_config"),
            canonical_slug=self.api_model_id,
        )


ANTHROPIC_MODEL_SPECS: dict[str, AnthropicModelSpec] = {
    "claude-haiku-5-5": AnthropicModelSpec(
        api_model_id="claude-haiku-5-5",
        display_name="Anthropic Direct: Claude Haiku 5.5",
        openrouter_id="anthropic/claude-haiku-5.5",
        dated_snapshot="claude-haiku-5-5-20261007",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="medium",
        minimum_cacheable_tokens=512,
        thinking_disable_mode="disabled",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("0.10"),
                output_usd_per_million=Decimal("0.50"),
                cache_read_usd_per_million=Decimal("0.01"),
                cache_write_5m_usd_per_million=Decimal("0.125"),
                cache_write_1h_usd_per_million=Decimal("0.20"),
            ),
            AnthropicPricingTier(
                min_prompt_tokens=100_000,
                input_usd_per_million=Decimal("0.50"),
                output_usd_per_million=Decimal("2.50"),
                cache_read_usd_per_million=Decimal("0.05"),
                cache_write_5m_usd_per_million=Decimal("0.625"),
                cache_write_1h_usd_per_million=Decimal("1.00"),
            ),
        ),
    ),
    "claude-sonnet-5-5": AnthropicModelSpec(
        api_model_id="claude-sonnet-5-5",
        display_name="Anthropic Direct: Claude Sonnet 5.5",
        openrouter_id="anthropic/claude-sonnet-5.5",
        dated_snapshot="claude-sonnet-5-5-20260928",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="high",
        minimum_cacheable_tokens=512,
        thinking_disable_mode="between_tools",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("2.00"),
                output_usd_per_million=Decimal("10.00"),
                cache_read_usd_per_million=Decimal("0.10"),
                cache_write_5m_usd_per_million=Decimal("2.50"),
                cache_write_1h_usd_per_million=Decimal("4.00"),
            ),
        ),
    ),
    "claude-opus-5-5": AnthropicModelSpec(
        api_model_id="claude-opus-5-5",
        display_name="Anthropic Direct: Claude Opus 5.5",
        openrouter_id="anthropic/claude-opus-5.5",
        dated_snapshot="claude-opus-5-5-20260921",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="medium",
        minimum_cacheable_tokens=1_024,
        thinking_disable_mode="adaptive_low_omitted",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("4.00"),
                output_usd_per_million=Decimal("20.00"),
                cache_read_usd_per_million=Decimal("0.20"),
                cache_write_5m_usd_per_million=Decimal("5.00"),
                cache_write_1h_usd_per_million=Decimal("8.00"),
            ),
        ),
    ),
    "claude-sonnet-5-6": AnthropicModelSpec(
        api_model_id="claude-sonnet-5-6",
        display_name="Anthropic Direct: Claude Sonnet 5.6",
        openrouter_id="anthropic/claude-sonnet-5.6",
        dated_snapshot="claude-sonnet-5-6-20261221",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="high",
        minimum_cacheable_tokens=1_024,
        thinking_disable_mode="adaptive_low_omitted",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("2.00"),
                output_usd_per_million=Decimal("10.00"),
                cache_read_usd_per_million=Decimal("0.10"),
                cache_write_5m_usd_per_million=Decimal("2.50"),
                cache_write_1h_usd_per_million=Decimal("4.00"),
            ),
        ),
    ),
    "claude-opus-5-6": AnthropicModelSpec(
        api_model_id="claude-opus-5-6",
        display_name="Anthropic Direct: Claude Opus 5.6",
        openrouter_id="anthropic/claude-opus-5.6",
        dated_snapshot="claude-opus-5-6-20261221",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="high",
        minimum_cacheable_tokens=1_024,
        thinking_disable_mode="adaptive_low_omitted",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("4.00"),
                output_usd_per_million=Decimal("20.00"),
                cache_read_usd_per_million=Decimal("0.20"),
                cache_write_5m_usd_per_million=Decimal("5.00"),
                cache_write_1h_usd_per_million=Decimal("8.00"),
            ),
        ),
    ),
    "claude-fable-5-2": AnthropicModelSpec(
        api_model_id="claude-fable-5-2",
        display_name="Anthropic Direct: Claude Fable 5.2",
        openrouter_id="anthropic/claude-fable-5.2",
        dated_snapshot="claude-fable-5-2-20261109",
        context_length=1_000_000,
        max_output_tokens=128_000,
        default_effort="high",
        minimum_cacheable_tokens=1_024,
        thinking_disable_mode="adaptive_low_omitted",
        pricing_tiers=(
            AnthropicPricingTier(
                min_prompt_tokens=0,
                input_usd_per_million=Decimal("8.00"),
                output_usd_per_million=Decimal("40.00"),
                cache_read_usd_per_million=Decimal("0.20"),
                cache_write_5m_usd_per_million=Decimal("10.00"),
                cache_write_1h_usd_per_million=Decimal("16.00"),
            ),
        ),
    ),
}

_MODEL_ALIAS_TO_API_ID: dict[str, str] = {
    "claude-haiku-5-5": "claude-haiku-5-5",
    "claude-haiku-5.5": "claude-haiku-5-5",
    "anthropic/claude-haiku-5.5": "claude-haiku-5-5",
    "anthropic/claude-haiku-5-5": "claude-haiku-5-5",
    "haiku-5.5": "claude-haiku-5-5",
    "haiku-5.5-direct": "claude-haiku-5-5",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "anthropic/claude-sonnet-5.5": "claude-sonnet-5-5",
    "anthropic/claude-sonnet-5-5": "claude-sonnet-5-5",
    "sonnet-5.5": "claude-sonnet-5-5",
    "sonnet-5.5-direct": "claude-sonnet-5-5",
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-opus-5.5": "claude-opus-5-5",
    "anthropic/claude-opus-5.5": "claude-opus-5-5",
    "anthropic/claude-opus-5-5": "claude-opus-5-5",
    "opus-5.5": "claude-opus-5-5",
    "opus-5.5-direct": "claude-opus-5-5",
    "claude-sonnet-5-6": "claude-sonnet-5-6",
    "claude-sonnet-5.6": "claude-sonnet-5-6",
    "anthropic/claude-sonnet-5.6": "claude-sonnet-5-6",
    "anthropic/claude-sonnet-5-6": "claude-sonnet-5-6",
    "sonnet-5.6": "claude-sonnet-5-6",
    "sonnet-5.6-direct": "claude-sonnet-5-6",
    "claude-opus-5-6": "claude-opus-5-6",
    "claude-opus-5.6": "claude-opus-5-6",
    "anthropic/claude-opus-5.6": "claude-opus-5-6",
    "anthropic/claude-opus-5-6": "claude-opus-5-6",
    "opus-5.6": "claude-opus-5-6",
    "opus-5.6-direct": "claude-opus-5-6",
    "claude-fable-5-2": "claude-fable-5-2",
    "claude-fable-5.2": "claude-fable-5-2",
    "anthropic/claude-fable-5.2": "claude-fable-5-2",
    "anthropic/claude-fable-5-2": "claude-fable-5-2",
    "fable-5.2": "claude-fable-5-2",
    "fable-5.2-direct": "claude-fable-5-2",
}

ANTHROPIC_DIRECT_ALIAS_MAP: dict[str, str] = {
    "haiku-5.5": "haiku-5.5-direct",
    "haiku-5.5-vertex": "haiku-5.5-direct",
    "sonnet-5.5": "sonnet-5.5-direct",
    "opus-5.5": "opus-5.5-direct",
    "sonnet-5.6": "sonnet-5.6-direct",
    "opus-5.6": "opus-5.6-direct",
    "fable-5.2": "fable-5.2-direct",
    "haiku-5.5-direct": "haiku-5.5-direct",
    "sonnet-5.5-direct": "sonnet-5.5-direct",
    "opus-5.5-direct": "opus-5.5-direct",
    "sonnet-5.6-direct": "sonnet-5.6-direct",
    "opus-5.6-direct": "opus-5.6-direct",
    "fable-5.2-direct": "fable-5.2-direct",
}


def resolve_canonical_model_alias(
    model: str,
    *,
    anthropic_direct: bool = False,
    extra_args: Sequence[str] = (),
) -> str:
    """Resolve canonical model alias identically across supervisor and ladder runner."""
    normalized = str(model or "").strip()
    if isinstance(extra_args, str):
        tokens = tuple(extra_args.split())
    else:
        tokens = tuple(str(tok).strip() for tok in extra_args)
    has_direct_flag = bool(anthropic_direct) or any(tok == "--anthropic-direct" for tok in tokens)
    if has_direct_flag:
        if normalized in ANTHROPIC_DIRECT_ALIAS_MAP:
            return ANTHROPIC_DIRECT_ALIAS_MAP[normalized]
        raise ValueError(
            "--anthropic-direct is only supported for Anthropic models "
            f"({sorted(ANTHROPIC_DIRECT_ALIAS_MAP)}), got {model!r}"
        )
    return normalized


def resolve_anthropic_model_id(model: str) -> str:
    """Normalize an alias or OpenRouter ID to an Anthropic direct Messages API model ID."""
    raw = str(model or "").strip()
    if not raw:
        raise ValueError("model must be non-empty")
    lowered = raw.lower()
    if lowered in _MODEL_ALIAS_TO_API_ID:
        return _MODEL_ALIAS_TO_API_ID[lowered]
    stripped = raw[len("anthropic/") :] if lowered.startswith("anthropic/") else raw
    if stripped.lower() in _MODEL_ALIAS_TO_API_ID:
        return _MODEL_ALIAS_TO_API_ID[stripped.lower()]
    # Preserve explicit dated snapshots (e.g. claude-sonnet-5-5-20260928) while fixing dot versions.
    m = _DATE_SUFFIX_RE.search(stripped)
    if m:
        stem = stripped[: m.start()].lower()
        if stem in _MODEL_ALIAS_TO_API_ID:
            return f"{_MODEL_ALIAS_TO_API_ID[stem]}{m.group(0)}"
    return stripped


def get_anthropic_model_spec(model: str) -> AnthropicModelSpec | None:
    """Look up official model metadata and pricing for a direct Anthropic model ID."""
    api_id = resolve_anthropic_model_id(model)
    if api_id in ANTHROPIC_MODEL_SPECS:
        return ANTHROPIC_MODEL_SPECS[api_id]
    base = _DATE_SUFFIX_RE.sub("", api_id).lower()
    if base in ANTHROPIC_MODEL_SPECS:
        return ANTHROPIC_MODEL_SPECS[base]
    mapped = _MODEL_ALIAS_TO_API_ID.get(base)
    if mapped and mapped in ANTHROPIC_MODEL_SPECS:
        return ANTHROPIC_MODEL_SPECS[mapped]
    return None


def _non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _decimal(value: Any) -> Decimal:
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"invalid decimal dollar amount: {value!r}") from exc
    if not d.is_finite() or d < 0:
        raise ValueError(f"dollar amount must be finite and non-negative: {value!r}")
    return d


def _nanodollars(value: Decimal, *, limit: bool = False) -> int:
    rounding = ROUND_FLOOR if limit else ROUND_CEILING
    return int((value * Decimal("1000000000")).to_integral_value(rounding=rounding))


def compute_anthropic_cost_breakdown(
    model: str,
    usage: Mapping[str, Any],
    *,
    cache_ttl: str | None = None,
) -> dict[str, Any]:
    """Compute exact USD cost breakdown from Anthropic Messages API ``usage`` fields.

    In Anthropic's Messages API:
    - ``input_tokens`` is the uncached input token count (excluding cache writes & reads).
    - ``cache_creation_input_tokens`` is tokens written to the prompt cache.
    - ``cache_read_input_tokens`` is tokens read from the prompt cache.
    - Total prompt tokens = ``input_tokens + cache_creation_input_tokens + cache_read_input_tokens``.
    - ``output_tokens`` includes visible text, tool_use JSON, and thinking tokens.
    """
    spec = get_anthropic_model_spec(model)
    if spec is None:
        raise AnthropicDirectError(
            f"No official direct Anthropic pricing table entry for model {model!r}"
        )

    uncached_input = _non_neg_int(usage.get("input_tokens"))
    cache_write_total = _non_neg_int(usage.get("cache_creation_input_tokens"))
    cache_read = _non_neg_int(usage.get("cache_read_input_tokens"))
    output_tokens = _non_neg_int(usage.get("output_tokens"))
    total_prompt = uncached_input + cache_write_total + cache_read

    tier = spec.pricing_for_prompt_tokens(total_prompt)
    million = Decimal("1000000")

    # Separate 5m vs 1h cache writes when Anthropic supplies the nested breakdown.
    cw_5m = 0
    cw_1h = 0
    cc = usage.get("cache_creation")
    if isinstance(cc, Mapping):
        raw_5m = _non_neg_int(cc.get("ephemeral_5m_input_tokens"))
        raw_1h = _non_neg_int(cc.get("ephemeral_1h_input_tokens"))
        if raw_5m + raw_1h > 0:
            cw_5m = raw_5m
            cw_1h = raw_1h
            remainder = max(0, cache_write_total - (cw_5m + cw_1h))
            if remainder:
                if cache_ttl == "1h":
                    cw_1h += remainder
                else:
                    cw_5m += remainder
            elif cache_write_total == 0:
                cache_write_total = cw_5m + cw_1h
                total_prompt = uncached_input + cache_write_total + cache_read
                tier = spec.pricing_for_prompt_tokens(total_prompt)
        else:
            if cache_ttl == "1h":
                cw_1h = cache_write_total
            else:
                cw_5m = cache_write_total
    else:
        if cache_ttl == "1h":
            cw_1h = cache_write_total
        else:
            cw_5m = cache_write_total

    input_cost = (Decimal(uncached_input) * tier.input_usd_per_million) / million
    cw_5m_cost = (Decimal(cw_5m) * tier.cache_write_5m_usd_per_million) / million
    cw_1h_cost = (Decimal(cw_1h) * tier.cache_write_1h_usd_per_million) / million
    cache_write_cost = cw_5m_cost + cw_1h_cost
    cache_read_cost = (Decimal(cache_read) * tier.cache_read_usd_per_million) / million
    output_cost = (Decimal(output_tokens) * tier.output_usd_per_million) / million
    total_cost = input_cost + cache_write_cost + cache_read_cost + output_cost

    # Uncached-equivalent cost for savings attribution (all input tokens at base input rate).
    uncached_input_equiv = (Decimal(total_prompt) * tier.input_usd_per_million) / million
    avoided_cost = max(Decimal("0"), (uncached_input_equiv + output_cost) - total_cost)

    tier_label = (
        f">={tier.min_prompt_tokens}_long_context"
        if tier.min_prompt_tokens > 0
        else "standard"
    )
    return {
        "provider": PROVIDER_NAME,
        "model": spec.api_model_id,
        "pricing_tier": tier_label,
        "uncached_input_tokens": uncached_input,
        "cache_creation_input_tokens": cache_write_total,
        "cache_creation_5m_tokens": cw_5m,
        "cache_creation_1h_tokens": cw_1h,
        "cache_read_input_tokens": cache_read,
        "total_prompt_tokens": total_prompt,
        "output_tokens": output_tokens,
        "input_cost_usd": float(input_cost),
        "cache_write_cost_usd": float(cache_write_cost),
        "cache_read_cost_usd": float(cache_read_cost),
        "output_cost_usd": float(output_cost),
        "total_cost_usd": float(total_cost),
        "total_cost_decimal": total_cost,
        "avoided_cost_usd": float(avoided_cost),
    }


def compute_anthropic_cost_usd(
    model: str,
    usage: Mapping[str, Any],
    *,
    cache_ttl: str | None = None,
) -> float:
    """Return exact USD cost for one Anthropic Messages API response."""
    return float(
        compute_anthropic_cost_breakdown(model, usage, cache_ttl=cache_ttl)["total_cost_usd"]
    )


def estimate_anthropic_l3_run_cost(
    model: str,
    *,
    requests: int = 100,
    avg_prompt_tokens: int = 75_000,
    avg_completion_tokens: int = 900,
    cache_hit_fraction: float = 0.90,
    cache_write_fraction: float = 0.08,
    cache_ttl: str | None = None,
) -> dict[str, Any]:
    """Estimate cached vs uncached L3 campaign cost for a direct Anthropic model."""
    spec = get_anthropic_model_spec(model)
    if spec is None:
        raise ValueError(f"Unknown Anthropic model {model!r}")
    uncached_frac = max(0.0, 1.0 - cache_hit_fraction - cache_write_fraction)
    per_req_cached_usage = {
        "input_tokens": int(round(avg_prompt_tokens * uncached_frac)),
        "cache_creation_input_tokens": int(round(avg_prompt_tokens * cache_write_fraction)),
        "cache_read_input_tokens": int(round(avg_prompt_tokens * cache_hit_fraction)),
        "output_tokens": int(avg_completion_tokens),
    }
    per_req_uncached_usage = {
        "input_tokens": int(avg_prompt_tokens),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": int(avg_completion_tokens),
    }
    cached_one = compute_anthropic_cost_usd(spec.api_model_id, per_req_cached_usage, cache_ttl=cache_ttl)
    uncached_one = compute_anthropic_cost_usd(spec.api_model_id, per_req_uncached_usage, cache_ttl=cache_ttl)
    return {
        "model": spec.api_model_id,
        "provider": PROVIDER_NAME,
        "assumptions": {
            "requests": requests,
            "avg_prompt_tokens": avg_prompt_tokens,
            "avg_completion_tokens": avg_completion_tokens,
            "cache_hit_fraction": cache_hit_fraction,
            "cache_write_fraction": cache_write_fraction,
        },
        "cached_run_usd": round(cached_one * requests, 4),
        "uncached_run_usd": round(uncached_one * requests, 4),
        "savings_fraction": round(
            1.0 - (cached_one / uncached_one), 4
        ) if uncached_one > 0 else 0.0,
    }


# --------------------------------------------------------------------------- #
# Isolated Anthropic Direct SQLite Spend Ledger
# --------------------------------------------------------------------------- #


class AnthropicDirectLedger:
    """Durable WAL SQLite spend ledger isolated strictly to direct Anthropic calls.

    Never shares a database or budget cap with OpenRouter ``PhaseSpend`` ledgers.
    Every attempt is tagged with ``provider='anthropic_direct'``.
    """

    def __init__(
        self,
        ledger_path: Path | str,
        *,
        pool_limit_usd: Decimal | float | str = DEFAULT_POOL_LIMIT_USD,
        draw_limit_usd: Decimal | float | str | None = None,
    ) -> None:
        self.path = Path(ledger_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pool_limit_usd = _decimal(pool_limit_usd)
        self.pool_limit_nanos = _nanodollars(self.pool_limit_usd, limit=True)
        self.draw_limit_usd = _decimal(draw_limit_usd) if draw_limit_usd is not None else None
        self.draw_limit_nanos = (
            _nanodollars(self.draw_limit_usd, limit=True)
            if self.draw_limit_usd is not None
            else None
        )
        self._ensure_wal_mode()
        with self._transaction() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS anthropic_budget (
                    id INTEGER PRIMARY KEY,
                    provider TEXT NOT NULL,
                    pool_limit_nanos INTEGER NOT NULL
                )
                """
            )
            db.execute(
                "INSERT OR IGNORE INTO anthropic_budget VALUES (1, ?, ?)",
                (PROVIDER_NAME, self.pool_limit_nanos),
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS anthropic_attempts (
                    id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT 'anthropic_direct',
                    owner INTEGER NOT NULL,
                    reserved_nanos INTEGER NOT NULL,
                    billed_nanos INTEGER,
                    status TEXT NOT NULL,
                    request_id TEXT,
                    message_id TEXT,
                    input_tokens INTEGER,
                    cache_creation_input_tokens INTEGER,
                    cache_read_input_tokens INTEGER,
                    output_tokens INTEGER,
                    cost_usd TEXT,
                    pricing_tier TEXT,
                    started TEXT DEFAULT CURRENT_TIMESTAMP,
                    settled TEXT,
                    error TEXT
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=_SQLITE_TIMEOUT_SECONDS)
        db.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        db.execute("PRAGMA synchronous=NORMAL")
        return db

    def _ensure_wal_mode(self) -> None:
        for attempt in range(25):
            db = sqlite3.connect(self.path, timeout=_SQLITE_TIMEOUT_SECONDS)
            try:
                db.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
                mode = db.execute("PRAGMA journal_mode").fetchone()
                if not mode or str(mode[0]).lower() != "wal":
                    db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" not in msg and "busy" not in msg) or attempt == 24:
                    raise
            finally:
                db.close()
            time.sleep(min(0.25, 0.01 * (1.3**attempt)) + random.uniform(0.0, 0.01))

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    @staticmethod
    def estimate_reservation_nanos(
        model: str,
        *,
        wire_payload: Mapping[str, Any],
        max_output_tokens: int,
    ) -> tuple[int, dict[str, Any]]:
        """Conservative pre-dispatch reservation from UTF-8 wire size + max_tokens."""
        spec = get_anthropic_model_spec(model)
        if spec is None:
            raise AnthropicDirectError(f"Unknown Anthropic model {model!r} for reservation")
        wire_fields = {
            k: wire_payload[k]
            for k in ("system", "messages", "tools", "tool_choice")
            if k in wire_payload
        }
        wire_bytes = json.dumps(
            wire_fields,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        est_tokens = max(1, (len(wire_bytes) * 10 + 28) // 29)
        margin = max(1_024, (est_tokens * 20 + 99) // 100)
        bounded_input = min(spec.context_length, est_tokens + margin)
        bounded_output = min(spec.max_output_tokens, max(1, int(max_output_tokens)))
        in_rate, out_rate = spec.worst_case_rates_per_token(bounded_input)
        reserved_usd = Decimal(bounded_input) * in_rate + Decimal(bounded_output) * out_rate
        reserved_nanos = _nanodollars(reserved_usd)
        bound = {
            "input_tokens_estimate": est_tokens,
            "reserved_input_tokens": bounded_input,
            "requested_output_tokens": bounded_output,
            "counter_method": "anthropic_wire_utf8_bytes_2.9_plus_margin_v1",
            "reservation_usd": round(reserved_nanos / 1e9, 6),
        }
        return reserved_nanos, bound

    def reserve(
        self,
        *,
        run_id: str,
        model: str,
        reserved_nanos: int,
    ) -> int:
        if type(reserved_nanos) is not int or reserved_nanos < 0:
            raise AnthropicDirectError("reserved_nanos must be a non-negative integer")
        with self._transaction() as db:
            pool_used = int(
                db.execute(
                    "SELECT COALESCE(SUM(COALESCE(billed_nanos, reserved_nanos)), 0) "
                    "FROM anthropic_attempts"
                ).fetchone()[0]
            )
            if pool_used + reserved_nanos > self.pool_limit_nanos or pool_used >= self.pool_limit_nanos:
                raise AnthropicDirectSpendLimitExceeded(
                    f"Anthropic direct pool limit reached: "
                    f"used=${pool_used / 1e9:.4f} + reserve=${reserved_nanos / 1e9:.4f} "
                    f"> pool_limit=${self.pool_limit_nanos / 1e9:.2f}"
                )
            if self.draw_limit_nanos is not None:
                draw_used = int(
                    db.execute(
                        "SELECT COALESCE(SUM(COALESCE(billed_nanos, reserved_nanos)), 0) "
                        "FROM anthropic_attempts WHERE run_id=?",
                        (run_id,),
                    ).fetchone()[0]
                )
                if draw_used + reserved_nanos > self.draw_limit_nanos or draw_used >= self.draw_limit_nanos:
                    raise AnthropicDirectSpendLimitExceeded(
                        f"Anthropic direct draw limit reached for {run_id!r}: "
                        f"used=${draw_used / 1e9:.4f} + reserve=${reserved_nanos / 1e9:.4f} "
                        f"> draw_limit=${self.draw_limit_nanos / 1e9:.2f}"
                    )
            cur = db.execute(
                """
                INSERT INTO anthropic_attempts (run_id, model, provider, owner, reserved_nanos, status)
                VALUES (?, ?, ?, ?, ?, 'pending')
                """,
                (run_id, model, PROVIDER_NAME, os.getpid(), reserved_nanos),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def settle(
        self,
        attempt: int,
        *,
        cost_usd: Decimal | float | str,
        request_id: str | None = None,
        message_id: str | None = None,
        breakdown: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        receipt = _decimal(cost_usd)
        billed_nanos = _nanodollars(receipt)
        in_tok = int(breakdown["uncached_input_tokens"]) if breakdown else None
        cw_tok = int(breakdown["cache_creation_input_tokens"]) if breakdown else None
        cr_tok = int(breakdown["cache_read_input_tokens"]) if breakdown else None
        out_tok = int(breakdown["output_tokens"]) if breakdown else None
        tier = str(breakdown["pricing_tier"]) if breakdown and "pricing_tier" in breakdown else None
        with self._transaction() as db:
            db.execute(
                """
                UPDATE anthropic_attempts
                SET billed_nanos=?, status='settled', request_id=COALESCE(?, request_id),
                    message_id=COALESCE(?, message_id),
                    input_tokens=COALESCE(?, input_tokens),
                    cache_creation_input_tokens=COALESCE(?, cache_creation_input_tokens),
                    cache_read_input_tokens=COALESCE(?, cache_read_input_tokens),
                    output_tokens=COALESCE(?, output_tokens),
                    cost_usd=?, pricing_tier=COALESCE(?, pricing_tier),
                    settled=CURRENT_TIMESTAMP, error=COALESCE(?, error)
                WHERE id=? AND status IN ('pending', 'unknown')
                """,
                (
                    billed_nanos,
                    request_id,
                    message_id,
                    in_tok,
                    cw_tok,
                    cr_tok,
                    out_tok,
                    str(receipt),
                    tier,
                    error,
                    attempt,
                ),
            )

    def mark_unknown(
        self,
        attempt: int,
        *,
        request_id: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._transaction() as db:
            db.execute(
                """
                UPDATE anthropic_attempts
                SET status='unknown', request_id=COALESCE(?, request_id),
                    error=COALESCE(?, error)
                WHERE id=? AND status='pending'
                """,
                (request_id, error, attempt),
            )

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def reconcile_dead_reservations(
        self,
        *,
        run_id: str | None = None,
        include_unknown: bool = False,
        billed_nanos: int | None = None,
        error: str | None = None,
        pid_alive_fn: Callable[[int], bool] | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Reconcile outstanding reservations owned by dead local PIDs.

        By default (``billed_nanos=None``), transitions dead-PID ``pending`` rows to
        ``status='unknown'`` while preserving ``reserved_nanos`` holds until an operator
        verifies provider billing. When an operator explicitly supplies ``billed_nanos``
        (e.g., ``billed_nanos=0`` after verifying no provider charge occurred), settles
        dead-PID rows to ``status='settled'`` with that exact billed amount.
        Live-PID rows and already-settled rows are never modified.
        """
        if billed_nanos is not None:
            if isinstance(billed_nanos, bool) or not isinstance(billed_nanos, int) or billed_nanos < 0:
                raise AnthropicDirectError(
                    f"billed_nanos must be a non-negative integer, got {billed_nanos!r}"
                )
        if not self.path.is_file():
            return []

        is_alive = pid_alive_fn if pid_alive_fn is not None else self._pid_is_alive
        target_statuses = ("pending", "unknown") if include_unknown else ("pending",)
        placeholders = ",".join("?" for _ in target_statuses)
        sql = (
            "SELECT id, run_id, model, owner, reserved_nanos, status, request_id, error "
            f"FROM anthropic_attempts WHERE status IN ({placeholders})"
        )
        params: list[Any] = list(target_statuses)
        if run_id is not None:
            sql += " AND run_id=?"
            params.append(str(run_id))
        sql += " ORDER BY id"

        def _apply(db: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = db.execute(sql, tuple(params)).fetchall()
            reconciled: list[dict[str, Any]] = []
            for row in rows:
                att_id = int(row[0])
                row_run_id = str(row[1])
                row_model = str(row[2])
                owner_pid = int(row[3])
                reserved_nanos = int(row[4])
                status_before = str(row[5])
                row_request_id = row[6]
                existing_error = row[7]
                if is_alive(owner_pid):
                    continue
                if billed_nanos is None:
                    if status_before != "pending":
                        continue
                    status_after = "unknown"
                    note = error or "dead_owner_pid_reconciled_unknown"
                    if not dry_run:
                        db.execute(
                            """
                            UPDATE anthropic_attempts
                            SET status='unknown', error=COALESCE(error, ?)
                            WHERE id=? AND status='pending'
                            """,
                            (note, att_id),
                        )
                else:
                    status_after = "settled"
                    note = error or (
                        "dead_owner_pid_released_unbilled"
                        if billed_nanos == 0
                        else "dead_owner_pid_settled"
                    )
                    cost_str = str(Decimal(billed_nanos) / Decimal("1000000000"))
                    if not dry_run:
                        db.execute(
                            """
                            UPDATE anthropic_attempts
                            SET billed_nanos=?, status='settled', cost_usd=?,
                                settled=CURRENT_TIMESTAMP, error=COALESCE(?, error)
                            WHERE id=? AND status IN ('pending', 'unknown')
                            """,
                            (billed_nanos, cost_str, note, att_id),
                        )
                reconciled.append(
                    {
                        "attempt_id": att_id,
                        "run_id": row_run_id,
                        "model": row_model,
                        "owner_pid": owner_pid,
                        "request_id": row_request_id,
                        "reserved_nanos": reserved_nanos,
                        "reserved_usd": reserved_nanos / 1e9,
                        "status_before": status_before,
                        "status_after": status_after,
                        "billed_nanos": billed_nanos,
                        "billed_usd": (billed_nanos / 1e9) if billed_nanos is not None else None,
                        "error": existing_error if (billed_nanos is None and existing_error) else note,
                        "dry_run": bool(dry_run),
                    }
                )
            return reconciled

        if dry_run:
            with closing(self._connect()) as db:
                return _apply(db)
        with self._transaction() as db:
            return _apply(db)

    def reconcile_draw(self, run_id: str) -> dict[str, Any]:
        """Return reconciled per-draw and cumulative pool spend matching ladder schema."""
        if not self.path.is_file():
            return {"ledger": str(self.path), "exists": False, "provider": PROVIDER_NAME}
        with closing(self._connect()) as db:
            draw_rows = db.execute(
                "SELECT status, reserved_nanos, billed_nanos FROM anthropic_attempts WHERE run_id=?",
                (run_id,),
            ).fetchall()
            all_rows = db.execute(
                "SELECT status, reserved_nanos, billed_nanos FROM anthropic_attempts"
            ).fetchall()
        settled_draw = [r for r in draw_rows if r[0] == "settled"]
        draw_reserved = [int(r[1]) for r in draw_rows]
        cumulative_settled_nanos = sum(int(r[2] or 0) for r in all_rows if r[0] == "settled")
        cumulative_held_nanos = sum(
            int(r[1]) for r in all_rows if r[0] in {"pending", "unknown"}
        )
        return {
            "ledger": str(self.path),
            "exists": True,
            "provider": PROVIDER_NAME,
            "program_id": PROVIDER_NAME,
            "draw_id": run_id,
            "run_ledger_attempts": len(draw_rows),
            "run_ledger_settled_count": len(settled_draw),
            "run_ledger_settled_usd": sum(int(r[2] or 0) for r in settled_draw) / 1e9,
            "run_ledger_min_reserved_usd": (min(draw_reserved) / 1e9) if draw_reserved else 0.0,
            "run_ledger_max_reserved_usd": (max(draw_reserved) / 1e9) if draw_reserved else 0.0,
            "run_ledger_unknown_holds": sum(1 for r in draw_rows if r[0] == "unknown"),
            "run_ledger_pending": sum(1 for r in draw_rows if r[0] == "pending"),
            "cumulative_ledger_settled_count": sum(1 for r in all_rows if r[0] == "settled"),
            "cumulative_ledger_settled_usd": cumulative_settled_nanos / 1e9,
            "cumulative_ledger_unknown_holds": sum(1 for r in all_rows if r[0] == "unknown"),
            "cumulative_ledger_pending": sum(1 for r in all_rows if r[0] == "pending"),
            "pool_limit_usd": self.pool_limit_nanos / 1e9,
            "pool_remaining_usd": max(
                0.0, (self.pool_limit_nanos - cumulative_settled_nanos - cumulative_held_nanos) / 1e9
            ),
        }

    def report(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT model, provider, status, COUNT(*),
                       COALESCE(SUM(billed_nanos), 0),
                       SUM(CASE WHEN billed_nanos IS NULL THEN reserved_nanos ELSE 0 END)
                FROM anthropic_attempts
                GROUP BY model, provider, status
                ORDER BY model, status
                """
            ).fetchall()
        billed = sum(int(r[4]) for r in rows)
        held = sum(int(r[5]) for r in rows)
        return {
            "ledger": str(self.path),
            "provider": PROVIDER_NAME,
            "pool_limit_usd": self.pool_limit_nanos / 1e9,
            "billed_usd": billed / 1e9,
            "outstanding_usd": held / 1e9,
            "pool_remaining_usd": max(0.0, (self.pool_limit_nanos - billed - held) / 1e9),
            "by_model": [
                {
                    "model": m,
                    "provider": p,
                    "status": st,
                    "attempts": int(cnt),
                    "billed_usd": int(b) / 1e9,
                    "outstanding_usd": int(h) / 1e9,
                }
                for m, p, st, cnt, b, h in rows
            ],
        }


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AnthropicDirectSettings:
    """Reproducible direct Anthropic Messages API transport settings."""

    base_url: str = DEFAULT_BASE_URL
    anthropic_version: str = ANTHROPIC_API_VERSION
    default_model: str | None = None
    context_cap: int | None = DEFAULT_CONTEXT_CAP
    default_max_tokens: int = 128_000
    timeout_seconds: float = 600.0
    generation_tokens_per_second: float = 0.0
    prefill_tokens_per_second: float = 0.0
    retries: int = 3
    backoff_seconds: float = 1.0
    fallback_context_tokens: int = 128_000

    prompt_cache: bool = True
    prompt_cache_ttl: str | None = None
    prompt_cache_breakpoints: int = MAX_CACHE_BREAKPOINTS

    reasoning_effort: str | None = "high"
    thinking_display: str | None = "summarized"
    strip_sampler_fields: tuple[str, ...] = ("temperature", "top_p", "top_k")

    stream: bool = True
    stream_liveness_seconds: float | None = 300.0
    stream_rate_limit_retries: int = 3

    max_spend_usd: float | None = None
    beta_headers: tuple[str, ...] = ()

    def canonical_dict(self) -> dict[str, Any]:
        return {
            key: (list(value) if isinstance(value, tuple) else value)
            for key, value in self.__dict__.items()
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# Rate-limit parsing & SSE streaming transport
# --------------------------------------------------------------------------- #


def _parse_iso_reset_seconds(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = dt.timestamp() - time.time()
        if not math.isfinite(delta) or delta <= 0:
            return None
        return min(180.0, max(0.5, delta))
    except ValueError:
        return None


def _parse_retry_after_headers(headers: Mapping[str, str]) -> float | None:
    norm = {str(k).lower(): str(v) for k, v in headers.items() if v is not None}
    raw_ra = norm.get("retry-after")
    if raw_ra is not None:
        try:
            val = float(raw_ra)
            if math.isfinite(val) and val >= 0:
                return min(180.0, max(0.5, val))
        except ValueError:
            try:
                dt = parsedate_to_datetime(raw_ra)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = dt.timestamp() - time.time()
                if math.isfinite(delta) and delta > 0:
                    return min(180.0, max(0.5, delta))
            except (TypeError, ValueError, OverflowError, OSError):
                pass
    for key in (
        "anthropic-ratelimit-requests-reset",
        "anthropic-ratelimit-tokens-reset",
        "anthropic-ratelimit-input-tokens-reset",
        "anthropic-ratelimit-output-tokens-reset",
    ):
        delay = _parse_iso_reset_seconds(norm.get(key))
        if delay is not None:
            return delay
    return None


def _parse_anthropic_error_body(body: str) -> tuple[str | None, str | None]:
    if not body or not body.strip():
        return None, None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None, None
    if not isinstance(parsed, Mapping):
        return None, None
    err = parsed.get("error")
    if isinstance(err, Mapping):
        err_type = err.get("type")
        err_msg = err.get("message")
        return (
            str(err_type) if isinstance(err_type, str) else None,
            str(err_msg) if isinstance(err_msg, str) else None,
        )
    return None, None


def _iter_anthropic_sse(
    response: http.client.HTTPResponse, deadline: float
) -> Iterator[tuple[str | None, bytes]]:
    """Yield ``(event_name, data_bytes)`` pairs from an Anthropic SSE stream."""
    partial = b""
    event_name: str | None = None
    data_lines: list[bytes] = []
    while True:
        if time.monotonic() >= deadline:
            raise AnthropicDirectStreamInterrupted(
                "Anthropic Messages API stream exceeded its request deadline"
            )
        chunk = response.read1(16_384)
        if not chunk:
            if data_lines:
                yield event_name, b"\n".join(data_lines)
            return
        if time.monotonic() >= deadline:
            raise AnthropicDirectStreamInterrupted(
                "Anthropic Messages API stream exceeded its request deadline"
            )
        *complete, partial = (partial + chunk).split(b"\n")
        for line in complete:
            line = line.removesuffix(b"\r")
            if not line:
                if data_lines:
                    yield event_name, b"\n".join(data_lines)
                    data_lines.clear()
                event_name = None
            elif line.startswith(b":"):
                continue
            elif line.startswith(b"event:"):
                event_name = line.partition(b":")[2].strip().decode("utf-8", errors="replace")
            elif line == b"data" or line.startswith(b"data:"):
                data_lines.append(line.partition(b":")[2].removeprefix(b" "))


def _read_anthropic_stream(
    response: http.client.HTTPResponse,
    *,
    deadline: float,
) -> dict[str, Any]:
    """Reassemble a complete Anthropic Messages object from SSE events."""
    message: dict[str, Any] = {
        "id": None,
        "type": "message",
        "role": "assistant",
        "model": None,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {},
    }
    blocks: dict[int, dict[str, Any]] = {}
    tool_json_buffers: dict[int, list[str]] = {}
    saw_message_start = False
    saw_message_stop = False

    try:
        for sse_event, data_bytes in _iter_anthropic_sse(response, deadline):
            if not data_bytes:
                continue
            payload = json.loads(data_bytes.decode("utf-8"))
            if not isinstance(payload, dict):
                raise AnthropicDirectStreamInterrupted(
                    "Anthropic SSE event data is not a JSON object"
                )
            ev_type = str(payload.get("type") or sse_event or "").strip()
            if ev_type == "ping":
                continue
            if ev_type == "error":
                err = payload.get("error")
                err_txt = json.dumps(err, ensure_ascii=True) if isinstance(err, Mapping) else str(err)
                raise AnthropicDirectStreamInterrupted(
                    f"Anthropic stream reported error: {err_txt[:500]}",
                    uncertain_receipt=saw_message_start,
                )
            if ev_type == "message_start":
                saw_message_start = True
                start_msg = payload.get("message")
                if not isinstance(start_msg, Mapping):
                    raise AnthropicDirectStreamInterrupted(
                        "Anthropic message_start omitted message object"
                    )
                for key in ("id", "type", "role", "model", "stop_reason", "stop_sequence"):
                    if key in start_msg:
                        message[key] = start_msg[key]
                start_usage = start_msg.get("usage")
                if isinstance(start_usage, Mapping):
                    message["usage"] = copy.deepcopy(dict(start_usage))
            elif ev_type == "content_block_start":
                idx = payload.get("index")
                block = payload.get("content_block")
                if type(idx) is not int or idx < 0 or not isinstance(block, Mapping):
                    raise AnthropicDirectStreamInterrupted(
                        "Anthropic content_block_start had invalid index or block"
                    )
                block_copy = copy.deepcopy(dict(block))
                if block_copy.get("type") == "tool_use":
                    tool_json_buffers[idx] = []
                blocks[idx] = block_copy
            elif ev_type == "content_block_delta":
                idx = payload.get("index")
                delta = payload.get("delta")
                if type(idx) is not int or idx not in blocks or not isinstance(delta, Mapping):
                    raise AnthropicDirectStreamInterrupted(
                        "Anthropic content_block_delta referenced unknown block or invalid delta"
                    )
                block = blocks[idx]
                d_type = delta.get("type")
                if d_type == "text_delta":
                    block["text"] = str(block.get("text") or "") + str(delta.get("text") or "")
                elif d_type == "thinking_delta":
                    block["thinking"] = str(block.get("thinking") or "") + str(delta.get("thinking") or "")
                elif d_type == "signature_delta":
                    block["signature"] = str(block.get("signature") or "") + str(delta.get("signature") or "")
                elif d_type == "input_json_delta":
                    tool_json_buffers.setdefault(idx, []).append(str(delta.get("partial_json") or ""))
            elif ev_type == "content_block_stop":
                idx = payload.get("index")
                if type(idx) is int and idx in blocks and blocks[idx].get("type") == "tool_use":
                    raw_json = "".join(tool_json_buffers.get(idx, ()))
                    if raw_json:
                        try:
                            parsed = json.loads(raw_json)
                            if isinstance(parsed, dict):
                                blocks[idx]["input"] = parsed
                            else:
                                blocks[idx]["_raw_input_json"] = raw_json
                        except json.JSONDecodeError:
                            blocks[idx]["_raw_input_json"] = raw_json
            elif ev_type == "message_delta":
                delta = payload.get("delta")
                if isinstance(delta, Mapping):
                    if "stop_reason" in delta:
                        message["stop_reason"] = delta["stop_reason"]
                    if "stop_sequence" in delta:
                        message["stop_sequence"] = delta["stop_sequence"]
                delta_usage = payload.get("usage")
                if isinstance(delta_usage, Mapping):
                    merged_usage = dict(message.get("usage") or {})
                    for u_key, u_val in delta_usage.items():
                        if u_val is not None:
                            merged_usage[u_key] = copy.deepcopy(u_val)
                    message["usage"] = merged_usage
            elif ev_type == "message_stop":
                saw_message_stop = True
                break
    except AnthropicDirectStreamInterrupted:
        raise
    except TimeoutError as exc:
        raise AnthropicDirectStreamInterrupted(
            "Anthropic Messages API stream liveness timeout",
            uncertain_receipt=saw_message_start,
        ) from exc
    except (ValueError, OSError, http.client.HTTPException) as exc:
        raise AnthropicDirectStreamInterrupted(
            f"Could not read Anthropic Messages API stream: {exc}",
            uncertain_receipt=saw_message_start,
        ) from exc

    if not saw_message_start or not saw_message_stop:
        raise AnthropicDirectStreamInterrupted(
            "Anthropic Messages API stream ended before message_stop",
            uncertain_receipt=saw_message_start,
        )

    ordered_indices = sorted(blocks)
    if ordered_indices and ordered_indices != list(range(len(ordered_indices))):
        raise AnthropicDirectStreamInterrupted(
            "Anthropic Messages API stream omitted a content block index",
            uncertain_receipt=True,
        )
    message["content"] = [blocks[i] for i in ordered_indices]
    return message


def _default_anthropic_transport(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str],
    timeout: float,
    *,
    stream_liveness_seconds: float | None = None,
) -> HTTPResponse:
    body = None
    request_headers = dict(headers)
    is_stream = bool(isinstance(payload, Mapping) and payload.get("stream") is True)
    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request_headers["content-type"] = "application/json"
    if is_stream:
        request_headers["accept"] = "text/event-stream"
    else:
        request_headers.setdefault("accept", "application/json")

    request = urllib.request.Request(
        url, data=body, headers=request_headers, method=method
    )
    request_timeout = (
        min(timeout, stream_liveness_seconds)
        if (is_stream and stream_liveness_seconds is not None)
        else timeout
    )
    deadline = time.monotonic() + timeout
    try:
        opener = urllib.request.build_opener(_TimedHTTPSHandler(), _DirectInferenceRedirects())
        with opener.open(request, timeout=request_timeout) as response:
            response_headers = {
                key.lower(): value for key, value in response.headers.items()
            }
            status = int(response.status)
            if is_stream:
                media_type = response_headers.get("content-type", "").partition(";")[0].strip().lower()
                if media_type == "text/event-stream":
                    streamed = _read_anthropic_stream(response, deadline=deadline)
                    return HTTPResponse(status=status, body=streamed, headers=response_headers)
                # Fall through if a server/proxy replied with plain JSON despite stream=True
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_headers = {
            key.lower(): value for key, value in (exc.headers or {}).items()
        }
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        err_type, _ = _parse_anthropic_error_body(error_body)
        raise AnthropicDirectHTTPError(
            exc.code,
            url,
            error_body,
            retry_after=_parse_retry_after_headers(error_headers),
            request_id=error_headers.get("request-id"),
            error_type=err_type,
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, OpenRouterConnectTimeout):
            raise AnthropicDirectConnectTimeout(str(exc.reason)) from exc
        raise

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AnthropicDirectProtocolError(
            f"Anthropic Messages API returned invalid JSON for {url}"
        ) from exc
    if not isinstance(decoded, dict):
        raise AnthropicDirectProtocolError(
            f"Anthropic Messages API response for {url} is not an object"
        )
    return HTTPResponse(status=status, body=decoded, headers=response_headers)


# --------------------------------------------------------------------------- #
# Message / Tool / Cache / Response translation helpers
# --------------------------------------------------------------------------- #


def _strip_openrouter_endpoint_suffix(token: str) -> str:
    """Strip any OpenRouter endpoint suffix appended to a signed Anthropic thinking block."""
    if "." in token:
        head, _, tail = token.rpartition(".")
        try:
            import base64

            padded = tail + "=" * (-len(tail) % 4)
            meta = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8"))
            if isinstance(meta, dict) and "endpoint_slug" in meta:
                return head
        except Exception:
            pass
    return token


def _strip_cache_control(block: Mapping[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in block.items() if k != "cache_control"}


def _translate_content_part(
    part: Any, *, include_thinking_blocks: bool
) -> dict[str, Any] | None:
    if isinstance(part, str):
        if not part:
            return None
        return {"type": "text", "text": part}
    if not isinstance(part, Mapping):
        text = str(part)
        return {"type": "text", "text": text} if text else None

    p_type = str(part.get("type") or "").strip()
    if p_type == "text":
        text = str(part.get("text") or "")
        if not text:
            return None
        return {"type": "text", "text": text}
    if p_type == "image_url":
        img = part.get("image_url")
        url = img.get("url") if isinstance(img, Mapping) else (img if isinstance(img, str) else "")
        url = str(url or "").strip()
        if not url:
            raise AnthropicDirectProtocolError("image_url block is missing a non-empty url")
        m = _DATA_URI_RE.match(url)
        if m:
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": m.group(1).strip(),
                    "data": m.group(2).strip(),
                },
            }
        return {
            "type": "image",
            "source": {"type": "url", "url": url},
        }
    if p_type in {"image", "document", "tool_use", "tool_result"}:
        return _strip_cache_control(part)
    if p_type == "thinking":
        if not include_thinking_blocks:
            return None
        sig = part.get("signature")
        if not isinstance(sig, str) or not sig:
            return None
        return {
            "type": "thinking",
            "thinking": str(part.get("thinking") or ""),
            "signature": _strip_openrouter_endpoint_suffix(sig),
        }
    if p_type == "redacted_thinking":
        if not include_thinking_blocks:
            return None
        data = part.get("data")
        if not isinstance(data, str) or not data:
            return None
        return {
            "type": "redacted_thinking",
            "data": _strip_openrouter_endpoint_suffix(data),
        }
    # Unknown block with text fallback
    if isinstance(part.get("text"), str) and part["text"]:
        return {"type": "text", "text": part["text"]}
    raise AnthropicDirectProtocolError(f"Unsupported content block type for Anthropic API: {p_type!r}")


def _translate_tool_result_content(raw_content: Any) -> str | list[dict[str, Any]]:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (bytes, bytearray)):
        blocks: list[dict[str, Any]] = []
        for part in raw_content:
            translated = _translate_content_part(part, include_thinking_blocks=False)
            if translated is not None:
                blocks.append(translated)
        return blocks if blocks else ""
    if raw_content is None:
        return ""
    return json.dumps(raw_content, ensure_ascii=False) if isinstance(raw_content, (dict, list)) else str(raw_content)


def _translate_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    include_thinking_blocks: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert OpenAI-format messages into Anthropic ``(system_blocks, api_messages)``."""
    system_blocks: list[dict[str, Any]] = []
    api_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")

        if role in {"system", "developer"}:
            if isinstance(content, str):
                if content.strip():
                    system_blocks.append({"type": "text", "text": content})
            elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
                for part in content:
                    translated = _translate_content_part(part, include_thinking_blocks=False)
                    if translated is not None:
                        if translated.get("type") != "text":
                            raise AnthropicDirectProtocolError(
                                f"Anthropic system prompt supports text blocks only, got {translated.get('type')!r}"
                            )
                        system_blocks.append(translated)
            continue

        if role == "tool":
            tool_call_id = str(msg.get("tool_call_id") or "").strip()
            if not tool_call_id:
                raise AnthropicDirectProtocolError("tool message is missing tool_call_id")
            tr_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": _translate_tool_result_content(content),
            }
            if msg.get("is_error") is True:
                tr_block["is_error"] = True
            blocks = [tr_block]
            target_role = "user"
        elif role == "user":
            blocks = []
            if isinstance(content, str):
                if content:
                    blocks.append({"type": "text", "text": content})
            elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
                for part in content:
                    translated = _translate_content_part(part, include_thinking_blocks=False)
                    if translated is not None:
                        blocks.append(translated)
            elif content is not None:
                text = str(content)
                if text:
                    blocks.append({"type": "text", "text": text})
            if not blocks:
                blocks.append({"type": "text", "text": " "})
            target_role = "user"
        elif role == "assistant":
            blocks = []
            raw_native = msg.get("_anthropic_blocks")
            if isinstance(raw_native, list) and raw_native:
                for blk in raw_native:
                    if not isinstance(blk, Mapping):
                        continue
                    b_type = blk.get("type")
                    if b_type in {"thinking", "redacted_thinking"} and not include_thinking_blocks:
                        continue
                    cleaned = _strip_cache_control(blk)
                    if cleaned.get("type") == "text" and not str(cleaned.get("text") or ""):
                        continue
                    blocks.append(cleaned)
            else:
                # 1. Thinking / redacted_thinking blocks first (in original index order)
                if include_thinking_blocks:
                    raw_details = msg.get("reasoning_details")
                    if isinstance(raw_details, Sequence) and not isinstance(raw_details, (str, bytes)):
                        indexed_details = list(enumerate(raw_details))
                        indexed_details.sort(
                            key=lambda pair: (
                                pair[1].get("index", pair[0])
                                if isinstance(pair[1], Mapping) and isinstance(pair[1].get("index"), int)
                                else pair[0],
                                pair[0],
                            )
                        )
                        for _, detail in indexed_details:
                            if not isinstance(detail, Mapping):
                                continue
                            d_type = detail.get("type")
                            if d_type == "reasoning.text" and isinstance(detail.get("signature"), str) and detail["signature"]:
                                blocks.append(
                                    {
                                        "type": "thinking",
                                        "thinking": str(detail.get("text") or ""),
                                        "signature": _strip_openrouter_endpoint_suffix(detail["signature"]),
                                    }
                                )
                            elif d_type == "reasoning.encrypted" and isinstance(detail.get("data"), str) and detail["data"]:
                                blocks.append(
                                    {
                                        "type": "redacted_thinking",
                                        "data": _strip_openrouter_endpoint_suffix(detail["data"]),
                                    }
                                )
                # 2. Visible text / content parts
                if isinstance(content, str):
                    if content:
                        blocks.append({"type": "text", "text": content})
                elif isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
                    for part in content:
                        translated = _translate_content_part(
                            part, include_thinking_blocks=include_thinking_blocks
                        )
                        if translated is not None:
                            blocks.append(translated)
                # 3. Tool use blocks
                raw_tool_calls = msg.get("tool_calls")
                if isinstance(raw_tool_calls, Sequence) and not isinstance(raw_tool_calls, (str, bytes)):
                    for call in raw_tool_calls:
                        if not isinstance(call, Mapping):
                            continue
                        fn = call.get("function")
                        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
                            continue
                        raw_args = fn.get("arguments", "{}")
                        if isinstance(raw_args, Mapping):
                            tool_input = copy.deepcopy(dict(raw_args))
                        elif isinstance(raw_args, str):
                            try:
                                loaded = json.loads(raw_args) if raw_args.strip() else {}
                                tool_input = loaded if isinstance(loaded, dict) else {"value": loaded}
                            except json.JSONDecodeError:
                                tool_input = {"_raw_arguments": raw_args}
                        else:
                            tool_input = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": str(call.get("id") or ""),
                                "name": fn["name"],
                                "input": tool_input,
                            }
                        )
            if not blocks:
                refusal_txt = msg.get("refusal")
                fallback_txt = str(refusal_txt).strip() if isinstance(refusal_txt, str) and refusal_txt.strip() else "[empty]"
                blocks.append({"type": "text", "text": fallback_txt})
            target_role = "assistant"
        else:
            raise AnthropicDirectProtocolError(f"Unsupported message role for Anthropic API: {role!r}")

        if api_messages and api_messages[-1]["role"] == target_role:
            api_messages[-1]["content"].extend(blocks)
        else:
            api_messages.append({"role": target_role, "content": blocks})

    return system_blocks, api_messages


def _translate_tools(tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    translated: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            fn = tool["function"]
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                raise AnthropicDirectProtocolError("function tool is missing name")
            params = fn.get("parameters")
            schema = (
                copy.deepcopy(dict(params))
                if isinstance(params, Mapping)
                else {"type": "object", "properties": {}}
            )
            entry: dict[str, Any] = {
                "name": name,
                "description": str(fn.get("description") or ""),
                "input_schema": schema,
            }
            translated.append(entry)
        elif "name" in tool and "input_schema" in tool:
            # Already in native Anthropic tool schema format
            translated.append(_strip_cache_control(tool))
        else:
            raise AnthropicDirectProtocolError(
                f"Anthropic direct adapter supports client-side function tools only, got {tool.get('type')!r}"
            )
    return translated


def _translate_tool_choice(
    tool_choice: str | Mapping[str, Any] | None,
    *,
    has_tools: bool,
) -> dict[str, Any] | None:
    if not has_tools or tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        lowered = tool_choice.strip().lower()
        if lowered == "auto":
            return {"type": "auto"}
        if lowered == "none":
            return {"type": "none"}
        if lowered in {"required", "any"}:
            return {"type": "any"}
        raise AnthropicDirectProtocolError(f"Unsupported tool_choice string: {tool_choice!r}")
    if isinstance(tool_choice, Mapping):
        tc_type = str(tool_choice.get("type") or "").strip().lower()
        if tc_type == "function" and isinstance(tool_choice.get("function"), Mapping):
            fn_name = tool_choice["function"].get("name")
            if not isinstance(fn_name, str) or not fn_name:
                raise AnthropicDirectProtocolError("tool_choice.function.name is required")
            return {"type": "tool", "name": fn_name}
        if tc_type in {"auto", "none", "any", "tool"}:
            return copy.deepcopy(dict(tool_choice))
        raise AnthropicDirectProtocolError(f"Unsupported tool_choice mapping: {dict(tool_choice)!r}")
    raise AnthropicDirectProtocolError(f"Unsupported tool_choice type: {type(tool_choice).__name__}")


def _last_cacheable_block_index(content: Sequence[Mapping[str, Any]]) -> int | None:
    for idx in range(len(content) - 1, -1, -1):
        blk = content[idx]
        if not isinstance(blk, Mapping):
            continue
        b_type = blk.get("type")
        if b_type not in _CACHEABLE_BLOCK_TYPES:
            continue
        if b_type == "text" and not str(blk.get("text") or "").strip():
            continue
        return idx
    return None


def _count_cache_control_breakpoints(wire: Mapping[str, Any]) -> int:
    count = 0
    for tool in wire.get("tools") or ():
        if isinstance(tool, Mapping) and "cache_control" in tool:
            count += 1
    sys_val = wire.get("system")
    if isinstance(sys_val, list):
        for blk in sys_val:
            if isinstance(blk, Mapping) and "cache_control" in blk:
                count += 1
    for msg in wire.get("messages") or ():
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, Mapping) and "cache_control" in blk:
                    count += 1
    return count


def _anthropic_message_prefix_digests(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    digests: list[str] = []
    running = sha256()
    for msg in messages:
        running.update(
            json.dumps(msg, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        )
        digests.append(running.hexdigest())
    return digests


_STOP_REASON_MAP: dict[str, tuple[str, str]] = {
    "end_turn": ("stop", "end_turn"),
    "stop_sequence": ("stop", "stop_sequence"),
    "tool_use": ("tool_calls", "tool_use"),
    "max_tokens": ("length", "max_tokens"),
    "refusal": ("content_filter", "refusal"),
    "pause_turn": ("stop", "pause_turn"),
    "model_context_window_exceeded": ("length", "model_context_window_exceeded"),
}


def _map_stop_reason(stop_reason: Any) -> tuple[str | None, str | None]:
    if not isinstance(stop_reason, str) or not stop_reason.strip():
        return None, None
    key = stop_reason.strip().lower()
    if key in _STOP_REASON_MAP:
        return _STOP_REASON_MAP[key]
    return key, key


def _is_canonical_block_order(blocks: Sequence[Mapping[str, Any]]) -> bool:
    """True when blocks follow thinking/redacted_thinking -> text -> tool_use."""
    stage = 0
    for blk in blocks:
        b_type = blk.get("type")
        if b_type in {"thinking", "redacted_thinking"}:
            b_stage = 0
        elif b_type == "text":
            b_stage = 1
        elif b_type == "tool_use":
            b_stage = 2
        else:
            return False
        if b_stage < stage:
            return False
        stage = b_stage
    return True


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class AnthropicDirectClient(TransportCeiling):
    """Direct Anthropic Messages API client with full OpenRouterClient parity."""

    RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        settings: AnthropicDirectSettings | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        fallback_context_length: int | None = None,
        cache_policy: CachePolicy | None = None,
        ledger: AnthropicDirectLedger | None = None,
        run_id: str | None = None,
        enforce_max_tokens: int | None = None,
        discovery_timeout: float = 30.0,
        transport: HTTPTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_rate_limit_wait: Callable[[float, int, str], None] | None = None,
    ) -> None:
        resolved = settings or AnthropicDirectSettings()
        if base_url is not None:
            resolved = _replace_settings(resolved, base_url=base_url)
        if timeout is not None:
            resolved = _replace_settings(resolved, timeout_seconds=float(timeout))
        if max_retries is not None:
            resolved = _replace_settings(resolved, retries=int(max_retries))
        if fallback_context_length is not None:
            resolved = _replace_settings(
                resolved, fallback_context_tokens=int(fallback_context_length)
            )

        if resolved.timeout_seconds <= 0 or discovery_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if resolved.retries < 0 or resolved.backoff_seconds < 0:
            raise ValueError("retry settings cannot be negative")
        if resolved.fallback_context_tokens <= 0:
            raise ValueError("fallback_context_tokens must be positive")
        if resolved.context_cap is not None and resolved.context_cap <= 0:
            raise ValueError("context_cap must be positive when set")
        if resolved.reasoning_effort is not None and resolved.reasoning_effort not in _VALID_EFFORTS:
            raise ValueError(
                f"Unsupported Anthropic reasoning_effort {resolved.reasoning_effort!r}; "
                f"expected one of {sorted(_VALID_EFFORTS)}"
            )
        if not 1 <= resolved.prompt_cache_breakpoints <= MAX_CACHE_BREAKPOINTS:
            raise ValueError(
                f"prompt_cache_breakpoints must be in 1..{MAX_CACHE_BREAKPOINTS}"
            )
        if resolved.stream_liveness_seconds is not None and (
            not math.isfinite(resolved.stream_liveness_seconds)
            or resolved.stream_liveness_seconds <= 0
        ):
            raise ValueError("stream_liveness_seconds must be finite and positive")

        parsed = urlsplit(resolved.base_url.rstrip("/"))
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP URL")
        path = parsed.path.rstrip("/") or "/v1"
        self.base_url = urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")
        self.settings = resolved

        key = api_key if api_key is not None else os.environ.get(API_KEY_ENVIRONMENT_VARIABLE)
        if not key:
            raise AnthropicDirectError(
                f"An Anthropic API key is required; set {API_KEY_ENVIRONMENT_VARIABLE} or pass api_key"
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
        self.ledger = ledger
        self.run_id = run_id or f"anthropic-direct-{os.getpid()}"
        self.phase_spend = None  # Never touch OpenRouter PhaseSpend!
        self._enforce_max_tokens: int | None = (
            int(enforce_max_tokens) if enforce_max_tokens is not None else None
        )
        self.cost = CostReport()
        self._transport: HTTPTransport | None = transport
        self._sleep = sleep
        self.on_rate_limit_wait = on_rate_limit_wait
        self._lock = RLock()
        self._cost_lock = RLock()
        self._anchors = _AnchorRegistry(
            capacity=self.cache_policy.anchor_capacity,
            ttl_seconds=self.cache_policy.effective_anchor_ttl_seconds,
        )

        # Wire-audit telemetry matching _LadderOpenRouterClient
        self.wire_requests_built: int = 0
        self.last_wire_reasoning: Any = None
        self.last_wire_thinking: dict[str, Any] | None = None
        self.last_wire_output_config: dict[str, Any] | None = None
        self.last_wire_max_tokens: int | None = None
        self.last_wire_cache_breakpoints: int = 0
        self.last_wire_provider: dict[str, Any] | None = {"provider": PROVIDER_NAME}

    def __repr__(self) -> str:
        return (
            f"AnthropicDirectClient(model={self.settings.default_model!r}, "
            f"provider={PROVIDER_NAME!r}, "
            f"reasoning_effort={self.settings.reasoning_effort!r}, "
            f"stream={self.settings.stream!r})"
        )

    # ------------------------------------------------------------------ #
    # Discovery & model info
    # ------------------------------------------------------------------ #

    def discover_models(self, *, refresh: bool = False) -> tuple[OpenRouterModel, ...]:
        del refresh
        return tuple(spec.to_openrouter_model() for spec in ANTHROPIC_MODEL_SPECS.values())

    def first_chat_model(
        self, models: Sequence[LMStudioModel] | None = None
    ) -> OpenRouterModel:
        default = self.settings.default_model
        if not default:
            raise ModelDiscoveryError(
                "AnthropicDirectClient has no implicit default model; pass model explicitly"
            )
        api_id = resolve_anthropic_model_id(default)
        candidates = models if models is not None else self.discover_models()
        for model in candidates:
            if model.id == api_id:
                return model  # type: ignore[return-value]
        spec = get_anthropic_model_spec(api_id)
        if spec is not None:
            return spec.to_openrouter_model()
        raise ModelDiscoveryError(f"model {default!r} is not in the Anthropic direct registry")

    def model_info(self, model_id: str) -> OpenRouterModel | None:
        spec = get_anthropic_model_spec(model_id)
        return spec.to_openrouter_model() if spec is not None else None

    def context_length(self, model_id: str) -> int:
        spec = get_anthropic_model_spec(model_id)
        resolved = spec.context_length if spec is not None else self.fallback_context_length
        if self.context_cap is not None:
            resolved = min(resolved, self.context_cap)
        return resolved

    get_context_length = context_length

    # ------------------------------------------------------------------ #
    # Spend-review parity hooks (no-op for OpenRouter SpendReview)
    # ------------------------------------------------------------------ #

    def wait_for_spend_review(self) -> None:
        return None

    @property
    def review_pause_seconds(self) -> float:
        return 0.0

    def _check_spend_limit(self) -> None:
        limit = self.settings.max_spend_usd
        if limit is None:
            return
        with self._cost_lock:
            spent = self.cost.cost_usd
        if spent >= limit:
            raise AnthropicDirectSpendLimitExceeded(
                f"Anthropic direct spend limit reached: ${spent:.4f} of ${limit:.4f}"
            )

    def cost_report(self) -> dict[str, Any]:
        with self._cost_lock:
            report = self.cost.as_dict()
        report["provider"] = PROVIDER_NAME
        if self.ledger is not None:
            report["anthropic_ledger"] = self.ledger.report()
        return report

    # ------------------------------------------------------------------ #
    # Wire payload & prompt-cache annotation
    # ------------------------------------------------------------------ #

    def _headers(self) -> dict[str, str]:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.settings.anthropic_version,
        }
        if self.settings.beta_headers:
            headers["anthropic-beta"] = ",".join(self.settings.beta_headers)
        return headers

    def _resolve_thinking_and_effort(
        self,
        *,
        api_model_id: str,
        reasoning_override: Mapping[str, Any] | None,
        extra_reasoning: Any,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
        """Resolve Anthropic ``(thinking, output_config, include_thinking_blocks)``."""
        spec = get_anthropic_model_spec(api_model_id)
        disable_mode = spec.thinking_disable_mode if spec is not None else "disabled"

        override: Mapping[str, Any] | None = None
        if isinstance(reasoning_override, Mapping):
            override = reasoning_override
        elif isinstance(extra_reasoning, Mapping):
            # Normalize legacy v1 handoff override {"effort": "low", "max_tokens": 16384}
            if extra_reasoning == {"effort": "low", "max_tokens": 16384}:
                override = {"effort": "low"}
            else:
                override = extra_reasoning

        # Determine whether caller asked to disable thinking (e.g. bounded compaction)
        disable_requested = False
        explicit_effort: str | None = None
        if override is not None:
            raw_eff = override.get("effort")
            if isinstance(raw_eff, str) and raw_eff.strip():
                explicit_effort = raw_eff.strip().lower()
            if (
                explicit_effort == "none"
                or override.get("enabled") is False
                or override.get("exclude") is True
                or str(override.get("type") or "").strip().lower() == "disabled"
            ):
                disable_requested = True
        elif self.settings.reasoning_effort == "none":
            disable_requested = True

        if disable_requested:
            if disable_mode == "disabled":
                return {"type": "disabled"}, None, False
            if disable_mode == "between_tools":
                # Sonnet 5.5 rejects {"type": "disabled"} with HTTP 400; "between_tools"
                # disables up-front thinking cleanly without modifying effort mid-conversation.
                return {"type": "between_tools"}, None, True
            # Opus 5.5 & Fable 5.2 enforce mandatory adaptive thinking; use lowest permitted
            # mode (effort="low" + display="omitted") so compaction never hits HTTP 400.
            return {"type": "adaptive", "display": "omitted"}, {"effort": "low"}, True

        effort = explicit_effort if explicit_effort is not None else self.settings.reasoning_effort
        if effort is not None and effort not in _VALID_EFFORTS:
            raise ValueError(f"Unsupported Anthropic reasoning effort {effort!r}")

        thinking: dict[str, Any] = {"type": "adaptive"}
        if self.settings.thinking_display:
            thinking["display"] = self.settings.thinking_display

        if effort in _ACTIVE_EFFORTS:
            output_config: dict[str, Any] | None = {"effort": effort}
        else:
            # effort is None or "provider": let Anthropic apply model default effort.
            output_config = None

        return thinking, output_config, True

    def _apply_prompt_cache_breakpoints(
        self,
        *,
        tools: list[dict[str, Any]],
        system_blocks: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> int:
        """Attach ``cache_control`` breakpoints cleanly across tools, system, and messages.

        Strictly respects ``min(self.cache_policy.max_breakpoints, 4)`` total breakpoints.
        Never attaches ``cache_control`` to ``thinking`` or ``redacted_thinking`` blocks.
        """
        policy = self.cache_policy
        if not policy.enabled:
            return 0

        budget = min(int(policy.max_breakpoints), MAX_CACHE_BREAKPOINTS)
        if budget <= 0:
            return 0

        marker: dict[str, Any] = {"type": "ephemeral"}
        if policy.ttl:
            marker["ttl"] = policy.ttl

        used = 0
        # Prefix evaluation order on Anthropic is strictly: tools -> system -> messages.
        # Reserve at least 1 slot for trailing conversation history when messages exist.
        has_messages = any(
            _last_cacheable_block_index(m.get("content", ())) is not None for m in messages
        )
        prefix_budget = budget - (1 if has_messages else 0)

        # When prefix_budget >= 2, mark BOTH tools[-1] and system[-1].
        # When prefix_budget == 1, marking system[-1] caches both tools + system in one breakpoint.
        if prefix_budget >= 2:
            if tools and used < prefix_budget:
                tools[-1] = {**tools[-1], "cache_control": dict(marker)}
                used += 1
            if system_blocks and used < prefix_budget:
                system_blocks[-1] = {**system_blocks[-1], "cache_control": dict(marker)}
                used += 1
        elif prefix_budget == 1:
            if system_blocks:
                system_blocks[-1] = {**system_blocks[-1], "cache_control": dict(marker)}
                used += 1
            elif tools:
                tools[-1] = {**tools[-1], "cache_control": dict(marker)}
                used += 1

        # 3. Conversation history: deepest known warm anchor + trailing message
        remaining = budget - used
        if remaining > 0 and messages:
            cacheable_indices = [
                idx
                for idx, m in enumerate(messages)
                if _last_cacheable_block_index(m.get("content", ())) is not None
            ]
            if cacheable_indices:
                digests = _anthropic_message_prefix_digests(messages)
                tail_idx = cacheable_indices[-1]
                chosen: list[int] = []

                if remaining >= 2 and len(cacheable_indices) >= 2:
                    # Prefer the deepest previously-cached prefix anchor for immediate hit
                    # even when the trailing message is brand-new (or a compaction prompt).
                    prior_anchor: int | None = None
                    for idx in reversed(cacheable_indices[:-1]):
                        if self._anchors.contains(digests[idx]):
                            prior_anchor = idx
                            break
                    if prior_anchor is None:
                        prior_anchor = cacheable_indices[-2]
                    chosen.append(prior_anchor)

                chosen.append(tail_idx)
                chosen = sorted(set(chosen))[-remaining:]
                for idx in chosen:
                    blk_idx = _last_cacheable_block_index(messages[idx]["content"])
                    assert blk_idx is not None
                    messages[idx]["content"][blk_idx] = {
                        **messages[idx]["content"][blk_idx],
                        "cache_control": dict(marker),
                    }
                    self._anchors.add(digests[idx])
                    used += 1

        return used

    def _build_wire_payload(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra: Mapping[str, Any] | None = None,
        reasoning_override: Mapping[str, Any] | None = None,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        api_model_id = resolve_anthropic_model_id(model)
        spec = get_anthropic_model_spec(api_model_id)
        max_allowed_out = spec.max_output_tokens if spec is not None else self.settings.default_max_tokens

        extra_dict = dict(extra) if extra else {}
        extra_reasoning = extra_dict.pop("reasoning", None)
        extra_dict.pop("reasoning_effort", None)
        extra_dict.pop("provider", None)
        extra_dict.pop("seed", None)
        extra_dict.pop("stream_options", None)

        thinking, output_config, include_thinking_blocks = self._resolve_thinking_and_effort(
            api_model_id=api_model_id,
            reasoning_override=reasoning_override,
            extra_reasoning=extra_reasoning,
        )

        system_blocks, api_messages = _translate_messages(
            messages, include_thinking_blocks=include_thinking_blocks
        )
        if not api_messages:
            raise AnthropicDirectProtocolError(
                "Anthropic Messages API requires at least one non-system message"
            )

        api_tools = _translate_tools(tools)
        api_tool_choice = _translate_tool_choice(tool_choice, has_tools=bool(api_tools))

        breakpoints = self._apply_prompt_cache_breakpoints(
            tools=api_tools,
            system_blocks=system_blocks,
            messages=api_messages,
        )

        # Resolve max_tokens (required positive int on Anthropic Messages API)
        if max_tokens is not None:
            resolved_max_tokens = int(max_tokens)
            if self._enforce_max_tokens is not None:
                resolved_max_tokens = min(resolved_max_tokens, self._enforce_max_tokens)
        elif self._enforce_max_tokens is not None:
            resolved_max_tokens = self._enforce_max_tokens
        else:
            resolved_max_tokens = min(self.settings.default_max_tokens, max_allowed_out)
        if resolved_max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {resolved_max_tokens}")
        if resolved_max_tokens > max_allowed_out:
            resolved_max_tokens = max_allowed_out

        wire: dict[str, Any] = {
            "model": api_model_id,
            "max_tokens": resolved_max_tokens,
            "messages": api_messages,
        }
        if system_blocks:
            wire["system"] = system_blocks
        if api_tools:
            wire["tools"] = api_tools
        if api_tool_choice is not None:
            wire["tool_choice"] = api_tool_choice
        if thinking is not None:
            wire["thinking"] = thinking
        if output_config is not None:
            wire["output_config"] = output_config

        effective_stream = self.settings.stream if stream is None else bool(stream)
        if effective_stream:
            wire["stream"] = True

        # Only attach sampling parameters when thinking is explicitly disabled and not stripped.
        thinking_active = thinking is None or thinking.get("type") != "disabled"
        if temperature is not None and not thinking_active and "temperature" not in self.settings.strip_sampler_fields:
            wire["temperature"] = temperature

        # Pass through safe extra Anthropic fields (e.g. stop_sequences, metadata, service_tier)
        for key in ("stop_sequences", "metadata", "service_tier"):
            if key in extra_dict:
                wire[key] = copy.deepcopy(extra_dict[key])

        if not thinking_active:
            for key in ("top_p", "top_k"):
                if key in extra_dict and key not in self.settings.strip_sampler_fields:
                    wire[key] = extra_dict[key]

        assert _count_cache_control_breakpoints(wire) <= MAX_CACHE_BREAKPOINTS, (
            f"Anthropic cache_control breakpoint cap exceeded: {_count_cache_control_breakpoints(wire)}"
        )

        self.wire_requests_built += 1
        self.last_wire_thinking = copy.deepcopy(thinking) if thinking is not None else None
        self.last_wire_output_config = copy.deepcopy(output_config) if output_config is not None else None
        self.last_wire_max_tokens = resolved_max_tokens
        self.last_wire_cache_breakpoints = breakpoints
        self.last_wire_reasoning = {
            "thinking": self.last_wire_thinking,
            "output_config": self.last_wire_output_config,
        }
        return wire

    # OpenRouter-compatible hook used by run_o010_3model_ladder.py --dry-run
    def _chat_wire_payload(self, payload: Mapping[str, Any], model: str) -> dict[str, Any]:
        known = {"model", "messages", "tools", "tool_choice", "max_tokens", "temperature", "stream", "reasoning_override"}
        extra = {k: v for k, v in payload.items() if k not in known}
        return self._build_wire_payload(
            model=model,
            messages=payload["messages"],
            tools=payload.get("tools"),
            tool_choice=payload.get("tool_choice"),
            max_tokens=payload.get("max_tokens"),
            temperature=payload.get("temperature"),
            extra=extra or None,
            reasoning_override=payload.get("reasoning_override"),
            stream=payload.get("stream"),
        )

    # ------------------------------------------------------------------ #
    # HTTP dispatch with retry & isolated ledger accounting
    # ------------------------------------------------------------------ #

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

    def _dispatch_once(
        self,
        url: str,
        wire: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> HTTPResponse:
        if self._transport is not None:
            return self._transport("POST", url, wire, headers, timeout)
        return _default_anthropic_transport(
            "POST",
            url,
            wire,
            headers,
            timeout,
            stream_liveness_seconds=self.settings.stream_liveness_seconds,
        )

    def _post_messages(
        self,
        wire: Mapping[str, Any],
        *,
        timeout: float | None = None,
    ) -> tuple[HTTPResponse, dict[str, Any]]:
        url = f"{self.base_url}/messages"
        headers = self._headers()
        request_timeout = self.timeout if timeout is None else float(timeout)
        attempts = max(
            self.max_retries,
            self.settings.stream_rate_limit_retries if wire.get("stream") else 0,
        )
        model_id = str(wire["model"])
        last_error: BaseException | None = None

        for attempt_idx in range(attempts + 1):
            ledger_attempt: int | None = None
            if self.ledger is not None:
                reserved_nanos, _ = self.ledger.estimate_reservation_nanos(
                    model_id,
                    wire_payload=wire,
                    max_output_tokens=int(wire["max_tokens"]),
                )
                ledger_attempt = self.ledger.reserve(
                    run_id=self.run_id,
                    model=model_id,
                    reserved_nanos=reserved_nanos,
                )

            try:
                response = self._dispatch_once(url, wire, headers, request_timeout)
                body = response.body
                if body.get("type") == "error":
                    err_obj = body.get("error") if isinstance(body.get("error"), Mapping) else {}
                    err_type = str(err_obj.get("type") or "api_error")
                    status_guess = 429 if err_type == "rate_limit_error" else (529 if err_type == "overloaded_error" else 500)
                    raise AnthropicDirectHTTPError(
                        status_guess,
                        url,
                        json.dumps(body, sort_keys=True),
                        retry_after=_parse_retry_after_headers(response.headers),
                        request_id=response.header("request-id"),
                        error_type=err_type,
                    )
                raw_usage = body.get("usage")
                breakdown = (
                    compute_anthropic_cost_breakdown(
                        model_id,
                        raw_usage,
                        cache_ttl=self.cache_policy.ttl,
                    )
                    if isinstance(raw_usage, Mapping)
                    else {}
                )
                if self.ledger is not None and ledger_attempt is not None:
                    if breakdown:
                        self.ledger.settle(
                            ledger_attempt,
                            cost_usd=breakdown["total_cost_decimal"],
                            request_id=response.header("request-id"),
                            message_id=str(body.get("id") or "") or None,
                            breakdown=breakdown,
                        )
                    else:
                        self.ledger.mark_unknown(
                            ledger_attempt,
                            request_id=response.header("request-id"),
                            error="response omitted usage object",
                        )
                return response, breakdown
            except AnthropicDirectConnectTimeout as exc:
                if self.ledger is not None and ledger_attempt is not None:
                    self.ledger.settle(ledger_attempt, cost_usd=Decimal("0"), error=str(exc))
                last_error = exc
                delay = None
            except AnthropicDirectHTTPError as exc:
                # Anthropic HTTP rejections (4xx, 429, 529, 5xx error envelopes without a message)
                # occur prior to generation and incur zero token billing.
                if self.ledger is not None and ledger_attempt is not None:
                    self.ledger.settle(
                        ledger_attempt,
                        cost_usd=Decimal("0"),
                        request_id=exc.request_id,
                        error=f"HTTP {exc.status} ({exc.error_type or 'error'})",
                    )
                if exc.status not in self.RETRYABLE_STATUS and not (500 <= exc.status < 600):
                    raise
                last_error = exc
                delay = exc.retry_after
                if exc.status in {429, 529}:
                    base_wait = min(
                        120.0, max(1.0, self.backoff_seconds) * (1.8**attempt_idx)
                    ) * random.uniform(0.85, 1.15)
                    delay = min(180.0, max(base_wait, delay or 0.0))
            except AnthropicDirectStreamInterrupted as exc:
                if self.ledger is not None and ledger_attempt is not None:
                    if exc.uncertain_receipt:
                        self.ledger.mark_unknown(ledger_attempt, error=str(exc))
                    else:
                        self.ledger.settle(ledger_attempt, cost_usd=Decimal("0"), error=str(exc))
                raise
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ConnectionError,
                OSError,
            ) as exc:
                if self.ledger is not None and ledger_attempt is not None:
                    self.ledger.mark_unknown(ledger_attempt, error=str(exc))
                last_error = exc
                delay = None
            except BaseException as exc:
                if self.ledger is not None and ledger_attempt is not None:
                    self.ledger.mark_unknown(ledger_attempt, error=str(exc))
                raise

            if attempt_idx < attempts:
                with self._cost_lock:
                    self.cost.retries += 1
                sleep_seconds = (
                    delay
                    if delay is not None
                    else self.backoff_seconds * (2**attempt_idx)
                )
                self._sleep_with_heartbeat(
                    sleep_seconds,
                    attempt_idx,
                    f"anthropic_retry:{model_id}",
                )

        raise AnthropicDirectUnavailable(
            f"Anthropic Messages API request failed after {attempts + 1} attempts: {last_error}"
        ) from last_error

    # ------------------------------------------------------------------ #
    # Response normalization & accounting
    # ------------------------------------------------------------------ #

    def _build_result(
        self,
        response: HTTPResponse,
        breakdown: Mapping[str, Any],
        *,
        requested_model: str,
        require_usage: bool,
        latency_seconds: float,
    ) -> OpenRouterChatResult:
        body = response.body
        raw_content = body.get("content")
        if not isinstance(raw_content, list):
            raise AnthropicDirectProtocolError(
                "Anthropic Messages API response has no content block list"
            )

        stop_reason = body.get("stop_reason")
        finish_reason, native_finish_reason = _map_stop_reason(stop_reason)
        is_refusal = native_finish_reason == "refusal"

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_details: list[dict[str, Any]] = []
        tool_calls_wire: list[dict[str, Any]] = []

        for idx, block in enumerate(raw_content):
            if not isinstance(block, Mapping):
                continue
            b_type = block.get("type")
            if b_type == "thinking":
                t_text = str(block.get("thinking") or "")
                sig = str(block.get("signature") or "")
                if t_text:
                    reasoning_parts.append(t_text)
                detail: dict[str, Any] = {
                    "type": "reasoning.text",
                    "format": "anthropic-claude-v1",
                    "index": idx,
                    "text": t_text,
                }
                if sig:
                    detail["signature"] = sig
                reasoning_details.append(detail)
            elif b_type == "redacted_thinking":
                data = str(block.get("data") or "")
                reasoning_details.append(
                    {
                        "type": "reasoning.encrypted",
                        "format": "anthropic-claude-v1",
                        "index": idx,
                        "data": data,
                    }
                )
            elif b_type == "text":
                text_parts.append(str(block.get("text") or ""))
            elif b_type == "tool_use":
                raw_input_json = block.get("_raw_input_json")
                if isinstance(raw_input_json, str):
                    args_json = raw_input_json
                else:
                    args_obj = block.get("input")
                    args_json = json.dumps(
                        args_obj if isinstance(args_obj, Mapping) else {},
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                tool_calls_wire.append(
                    {
                        "id": str(block.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": args_json,
                        },
                    }
                )

        if is_refusal:
            refusal_text = (
                "\n".join(p for p in text_parts if p).strip()
                or "Anthropic Messages API refused the request (stop_reason=refusal)"
            )
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "refusal": refusal_text,
            }
            if reasoning_parts:
                assistant_message["reasoning"] = "\n\n".join(reasoning_parts)
            if reasoning_details:
                assistant_message["reasoning_details"] = reasoning_details
        else:
            joined_text = "\n".join(text_parts)
            assistant_message = {
                "role": "assistant",
                "content": joined_text if text_parts else (None if tool_calls_wire else ""),
            }
            if tool_calls_wire:
                assistant_message["tool_calls"] = tool_calls_wire
            if reasoning_parts:
                assistant_message["reasoning"] = "\n\n".join(reasoning_parts)
            if reasoning_details:
                assistant_message["reasoning_details"] = reasoning_details
            if raw_content and not _is_canonical_block_order(raw_content):
                assistant_message["_anthropic_blocks"] = copy.deepcopy(raw_content)

        raw_usage = body.get("usage")
        usage: OpenRouterUsage | None = None
        if isinstance(raw_usage, Mapping):
            raw_out = raw_usage.get("output_tokens")
            if raw_out is None or isinstance(raw_out, bool) or not isinstance(raw_out, int) or raw_out < 0:
                if require_usage:
                    raise AnthropicDirectProtocolError(
                        "Anthropic Messages API response omitted valid output_tokens"
                    )
            else:
                uncached_in = _non_neg_int(raw_usage.get("input_tokens"))
                cache_write = _non_neg_int(raw_usage.get("cache_creation_input_tokens"))
                cache_read = _non_neg_int(raw_usage.get("cache_read_input_tokens"))
                total_prompt = uncached_in + cache_write + cache_read
                total_tokens = total_prompt + raw_out
                # Report reasoning_tokens only if explicitly supplied by the API (Invariant 10).
                raw_rt = raw_usage.get("thinking_tokens")
                if raw_rt is None and isinstance(raw_usage.get("output_tokens_details"), Mapping):
                    raw_rt = raw_usage["output_tokens_details"].get("reasoning_tokens")
                reasoning_tokens = (
                    raw_rt
                    if (isinstance(raw_rt, int) and not isinstance(raw_rt, bool) and 0 <= raw_rt <= raw_out)
                    else None
                )
                cost_usd = float(breakdown.get("total_cost_usd", 0.0))
                usage_raw: dict[str, Any] = {
                    **dict(raw_usage),
                    "prompt_tokens": total_prompt,
                    "completion_tokens": raw_out,
                    "total_tokens": total_tokens,
                    "cost": cost_usd,
                    "provider": PROVIDER_NAME,
                    "prompt_tokens_details": {
                        "cached_tokens": cache_read,
                        "cache_write_tokens": cache_write,
                    },
                    "cost_details": {
                        "provider": PROVIDER_NAME,
                        "pricing_tier": breakdown.get("pricing_tier"),
                        "input_cost_usd": breakdown.get("input_cost_usd", 0.0),
                        "cache_write_cost_usd": breakdown.get("cache_write_cost_usd", 0.0),
                        "cache_read_cost_usd": breakdown.get("cache_read_cost_usd", 0.0),
                        "output_cost_usd": breakdown.get("output_cost_usd", 0.0),
                        "upstream_inference_cost": cost_usd,
                    },
                }
                if reasoning_tokens is not None:
                    usage_raw["completion_tokens_details"] = {
                        "reasoning_tokens": reasoning_tokens
                    }
                usage = OpenRouterUsage(
                    prompt_tokens=total_prompt,
                    completion_tokens=raw_out,
                    total_tokens=total_tokens,
                    raw=usage_raw,
                    reasoning_tokens=reasoning_tokens,
                    cached_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    cost_usd=cost_usd,
                    upstream_cost_usd=cost_usd,
                )
        elif require_usage:
            raise AnthropicDirectProtocolError(
                "Anthropic Messages API response omitted required usage object"
            )

        normalized_raw: dict[str, Any] = {
            **dict(body),
            "provider": PROVIDER_NAME,
            "request_id": response.header("request-id"),
            "choices": [
                {
                    "index": 0,
                    "message": dict(assistant_message),
                    "finish_reason": finish_reason,
                    "native_finish_reason": native_finish_reason,
                }
            ],
        }
        return OpenRouterChatResult(
            model=str(body.get("model") or resolve_anthropic_model_id(requested_model)),
            message=assistant_message,
            content=assistant_message.get("content"),
            tool_calls=LMStudioClient._parse_tool_calls(assistant_message),
            finish_reason=finish_reason,
            usage=usage,
            raw=normalized_raw,
            provider=PROVIDER_NAME,
            cost_usd=usage.cost_usd if usage is not None else 0.0,
            cache_origin="upstream",
            response_cache_status=None,
            native_finish_reason=native_finish_reason,
            latency_seconds=latency_seconds,
            batched=False,
        )

    def _record_cost(
        self,
        usage: OpenRouterUsage | None,
        breakdown: Mapping[str, Any],
    ) -> None:
        with self._cost_lock:
            self.cost.requests += 1
            self.cost.upstream_requests += 1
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
            self.cost.cost_usd += usage.cost_usd
            self.cost.avoided_usd += float(breakdown.get("avoided_cost_usd", 0.0))

    # ------------------------------------------------------------------ #
    # Public chat API (drop-in replacement for OpenRouterClient)
    # ------------------------------------------------------------------ #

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
        reasoning_override: Mapping[str, Any] | None = None,
    ) -> OpenRouterChatResult:
        del seed  # Anthropic Messages API does not support a sampling seed parameter.
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        if credit_meter is not None and (not isinstance(agent_id, str) or not agent_id):
            raise ValueError("agent_id is required when metering chat usage")
        if credit_meter is not None and credit_meter.exhausted:
            raise ValueError("cannot request metered inference with zero credits")

        self._check_spend_limit()
        wire = self._build_wire_payload(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            extra=extra,
            reasoning_override=reasoning_override,
        )

        started = time.monotonic()
        response, breakdown = self._post_messages(wire, timeout=timeout)
        elapsed = time.monotonic() - started

        result = self._build_result(
            response,
            breakdown,
            requested_model=model,
            require_usage=require_usage or credit_meter is not None,
            latency_seconds=elapsed,
        )
        self._record_cost(
            result.usage if isinstance(result.usage, OpenRouterUsage) else None,
            breakdown,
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

    # Convenience aliases matching common harness callers
    chat_completion = chat
    chat_with_tools = chat

    def chat_many(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        concurrency: int = 4,
        raise_on_error: bool = False,
    ) -> list[OpenRouterChatResult | BaseException]:
        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if not requests:
            return []

        def _call(req: Mapping[str, Any]) -> OpenRouterChatResult | BaseException:
            try:
                return self.chat(**req)
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(max_workers=min(concurrency, len(requests))) as pool:
            results = list(pool.map(_call, requests))

        if raise_on_error:
            for item in results:
                if isinstance(item, BaseException):
                    raise item
        return results


def _replace_settings(settings: AnthropicDirectSettings, **changes: Any) -> AnthropicDirectSettings:
    data = dict(settings.__dict__)
    data.update(changes)
    return AnthropicDirectSettings(**data)


__all__ = [
    "ANTHROPIC_API_VERSION",
    "ANTHROPIC_DIRECT_ALIAS_MAP",
    "ANTHROPIC_MODEL_SPECS",
    "API_KEY_ENVIRONMENT_VARIABLE",
    "AnthropicDirectClient",
    "AnthropicDirectConnectTimeout",
    "AnthropicDirectError",
    "AnthropicDirectHTTPError",
    "AnthropicDirectLedger",
    "AnthropicDirectProtocolError",
    "AnthropicDirectSettings",
    "AnthropicDirectSpendLimitExceeded",
    "AnthropicDirectStreamInterrupted",
    "AnthropicDirectUnavailable",
    "AnthropicModelSpec",
    "AnthropicPricingTier",
    "DEFAULT_BASE_URL",
    "DEFAULT_CONTEXT_CAP",
    "DEFAULT_POOL_LIMIT_USD",
    "MAX_CACHE_BREAKPOINTS",
    "PROVIDER_NAME",
    "compute_anthropic_cost_breakdown",
    "compute_anthropic_cost_usd",
    "estimate_anthropic_l3_run_cost",
    "get_anthropic_model_spec",
    "resolve_anthropic_model_id",
    "resolve_canonical_model_alias",
]
