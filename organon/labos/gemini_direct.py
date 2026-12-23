"""Direct Google Gemini API client (``https://generativelanguage.googleapis.com/v1beta``).

Drop-in replacement for :class:`organon.labos.openrouter.OpenRouterClient` that routes
Gemini 4 models (Helium, Hydrogen, Neon) directly to Google's first-party Gemini API
using ``GEMINI_API_KEY`` via the ``x-goog-api-key`` header (never in query strings),
with ``$0.00`` OpenRouter spend.

Design invariants:
- Preserves exact Gemini ``Content.parts`` (including ``thoughtSignature`` and
  ``functionCall.id``) across multi-turn tool loops and JSON snapshot save/restore via
  ``assistant_message["gemini_parts"]``.
- Counts every generated token once (Invariant 10): Gemini's ``candidatesTokenCount``
  excludes ``thoughtsTokenCount``, so ``completion_tokens = candidatesTokenCount +
  thoughtsTokenCount`` and ``reasoning_tokens = thoughtsTokenCount``.
- Supports ``serviceTier`` (``"flex"``, ``"standard"``, ``"priority"``), native
  ``thinkingConfig`` (``thinkingLevel`` + ``includeThoughts``), implicit prompt caching
  (``cachedContentTokenCount`` at 95% discount), SSE streaming with liveness timeouts,
  rate-limit/transient retries, and an isolated SQLite spend ledger.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
import http.client
import json
import math
import os
from pathlib import Path
import random
import sqlite3
from threading import RLock
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

from organon.labos.lmstudio import (
    LMStudioClient,
    LMStudioModel,
    ModelDiscoveryError,
    TransportCeiling,
)
from organon.labos.openrouter import (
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
    _DirectInferenceRedirects,
    _TimedHTTPSHandler,
)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
API_KEY_ENVIRONMENT_VARIABLE = "GEMINI_API_KEY"
PROVIDER_NAME = "gemini_direct"
DEFAULT_CONTEXT_CAP = 128_000
DEFAULT_POOL_LIMIT_USD = Decimal("150.00")

_SQLITE_TIMEOUT_SECONDS = 60.0
_SQLITE_BUSY_TIMEOUT_MS = 60_000

_VALID_EFFORTS = frozenset({"provider", "none", "minimal", "low", "medium", "high", "xhigh"})
_VALID_SERVICE_TIERS = frozenset({"flex", "standard", "priority"})
_SAFETY_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "SPII",
        "RECITATION",
        "BLOCKLIST",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
    }
)


# --------------------------------------------------------------------------- #
# Exceptions (subclass OpenRouterError hierarchy for WorkcellRuntime parity)
# --------------------------------------------------------------------------- #


class GeminiDirectError(OpenRouterError):
    """Base error for direct Google Gemini API calls."""


class GeminiDirectHTTPError(OpenRouterHTTPError, GeminiDirectError):
    """HTTP error returned by the Google Gemini API."""

    def __init__(
        self,
        status: int,
        url: str,
        body: str = "",
        *,
        retry_after: float | None = None,
        request_id: str | None = None,
        error_status: str | None = None,
    ) -> None:
        self.request_id = request_id
        self.error_status = error_status
        safe_url = url.split("?", 1)[0]
        super().__init__(
            status,
            safe_url,
            body,
            retry_after=retry_after,
            generation_id=request_id,
        )
        self.args = (
            f"Gemini Direct API returned HTTP {status} for {safe_url}: {body[:300]}",
        )


class GeminiDirectProtocolError(OpenRouterProtocolError, GeminiDirectError):
    """Raised when a Gemini API response has an invalid shape."""


class GeminiDirectStreamInterrupted(OpenRouterStreamInterrupted, GeminiDirectError):
    """Raised when a Gemini SSE stream fails before completing."""


class GeminiDirectUnavailable(OpenRouterUnavailable, GeminiDirectError):
    """Raised after retryable Gemini transport failures are exhausted."""


class GeminiDirectConnectTimeout(OpenRouterConnectTimeout):
    """Raised when the initial HTTPS connection to Gemini times out before send."""


class GeminiDirectSpendLimitExceeded(OpenRouterSpendLimitExceeded, GeminiDirectError):
    """Raised before dispatching a request that would exceed the Gemini pool or draw cap."""


# --------------------------------------------------------------------------- #
# Pricing & model registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GeminiPricingRates:
    """Gemini direct pricing rates in USD per 1,000,000 tokens."""

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    cache_read_usd_per_million: Decimal


@dataclass(frozen=True)
class GeminiModelSpec:
    """Model metadata, thinking policy, and official Google AI Studio direct pricing."""

    api_model_id: str
    display_name: str
    openrouter_id: str
    context_length: int = 1_048_576
    max_output_tokens: int = 65_536
    default_effort: str = "high"
    default_service_tier: str = "flex"
    compaction_thinking_level: str = "LOW"
    flex_pricing: GeminiPricingRates = GeminiPricingRates(
        input_usd_per_million=Decimal("0.75"),
        output_usd_per_million=Decimal("3.75"),
        cache_read_usd_per_million=Decimal("0.0375"),
    )
    standard_pricing: GeminiPricingRates = GeminiPricingRates(
        input_usd_per_million=Decimal("1.50"),
        output_usd_per_million=Decimal("7.50"),
        cache_read_usd_per_million=Decimal("0.075"),
    )
    priority_pricing: GeminiPricingRates = GeminiPricingRates(
        input_usd_per_million=Decimal("2.70"),
        output_usd_per_million=Decimal("13.50"),
        cache_read_usd_per_million=Decimal("0.135"),
    )

    def pricing_for_tier(self, service_tier: str | None) -> GeminiPricingRates:
        norm = str(service_tier or self.default_service_tier).strip().lower()
        if norm == "flex":
            return self.flex_pricing
        if norm == "priority":
            return self.priority_pricing
        return self.standard_pricing

    def worst_case_rates_per_token(self, service_tier: str | None = None) -> tuple[Decimal, Decimal]:
        rates = self.pricing_for_tier(service_tier)
        return (
            rates.input_usd_per_million / Decimal("1000000"),
            rates.output_usd_per_million / Decimal("1000000"),
        )

    def to_openrouter_model(self, service_tier: str | None = None) -> OpenRouterModel:
        rates = self.pricing_for_tier(service_tier)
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
                "openrouter_id": self.openrouter_id,
                "provider": PROVIDER_NAME,
                "max_output_tokens": self.max_output_tokens,
                "service_tier": service_tier or self.default_service_tier,
            },
            prompt_usd_per_million=float(rates.input_usd_per_million),
            completion_usd_per_million=float(rates.output_usd_per_million),
            cache_read_usd_per_million=float(rates.cache_read_usd_per_million),
            cache_write_usd_per_million=0.0,
            request_usd=0.0,
            supported_parameters=("tools", "tool_choice", "max_tokens", "reasoning", "reasoning_effort"),
            canonical_slug=self.api_model_id,
        )


GEMINI_MODEL_SPECS: dict[str, GeminiModelSpec] = {
    "gemini-4-helium": GeminiModelSpec(
        api_model_id="gemini-4-helium",
        display_name="Gemini Direct: Gemini 4 Helium",
        openrouter_id="google/gemini-4-helium",
        context_length=1_048_576,
        max_output_tokens=65_536,
        default_effort="high",
        default_service_tier="flex",
        compaction_thinking_level="LOW",
        flex_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("0.75"),
            output_usd_per_million=Decimal("3.75"),
            cache_read_usd_per_million=Decimal("0.0375"),
        ),
        standard_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("1.50"),
            output_usd_per_million=Decimal("7.50"),
            cache_read_usd_per_million=Decimal("0.075"),
        ),
        priority_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("2.70"),
            output_usd_per_million=Decimal("13.50"),
            cache_read_usd_per_million=Decimal("0.135"),
        ),
    ),
    "gemini-4-hydrogen": GeminiModelSpec(
        api_model_id="gemini-4-hydrogen",
        display_name="Gemini Direct: Gemini 4 Hydrogen",
        openrouter_id="google/gemini-4-hydrogen",
        context_length=1_048_576,
        max_output_tokens=65_536,
        default_effort="high",
        default_service_tier="flex",
        compaction_thinking_level="LOW",
        flex_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("0.75"),
            output_usd_per_million=Decimal("3.75"),
            cache_read_usd_per_million=Decimal("0.0375"),
        ),
        standard_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("1.50"),
            output_usd_per_million=Decimal("7.50"),
            cache_read_usd_per_million=Decimal("0.075"),
        ),
        priority_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("2.70"),
            output_usd_per_million=Decimal("13.50"),
            cache_read_usd_per_million=Decimal("0.135"),
        ),
    ),
    "gemini-4-neon": GeminiModelSpec(
        api_model_id="gemini-4-neon",
        display_name="Gemini Direct: Gemini 4 Neon",
        openrouter_id="google/gemini-4-neon",
        context_length=1_048_576,
        max_output_tokens=65_536,
        default_effort="high",
        default_service_tier="flex",
        compaction_thinking_level="LOW",
        flex_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("1.50"),
            output_usd_per_million=Decimal("7.50"),
            cache_read_usd_per_million=Decimal("0.075"),
        ),
        standard_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("3.00"),
            output_usd_per_million=Decimal("15.00"),
            cache_read_usd_per_million=Decimal("0.15"),
        ),
        priority_pricing=GeminiPricingRates(
            input_usd_per_million=Decimal("5.40"),
            output_usd_per_million=Decimal("27.00"),
            cache_read_usd_per_million=Decimal("0.27"),
        ),
    ),
}

GEMINI_DIRECT_ALIAS_MAP: dict[str, str] = {
    "helium": "helium-direct",
    "helium-direct": "helium-direct",
    "gemini-4-helium": "helium-direct",
    "gemini-helium": "helium-direct",
    "google/gemini-4-helium": "helium-direct",
    "hydrogen": "hydrogen-direct",
    "hydrogen-direct": "hydrogen-direct",
    "gemini-4-hydrogen": "hydrogen-direct",
    "google/gemini-4-hydrogen": "hydrogen-direct",
    "neon": "neon-direct",
    "neon-direct": "neon-direct",
    "gemini-4-neon": "neon-direct",
    "google/gemini-4-neon": "neon-direct",
}

_MODEL_ID_ALIASES: dict[str, str] = {
    "helium": "gemini-4-helium",
    "helium-direct": "gemini-4-helium",
    "gemini-helium": "gemini-4-helium",
    "gemini-4-helium": "gemini-4-helium",
    "models/gemini-4-helium": "gemini-4-helium",
    "models/gemini-helium": "gemini-4-helium",
    "google/gemini-4-helium": "gemini-4-helium",
    "hydrogen": "gemini-4-hydrogen",
    "hydrogen-direct": "gemini-4-hydrogen",
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "models/gemini-4-hydrogen": "gemini-4-hydrogen",
    "google/gemini-4-hydrogen": "gemini-4-hydrogen",
    "neon": "gemini-4-neon",
    "neon-direct": "gemini-4-neon",
    "gemini-4-neon": "gemini-4-neon",
    "models/gemini-4-neon": "gemini-4-neon",
    "google/gemini-4-neon": "gemini-4-neon",
}


def resolve_gemini_model_id(model: str) -> str:
    raw = str(model or "").strip()
    if not raw:
        raise ValueError("Gemini model identifier must be non-empty")
    lowered = raw.lower()
    if lowered in _MODEL_ID_ALIASES:
        return _MODEL_ID_ALIASES[lowered]
    if lowered.startswith("models/"):
        return raw.split("/", 1)[1]
    if lowered.startswith("google/"):
        return raw.split("/", 1)[1]
    return raw


def get_gemini_model_spec(model: str) -> GeminiModelSpec | None:
    try:
        resolved = resolve_gemini_model_id(model)
    except ValueError:
        return None
    return GEMINI_MODEL_SPECS.get(resolved)


def _non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool) or value is None:
        return Decimal("0")
    return Decimal(str(value))


def _nanodollars(value: Decimal, *, limit: bool = False) -> int:
    rounding = ROUND_HALF_UP if limit else ROUND_CEILING
    return int((value * Decimal("1000000000")).quantize(Decimal("1"), rounding=rounding))


def compute_gemini_cost_breakdown(
    model: str,
    usage_metadata: Mapping[str, Any],
    *,
    requested_service_tier: str | None = None,
) -> dict[str, Any]:
    """Compute exact Gemini direct USD cost breakdown from ``usageMetadata``."""
    spec = get_gemini_model_spec(model)
    if spec is None:
        raise ValueError(f"Unknown Gemini direct model for pricing: {model!r}")

    observed_tier = str(
        usage_metadata.get("serviceTier") or requested_service_tier or spec.default_service_tier
    ).strip().lower()
    rates = spec.pricing_for_tier(observed_tier)

    prompt_tokens = _non_neg_int(usage_metadata.get("promptTokenCount"))
    cached_tokens = min(
        prompt_tokens,
        _non_neg_int(usage_metadata.get("cachedContentTokenCount")),
    )
    uncached_prompt_tokens = max(0, prompt_tokens - cached_tokens)
    visible_output_tokens = _non_neg_int(usage_metadata.get("candidatesTokenCount"))
    raw_thoughts = usage_metadata.get("thoughtsTokenCount")
    reasoning_tokens: int | None = (
        _non_neg_int(raw_thoughts) if isinstance(raw_thoughts, int) and not isinstance(raw_thoughts, bool) else None
    )
    # Invariant 10: Gemini's candidatesTokenCount excludes thoughtsTokenCount; total
    # generated output tokens billed at output rate is visible + thoughts.
    completion_tokens = visible_output_tokens + (reasoning_tokens or 0)
    total_tokens = prompt_tokens + completion_tokens

    one_m = Decimal("1000000")
    uncached_in_cost = (Decimal(uncached_prompt_tokens) * rates.input_usd_per_million) / one_m
    cached_in_cost = (Decimal(cached_tokens) * rates.cache_read_usd_per_million) / one_m
    output_cost = (Decimal(completion_tokens) * rates.output_usd_per_million) / one_m
    total_cost = uncached_in_cost + cached_in_cost + output_cost
    unoptimized_in_cost = (Decimal(prompt_tokens) * rates.input_usd_per_million) / one_m
    avoided_cost = max(Decimal("0"), unoptimized_in_cost - (uncached_in_cost + cached_in_cost))

    return {
        "model": spec.api_model_id,
        "provider": PROVIDER_NAME,
        "service_tier": observed_tier,
        "prompt_tokens": prompt_tokens,
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "cached_tokens": cached_tokens,
        "visible_output_tokens": visible_output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_usd_per_million": str(rates.input_usd_per_million),
        "output_usd_per_million": str(rates.output_usd_per_million),
        "cache_read_usd_per_million": str(rates.cache_read_usd_per_million),
        "cost_usd": float(total_cost),
        "cost_usd_decimal": str(total_cost),
        "cost_nanos": _nanodollars(total_cost),
        "avoided_cost_usd": float(avoided_cost),
    }


# --------------------------------------------------------------------------- #
# Isolated SQLite spend ledger (zero interaction with OpenRouter PhaseSpend)
# --------------------------------------------------------------------------- #


class GeminiDirectLedger:
    """Thread- and multi-process-safe SQLite spend ledger for direct Gemini API runs."""

    def __init__(
        self,
        path: str | Path,
        *,
        pool_limit_usd: str | Decimal | float = DEFAULT_POOL_LIMIT_USD,
        draw_limit_usd: str | Decimal | float | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pool_limit_usd = _decimal(pool_limit_usd)
        self.pool_limit_nanos = _nanodollars(self.pool_limit_usd, limit=True)
        self.draw_limit_usd = _decimal(draw_limit_usd) if draw_limit_usd is not None else None
        self.draw_limit_nanos = (
            _nanodollars(self.draw_limit_usd, limit=True)
            if self.draw_limit_usd is not None
            else None
        )
        self._lock = RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path),
            timeout=_SQLITE_TIMEOUT_SECONDS,
            isolation_level=None,
        )
        conn.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL DEFAULT 'gemini_direct',
                    run_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    service_tier TEXT NOT NULL DEFAULT 'flex',
                    owner_pid INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    reserved_nanos INTEGER NOT NULL,
                    billed_nanos INTEGER,
                    prompt_tokens INTEGER,
                    cached_tokens INTEGER,
                    completion_tokens INTEGER,
                    reasoning_tokens INTEGER,
                    request_id TEXT,
                    note TEXT,
                    created_at REAL NOT NULL,
                    settled_at REAL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_gemini_attempts_run_status "
                "ON gemini_attempts (run_id, status)"
            )

    @staticmethod
    def estimate_reservation_nanos(
        model: str,
        *,
        wire_payload: Mapping[str, Any],
        max_output_tokens: int,
        service_tier: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        spec = get_gemini_model_spec(model)
        if spec is None:
            raise ValueError(f"Unknown Gemini direct model for reservation: {model!r}")
        raw_json = json.dumps(wire_payload, ensure_ascii=False, separators=(",", ":"))
        est_input_tokens = max(64, int(math.ceil(len(raw_json) / 3.0)))
        reserved_input = int(math.ceil(est_input_tokens * 1.15))
        req_out = max(1, int(max_output_tokens))
        in_rate, out_rate = spec.worst_case_rates_per_token(service_tier)
        est_usd = Decimal(reserved_input) * in_rate + Decimal(req_out) * out_rate
        amount_nanos = _nanodollars(est_usd)
        bound = {
            "input_tokens_estimate": est_input_tokens,
            "reserved_input_tokens": reserved_input,
            "requested_output_tokens": req_out,
            "service_tier": str(service_tier or spec.default_service_tier),
            "counter_method": "utf8_chars_div_3_x1.15",
            "reservation_usd": round(amount_nanos / 1e9, 6),
        }
        return amount_nanos, bound

    def _committed_nanos(self, conn: sqlite3.Connection, *, run_id: str | None = None) -> int:
        if run_id is None:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(
                    CASE
                        WHEN status = 'settled' THEN COALESCE(billed_nanos, 0)
                        WHEN status IN ('pending', 'unknown') THEN reserved_nanos
                        ELSE 0
                    END
                ), 0)
                FROM gemini_attempts
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(
                    CASE
                        WHEN status = 'settled' THEN COALESCE(billed_nanos, 0)
                        WHEN status IN ('pending', 'unknown') THEN reserved_nanos
                        ELSE 0
                    END
                ), 0)
                FROM gemini_attempts
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return int(row[0] or 0) if row else 0

    def reserve(
        self,
        *,
        run_id: str,
        model: str,
        service_tier: str,
        amount_nanos: int,
    ) -> int:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                pool_used = self._committed_nanos(conn)
                if pool_used + amount_nanos > self.pool_limit_nanos:
                    raise GeminiDirectSpendLimitExceeded(
                        f"Gemini direct pool limit exceeded: committed=${pool_used / 1e9:.4f} + "
                        f"reserve=${amount_nanos / 1e9:.4f} > limit=${self.pool_limit_nanos / 1e9:.2f}"
                    )
                if self.draw_limit_nanos is not None:
                    draw_used = self._committed_nanos(conn, run_id=run_id)
                    if draw_used + amount_nanos > self.draw_limit_nanos:
                        raise GeminiDirectSpendLimitExceeded(
                            f"Gemini direct draw limit exceeded for {run_id}: committed=${draw_used / 1e9:.4f} + "
                            f"reserve=${amount_nanos / 1e9:.4f} > limit=${self.draw_limit_nanos / 1e9:.2f}"
                        )
                cur = conn.execute(
                    """
                    INSERT INTO gemini_attempts (
                        provider, run_id, model, service_tier, owner_pid,
                        status, reserved_nanos, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (PROVIDER_NAME, run_id, model, service_tier, os.getpid(), int(amount_nanos), now),
                )
                attempt_id = int(cur.lastrowid)
                conn.execute("COMMIT")
                return attempt_id
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def settle(
        self,
        attempt_id: int,
        *,
        billed_nanos: int,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        request_id: str | None = None,
        note: str | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE gemini_attempts
                    SET status = 'settled',
                        billed_nanos = ?,
                        prompt_tokens = ?,
                        cached_tokens = ?,
                        completion_tokens = ?,
                        reasoning_tokens = ?,
                        request_id = ?,
                        note = ?,
                        settled_at = ?
                    WHERE id = ?
                    """,
                    (
                        int(billed_nanos),
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        reasoning_tokens,
                        request_id,
                        note,
                        now,
                        int(attempt_id),
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def mark_unknown(self, attempt_id: int, *, note: str | None = None) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE gemini_attempts
                    SET status = 'unknown', note = ?, settled_at = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (note, now, int(attempt_id)),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def reconcile_draw(self, run_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*), COALESCE(SUM(billed_nanos), 0), COALESCE(SUM(reserved_nanos), 0)
                FROM gemini_attempts
                WHERE run_id = ?
                GROUP BY status
                """,
                (run_id,),
            ).fetchall()
        by_status = {str(r[0]): (int(r[1]), int(r[2]), int(r[3])) for r in rows}
        settled_cnt, settled_billed, _ = by_status.get("settled", (0, 0, 0))
        pending_cnt, _, pending_res = by_status.get("pending", (0, 0, 0))
        unknown_cnt, _, unknown_res = by_status.get("unknown", (0, 0, 0))
        return {
            "provider": PROVIDER_NAME,
            "run_id": run_id,
            "ledger_path": str(self.path),
            "settled_attempts": settled_cnt,
            "pending_attempts": pending_cnt,
            "unknown_attempts": unknown_cnt,
            "settled_cost_usd": round(settled_billed / 1e9, 6),
            "pending_reserved_usd": round(pending_res / 1e9, 6),
            "unknown_reserved_usd": round(unknown_res / 1e9, 6),
            "total_reconciled_usd": round((settled_billed + pending_res + unknown_res) / 1e9, 6),
        }

    def report(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*), COALESCE(SUM(billed_nanos), 0), COALESCE(SUM(reserved_nanos), 0)
                FROM gemini_attempts
                GROUP BY status
                """
            ).fetchall()
        by_status = {str(r[0]): (int(r[1]), int(r[2]), int(r[3])) for r in rows}
        settled_cnt, settled_billed, _ = by_status.get("settled", (0, 0, 0))
        pending_cnt, _, pending_res = by_status.get("pending", (0, 0, 0))
        unknown_cnt, _, unknown_res = by_status.get("unknown", (0, 0, 0))
        committed = settled_billed + pending_res + unknown_res
        return {
            "provider": PROVIDER_NAME,
            "ledger_path": str(self.path),
            "pool_limit_usd": float(self.pool_limit_usd),
            "settled_attempts": settled_cnt,
            "pending_attempts": pending_cnt,
            "unknown_attempts": unknown_cnt,
            "settled_cost_usd": round(settled_billed / 1e9, 6),
            "committed_usd": round(committed / 1e9, 6),
            "remaining_usd": round(max(0, self.pool_limit_nanos - committed) / 1e9, 6),
        }


# --------------------------------------------------------------------------- #
# Settings & SSE / HTTP transport
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GeminiDirectSettings:
    """Configuration for :class:`GeminiDirectClient`."""

    base_url: str = DEFAULT_BASE_URL
    default_model: str = "gemini-4-helium"
    service_tier: str = "flex"
    context_cap: int | None = DEFAULT_CONTEXT_CAP
    fallback_context_tokens: int = 1_048_576
    default_max_tokens: int = 65_536
    timeout_seconds: float = 600.0
    retries: int = 4
    backoff_seconds: float = 2.0
    reasoning_effort: str | None = "high"
    include_thoughts: bool = True
    strip_sampler_fields: tuple[str, ...] = ("temperature", "top_p", "top_k")
    stream: bool = True
    stream_liveness_seconds: float | None = 300.0
    stream_rate_limit_retries: int = 8
    max_spend_usd: float | None = None
    generation_tokens_per_second: float = 60.0
    prefill_tokens_per_second: float = 4000.0


def _parse_gemini_error_body(body: str) -> tuple[str | None, str | None]:
    if not body or not body.strip():
        return None, None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None, None
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if not isinstance(parsed, Mapping):
        return None, None
    err = parsed.get("error")
    if isinstance(err, Mapping):
        status = err.get("status")
        msg = err.get("message")
        return (
            str(status) if isinstance(status, str) else None,
            str(msg) if isinstance(msg, str) else None,
        )
    return None, None


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) and val >= 0 else None
    except ValueError:
        return None


def _iter_sse_data(
    response: http.client.HTTPResponse,
    deadline: float,
) -> Iterator[bytes]:
    """Yield SSE ``data:`` payloads from Gemini ``streamGenerateContent?alt=sse``."""
    partial = b""
    data_lines: list[bytes] = []
    while True:
        if time.monotonic() >= deadline:
            raise GeminiDirectStreamInterrupted(
                "Gemini Direct API stream exceeded its request deadline"
            )
        chunk = response.read1(16_384)
        if not chunk:
            if data_lines:
                yield b"\n".join(data_lines)
            return
        if time.monotonic() >= deadline:
            raise GeminiDirectStreamInterrupted(
                "Gemini Direct API stream exceeded its request deadline"
            )
        *complete, partial = (partial + chunk).split(b"\n")
        for line in complete:
            line = line.removesuffix(b"\r")
            if not line:
                if data_lines:
                    yield b"\n".join(data_lines)
                    data_lines.clear()
            elif line.startswith(b":"):
                continue
            elif line == b"data" or line.startswith(b"data:"):
                data_lines.append(line.partition(b":")[2].removeprefix(b" "))


def _merge_gemini_part(accumulated: list[dict[str, Any]], part: Mapping[str, Any]) -> None:
    """Append a streamed Gemini part, merging consecutive plain text/thought deltas.

    Preserves every ``thoughtSignature``, ``functionCall``, and non-text part intact.
    """
    p = copy.deepcopy(dict(part))
    is_text_only = (
        "text" in p
        and "functionCall" not in p
        and "functionResponse" not in p
        and "inlineData" not in p
    )
    if is_text_only:
        is_thought = bool(p.get("thought") is True)
        has_sig = bool(p.get("thoughtSignature"))
        text_val = str(p.get("text") or "")
        # Drop empty trailing text parts unless they carry a thoughtSignature.
        if text_val == "" and not has_sig:
            return
        if (
            accumulated
            and "text" in accumulated[-1]
            and "functionCall" not in accumulated[-1]
            and bool(accumulated[-1].get("thought") is True) == is_thought
            and not accumulated[-1].get("thoughtSignature")
        ):
            accumulated[-1]["text"] = str(accumulated[-1].get("text") or "") + text_val
            if has_sig:
                accumulated[-1]["thoughtSignature"] = p["thoughtSignature"]
            return
    accumulated.append(p)


def _read_gemini_stream(
    response: http.client.HTTPResponse,
    *,
    deadline: float,
) -> dict[str, Any]:
    """Reassemble a complete Gemini ``GenerateContentResponse`` from SSE chunks."""
    merged_parts: list[dict[str, Any]] = []
    finish_reason: str | None = None
    finish_message: str | None = None
    safety_ratings: list[Any] = []
    usage_metadata: dict[str, Any] = {}
    prompt_feedback: dict[str, Any] | None = None
    model_version: str | None = None
    response_id: str | None = None
    saw_any_chunk = False

    try:
        for data_bytes in _iter_sse_data(response, deadline):
            if not data_bytes:
                continue
            raw_text = data_bytes.decode("utf-8").strip()
            if not raw_text or raw_text == "[DONE]":
                continue
            payload = json.loads(raw_text)
            if not isinstance(payload, dict):
                raise GeminiDirectStreamInterrupted(
                    "Gemini SSE event data is not a JSON object",
                    uncertain_receipt=saw_any_chunk,
                )
            if "error" in payload:
                err_txt = json.dumps(payload["error"], ensure_ascii=True)
                raise GeminiDirectStreamInterrupted(
                    f"Gemini stream reported error: {err_txt[:500]}",
                    uncertain_receipt=saw_any_chunk,
                )
            saw_any_chunk = True
            if payload.get("modelVersion"):
                model_version = str(payload["modelVersion"])
            if payload.get("responseId"):
                response_id = str(payload["responseId"])
            if isinstance(payload.get("usageMetadata"), Mapping):
                usage_metadata = copy.deepcopy(dict(payload["usageMetadata"]))
            if isinstance(payload.get("promptFeedback"), Mapping):
                prompt_feedback = copy.deepcopy(dict(payload["promptFeedback"]))
            candidates = payload.get("candidates")
            if isinstance(candidates, list) and candidates:
                cand0 = candidates[0]
                if isinstance(cand0, Mapping):
                    content = cand0.get("content")
                    if isinstance(content, Mapping):
                        parts = content.get("parts")
                        if isinstance(parts, list):
                            for part in parts:
                                if isinstance(part, Mapping):
                                    _merge_gemini_part(merged_parts, part)
                    if cand0.get("finishReason"):
                        finish_reason = str(cand0["finishReason"])
                    if cand0.get("finishMessage"):
                        finish_message = str(cand0["finishMessage"])
                    if isinstance(cand0.get("safetyRatings"), list):
                        safety_ratings = copy.deepcopy(cand0["safetyRatings"])
    except GeminiDirectStreamInterrupted:
        raise
    except TimeoutError as exc:
        raise GeminiDirectStreamInterrupted(
            "Gemini Direct API stream liveness timeout",
            uncertain_receipt=saw_any_chunk,
        ) from exc
    except (ValueError, OSError, http.client.HTTPException) as exc:
        raise GeminiDirectStreamInterrupted(
            f"Could not read Gemini Direct API stream: {exc}",
            uncertain_receipt=saw_any_chunk,
        ) from exc

    if not saw_any_chunk:
        raise GeminiDirectStreamInterrupted(
            "Gemini Direct API stream ended with zero chunks",
            uncertain_receipt=False,
        )

    out: dict[str, Any] = {
        "candidates": [],
        "usageMetadata": usage_metadata,
    }
    if model_version:
        out["modelVersion"] = model_version
    if response_id:
        out["responseId"] = response_id
    if prompt_feedback is not None:
        out["promptFeedback"] = prompt_feedback
    if merged_parts or finish_reason is not None:
        cand_obj: dict[str, Any] = {
            "index": 0,
            "content": {"role": "model", "parts": merged_parts},
        }
        if finish_reason is not None:
            cand_obj["finishReason"] = finish_reason
        if finish_message is not None:
            cand_obj["finishMessage"] = finish_message
        if safety_ratings:
            cand_obj["safetyRatings"] = safety_ratings
        out["candidates"] = [cand_obj]
    return out


def _default_gemini_transport(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str],
    timeout: float,
    *,
    is_stream: bool = False,
    stream_liveness_seconds: float | None = None,
) -> HTTPResponse:
    body = None
    request_headers = dict(headers)
    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request_headers["content-type"] = "application/json"
    if is_stream:
        request_headers["accept"] = "text/event-stream"
    else:
        request_headers.setdefault("accept", "application/json")

    request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
    request_timeout = (
        min(timeout, stream_liveness_seconds)
        if (is_stream and stream_liveness_seconds is not None)
        else timeout
    )
    deadline = time.monotonic() + timeout
    try:
        opener = urllib.request.build_opener(_TimedHTTPSHandler(), _DirectInferenceRedirects())
        with opener.open(request, timeout=request_timeout) as response:
            response_headers = {k.lower(): v for k, v in response.headers.items()}
            status = int(response.status)
            if is_stream:
                media_type = response_headers.get("content-type", "").partition(";")[0].strip().lower()
                if media_type == "text/event-stream":
                    streamed = _read_gemini_stream(response, deadline=deadline)
                    return HTTPResponse(status=status, body=streamed, headers=response_headers)
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        err_status, _ = _parse_gemini_error_body(error_body)
        raise GeminiDirectHTTPError(
            exc.code,
            url,
            error_body,
            retry_after=_parse_retry_after(error_headers),
            request_id=error_headers.get("x-request-id"),
            error_status=err_status,
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, OpenRouterConnectTimeout):
            raise GeminiDirectConnectTimeout(str(exc.reason)) from exc
        raise

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GeminiDirectProtocolError(
            f"Gemini Direct API returned invalid JSON for {url.split('?', 1)[0]}"
        ) from exc
    if not isinstance(decoded, dict):
        raise GeminiDirectProtocolError(
            f"Gemini Direct API response for {url.split('?', 1)[0]} is not an object"
        )
    return HTTPResponse(status=status, body=decoded, headers=response_headers)


# --------------------------------------------------------------------------- #
# Message / Tool / Response translation
# --------------------------------------------------------------------------- #


def _sanitize_json_schema(schema: Any) -> Any:
    """Copy a JSON schema dict removing only non-runtime metadata like ``$schema``."""
    if isinstance(schema, Mapping):
        out: dict[str, Any] = {}
        for k, v in schema.items():
            if k in {"$schema", "$id"}:
                continue
            out[str(k)] = _sanitize_json_schema(v)
        return out
    if isinstance(schema, list):
        return [_sanitize_json_schema(item) for item in schema]
    return schema


def _translate_tools(tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    decls: list[dict[str, Any]] = []
    for entry in tools:
        if not isinstance(entry, Mapping):
            continue
        fn = entry.get("function") if entry.get("type") == "function" else entry
        if not isinstance(fn, Mapping):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "description": str(fn.get("description") or ""),
        }
        params = fn.get("parameters")
        if isinstance(params, Mapping):
            decl["parametersJsonSchema"] = _sanitize_json_schema(params)
        else:
            decl["parametersJsonSchema"] = {"type": "object", "properties": {}}
        decls.append(decl)
    return [{"functionDeclarations": decls}] if decls else []


def _translate_tool_choice(tool_choice: str | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        norm = tool_choice.strip().lower()
        if norm == "auto":
            return {"functionCallingConfig": {"mode": "AUTO"}}
        if norm == "none":
            return {"functionCallingConfig": {"mode": "NONE"}}
        if norm in {"required", "any"}:
            return {"functionCallingConfig": {"mode": "ANY"}}
        return None
    if isinstance(tool_choice, Mapping):
        fn = tool_choice.get("function")
        name = fn.get("name") if isinstance(fn, Mapping) else tool_choice.get("name")
        if isinstance(name, str) and name.strip():
            return {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [name.strip()],
                }
            }
    return None


def _extract_text_parts(raw_content: Any) -> list[dict[str, Any]]:
    if raw_content is None:
        return []
    if isinstance(raw_content, str):
        return [{"text": raw_content}] if raw_content != "" else []
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes)):
        parts: list[dict[str, Any]] = []
        for item in raw_content:
            if isinstance(item, str):
                if item:
                    parts.append({"text": item})
            elif isinstance(item, Mapping):
                itype = item.get("type")
                if itype == "text" or "text" in item:
                    txt = str(item.get("text") or "")
                    if txt:
                        parts.append({"text": txt})
        return parts
    return [{"text": str(raw_content)}]


def _parse_tool_result_payload(raw_content: Any) -> dict[str, Any]:
    if isinstance(raw_content, Mapping):
        return dict(raw_content)
    if isinstance(raw_content, str):
        stripped = raw_content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"result": raw_content}
    return {"result": raw_content}


def _translate_messages(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Translate OpenAI-style chat messages to Gemini ``(systemInstruction, contents)``."""
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []
    call_id_to_name: dict[str, str] = {}

    def _append_content(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        if role in {"system", "developer"}:
            for p in _extract_text_parts(msg.get("content")):
                if p.get("text"):
                    system_texts.append(str(p["text"]))
            continue

        if role == "user":
            parts = _extract_text_parts(msg.get("content"))
            if not parts:
                parts = [{"text": " "}]
            _append_content("user", parts)
            continue

        if role == "assistant":
            # Record tool_call id -> name mappings for subsequent tool result messages.
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes)):
                for tc in raw_tcs:
                    if isinstance(tc, Mapping):
                        tc_id = str(tc.get("id") or "")
                        fn = tc.get("function")
                        fn_name = str(fn.get("name") or "") if isinstance(fn, Mapping) else str(tc.get("name") or "")
                        if tc_id and fn_name:
                            call_id_to_name[tc_id] = fn_name

            # Replay verbatim Gemini parts (preserving thoughtSignature & functionCall.id).
            gemini_parts = msg.get("gemini_parts")
            if isinstance(gemini_parts, Sequence) and not isinstance(gemini_parts, (str, bytes)) and gemini_parts:
                replayed: list[dict[str, Any]] = []
                for gp in gemini_parts:
                    if isinstance(gp, Mapping):
                        replayed.append(copy.deepcopy(dict(gp)))
                        fc = gp.get("functionCall")
                        if isinstance(fc, Mapping) and fc.get("id") and fc.get("name"):
                            call_id_to_name[str(fc["id"])] = str(fc["name"])
                if replayed:
                    _append_content("model", replayed)
                    continue

            # Fallback reconstruction when no verbatim gemini_parts exist.
            parts = _extract_text_parts(msg.get("content"))
            if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes)):
                for tc in raw_tcs:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, Mapping):
                        continue
                    fn_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, Mapping):
                        args_obj = dict(raw_args)
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            parsed = json.loads(raw_args)
                            args_obj = parsed if isinstance(parsed, dict) else {"raw": raw_args}
                        except json.JSONDecodeError:
                            args_obj = {"raw": raw_args}
                    else:
                        args_obj = {}
                    fc_body: dict[str, Any] = {"name": fn_name, "args": args_obj}
                    if tc.get("id"):
                        fc_body["id"] = str(tc["id"])
                    parts.append({"functionCall": fc_body})
            if parts:
                _append_content("model", parts)
            continue

        if role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            fn_name = str(msg.get("name") or call_id_to_name.get(tc_id) or "unknown_tool")
            fr_body: dict[str, Any] = {
                "name": fn_name,
                "response": _parse_tool_result_payload(msg.get("content")),
            }
            if tc_id:
                fr_body["id"] = tc_id
            _append_content("user", [{"functionResponse": fr_body}])
            continue

    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    )
    if not contents:
        contents = [{"role": "user", "parts": [{"text": " "}]}]
    return system_instruction, contents


def _map_finish_reason(
    native_reason: str | None,
    *,
    has_tool_calls: bool,
    block_reason: str | None = None,
) -> tuple[str | None, str | None]:
    if block_reason:
        return "content_filter", str(block_reason)
    if native_reason is None:
        return ("tool_calls" if has_tool_calls else None), None
    upper = str(native_reason).strip().upper()
    if upper in _SAFETY_FINISH_REASONS:
        return "content_filter", upper
    if upper == "MAX_TOKENS":
        return "length", upper
    if upper == "STOP":
        return ("tool_calls" if has_tool_calls else "stop"), upper
    if upper == "MALFORMED_FUNCTION_CALL":
        return "error", upper
    return ("tool_calls" if has_tool_calls else "stop"), upper


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class GeminiDirectClient(TransportCeiling):
    """Direct Google Gemini API client with full OpenRouterClient parity."""

    RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        settings: GeminiDirectSettings | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        fallback_context_length: int | None = None,
        ledger: GeminiDirectLedger | None = None,
        run_id: str | None = None,
        enforce_max_tokens: int | None = None,
        discovery_timeout: float = 30.0,
        transport: Callable[..., HTTPResponse] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_rate_limit_wait: Callable[[float, int, str], None] | None = None,
    ) -> None:
        resolved = settings or GeminiDirectSettings()
        if base_url is not None:
            resolved = replace(resolved, base_url=base_url)
        if timeout is not None:
            resolved = replace(resolved, timeout_seconds=float(timeout))
        if max_retries is not None:
            resolved = replace(resolved, retries=int(max_retries))
        if fallback_context_length is not None:
            resolved = replace(resolved, fallback_context_tokens=int(fallback_context_length))

        if resolved.timeout_seconds <= 0 or discovery_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if resolved.retries < 0 or resolved.backoff_seconds < 0:
            raise ValueError("retry settings cannot be negative")
        if resolved.service_tier not in _VALID_SERVICE_TIERS:
            raise ValueError(
                f"Unsupported Gemini service_tier {resolved.service_tier!r}; "
                f"expected one of {sorted(_VALID_SERVICE_TIERS)}"
            )
        if resolved.reasoning_effort is not None and resolved.reasoning_effort not in _VALID_EFFORTS:
            raise ValueError(
                f"Unsupported Gemini reasoning_effort {resolved.reasoning_effort!r}; "
                f"expected one of {sorted(_VALID_EFFORTS)}"
            )

        parsed = urlsplit(resolved.base_url.rstrip("/"))
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP URL")
        path = parsed.path.rstrip("/") or "/v1beta"
        self.base_url = urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")
        self.settings = resolved

        key = api_key if api_key is not None else os.environ.get(API_KEY_ENVIRONMENT_VARIABLE)
        if not key:
            raise GeminiDirectError(
                f"A Gemini API key is required; set {API_KEY_ENVIRONMENT_VARIABLE} or pass api_key"
            )
        self.api_key = key

        self.generation_tokens_per_second = resolved.generation_tokens_per_second
        self.prefill_tokens_per_second = resolved.prefill_tokens_per_second
        self.timeout = resolved.timeout_seconds
        self.discovery_timeout = discovery_timeout
        self.max_retries = resolved.retries
        self.backoff_seconds = resolved.backoff_seconds
        self.fallback_context_length = resolved.fallback_context_tokens
        self.context_cap = resolved.context_cap

        self.ledger = ledger
        self.run_id = run_id or f"gemini-direct-{os.getpid()}"
        self.phase_spend = None  # Never touch OpenRouter PhaseSpend!
        self._enforce_max_tokens: int | None = (
            int(enforce_max_tokens) if enforce_max_tokens is not None else None
        )
        self.cost = CostReport()
        self._transport = transport
        self._sleep = sleep
        self.on_rate_limit_wait = on_rate_limit_wait
        self._cost_lock = RLock()

        # Wire-audit telemetry matching _LadderOpenRouterClient & AnthropicDirectClient
        self.wire_requests_built: int = 0
        self.last_wire_reasoning: Any = None
        self.last_wire_max_tokens: int | None = None
        self.last_wire_provider: dict[str, Any] = {
            "provider": PROVIDER_NAME,
            "service_tier": resolved.service_tier,
        }

    def __repr__(self) -> str:
        return (
            f"GeminiDirectClient(model={self.settings.default_model!r}, "
            f"provider={PROVIDER_NAME!r}, "
            f"service_tier={self.settings.service_tier!r}, "
            f"reasoning_effort={self.settings.reasoning_effort!r}, "
            f"stream={self.settings.stream!r})"
        )

    # ------------------------------------------------------------------ #
    # Discovery & model info
    # ------------------------------------------------------------------ #

    def discover_models(self, *, refresh: bool = False) -> tuple[OpenRouterModel, ...]:
        del refresh
        return tuple(
            spec.to_openrouter_model(self.settings.service_tier)
            for spec in GEMINI_MODEL_SPECS.values()
        )

    def first_chat_model(
        self, models: Sequence[LMStudioModel] | None = None
    ) -> OpenRouterModel:
        default = self.settings.default_model
        if not default:
            raise ModelDiscoveryError(
                "GeminiDirectClient has no implicit default model; pass model explicitly"
            )
        api_id = resolve_gemini_model_id(default)
        candidates = models if models is not None else self.discover_models()
        for model in candidates:
            if model.id == api_id:
                return model  # type: ignore[return-value]
        spec = get_gemini_model_spec(api_id)
        if spec is not None:
            return spec.to_openrouter_model(self.settings.service_tier)
        raise ModelDiscoveryError(f"model {default!r} is not in the Gemini direct registry")

    def model_info(self, model_id: str) -> OpenRouterModel | None:
        spec = get_gemini_model_spec(model_id)
        return spec.to_openrouter_model(self.settings.service_tier) if spec is not None else None

    def context_length(self, model_id: str) -> int:
        spec = get_gemini_model_spec(model_id)
        resolved = spec.context_length if spec is not None else self.fallback_context_length
        if self.context_cap is not None:
            resolved = min(resolved, self.context_cap)
        return resolved

    get_context_length = context_length

    # ------------------------------------------------------------------ #
    # Spend-review parity hooks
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
            raise GeminiDirectSpendLimitExceeded(
                f"Gemini direct spend limit reached: ${spent:.4f} of ${limit:.4f}"
            )

    def cost_report(self) -> dict[str, Any]:
        with self._cost_lock:
            report = self.cost.as_dict()
        report["provider"] = PROVIDER_NAME
        report["service_tier"] = self.settings.service_tier
        if self.ledger is not None:
            report["gemini_ledger"] = self.ledger.report()
        return report

    # ------------------------------------------------------------------ #
    # Wire payload builder
    # ------------------------------------------------------------------ #

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key}

    def _resolve_thinking_config(
        self,
        *,
        spec: GeminiModelSpec | None,
        reasoning_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        effort = self.settings.reasoning_effort
        include_thoughts = bool(self.settings.include_thoughts)
        if isinstance(reasoning_override, Mapping):
            if reasoning_override.get("enabled") is False or str(reasoning_override.get("effort") or "").lower() == "none":
                lvl = spec.compaction_thinking_level if spec is not None else "LOW"
                return {"thinkingLevel": lvl, "includeThoughts": False}
            if reasoning_override.get("effort"):
                effort = str(reasoning_override["effort"]).strip().lower()

        if effort is None or effort == "provider":
            return {"includeThoughts": include_thoughts} if include_thoughts else None
        if effort == "none":
            lvl = spec.compaction_thinking_level if spec is not None else "LOW"
            return {"thinkingLevel": lvl, "includeThoughts": False}
        return {
            "thinkingLevel": effort.upper(),
            "includeThoughts": include_thoughts,
        }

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
    ) -> dict[str, Any]:
        del extra  # Gemini wire payload uses native schema only.
        api_id = resolve_gemini_model_id(model)
        spec = get_gemini_model_spec(api_id)
        system_instruction, contents = _translate_messages(messages)

        spec_max = spec.max_output_tokens if spec is not None else self.settings.default_max_tokens
        req_max = max_tokens if max_tokens is not None else (
            self._enforce_max_tokens if self._enforce_max_tokens is not None else spec_max
        )
        effective_max = min(int(req_max), int(spec_max))

        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": effective_max,
        }
        if temperature is not None and "temperature" not in self.settings.strip_sampler_fields:
            gen_cfg["temperature"] = float(temperature)
        thinking_cfg = self._resolve_thinking_config(
            spec=spec,
            reasoning_override=reasoning_override,
        )
        if thinking_cfg is not None:
            gen_cfg["thinkingConfig"] = thinking_cfg

        wire: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
            "serviceTier": self.settings.service_tier,
        }
        if system_instruction is not None:
            wire["systemInstruction"] = system_instruction

        translated_tools = _translate_tools(tools)
        if translated_tools:
            wire["tools"] = translated_tools
            tc_cfg = _translate_tool_choice(tool_choice)
            if tc_cfg is not None:
                wire["toolConfig"] = tc_cfg

        self.wire_requests_built += 1
        self.last_wire_reasoning = {
            "thinkingConfig": thinking_cfg,
            "serviceTier": self.settings.service_tier,
        }
        self.last_wire_max_tokens = effective_max
        return wire

    # ------------------------------------------------------------------ #
    # Dispatch & retries
    # ------------------------------------------------------------------ #

    def _sleep_with_heartbeat(self, seconds: float, retry: int, reason: str) -> None:
        if seconds <= 0:
            return
        if self.on_rate_limit_wait is not None:
            try:
                self.on_rate_limit_wait(float(seconds), int(retry), str(reason))
            except Exception:
                pass
        self._sleep(seconds)

    def _endpoint_url(self, api_model_id: str, *, is_stream: bool) -> str:
        if is_stream:
            return f"{self.base_url}/models/{api_model_id}:streamGenerateContent?alt=sse"
        return f"{self.base_url}/models/{api_model_id}:generateContent"

    def _dispatch_once(
        self,
        *,
        api_model_id: str,
        wire: Mapping[str, Any],
        timeout: float,
    ) -> HTTPResponse:
        is_stream = bool(self.settings.stream)
        url = self._endpoint_url(api_model_id, is_stream=is_stream)
        if self._transport is not None:
            return self._transport("POST", url, wire, self._headers(), timeout)
        return _default_gemini_transport(
            "POST",
            url,
            wire,
            self._headers(),
            timeout,
            is_stream=is_stream,
            stream_liveness_seconds=self.settings.stream_liveness_seconds,
        )

    def _post_generate(
        self,
        *,
        api_model_id: str,
        wire: Mapping[str, Any],
        timeout: float | None = None,
    ) -> tuple[HTTPResponse, dict[str, Any]]:
        effective_timeout = float(timeout) if timeout is not None else self.timeout
        max_out = int((wire.get("generationConfig") or {}).get("maxOutputTokens") or self.settings.default_max_tokens)
        max_attempts = max(self.max_retries, self.settings.stream_rate_limit_retries) + 1
        malformed_retries = 0
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            attempt_id: int | None = None
            if self.ledger is not None:
                res_nanos, _ = GeminiDirectLedger.estimate_reservation_nanos(
                    api_model_id,
                    wire_payload=wire,
                    max_output_tokens=max_out,
                    service_tier=self.settings.service_tier,
                )
                attempt_id = self.ledger.reserve(
                    run_id=self.run_id,
                    model=api_model_id,
                    service_tier=self.settings.service_tier,
                    amount_nanos=res_nanos,
                )
            try:
                response = self._dispatch_once(
                    api_model_id=api_model_id,
                    wire=wire,
                    timeout=effective_timeout,
                )
                body = response.body if isinstance(response.body, Mapping) else {}
                usage_meta = body.get("usageMetadata") if isinstance(body.get("usageMetadata"), Mapping) else {}
                breakdown = compute_gemini_cost_breakdown(
                    api_model_id,
                    usage_meta,
                    requested_service_tier=self.settings.service_tier,
                )
                if attempt_id is not None and self.ledger is not None:
                    self.ledger.settle(
                        attempt_id,
                        billed_nanos=int(breakdown["cost_nanos"]),
                        prompt_tokens=breakdown["prompt_tokens"],
                        cached_tokens=breakdown["cached_tokens"],
                        completion_tokens=breakdown["completion_tokens"],
                        reasoning_tokens=breakdown["reasoning_tokens"],
                        request_id=str(body.get("responseId") or response.header("x-request-id") or ""),
                    )

                # Retry once on transient MALFORMED_FUNCTION_CALL with no usable content.
                cands = body.get("candidates")
                if (
                    isinstance(cands, list)
                    and cands
                    and isinstance(cands[0], Mapping)
                    and str(cands[0].get("finishReason") or "").upper() == "MALFORMED_FUNCTION_CALL"
                    and malformed_retries < 2
                    and attempt + 1 < max_attempts
                ):
                    malformed_retries += 1
                    self._sleep_with_heartbeat(2.0, attempt + 1, "malformed_function_call_retry")
                    continue

                return response, breakdown

            except GeminiDirectHTTPError as exc:
                if attempt_id is not None and self.ledger is not None:
                    self.ledger.settle(attempt_id, billed_nanos=0, note=f"http_{exc.status}")
                if exc.status in self.RETRYABLE_STATUS and attempt + 1 < max_attempts:
                    delay = exc.retry_after if exc.retry_after is not None else min(
                        60.0, self.backoff_seconds * (2 ** min(attempt, 5)) + random.uniform(0.25, 1.5)
                    )
                    last_exc = exc
                    self._sleep_with_heartbeat(delay, attempt + 1, f"http_{exc.status}")
                    continue
                raise
            except (GeminiDirectStreamInterrupted, GeminiDirectConnectTimeout, TimeoutError, urllib.error.URLError, OSError) as exc:
                if attempt_id is not None and self.ledger is not None:
                    if getattr(exc, "uncertain_receipt", False):
                        self.ledger.mark_unknown(attempt_id, note=exc.__class__.__name__)
                    else:
                        self.ledger.settle(attempt_id, billed_nanos=0, note=exc.__class__.__name__)
                if attempt + 1 < max_attempts:
                    delay = min(60.0, self.backoff_seconds * (2 ** min(attempt, 5)) + random.uniform(0.25, 1.5))
                    last_exc = exc
                    self._sleep_with_heartbeat(delay, attempt + 1, exc.__class__.__name__)
                    continue
                raise GeminiDirectUnavailable(
                    f"Gemini Direct API unavailable after {attempt + 1} attempts: {exc}"
                ) from exc

        raise GeminiDirectUnavailable(
            f"Gemini Direct API failed after {max_attempts} attempts: {last_exc}"
        )

    # ------------------------------------------------------------------ #
    # Result construction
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
        if not isinstance(body, Mapping):
            raise GeminiDirectProtocolError("Gemini Direct API response body is not a mapping")

        prompt_feedback = body.get("promptFeedback")
        block_reason = (
            str(prompt_feedback.get("blockReason"))
            if isinstance(prompt_feedback, Mapping) and prompt_feedback.get("blockReason")
            else None
        )

        candidates = body.get("candidates")
        cand0 = (
            candidates[0]
            if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping)
            else None
        )

        native_parts: list[dict[str, Any]] = []
        visible_texts: list[str] = []
        thought_texts: list[str] = []
        tool_calls_wire: list[dict[str, Any]] = []

        if cand0 is not None:
            content_obj = cand0.get("content")
            raw_parts = content_obj.get("parts") if isinstance(content_obj, Mapping) else None
            if isinstance(raw_parts, list):
                for part in raw_parts:
                    if not isinstance(part, Mapping):
                        continue
                    part_copy = copy.deepcopy(dict(part))
                    native_parts.append(part_copy)
                    if "functionCall" in part_copy and isinstance(part_copy["functionCall"], Mapping):
                        fc = part_copy["functionCall"]
                        call_id = str(fc.get("id") or f"call_gemini_{len(tool_calls_wire)}")
                        fc_args = fc.get("args")
                        args_json = json.dumps(fc_args if isinstance(fc_args, Mapping) else {}, ensure_ascii=False)
                        tool_calls_wire.append(
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": str(fc.get("name") or ""),
                                    "arguments": args_json,
                                },
                            }
                        )
                    elif "text" in part_copy:
                        txt = str(part_copy.get("text") or "")
                        if part_copy.get("thought") is True:
                            if txt:
                                thought_texts.append(txt)
                        else:
                            if txt:
                                visible_texts.append(txt)

        native_finish = str(cand0.get("finishReason")) if (cand0 is not None and cand0.get("finishReason")) else None
        finish_reason, native_finish_reason = _map_finish_reason(
            native_finish,
            has_tool_calls=bool(tool_calls_wire),
            block_reason=block_reason,
        )

        content_str: str | None = "".join(visible_texts) if visible_texts else (None if tool_calls_wire else "")
        reasoning_str: str | None = "\n\n".join(thought_texts) if thought_texts else None

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": content_str,
        }
        if tool_calls_wire:
            assistant_message["tool_calls"] = tool_calls_wire
        if reasoning_str:
            assistant_message["reasoning"] = reasoning_str
            assistant_message["reasoning_details"] = [
                {"type": "reasoning.text", "text": reasoning_str}
            ]
        if native_parts:
            # Preserved verbatim across turns and JSON snapshots for thoughtSignature fidelity.
            assistant_message["gemini_parts"] = native_parts
        if finish_reason == "content_filter":
            assistant_message["refusal"] = (
                f"Gemini safety/content filter triggered ({native_finish_reason or 'CONTENT_FILTER'})"
            )

        usage_meta = body.get("usageMetadata")
        usage: OpenRouterUsage | None = None
        if isinstance(usage_meta, Mapping) and usage_meta:
            prompt_tokens = int(breakdown["prompt_tokens"])
            cached_tokens = int(breakdown["cached_tokens"])
            completion_tokens = int(breakdown["completion_tokens"])
            reasoning_tokens = breakdown["reasoning_tokens"]
            total_tokens = int(breakdown["total_tokens"])
            cost_usd = float(breakdown["cost_usd"])
            usage_raw: dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cost": cost_usd,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "gemini_usage_metadata": dict(usage_meta),
            }
            if reasoning_tokens is not None:
                usage_raw["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
            usage = OpenRouterUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw=usage_raw,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
                cache_write_tokens=0,
                cost_usd=cost_usd,
                upstream_cost_usd=cost_usd,
            )
        elif require_usage:
            raise GeminiDirectProtocolError(
                "Gemini Direct API response omitted required usageMetadata"
            )

        normalized_raw: dict[str, Any] = {
            **dict(body),
            "provider": PROVIDER_NAME,
            "service_tier": breakdown.get("service_tier"),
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
            model=str(body.get("modelVersion") or resolve_gemini_model_id(requested_model)),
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
        credit_meter: Any | None = None,
        agent_id: str | None = None,
        reasoning_override: Mapping[str, Any] | None = None,
    ) -> OpenRouterChatResult:
        del seed
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        if credit_meter is not None and (not isinstance(agent_id, str) or not agent_id):
            raise ValueError("agent_id is required when metering chat usage")
        if credit_meter is not None and credit_meter.exhausted:
            raise ValueError("cannot request metered inference with zero credits")

        self._check_spend_limit()
        api_model_id = resolve_gemini_model_id(model)
        wire = self._build_wire_payload(
            model=api_model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            extra=extra,
            reasoning_override=reasoning_override,
        )

        started = time.monotonic()
        response, breakdown = self._post_generate(
            api_model_id=api_model_id,
            wire=wire,
            timeout=timeout,
        )
        elapsed = time.monotonic() - started

        result = self._build_result(
            response,
            breakdown,
            requested_model=api_model_id,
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
                return self.chat(**dict(req))
            except BaseException as exc:
                if raise_on_error:
                    raise
                return exc

        with ThreadPoolExecutor(max_workers=min(concurrency, len(requests))) as pool:
            return list(pool.map(_call, requests))


__all__ = [
    "API_KEY_ENVIRONMENT_VARIABLE",
    "DEFAULT_BASE_URL",
    "DEFAULT_POOL_LIMIT_USD",
    "GEMINI_DIRECT_ALIAS_MAP",
    "GEMINI_MODEL_SPECS",
    "PROVIDER_NAME",
    "GeminiDirectClient",
    "GeminiDirectConnectTimeout",
    "GeminiDirectError",
    "GeminiDirectHTTPError",
    "GeminiDirectLedger",
    "GeminiDirectProtocolError",
    "GeminiDirectSettings",
    "GeminiDirectSpendLimitExceeded",
    "GeminiDirectStreamInterrupted",
    "GeminiDirectUnavailable",
    "GeminiModelSpec",
    "GeminiPricingRates",
    "compute_gemini_cost_breakdown",
    "get_gemini_model_spec",
    "resolve_gemini_model_id",
]
