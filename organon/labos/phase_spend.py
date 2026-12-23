"""Durable pre-dispatch reservations for a phase's pinned OpenRouter chat calls."""

from __future__ import annotations

import json
import os
import random
import sqlite3
from time import monotonic, sleep, time
from collections.abc import Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from typing import Any


_SQLITE_TIMEOUT_SECONDS = 60.0
_SQLITE_BUSY_TIMEOUT_MS = 60000


def _connect_ledger(path: Path) -> sqlite3.Connection:
    """Open a SQLite ledger connection with WAL-safe timeout and pragmas."""
    db = sqlite3.connect(path, timeout=_SQLITE_TIMEOUT_SECONDS)
    db.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
    db.execute("PRAGMA synchronous=NORMAL")
    return db


class PhaseSpendError(RuntimeError):
    """A request cannot be priced, funded, or reconciled safely."""


class PhaseDrawSpendLimit(PhaseSpendError):
    """A draw has reached its independent dollar guard."""


class PhaseFundedSpendLimit(PhaseSpendError):
    """A request would exceed the program stop or funded balance."""


class PhaseDispatchPaused(PhaseSpendError):
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        super().__init__(f"provider admission paused for {seconds:.3f} seconds")


class PhaseAdmissionExpired(PhaseSpendError):
    """The operator's dispatch window expired before a request could start."""


def _decimal(value: Any) -> Decimal:
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise PhaseSpendError("missing or invalid dollar amount") from exc
    if not number.is_finite() or number < 0:
        raise PhaseSpendError("dollar amount must be finite and nonnegative")
    return number


def _nanodollars(value: Decimal, *, limit: bool = False) -> int:
    rounding = ROUND_FLOOR if limit else ROUND_CEILING
    return int((value * 10**9).to_integral_value(rounding=rounding))


def _bounded_rates(prices: Mapping[str, Any]) -> tuple[Decimal, Decimal]:
    known = {
        "prompt",
        "completion",
        "input_cache_read",
        "input_cache_write",
        "input_cache_write_1h",
        "discount",
    }
    if any(_decimal(v) for k, v in prices.items() if k not in known):
        raise PhaseSpendError("unpriced supplemental fees")
    return max(
        _decimal(prices["prompt"]),
        _decimal(prices.get("input_cache_read", 0)),
        _decimal(prices.get("input_cache_write", 0)),
        _decimal(prices.get("input_cache_write_1h", 0)),
    ), _decimal(prices["completion"])


_WEEK = 7 * 86400
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _minute_of_day(value: int) -> int:
    if type(value) is not int or not (0 <= value < 2400 and value % 100 < 60):
        raise PhaseSpendError("invalid UTC price interval")
    return value // 100 * 60 + value % 100


def _off_peak_windows(overrides, maximum_rates):
    """UTC intervals with fully specified catalog rates below the policy ceilings."""
    windows = []
    all_intervals = []
    for row in overrides:
        prices = {
            k: v
            for k, v in row.items()
            if k not in {"utc_days", "utc_start", "utc_end"}
        }
        prompt, completion = _bounded_rates(prices)
        start = _minute_of_day(row.get("utc_start", 0))
        end = _minute_of_day(row.get("utc_end", 0)) or 1440
        if start >= end:
            raise PhaseSpendError("invalid UTC price interval")
        for day in row["utc_days"]:
            if day not in _DAYS:
                raise PhaseSpendError("invalid UTC price day")
            offset = _DAYS.index(day) * 86400
            interval = (offset + start * 60, offset + end * 60)
            all_intervals.append(interval)
            if prompt <= maximum_rates[0] and completion <= maximum_rates[1]:
                windows.append(interval)
    previous_end = 0
    for start, end in sorted(all_intervals):
        if start != previous_end:
            raise PhaseSpendError(
                "catalog price schedule has overlapping or missing intervals"
            )
        previous_end = end
    if previous_end != _WEEK or not windows:
        raise PhaseSpendError("no verified weekly off-peak price schedule")
    # Join adjacent windows, including Sunday night into the following week.
    joined = []
    for start, end in sorted(windows) + [
        (s + _WEEK, e + _WEEK) for s, e in sorted(windows)
    ]:
        if joined and joined[-1][1] == start:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


class PhaseSpend:
    operation_deadline: float | None = None
    def __init__(self, policy_path: str) -> None:
        path = Path(policy_path).resolve()
        policy = json.loads(path.read_text())
        self.path = path.parent / policy["ledger"]
        self.limit = _nanodollars(_decimal(policy["limit_usd"]), limit=True)
        self.retained_unknown_attempt: int | None = None
        self.retained_unknown_attempts: tuple[int, ...] = ()
        self.draw_limit: tuple[int, int] | None = None
        self.terminal_reserve_nanos = 0
        self.terminal_stage = False
        self.funded_limit: int | None = None
        self.operation_deadline: float | None = None
        self.ensure_owner_admitted = None
        self.spend_review = None
        self.routes = {}
        self.provider_names: dict[str, str] = {}
        self.service_tiers: dict[str, str] = {}
        self.off_peak_windows: dict[str, list[tuple[int, int]]] = {}
        self.reservation_rates: dict[str, tuple[Decimal, Decimal]] = {}
        self.prompt_tier_rates: dict[str, list[tuple[int, tuple[Decimal, Decimal]]]] = {}
        self.allowed_providers: dict[str, tuple[str, ...]] = {}
        self.provider_orders: dict[str, tuple[str, ...]] = {}
        self.allowed_provider_tags: dict[str, tuple[str, ...]] = {}
        self._provider_tag_by_name: dict[str, dict[str, str]] = {}
        free_models: set[str] = set()
        allow_fallbacks_routes: set[str] = set()
        for model, entry in policy["routes"].items():
            catalog = json.loads((path.parent / entry["catalog"]).read_text())["data"]
            if catalog["id"] != model:
                raise PhaseSpendError(f"catalog does not identify {model}")
            endpoints = catalog.get("endpoints")
            if not isinstance(endpoints, list) or not endpoints:
                raise PhaseSpendError(f"catalog does not identify endpoints for {model}")
            raw_pin = entry.get("pin")
            raw_provider = entry.get("provider")
            entry_allow_fallbacks = bool(entry.get("allow_fallbacks", False))
            raw_order = entry.get("provider_order")
            if raw_order is not None:
                if not isinstance(raw_order, list) or not all(
                    isinstance(item, str) and item.strip() for item in raw_order
                ):
                    raise PhaseSpendError(f"invalid provider_order for {model}")
                provider_order = tuple(raw_order)
            else:
                provider_order = ()
            is_wildcard = raw_pin == "*" or raw_provider == "*"
            is_multi_provider = entry_allow_fallbacks or is_wildcard or len(provider_order) > 1
            if not is_multi_provider:
                if not isinstance(raw_pin, str) or not raw_pin.strip() or raw_pin == "*":
                    raise PhaseSpendError(f"missing provider pin for {model}")
                pin = raw_pin
                matches = [ep for ep in endpoints if ep["tag"] == pin]
                if len(matches) != 1:
                    raise PhaseSpendError(
                        f"catalog does not identify a unique {model} at {pin}"
                    )
            else:
                if is_wildcard or not provider_order:
                    matches = list(endpoints)
                    pin = "*"
                else:
                    matches = []
                    for tag in provider_order:
                        tag_matches = [ep for ep in endpoints if ep["tag"] == tag]
                        if len(tag_matches) != 1:
                            raise PhaseSpendError(
                                f"catalog does not identify a unique {model} at {tag}"
                            )
                        matches.append(tag_matches[0])
                    pin = raw_pin if isinstance(raw_pin, str) and raw_pin.strip() else "*"

            tier = entry.get("service_tier")
            parsed_endpoints: list[tuple[str, str, int, int, Decimal, Decimal, list[tuple[int, tuple[Decimal, Decimal]]], list[tuple[int, int]] | None, tuple[Decimal, Decimal] | None]] = []
            for endpoint in matches:
                provider_name = endpoint.get("provider_name")
                ep_tag = endpoint.get("tag")
                if not isinstance(provider_name, str) or not provider_name.strip():
                    raise PhaseSpendError(f"missing provider identity for {model} at {ep_tag or pin}")
                if tier != endpoint.get("service_tier"):
                    raise PhaseSpendError("phase service tier disagrees with catalog")
                prices = dict(endpoint["pricing"])
                overrides = prices.pop("overrides", None)
                _GEMINI_TEXT_MODELS = {
                    "google/gemini-4-neon",
                    "google/gemini-4-hydrogen",
                    "google/gemini-helium",
                    "google/gemini-4-carbon",
                    "google/gemini-3.8-flash",
                }
                _WEB_SEARCH_TEXT_MODELS = {
                    "anthropic/claude-opus-5.6",
                    "anthropic/claude-sonnet-5.6",
                    "anthropic/claude-opus-5.5",
                    "anthropic/claude-fable-5.2",
                    "anthropic/claude-sonnet-5.5",
                    "anthropic/claude-haiku-5.5",
                    "openai/gpt-6.3-astra",
                    "openai/gpt-6.2-astra",
                    "openai/gpt-6.2-sol",
                    "openai/gpt-6-luna",
                    "openai/gpt-6.1-terra",
                }
                if model in _GEMINI_TEXT_MODELS:
                    # This route admits text messages and client-side function tools
                    # only. Google's output price already includes thinking tokens.
                    if _decimal(prices.get("internal_reasoning", 0)) != _decimal(prices["completion"]):
                        raise PhaseSpendError("unverified Gemini thinking price")
                    for unused in ("image", "audio", "input_audio_cache", "web_search", "internal_reasoning"):
                        prices.pop(unused, None)
                if model in _WEB_SEARCH_TEXT_MODELS:
                    # Only client-side function tools and text are admitted below.
                    # Server web search cannot be enabled on this priced path.
                    prices.pop("web_search", None)
                ep_prompt, ep_completion = _bounded_rates(prices)
                ep_tiers: list[tuple[int, tuple[Decimal, Decimal]]] = []
                ep_windows: list[tuple[int, int]] | None = None
                ep_reserve_rates: tuple[Decimal, Decimal] | None = None
                prompt_tiers = (
                    isinstance(overrides, list)
                    and bool(overrides)
                    and "off_peak_max_per_million" not in entry
                    and all(
                        isinstance(row, Mapping)
                        and "min_prompt_tokens" in row
                        and not any(k.startswith("utc_") for k in row)
                        for row in overrides
                    )
                )
                if prompt_tiers:
                    for row in overrides:
                        threshold = row["min_prompt_tokens"]
                        if type(threshold) is not int or threshold <= 0:
                            raise PhaseSpendError("invalid prompt-tier pricing threshold")
                        tier_prices = {k: v for k, v in row.items() if k != "min_prompt_tokens"}
                        ep_tiers.append((threshold, _bounded_rates(tier_prices)))
                    ep_tiers.sort(key=lambda item: item[0])
                elif overrides is not None or "off_peak_max_per_million" in entry:
                    caps = entry.get("off_peak_max_per_million")
                    if not isinstance(caps, dict) or not isinstance(overrides, list):
                        raise PhaseSpendError(
                            "scheduled rates require explicit off-peak ceilings"
                        )
                    limits = (
                        _decimal(caps["prompt"]) / 10**6,
                        _decimal(caps["completion"]) / 10**6,
                    )
                    ep_windows = _off_peak_windows(overrides, limits)
                    # Reserve peak prices as well, e.g. if a generation outlives its socket.
                    rates = [
                        _bounded_rates(
                            {k: v for k, v in row.items() if not k.startswith("utc_")}
                        )
                        for row in overrides
                    ] + [(ep_prompt, ep_completion)]
                    ep_reserve_rates = (
                        max(p for p, _ in rates),
                        max(c for _, c in rates),
                    )
                    ep_prompt, ep_completion = limits
                ep_native = endpoint["context_length"]
                if type(ep_native) is not int or ep_native <= 0:
                    raise PhaseSpendError("missing native context bound")
                ep_output_limit = endpoint.get("max_completion_tokens") or ep_native
                parsed_endpoints.append((
                    str(ep_tag),
                    provider_name,
                    ep_native,
                    ep_output_limit,
                    ep_prompt,
                    ep_completion,
                    ep_tiers,
                    ep_windows,
                    ep_reserve_rates,
                ))

            if tier is not None:
                self.service_tiers[model] = tier

            if not is_multi_provider:
                (
                    _,
                    provider_name,
                    native,
                    output_limit,
                    prompt,
                    completion,
                    ep_tiers,
                    ep_windows,
                    ep_reserve_rates,
                ) = parsed_endpoints[0]
                self.provider_names[model] = provider_name
                if ep_tiers:
                    self.prompt_tier_rates[model] = ep_tiers
                if ep_windows is not None:
                    self.off_peak_windows[model] = ep_windows
                if ep_reserve_rates is not None:
                    self.reservation_rates[model] = ep_reserve_rates
                self.routes[model] = (pin, native, prompt, completion, output_limit)
                reserve_prompt, reserve_completion = self.reservation_rates.get(model, (prompt, completion))
                is_zero_cost = (
                    prompt == Decimal("0")
                    and completion == Decimal("0")
                    and reserve_prompt == Decimal("0")
                    and reserve_completion == Decimal("0")
                    and not ep_windows
                    and all(tp == Decimal("0") and tc == Decimal("0") for _, (tp, tc) in ep_tiers)
                )
                if is_zero_cost:
                    free_models.add(model)
                    self.allowed_providers[model] = (provider_name,)
                    self.allowed_provider_tags[model] = (pin,)
                    self._provider_tag_by_name[model] = {
                        provider_name.strip().lower(): pin,
                        pin.strip().lower(): pin,
                    }
            else:
                for (
                    _,
                    _,
                    _,
                    _,
                    ep_prompt,
                    ep_completion,
                    ep_tiers,
                    ep_windows,
                    ep_reserve_rates,
                ) in parsed_endpoints:
                    ep_reserve_p, ep_reserve_c = ep_reserve_rates or (ep_prompt, ep_completion)
                    if (
                        ep_prompt != Decimal("0")
                        or ep_completion != Decimal("0")
                        or ep_reserve_p != Decimal("0")
                        or ep_reserve_c != Decimal("0")
                        or ep_windows is not None
                        or any(tp != Decimal("0") or tc != Decimal("0") for _, (tp, tc) in ep_tiers)
                    ):
                        raise PhaseSpendError(f"a phase requires one exact provider pin for paid model {model}")
                native = min(item[2] for item in parsed_endpoints)
                output_limit = min(item[3] for item in parsed_endpoints)
                free_models.add(model)
                allow_fallbacks_routes.add(model)
                provider_tags = tuple(dict.fromkeys(item[0] for item in parsed_endpoints))
                provider_names_tuple = tuple(dict.fromkeys(item[1] for item in parsed_endpoints))
                self.allowed_provider_tags[model] = () if is_wildcard else provider_tags
                self.allowed_providers[model] = ("*",) if is_wildcard else provider_names_tuple
                self.provider_names[model] = "*" if is_wildcard else provider_names_tuple[0]
                if provider_order:
                    self.provider_orders[model] = provider_order
                tag_map: dict[str, str] = {}
                for ep in endpoints:
                    ep_tag = ep.get("tag")
                    ep_pname = ep.get("provider_name")
                    if isinstance(ep_tag, str) and ep_tag.strip():
                        tag_map[ep_tag.strip().lower()] = ep_tag
                        if isinstance(ep_pname, str) and ep_pname.strip():
                            tag_map[ep_pname.strip().lower()] = ep_tag
                self._provider_tag_by_name[model] = tag_map
                self.routes[model] = (pin, native, Decimal("0"), Decimal("0"), output_limit)

        self.free_models = frozenset(free_models)
        self.allow_fallbacks_routes = frozenset(allow_fallbacks_routes)

        self._ensure_wal_mode()
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, cap INTEGER NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO budget VALUES (1, ?)", (self.limit,))
            if (
                db.execute("SELECT cap FROM budget WHERE id=1").fetchone()[0]
                != self.limit
            ):
                raise PhaseSpendError("phase cap disagrees with existing ledger")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, model TEXT NOT NULL, pin TEXT NOT NULL,
                owner INTEGER NOT NULL, reserved INTEGER NOT NULL, billed INTEGER,
                status TEXT NOT NULL, generation TEXT, receipt_usd TEXT,
                started TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("""CREATE TABLE IF NOT EXISTS route_cooldowns (
                model TEXT NOT NULL, pin TEXT NOT NULL, resume_after REAL NOT NULL,
                PRIMARY KEY (model, pin))""")
            db.execute(
                "CREATE TABLE IF NOT EXISTS request_bounds (attempt INTEGER PRIMARY KEY, evidence_json TEXT NOT NULL)"
            )
            db.execute("""
                CREATE TABLE IF NOT EXISTS stream_attempts (
                    attempt INTEGER PRIMARY KEY REFERENCES attempts(id),
                    request_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'interrupted')),
                    usage_json TEXT,
                    response_json TEXT,
                    interruption TEXT
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        return _connect_ledger(self.path)

    def _ensure_wal_mode(self) -> None:
        """Enable SQLite WAL mode once at startup, retrying transient lock contention."""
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
            sleep(min(0.25, 0.01 * (1.3**attempt)) + random.uniform(0.0, 0.01))

    @contextmanager
    def _transaction(self):
        db = self._connect()
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def check_operation_deadline(self, delay: float = 0.0) -> None:
        if self.operation_deadline is not None and monotonic() + delay >= self.operation_deadline:
            raise PhaseAdmissionExpired("operator dispatch window expired before provider admission")

    def dispatch_delay(
        self, model: str, timeout: float, now: datetime | None = None
    ) -> float:
        windows = self.off_peak_windows.get(model)
        if windows is None:
            return 0.0
        utc = (now or datetime.now(UTC)).astimezone(UTC)
        position = (
            utc.weekday() * 86400
            + utc.hour * 3600
            + utc.minute * 60
            + utc.second
            + utc.microsecond / 1e6
        )
        for start, end in windows:
            dispatch = max(start, position)
            if dispatch + timeout + 1 <= end:
                return dispatch - position
        raise PhaseSpendError("no off-peak interval can carry the requested timeout")

    def resolve_provider_tag(self, model: str, provider_name_or_tag: str) -> str:
        """Map an OpenRouter provider_name or tag to its catalog endpoint tag when known."""
        mapping = self._provider_tag_by_name.get(model)
        if not mapping:
            return provider_name_or_tag
        return mapping.get(provider_name_or_tag.strip().lower(), provider_name_or_tag)

    def price_request(self, payload: Mapping[str, Any], *, streamed: bool = False) -> tuple[dict, int]:
        model = payload.get("model")
        if model not in self.routes:
            raise PhaseSpendError(f"no verified route for {model}")
        pin, native, prompt, completion, output_limit = self.routes[model]
        provider = dict(payload.get("provider") or {})
        is_multi_free = model in self.allow_fallbacks_routes
        if is_multi_free:
            allowed_tags = self.allowed_provider_tags.get(model, ())
            if "only" in provider:
                only = provider["only"]
                if not isinstance(only, list) or not only or (
                    allowed_tags and not all(tag in allowed_tags for tag in only)
                ):
                    raise PhaseSpendError(f"phase provider.only is not permitted for {model}")
            if "order" in provider:
                order = provider["order"]
                if not isinstance(order, list) or (
                    allowed_tags and not all(tag in allowed_tags for tag in order)
                ):
                    raise PhaseSpendError(f"phase provider.order is not permitted for {model}")
            elif model in self.provider_orders:
                provider["order"] = list(self.provider_orders[model])
            provider["allow_fallbacks"] = bool(provider.get("allow_fallbacks", True))
        elif provider.get("only") != [pin]:
            raise PhaseSpendError(f"phase requires exact provider pin {pin}")
        tokens = payload.get("max_tokens")
        if type(tokens) is not int or tokens <= 0:
            raise PhaseSpendError("phase requires an explicit positive output bound")
        if tokens > output_limit:
            raise PhaseSpendError(
                "requested output exceeds the pinned endpoint ceiling"
            )
        supported_options = set()
        if payload.get("stream") is True and payload.get("stream_options") == {"include_usage": True}:
            if streamed:
                supported_options.update(("stream", "stream_options"))
            elif model in {"google/gemini-4-neon", "google/gemini-4-hydrogen", "google/gemini-4-carbon", "google/gemini-3.8-flash"} and payload.get("debug") == {"echo_upstream_body": True}:
                supported_options.update(("stream", "stream_options", "debug"))
        if payload.keys() - supported_options - {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
            "max_tokens",
            "reasoning",
            "provider",
            "seed",
            "prompt_cache_options",
        }:
            raise PhaseSpendError("unsupported fields on phase-priced text chat")
        if any(tool.get("type") != "function" for tool in payload.get("tools", [])):
            raise PhaseSpendError("phase prices cover client-side function tools only")
        for message in payload["messages"]:
            if model in {
                "google/gemini-4-neon",
                "google/gemini-4-hydrogen",
                "google/gemini-4-carbon",
                "google/gemini-3.8-flash",
                "anthropic/claude-sonnet-5.6",
                "anthropic/claude-opus-5.6",
                "anthropic/claude-sonnet-5.5",
                "anthropic/claude-haiku-5.5",
                "openai/gpt-6.2-sol",
                "openai/gpt-6-luna",
                "openai/gpt-6.1-terra",
            } and "audio" in message:
                raise PhaseSpendError("phase prices cover text inputs only")
            content = message.get("content")
            if isinstance(content, list) and any(
                b.get("type") != "text" for b in content
            ):
                raise PhaseSpendError("phase prices cover text inputs only")
        old_prices = provider.get("max_price", {})
        provider["max_price"] = {
            "prompt": min(
                float(prompt * 10**6), old_prices.get("prompt", float("inf"))
            ),
            "completion": min(
                float(completion * 10**6), old_prices.get("completion", float("inf"))
            ),
            "request": 0,
        }
        if not is_multi_free:
            provider["allow_fallbacks"] = False
        # Native context covers hidden chat-template tokens and tool schemas.
        # Never size the prompt reservation from ORGANON's byte estimate.
        priced = {**payload, "provider": provider}
        if model in self.service_tiers:
            priced["service_tier"] = self.service_tiers[model]
        return priced, self.request_reservation(model, native, tokens)

    def request_reservation(self, model: str, input_tokens: int, output_tokens: int) -> int:
        """Price a trusted upper bound; transport must establish any sub-native bound."""
        _, native, prompt, completion, output_limit = self.routes[model]
        if (type(input_tokens) is not int or not 0 < input_tokens <= native
                or type(output_tokens) is not int or not 0 < output_tokens <= output_limit):
            raise PhaseSpendError("invalid trusted input/output reservation bound")
        reserve_prompt, reserve_completion = self.reservation_rates.get(model, (prompt, completion))
        for threshold, (tier_prompt, tier_completion) in self.prompt_tier_rates.get(model, ()):
            if input_tokens >= threshold:
                reserve_prompt = max(reserve_prompt, tier_prompt)
                reserve_completion = max(reserve_completion, tier_completion)
        return _nanodollars(input_tokens * reserve_prompt + output_tokens * reserve_completion)

    def pause_dispatch(self, model: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._transaction() as db:
            db.execute("""INSERT INTO route_cooldowns (model,pin,resume_after) VALUES (?,?,?)
                ON CONFLICT(model,pin) DO UPDATE SET resume_after=MAX(resume_after,excluded.resume_after)""",
                (model, self.routes[model][0], time() + seconds))

    def _admission_delay(self, db: sqlite3.Connection, model: str) -> float:
        cooldown = db.execute("SELECT resume_after FROM route_cooldowns WHERE model=? AND pin=?",
                              (model, self.routes[model][0])).fetchone()
        return max(0.0, cooldown[0] - time()) if cooldown else 0.0

    def admission_delay(self, model: str) -> float:
        with closing(self._connect()) as db:
            return self._admission_delay(db, model)

    def draw_billed_nanos(self) -> int | None:
        if self.spend_review is not None:
            with closing(self._connect()) as db:
                return db.execute("SELECT COALESCE(SUM(a.billed),0) FROM attempts a "
                                  "JOIN spend_review_attempts r ON r.attempt=a.id "
                                  "WHERE r.program=? AND r.draw=?",
                                  (self.spend_review.program_id, self.spend_review.draw_id)).fetchone()[0]
        if self.draw_limit is None:
            return None
        with closing(self._connect()) as db:
            return db.execute("SELECT COALESCE(SUM(billed),0) FROM attempts WHERE owner=? AND id>?",
                              (os.getpid(), self.draw_limit[0])).fetchone()[0]

    def wait_for_spend_review(self) -> None:
        if self.spend_review is not None:
            with self._transaction() as db:
                if self.ensure_owner_admitted is not None:
                    self.ensure_owner_admitted(db)
                pending = self.spend_review.check(db)
            self.spend_review.wait(pending)

    def reserve(self, model: str, amount: int, *, stream_request_sha256: str | None = None,
                request_bound: Mapping[str, Any] | None = None) -> int:
        while True:
            result = self._reserve_once(model, amount, stream_request_sha256=stream_request_sha256,
                                        request_bound=request_bound)
            if isinstance(result, int):
                return result
            self.spend_review.wait(result)

    def _reserve_once(self, model: str, amount: int, *, stream_request_sha256: str | None = None,
                request_bound: Mapping[str, Any] | None = None) -> int | tuple[str, ...]:
        if type(amount) is not int or amount < 0:
            raise PhaseSpendError("invalid request reservation")
        with self._transaction() as db:
            self.check_operation_deadline()
            if db.execute("SELECT 1 FROM attempts WHERE status='excess' LIMIT 1").fetchone() is not None:
                raise PhaseSpendError(
                    "phase has an unresolved charge; reconcile before dispatch"
                )
            retained = (self.retained_unknown_attempt, *self.retained_unknown_attempts)
            if self.spend_review is not None:
                unresolved = db.execute(
                    "SELECT a.id,a.status,a.billed,a.reserved FROM attempts a "
                    "LEFT JOIN spend_review_attempts r ON r.attempt=a.id "
                    "WHERE a.status='unknown' AND ((r.program=? AND r.draw=?) OR (r.attempt IS NULL AND a.owner=?))",
                    (self.spend_review.program_id, self.spend_review.draw_id, os.getpid()),
                )
            else:
                unresolved = db.execute(
                    "SELECT id,status,billed,reserved FROM attempts WHERE status='unknown'"
                )
            if any(status != 'unknown' or attempt not in retained or billed is not None or reserved <= 0
                   for attempt, status, billed, reserved in unresolved):
                raise PhaseSpendError(
                    "phase has an unresolved charge; reconcile before dispatch"
                )
            if remaining := self._admission_delay(db, model):
                raise PhaseDispatchPaused(remaining)
            if self.spend_review is not None:
                pending_owners = db.execute(
                    "SELECT DISTINCT a.owner FROM attempts a "
                    "LEFT JOIN spend_review_attempts r ON r.attempt=a.id "
                    "WHERE a.status='pending' AND ((r.program=? AND r.draw=?) OR (r.attempt IS NULL AND a.owner=?))",
                    (self.spend_review.program_id, self.spend_review.draw_id, os.getpid()),
                )
            else:
                pending_owners = db.execute(
                    "SELECT DISTINCT owner FROM attempts WHERE status='pending'"
                )
            for (owner,) in pending_owners:
                try:
                    os.kill(owner, 0)
                except ProcessLookupError as exc:
                    raise PhaseSpendError(
                        "interrupted request needs billing reconciliation"
                    ) from exc
            used = db.execute(
                "SELECT COALESCE(SUM(COALESCE(billed,reserved)),0) FROM attempts"
            ).fetchone()[0]
            if self.spend_review is not None:
                if self.ensure_owner_admitted is not None:
                    self.ensure_owner_admitted(db)
                pending = self.spend_review.check(db)
                if pending:
                    return pending
            if self.spend_review is None and self.funded_limit is not None and (used + amount > self.funded_limit or used >= self.funded_limit):
                raise PhaseFundedSpendLimit("request reservation would exceed the funded program stop")
            if self.spend_review is None and (used + amount > self.limit or used >= self.limit):
                raise PhaseSpendError(
                    "request reservation would exceed phase spend limit"
                )
            if self.spend_review is None and self.draw_limit is not None:
                watermark, cap = self.draw_limit
                if not self.terminal_stage:
                    cap -= self.terminal_reserve_nanos
                draw_used = db.execute(
                    "SELECT COALESCE(SUM(COALESCE(billed,reserved)),0) FROM attempts "
                    "WHERE owner=? AND id>?", (os.getpid(), watermark),
                ).fetchone()[0]
                if draw_used + amount > cap or draw_used >= cap:
                    raise PhaseDrawSpendLimit("request reservation would exceed the draw's dollar guard")
            if self.spend_review is None and self.ensure_owner_admitted is not None:
                self.ensure_owner_admitted(db)
            row = db.execute(
                "INSERT INTO attempts (model,pin,owner,reserved,status) VALUES (?,?,?,?,'pending')",
                (model, self.routes[model][0], os.getpid(), amount),
            )
            attempt = row.lastrowid
            if self.spend_review is not None:
                self.spend_review.bind_attempt(db, attempt)
            if request_bound is not None:
                db.execute("INSERT INTO request_bounds VALUES (?,?)", (attempt, json.dumps(request_bound, allow_nan=False)))
            if stream_request_sha256 is not None:
                db.execute(
                    "INSERT INTO stream_attempts (attempt,request_sha256,status) VALUES (?,?,'pending')",
                    (attempt, stream_request_sha256),
                )
            return attempt

    def record_generation_header(self, attempt: int, generation: str) -> None:
        """Journal the provider's response ID while the body is still in flight."""
        with self._transaction() as db:
            db.execute(
                "UPDATE attempts SET generation=? WHERE id=? AND status='pending'",
                (generation, attempt),
            )

    def record_bound_receipt(self, attempt: int, usage: Mapping[str, Any]) -> None:
        with self._transaction() as db:
            row = db.execute("SELECT evidence_json FROM request_bounds WHERE attempt=?", (attempt,)).fetchone()
            if row is None:
                raise PhaseSpendError("bounded receipt lacks request evidence")
            evidence = json.loads(row[0])
            evidence["receipt_prompt_tokens"] = usage.get("prompt_tokens")
            evidence["receipt_completion_tokens"] = usage.get("completion_tokens")
            native = evidence.get("count_evidence", {}).get("native_tokens", evidence["input_tokens"])
            if type(usage.get("prompt_tokens")) is int:
                evidence["native_receipt_difference_tokens"] = usage["prompt_tokens"] - native
            db.execute("UPDATE request_bounds SET evidence_json=? WHERE attempt=?",
                       (json.dumps(evidence, allow_nan=False), attempt))

    def record_stream_usage(self, attempt: int, usage: Mapping[str, Any]) -> None:
        """Preserve a terminal usage frame even if the stream then disconnects."""
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE stream_attempts SET usage_json=? "
                "WHERE attempt=? AND status='pending' AND usage_json IS NULL",
                (json.dumps(usage, allow_nan=False), attempt),
            ).rowcount
            if updated != 1:
                raise PhaseSpendError("stream usage requires a pending attempt without a receipt")

    def unknown(
        self, attempt: int, generation: str | None = None, *, stream_error: str | None = None
    ) -> None:
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE attempts SET status='unknown',generation=COALESCE(?,generation) WHERE id=? AND status='pending'",
                (generation, attempt),
            ).rowcount
            if updated and stream_error is not None:
                self._close_stream(db, attempt, response=None, error=stream_error)

    @staticmethod
    def _close_stream(
        db: sqlite3.Connection,
        attempt: int,
        *,
        response: Mapping[str, Any] | None,
        error: str | None,
    ) -> None:
        response_json = json.dumps(response, allow_nan=False) if response is not None else None
        status = "completed" if response_json is not None else "interrupted"
        updated = db.execute(
            "UPDATE stream_attempts SET status=?,response_json=?,interruption=? "
            "WHERE attempt=? AND status='pending'",
            (status, response_json, error, attempt),
        ).rowcount
        if updated != 1:
            raise PhaseSpendError("stream closure requires a pending stream attempt")

    def hold_failed_request(self, attempt: int, generation: str | None) -> None:
        """Retain the full reservation for a confirmed 5xx without a usable reply."""
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE attempts SET status='retry_hold',generation=? WHERE id=? AND status='pending'",
                (generation, attempt),
            ).rowcount
            if changed != 1:
                raise PhaseSpendError("retry requires a pending attempt")

    def report(self) -> dict[str, Any]:
        """Read cumulative phase charges and every outstanding reservation."""
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT model, pin, status, COUNT(*),
                          COALESCE(SUM(billed),0),
                          SUM(CASE WHEN billed IS NULL THEN reserved ELSE 0 END)
                   FROM attempts GROUP BY model,pin,status ORDER BY model,pin,status"""
            ).fetchall()
        return {
            "ledger": str(self.path),
            "limit_usd": self.limit / 10**9,
            "billed_usd": sum(row[4] for row in rows) / 10**9,
            "outstanding_usd": sum(row[5] for row in rows) / 10**9,
            "by_route": [
                {
                    "model": model,
                    "pin": pin,
                    "status": status,
                    "attempts": count,
                    "billed_usd": billed / 10**9,
                    "outstanding_usd": held / 10**9,
                }
                for model, pin, status, count, billed, held in rows
            ],
        }

    def settle(
        self,
        attempt: int,
        charge: Any,
        generation: str | None,
        *,
        stream_response: Mapping[str, Any] | None = None,
        stream_error: str | None = None,
    ) -> None:
        """Record an explicit provider receipt, also usable after operator reconciliation."""
        receipt = _decimal(charge)
        billed = _nanodollars(receipt)
        with self._transaction() as db:
            row = db.execute(
                "SELECT reserved,status FROM attempts WHERE id=?", (attempt,)
            ).fetchone()
            if not row or row[1] not in {"pending", "unknown", "retry_hold"}:
                raise PhaseSpendError("settlement requires an outstanding attempt")
            status = "excess" if billed > row[0] else "settled"
            db.execute(
                "UPDATE attempts SET billed=?,status=?,generation=COALESCE(?,generation),receipt_usd=? WHERE id=?",
                (billed, status, generation, str(receipt), attempt),
            )
            if stream_response is not None or stream_error is not None:
                if status == "excess":
                    stream_response = None
                    stream_error = "provider charge exceeded its reservation"
                self._close_stream(db, attempt, response=stream_response, error=stream_error)
        if status == "excess":
            raise PhaseSpendError(
                "provider charge exceeded its reservation; phase stopped"
            )
