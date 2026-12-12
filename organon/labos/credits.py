"""Exact campaign credit accounting.

Credits are represented as :class:`~decimal.Decimal` values from end to end.
This is deliberately stricter than normal application accounting: a benchmark
result must not change because two concurrent agents happened to accumulate
binary floating-point error in a different order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from threading import RLock
from typing import Any, Mapping


TOKEN_CATEGORY = "tokens"
EXPERIMENT_CATEGORY = "experiments"
INSTRUMENT_CATEGORY = "instruments"
ANALYSIS_CATEGORY = "analysis"


class CreditError(ValueError):
    """Base class for credit-accounting errors."""


class InsufficientCredits(CreditError):
    """Raised when a charge would take the campaign below zero credits."""


def decimal_credit(value: Decimal | int | str) -> Decimal:
    """Return an exact finite Decimal, rejecting binary floats and booleans."""

    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("credit values must be Decimal, int, or decimal strings")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise CreditError(f"invalid credit value: {value!r}") from exc
    if not result.is_finite():
        raise CreditError("credit values must be finite")
    return result


@dataclass(frozen=True)
class CreditPrices:
    """Configurable v0 exchange rates."""

    token_per_1k: Decimal = Decimal("1")
    experiment_run: Decimal = Decimal("20")
    instrument_build: Decimal = Decimal("50")
    # Analysis calls do no laboratory work, so they were free.  Free turned out
    # to mean unbounded: a campaign that spends its rounds on arithmetic burns
    # wall-clock and provider dollars without moving the credit meter, which is
    # the campaign's only termination condition.  v14 measured 546 analysis
    # calls against 53 experiment runs on one arm, 485 rounds, and a bill 5.5x
    # the estimate.  This is a token-scale trickle, not a deterrent: at 0.1 a
    # 2000-credit campaign can still make twenty thousand of them.  What it
    # restores is the link between round trips and the budget.
    analysis_call: Decimal = Decimal("0.1")

    def __post_init__(self) -> None:
        for name in (
            "token_per_1k",
            "experiment_run",
            "instrument_build",
            "analysis_call",
        ):
            value = decimal_credit(getattr(self, name))
            if value < 0:
                raise CreditError(f"{name} cannot be negative")
            object.__setattr__(self, name, value)

    @property
    def tokens_per_1k(self) -> Decimal:
        """Plural spelling retained as a readable compatibility alias."""

        return self.token_per_1k

    def as_dict(self) -> dict[str, str]:
        return {
            "token_per_1k": str(self.token_per_1k),
            "experiment_run": str(self.experiment_run),
            "instrument_build": str(self.instrument_build),
            "analysis_call": str(self.analysis_call),
        }


@dataclass(frozen=True)
class CreditCharge:
    sequence: int
    agent_id: str
    category: str
    amount: Decimal
    units: Decimal
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "agent_id": self.agent_id,
            "category": self.category,
            "amount": str(self.amount),
            "units": str(self.units),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CreditReservation:
    """Temporary upper-bound hold for a concurrent priced operation."""

    reservation_id: int
    agent_id: str
    amount: Decimal
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id,
            "agent_id": self.agent_id,
            "amount": str(self.amount),
            "metadata": dict(self.metadata),
        }


class CreditMeter:
    """A thread-safe, exact, single-ledger campaign budget.

    The meter never infers token usage from text. ``charge_usage`` accepts only
    counters returned by an inference API. Prompt and total tokens remain in
    telemetry, but only generated completion tokens consume campaign credits.
    """

    def __init__(
        self,
        starting_credits: Decimal | int | str | None,
        prices: CreditPrices | None = None,
    ) -> None:
        starting = Decimal("Infinity") if starting_credits is None else decimal_credit(starting_credits)
        if starting < 0:
            raise CreditError("starting credits cannot be negative")
        self.starting_credits = starting
        self.prices = prices or CreditPrices()
        self._spent = Decimal("0")
        self._charges: list[CreditCharge] = []
        self._by_category: dict[str, Decimal] = {}
        self._by_agent_category: dict[str, dict[str, Decimal]] = {}
        self._reservations: dict[int, CreditReservation] = {}
        self._next_reservation_id = 0
        self._lock = RLock()

    @property
    def spent(self) -> Decimal:
        with self._lock:
            return self._spent

    @property
    def remaining(self) -> Decimal:
        with self._lock:
            return self.starting_credits - self._spent

    @property
    def available(self) -> Decimal:
        """Credits not spent and not held by in-flight operations."""

        with self._lock:
            return self.starting_credits - self._spent - self.reserved

    @property
    def reserved(self) -> Decimal:
        with self._lock:
            return sum((hold.amount for hold in self._reservations.values()), Decimal("0"))

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0

    @property
    def charges(self) -> tuple[CreditCharge, ...]:
        with self._lock:
            return tuple(self._charges)

    @property
    def reservations(self) -> tuple[CreditReservation, ...]:
        with self._lock:
            return tuple(self._reservations.values())

    def reserve(
        self,
        *,
        agent_id: str,
        amount: Decimal | int | str,
        metadata: Mapping[str, Any] | None = None,
    ) -> CreditReservation:
        """Atomically hold an upper-bound amount without counting it as spend."""

        held = decimal_credit(amount)
        if held < 0:
            raise CreditError("reservation amount cannot be negative")
        if not isinstance(agent_id, str) or not agent_id:
            raise CreditError("agent_id must be a non-empty string")
        with self._lock:
            available = self.available
            if held > available:
                raise InsufficientCredits(
                    f"reservation of {held} exceeds available credits {available}"
                )
            reservation = CreditReservation(
                reservation_id=self._next_reservation_id,
                agent_id=agent_id,
                amount=held,
                metadata=dict(metadata or {}),
            )
            self._next_reservation_id += 1
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    def _active_reservation(
        self, reservation: CreditReservation
    ) -> CreditReservation:
        if not isinstance(reservation, CreditReservation):
            raise CreditError("reservation has an invalid type")
        active = self._reservations.get(reservation.reservation_id)
        if active != reservation:
            raise CreditError("reservation is unknown or already settled")
        return active

    def release(self, reservation: CreditReservation) -> Decimal:
        """Release an unused hold and return its exact amount."""

        with self._lock:
            active = self._active_reservation(reservation)
            self._reservations.pop(active.reservation_id)
            return active.amount

    def _token_charge_data(
        self, total_tokens: int, prompt_tokens: int | None,
        completion_tokens: int | None, reasoning_tokens: int | None,
    ) -> tuple[int, Decimal, dict[str, Any]]:
        for name, value in (
            ("total_tokens", total_tokens), ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens), ("reasoning_tokens", reasoning_tokens),
        ):
            if value is None and name != "total_tokens":
                continue
            if type(value) is not int or value < 0:
                raise CreditError(f"{name} must be a non-negative integer")
        if prompt_tokens is not None and prompt_tokens > total_tokens:
            raise CreditError("prompt_tokens exceeds total_tokens")
        if completion_tokens is not None:
            if completion_tokens > total_tokens:
                raise CreditError("completion_tokens exceeds total_tokens")
            if prompt_tokens is not None and prompt_tokens + completion_tokens != total_tokens:
                raise CreditError("total_tokens must equal prompt_tokens plus completion_tokens")
        # Direct ledger callers historically supply a single output quantity.
        # Provider-facing usage paths require an attributable completion count.
        output = completion_tokens if completion_tokens is not None else total_tokens - (prompt_tokens or 0)
        if output < 0 or (reasoning_tokens is not None and reasoning_tokens > output):
            raise CreditError("inconsistent completion or reasoning token counters")
        price = self.prices.token_per_1k
        metadata = {
            "total_tokens": total_tokens, "completion_tokens": output,
            "billed_tokens": output, "billing_basis": "all_completion_tokens",
            "reasoning_tokens": reasoning_tokens,
            "reasoning_credits": None if reasoning_tokens is None else str(price * reasoning_tokens / 1000),
        }
        if prompt_tokens is not None:
            metadata["prompt_tokens"] = prompt_tokens
        return output, price * output / 1000, metadata

    def settle_tokens(
        self,
        reservation: CreditReservation,
        *,
        total_tokens: int,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> CreditCharge:
        """Replace a token upper-bound hold with exact API-reported spend."""
        output, amount, metadata = self._token_charge_data(
            total_tokens, prompt_tokens, completion_tokens, reasoning_tokens,
        )
        with self._lock:
            active = self._active_reservation(reservation)
            if amount > active.amount:
                raise CreditError(
                    f"reported token cost {amount} exceeds reservation {active.amount}"
                )
            self._reservations.pop(active.reservation_id)
            return self._record(
                agent_id=active.agent_id, category=TOKEN_CATEGORY, amount=amount,
                units=Decimal(output),
                metadata={**active.metadata, **metadata, "reservation_amount": str(active.amount)},
            )

    def settle_analysis(
        self,
        reservation: CreditReservation,
        *,
        amount: Decimal,
        units: Decimal,
        metadata: Mapping[str, Any],
    ) -> CreditCharge:
        """Replace an analysis hold with metered CPU and memory charges."""
        amount = decimal_credit(amount)
        units = decimal_credit(units)
        if amount < 0 or units < 0:
            raise CreditError("analysis charges and units cannot be negative")
        with self._lock:
            active = self._active_reservation(reservation)
            if amount > active.amount:
                raise CreditError("analysis cost exceeds reservation")
            self._reservations.pop(active.reservation_id)
            return self._record(
                agent_id=active.agent_id,
                category=ANALYSIS_CATEGORY,
                amount=amount,
                units=units,
                metadata={**active.metadata, **metadata, "reservation_amount": str(active.amount)},
            )

    @staticmethod
    def _usage_counters(usage: Mapping[str, Any]) -> dict[str, Any]:
        total = usage.get("total_tokens")
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if completion is None and type(total) is int and type(prompt) is int:
            completion = total - prompt
        if type(completion) is not int:
            raise CreditError("usage must report completion_tokens for output billing")
        if total is None:
            if type(prompt) is not int:
                raise CreditError("usage must report total_tokens or both token components")
            total = prompt + completion
        details = usage.get("completion_tokens_details")
        return dict(total_tokens=total, prompt_tokens=prompt, completion_tokens=completion,
                    reasoning_tokens=details.get("reasoning_tokens") if isinstance(details, Mapping) else None)

    def settle_usage(
        self, reservation: CreditReservation, usage: Mapping[str, Any],
    ) -> CreditCharge:
        return self.settle_tokens(reservation, **self._usage_counters(usage))

    def _record(
        self,
        *,
        agent_id: str,
        category: str,
        amount: Decimal,
        units: Decimal,
        metadata: Mapping[str, Any] | None = None,
    ) -> CreditCharge:
        if not agent_id or not isinstance(agent_id, str):
            raise CreditError("agent_id must be a non-empty string")
        if not category or not isinstance(category, str):
            raise CreditError("category must be a non-empty string")
        if amount < 0 or units < 0:
            raise CreditError("charges and units cannot be negative")

        with self._lock:
            available = self.available
            if amount > available:
                raise InsufficientCredits(
                    f"charge of {amount} exceeds available credits {available}"
                )
            charge = CreditCharge(
                sequence=len(self._charges),
                agent_id=agent_id,
                category=category,
                amount=amount,
                units=units,
                metadata=dict(metadata or {}),
            )
            self._charges.append(charge)
            self._spent += amount
            self._by_category[category] = self._by_category.get(
                category, Decimal("0")
            ) + amount
            agent_totals = self._by_agent_category.setdefault(agent_id, {})
            agent_totals[category] = agent_totals.get(
                category, Decimal("0")
            ) + amount
            return charge

    def charge_tokens(
        self,
        *,
        agent_id: str,
        total_tokens: int,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> CreditCharge:
        output, amount, metadata = self._token_charge_data(
            total_tokens, prompt_tokens, completion_tokens, reasoning_tokens,
        )
        return self._record(
            agent_id=agent_id, category=TOKEN_CATEGORY, amount=amount,
            units=Decimal(output), metadata=metadata,
        )

    def charge_usage(self, *, agent_id: str, usage: Mapping[str, Any]) -> CreditCharge:
        """Charge counters reported by a chat-completions response."""
        return self.charge_tokens(agent_id=agent_id, **self._usage_counters(usage))

    def charge_experiment(
        self, *, agent_id: str, metadata: Mapping[str, Any] | None = None, amount: Decimal | None = None,
    ) -> CreditCharge:
        return self._record(
            agent_id=agent_id,
            category=EXPERIMENT_CATEGORY,
            amount=self.prices.experiment_run if amount is None else amount,
            units=Decimal("1"),
            metadata=metadata,
        )

    def charge_instrument(
        self,
        *,
        agent_id: str,
        metadata: Mapping[str, Any] | None = None,
        amount: Decimal | None = None,
    ) -> CreditCharge:
        return self._record(
            agent_id=agent_id,
            category=INSTRUMENT_CATEGORY,
            amount=self.prices.instrument_build if amount is None else decimal_credit(amount),
            units=Decimal("1"),
            metadata=metadata,
        )

    def charge_analysis(
        self,
        *,
        agent_id: str,
        units: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> CreditCharge:
        """Charge one trickle-priced analysis call on already-paid-for data."""

        if isinstance(units, bool) or not isinstance(units, int) or units < 1:
            raise CreditError("analysis charges must cover at least one unit")
        return self._record(
            agent_id=agent_id,
            category=ANALYSIS_CATEGORY,
            amount=self.prices.analysis_call * Decimal(units),
            units=Decimal(units),
            metadata=metadata,
        )

    def total_for_category(self, category: str) -> Decimal:
        with self._lock:
            return self._by_category.get(category, Decimal("0"))

    def charge_action_fee(self, agent_id: str, action: str, fee: Decimal) -> CreditCharge:
        if not fee.is_finite() or fee <= 0:
            raise CreditError("action fees must be positive and finite")
        return self._record(agent_id=agent_id, category="action_fees", amount=fee,
                            units=Decimal(1), metadata={"tool": action})

    def settle_action_fee(self, reservation: CreditReservation, action: str) -> CreditCharge:
        """Commit a held flat fee after validation, without an unguarded balance gap."""
        with self._lock:
            active = self._active_reservation(reservation)
            self.release(active)
            return self.charge_action_fee(active.agent_id, action, active.amount)

    def total_for_agent(self, agent_id: str, category: str | None = None) -> Decimal:
        with self._lock:
            totals = self._by_agent_category.get(agent_id, {})
            if category is not None:
                return totals.get(category, Decimal("0"))
            return sum(totals.values(), Decimal("0"))

    def token_usage(self) -> dict[str, Any]:
        """Report the known reasoning subtotal and the volume with an unknown split."""
        with self._lock:
            output = reasoning = unattributed = missing = 0
            for charge in self._charges:
                if charge.category != TOKEN_CATEGORY:
                    continue
                count = charge.metadata["billed_tokens"]
                output += count
                hidden = charge.metadata["reasoning_tokens"]
                if hidden is None:
                    unattributed += count
                    missing += 1
                else:
                    reasoning += hidden
            return {
                "credits_per_1000_output_tokens": str(self.prices.token_per_1k),
                "completion_tokens": output,
                "completion_credits": str(self._by_category.get(TOKEN_CATEGORY, Decimal(0))),
                "reported_reasoning_tokens": reasoning,
                "reported_reasoning_credits": str(Decimal(reasoning) * self.prices.token_per_1k / 1000),
                "unattributed_completion_tokens": unattributed,
                "requests_without_reasoning_split": missing,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_agent: dict[str, Any] = {}
            for agent_id, categories in sorted(self._by_agent_category.items()):
                by_agent[agent_id] = {
                    "total": str(sum(categories.values(), Decimal("0"))),
                    "by_category": {
                        key: str(value) for key, value in sorted(categories.items())
                    },
                }
            return {
                "starting_credits": str(self.starting_credits) if self.starting_credits.is_finite() else None,
                "spent": str(self._spent),
                "remaining": str(self.remaining) if self.starting_credits.is_finite() else None,
                "reserved": str(self.reserved),
                "available": str(self.available) if self.starting_credits.is_finite() else None,
                "prices": self.prices.as_dict(),
                "token_usage": self.token_usage(),
                "by_category": {
                    key: str(value)
                    for key, value in sorted(self._by_category.items())
                },
                "by_agent": by_agent,
                "charges": [charge.as_dict() for charge in self._charges],
                "reservations": [
                    reservation.as_dict()
                    for reservation in self._reservations.values()
                ],
            }
