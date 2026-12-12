"""Half-price batch inference for ORGANON campaigns.

OpenRouter's Batch API bills token usage at 50% of standard rates in exchange
for an asynchronous 24-hour completion window. It cannot speed up or cheapen a
*single* campaign: an ORGANON turn depends on the tool results of the turn
before it, so a campaign's requests are strictly sequential.

What it can batch is *independent campaigns running the same model*. The Batch
API applies one model to the whole batch, so a batch cannot mix entrants — but a
seed sweep, which is how the benchmark gains statistical power, is exactly the
right shape. :class:`BatchCoordinator` runs such campaigns in lock step: each
campaign thread blocks when it needs a completion, and once every live campaign
is waiting, their pending turns are submitted together as one half-price batch.

The trade is latency, and it is not small. Each barrier costs as long as the
batch takes to clear, so a 24-turn sweep is a background job, not an interactive
one. Use it for planned sweeps; use the ordinary client for everything else.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Condition
from typing import Any, Callable, Mapping, Protocol, Sequence

from .openrouter import OpenRouterError, OpenRouterProtocolError

BATCH_PRICE_MULTIPLIER = 0.5
COMPLETION_WINDOW = "24h"
TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
DEFAULT_ENDPOINT = "/v1/chat/completions"


class BatchError(OpenRouterError):
    """Raised when a batch cannot be submitted or does not complete."""


class BatchBackend(Protocol):
    """The two calls a coordinator needs from a transport."""

    def create_batch(
        self,
        *,
        endpoint: str,
        model: str,
        requests: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        ...

    def get_batch(self, batch_id: str) -> Mapping[str, Any]:
        ...


def standard_slug(model: str) -> str:
    """Strip a ``:batch`` suffix.

    The catalogue lists ``vendor/model:batch`` entries to advertise batch
    pricing, but the Batch API itself rejects the variant slug and expects the
    standard one. Accepting either spelling keeps the CLI forgiving.
    """

    return model[: -len(":batch")] if model.endswith(":batch") else model


@dataclass
class _Slot:
    """One campaign's pending turn."""

    payload: Mapping[str, Any]
    response: Mapping[str, Any] | None = None
    error: BaseException | None = None
    done: bool = False


@dataclass
class BatchStats:
    batches: int = 0
    requests: int = 0
    failed_requests: int = 0
    barrier_timeouts: int = 0
    wait_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["mean_batch_size"] = self.requests / self.batches if self.batches else 0.0
        data["price_multiplier"] = BATCH_PRICE_MULTIPLIER
        return data


class BatchCoordinator:
    """Collects one pending turn per live campaign and submits them together.

    Thread model: every participating campaign runs in its own thread and calls
    :meth:`submit_request`, which blocks. When the number of waiting threads
    reaches the number of live participants, whichever thread completes the
    barrier submits the batch, polls it to a terminal status, distributes the
    results, and wakes everyone.
    """

    def __init__(
        self,
        backend: BatchBackend,
        *,
        model: str,
        participants: int,
        endpoint: str = DEFAULT_ENDPOINT,
        poll_interval_seconds: float = 15.0,
        max_wait_seconds: float = 86_400.0,
        barrier_timeout_seconds: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if participants <= 0:
            raise ValueError("participants must be positive")
        if poll_interval_seconds <= 0 or max_wait_seconds <= 0:
            raise ValueError("poll interval and max wait must be positive")
        if barrier_timeout_seconds <= 0:
            raise ValueError("barrier timeout must be positive")
        self.backend = backend
        self.model = standard_slug(model)
        self.endpoint = endpoint
        self.poll_interval_seconds = poll_interval_seconds
        self.max_wait_seconds = max_wait_seconds
        self.barrier_timeout_seconds = barrier_timeout_seconds
        self.stats = BatchStats()
        self._sleep = sleep
        self._clock = clock
        self._condition = Condition()
        self._pending: list[_Slot] = []
        self._participants = participants
        self._flushing = False

    # ------------------------------------------------------------------ #
    # Participation
    # ------------------------------------------------------------------ #

    def release(self) -> None:
        """Declare one campaign finished, so the barrier no longer waits on it."""

        with self._condition:
            if self._participants > 0:
                self._participants -= 1
            self._condition.notify_all()

    @property
    def participants(self) -> int:
        with self._condition:
            return self._participants

    def close(self) -> None:
        """Flush anything still pending, so no caller is left blocked."""

        with self._condition:
            self._participants = 0
            self._condition.notify_all()

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #

    def submit_request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Block until this request's turn has been answered by a batch."""

        requested = standard_slug(str(payload.get("model", "")))
        if requested != self.model:
            raise BatchError(
                "a batch applies one model to every request; coordinator is "
                f"pinned to {self.model!r} but got {requested!r}"
            )
        slot = _Slot(payload=dict(payload))
        started = self._clock()
        with self._condition:
            self._pending.append(slot)
            deadline = started + self.barrier_timeout_seconds
            while not slot.done:
                if self._should_flush() and not self._flushing:
                    self._flush_locked()
                    continue
                remaining = deadline - self._clock()
                if remaining <= 0 and not self._flushing and self._pending:
                    # A participant is slow or wedged. Send what is queued
                    # rather than holding every other campaign hostage.
                    self.stats.barrier_timeouts += 1
                    self._flush_locked()
                    continue
                self._condition.wait(timeout=max(remaining, 0.05))
        self.stats.wait_seconds += self._clock() - started
        if slot.error is not None:
            raise slot.error
        assert slot.response is not None
        return slot.response

    def _should_flush(self) -> bool:
        return bool(self._pending) and len(self._pending) >= self._participants

    def _flush_locked(self) -> None:
        """Submit the queued turns. Called with the condition held."""

        batch = self._pending
        self._pending = []
        self._flushing = True
        self._condition.release()
        try:
            responses, error = self._run_batch(batch)
        finally:
            self._condition.acquire()
            self._flushing = False
        for index, slot in enumerate(batch):
            if error is not None:
                slot.error = error
            else:
                outcome = responses[index]
                if isinstance(outcome, BaseException):
                    slot.error = outcome
                else:
                    slot.response = outcome
            slot.done = True
        self._condition.notify_all()

    def _run_batch(
        self, batch: Sequence[_Slot]
    ) -> tuple[list[Mapping[str, Any] | BaseException], BaseException | None]:
        requests = [
            {
                "custom_id": f"organon-{index}",
                "body": {
                    key: value
                    for key, value in slot.payload.items()
                    if key != "model"
                },
            }
            for index, slot in enumerate(batch)
        ]
        try:
            created = self.backend.create_batch(
                endpoint=self.endpoint, model=self.model, requests=requests
            )
            batch_id = created.get("id")
            if not isinstance(batch_id, str) or not batch_id:
                raise OpenRouterProtocolError("batch creation returned no id")
            terminal = self._poll(batch_id, created)
            outcomes = self._distribute(terminal, len(batch))
        except BaseException as exc:  # every waiter must learn about it
            return [], exc
        self.stats.batches += 1
        self.stats.requests += len(batch)
        self.stats.failed_requests += sum(
            1 for outcome in outcomes if isinstance(outcome, BaseException)
        )
        return outcomes, None

    def _poll(self, batch_id: str, created: Mapping[str, Any]) -> Mapping[str, Any]:
        started = self._clock()
        current: Mapping[str, Any] = created
        while True:
            status = str(current.get("status", ""))
            if status in TERMINAL_STATUSES:
                if status != "completed":
                    raise BatchError(
                        f"batch {batch_id} finished with status {status!r}: "
                        f"{current.get('error') or 'no detail'}"
                    )
                return current
            if self._clock() - started > self.max_wait_seconds:
                raise BatchError(
                    f"batch {batch_id} did not complete within "
                    f"{self.max_wait_seconds:.0f}s (last status {status!r})"
                )
            self._sleep(self.poll_interval_seconds)
            current = self.backend.get_batch(batch_id)

    @staticmethod
    def _distribute(
        terminal: Mapping[str, Any], expected: int
    ) -> list[Mapping[str, Any] | BaseException]:
        results = terminal.get("results")
        if not isinstance(results, list):
            raise OpenRouterProtocolError("completed batch has no results array")
        by_id: dict[str, Mapping[str, Any]] = {}
        for item in results:
            if isinstance(item, dict) and isinstance(item.get("custom_id"), str):
                by_id[item["custom_id"]] = item
        outcomes: list[Mapping[str, Any] | BaseException] = []
        for index in range(expected):
            item = by_id.get(f"organon-{index}")
            if item is None:
                outcomes.append(
                    BatchError(f"batch omitted a result for request {index}")
                )
                continue
            error = item.get("error")
            if error:
                outcomes.append(BatchError(f"batch request {index} failed: {error}"))
                continue
            response = item.get("response")
            body = response.get("body") if isinstance(response, dict) else None
            status_code = (
                response.get("status_code") if isinstance(response, dict) else None
            )
            if not isinstance(body, dict):
                outcomes.append(
                    BatchError(f"batch request {index} returned no response body")
                )
                continue
            if isinstance(status_code, int) and status_code >= 400:
                outcomes.append(
                    BatchError(f"batch request {index} returned HTTP {status_code}")
                )
                continue
            outcomes.append(body)
        return outcomes
