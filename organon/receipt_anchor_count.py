"""PI O-007-D4 scheduling estimates; never a replacement for native billing.

The 2.5 characters/token term is the PI-admitted scheduling estimate, not a
universal tokenizer bound. Callers settle and reconcile native receipts before
observing them here. A counter belongs to one serial conversation/serving route.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable, Mapping


# These fields can carry prompt content in the admitted text/function interface.
# Transport, sampling, stream and price metadata do not add prompt content.
_PROMPT_FIELDS = ("tools", "tool_choice", "response_format")


def _serialized(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False,
                      separators=(",", ":"), allow_nan=False)


def _tokens(value: Any, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} integer tokens")
    return value


def _snapshot(wire: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    messages = wire.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, Mapping) for m in messages):
        raise ValueError("receipt anchor requires a list of message objects")
    return (tuple(_serialized(m) for m in messages),
            tuple(_serialized(wire.get(field)) for field in _PROMPT_FIELDS))


@dataclass(frozen=True)
class ReceiptAnchor:
    """Immutable receipt provenance and content snapshot, with no mutable wire refs."""

    input_tokens: int
    output_tokens: int
    request_sha256: str
    assistant_sha256: str | None
    receipt_id: str | None
    messages: tuple[str, ...]
    prompt_fields: tuple[str, ...]
    model: str | None = None


@dataclass(frozen=True)
class SchedulingEstimate:
    native_tokens: int
    scheduling_tokens: int
    receipt_tokens: int | None
    appended_characters: int
    appended_tokens: int
    mode: str
    reset_reason: str
    receipt_request_sha256: str | None
    receipt_id: str | None


class ReceiptAnchoredCounter:
    """Callable final-wire counter with explicit post-settlement receipt updates.

    Count calls do not advance the anchor: retries and speculative capacity
    checks therefore cannot manufacture receipts. ``observe_response`` stores
    the prior request plus its exact assistant message. If the assistant is not
    available, future assistant content is charged again conservatively.

    For edits/removals we retain the entire input+output receipt and count every
    current message after the first differing message. No removed content earns
    a subtraction. An exact shorter prefix thus keeps the full receipt floor,
    except inside an explicit D6 pending-handoff scope verified against the
    prior request and its signed assistant/tool transaction, or a D5 forecast
    format retry verified against its observed original no-tools request.
    Changed tool schemas/control fields are charged in full. JSON framing and
    escaping are included in the character estimate (Unicode code points).

    Only an explicit harness-confirmed reset (new draw or completed compaction)
    clears the receipt. Its next request is recorded as native-only. This helper
    never changes wire content, signed thoughts, provider usage, or ledger data.
    """

    def __init__(self, native_counter: Callable[[Mapping[str, Any]], int]):
        self.native_counter = native_counter
        self.anchor: ReceiptAnchor | None = None
        self.last_estimate: SchedulingEstimate | None = None
        self.reset_reason = "initial_prompt"
        self._pending_handoff = None
        self._forecast_retry = None

    @contextmanager
    def pending_handoff(self, *, previous_messages, pending_messages, handoff_message, retry_message):
        """Scope D6 to an exact earlier input while its signed transaction is held.

        Unrecognized history never earns a subtraction. The runtime owns the
        pending messages and installs them once after committing the handoff.
        Neither this context nor a speculative count clears or advances receipts.
        """
        old_scope = self._pending_handoff
        anchor = self.anchor
        scope = None
        if anchor is not None and anchor.assistant_sha256 is not None and pending_messages:
            previous = tuple(_serialized(message) for message in previous_messages)
            pending = tuple(_serialized(message) for message in pending_messages)
            assistant = pending_messages[0]
            calls = assistant.get("tool_calls") or []
            ids = [call.get("id") for call in calls]
            replies = pending_messages[1:]
            valid_transaction = (
                assistant.get("role") == "assistant"
                and all(isinstance(call_id, str) and call_id for call_id in ids)
                and len(set(ids)) == len(ids)
                and all(reply.get("role") == "tool" for reply in replies)
                and [reply.get("tool_call_id") for reply in replies] == ids
            )
            if (valid_transaction and previous == anchor.messages[:-1]
                    and pending[0] == anchor.messages[-1]
                    and handoff_message.get("role") == "user"
                    and retry_message.get("role") == "user"):
                handoff = (*previous, _serialized(handoff_message))
                full_handoff = (*previous, *pending, _serialized(handoff_message))
                scope = (anchor, (handoff, (*handoff, _serialized(retry_message))),
                         (full_handoff, (*full_handoff, _serialized(retry_message))))
        self._pending_handoff = scope
        try:
            yield scope is not None
        finally:
            self._pending_handoff = old_scope

    @contextmanager
    def forecast_retry(self, *, original_request, retry_message):
        """Bound one format-only retry of an observed no-tools V1 forecast.

        Both answers stay archived by the forecaster. Only the exact original
        request and the controlled format constraint are sent again; missing
        receipts, unknown prefixes, and all other requests keep the old floor.
        """
        from organon.score.self_forecast import (
            V1_FORECAST_PROMPT, V1_FORECAST_RETRY_PREFIX, V1_FORECAST_RETRY_SUFFIX,
        )

        old_scope = self._forecast_retry
        anchor = self.anchor
        scope = None
        messages, fields = _snapshot(original_request)
        content = retry_message.get("content")
        known_constraint = (
            retry_message.get("role") == "user"
            and set(retry_message) == {"role", "content"}
            and isinstance(content, str)
            and content.startswith(V1_FORECAST_RETRY_PREFIX)
            and content.endswith(V1_FORECAST_RETRY_SUFFIX)
            and len(content) > len(V1_FORECAST_RETRY_PREFIX) + len(V1_FORECAST_RETRY_SUFFIX)
        )
        if (anchor is not None and anchor.assistant_sha256 is not None
                and original_request.get("model") == anchor.model
                and original_request.get("tool_choice") == "none"
                and not original_request.get("tools")
                and fields == anchor.prompt_fields
                and messages == anchor.messages[:-1]
                and messages
                and original_request["messages"][-1] == {"role": "user", "content": V1_FORECAST_PROMPT}
                and known_constraint):
            scope = (anchor, (*messages, _serialized(retry_message)))
        self._forecast_retry = scope
        try:
            yield scope is not None
        finally:
            self._forecast_retry = old_scope

    def reset(self, *, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("receipt anchor reset requires an explicit reason")
        self.anchor = None
        self.last_estimate = None
        self.reset_reason = reason

    def observe_response(
        self, wire: Mapping[str, Any], *, input_tokens: int, output_tokens: int,
        assistant_message: Mapping[str, Any] | None = None,
        receipt_id: str | None = None,
    ) -> None:
        """Accept an already settled exact receipt; never infer missing usage."""
        input_tokens = _tokens(input_tokens, "input_tokens", positive=True)
        output_tokens = _tokens(output_tokens, "output_tokens")
        messages, fields = _snapshot(wire)
        assistant = None
        if assistant_message is not None:
            if not isinstance(assistant_message, Mapping) or assistant_message.get("role") != "assistant":
                raise ValueError("receipt response must be an assistant message")
            assistant = _serialized(assistant_message)
            messages = (*messages, assistant)
        if receipt_id is not None and (not isinstance(receipt_id, str) or not receipt_id):
            raise ValueError("receipt_id must be a nonempty string when provided")
        self.anchor = ReceiptAnchor(
            input_tokens=input_tokens, output_tokens=output_tokens,
            request_sha256=hashlib.sha256(_serialized(wire).encode()).hexdigest(),
            assistant_sha256=None if assistant is None else hashlib.sha256(assistant.encode()).hexdigest(),
            receipt_id=receipt_id, messages=messages, prompt_fields=fields, model=wire.get("model"),
        )

    def __call__(self, wire: Mapping[str, Any]) -> int:
        messages, fields = _snapshot(wire)
        native = _tokens(self.native_counter(wire), "native count", positive=True)
        anchor = self.anchor
        characters = appended = 0
        receipt = None
        mode = "native_only"
        if anchor is not None:
            shared = 0
            for old, new in zip(anchor.messages, messages):
                if old != new:
                    break
                shared += 1
            characters = sum(map(len, messages[shared:]))
            characters += sum(len(new) for old, new in zip(anchor.prompt_fields, fields) if old != new)
            # ceil(characters / 2.5), exactly, with no floating-point rounding.
            appended = (characters * 2 + 4) // 5
            receipt = anchor.input_tokens + anchor.output_tokens
            mode = "append" if shared == len(anchor.messages) else "changed_history"
            scope = self._pending_handoff
            if (scope is not None and scope[0] is anchor and messages in scope[1]
                    and fields[0] == anchor.prompt_fields[0]
                    and fields[2] == anchor.prompt_fields[2]
                    and wire.get("tool_choice") == "none"
                    and wire.get("model") == anchor.model):
                # Only the verified previous input is sent. The latest output
                # remains pending; it is neither summarized nor discarded.
                receipt = anchor.input_tokens
                mode = "exact_pending_handoff"
            elif (scope is not None and anchor.assistant_sha256 is not None
                    and any(anchor.messages[:-1] == first and messages == retry
                            for first, retry in (scope[1], scope[2]))
                    and anchor.model == scope[0].model == wire.get("model")
                    and fields == anchor.prompt_fields
                    and fields[0] == scope[0].prompt_fields[0]
                    and fields[2] == scope[0].prompt_fields[2]
                    and wire.get("tool_choice") == "none"):
                # The empty first handoff has its own native receipt. Its
                # output is archived, not replayed by the existing retry path.
                # Recognize exactly that request plus the fixed retry prompt;
                # retain its input receipt and count only the appended prompt.
                content = json.loads(anchor.messages[-1]).get("content")
                visible = content.strip() if isinstance(content, str) else (
                    "".join(part["text"] for part in content
                            if isinstance(part, dict) and part.get("type") == "text"
                            and isinstance(part.get("text"), str)).strip()
                    if isinstance(content, list) else ""
                )
                if not visible:
                    receipt = anchor.input_tokens
                    mode = "exact_handoff_retry"
            retry_scope = self._forecast_retry
            if (retry_scope is not None and retry_scope[0] is anchor
                    and messages == retry_scope[1] and fields == anchor.prompt_fields
                    and wire.get("model") == anchor.model):
                receipt = anchor.input_tokens
                mode = "exact_forecast_format_retry"
        count = max(native, (receipt or 0) + appended)
        self.last_estimate = SchedulingEstimate(
            native_tokens=native, scheduling_tokens=count, receipt_tokens=receipt,
            appended_characters=characters, appended_tokens=appended, mode=mode,
            reset_reason=self.reset_reason,
            receipt_request_sha256=None if anchor is None else anchor.request_sha256,
            receipt_id=None if anchor is None else anchor.receipt_id,
        )
        return count
