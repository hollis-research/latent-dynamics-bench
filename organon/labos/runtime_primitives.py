"""World-agnostic compaction handoff and final-submission window primitives.

Extracted from ``organon.agent_runtime`` so downstream v2 runtimes reuse the
transport, receipt-triggered compaction, and 3-request final submission window
without pulling in v1 credits, oscillators, or gym schemas.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Callable, Mapping, Sequence

from .charter import CompactionManager, CompactionPolicy, CompactionResult
from .openrouter import OpenRouterStreamInterrupted


DEFAULT_NEUTRAL_HANDOFF_PROMPT = (
    "this is the note you wrote before your context checkpoint. "
    "Summarize your verified findings, open hypotheses, active orders, and next steps."
)

DEFAULT_HANDOFF_TOKEN_CAP = 6_000
DEFAULT_COMPACTION_TRIGGER_TOKENS = 128_000


@dataclass(frozen=True)
class CompactionOutcome:
    """Result of executing a receipt-triggered compaction handoff."""

    performed: bool
    messages: tuple[Mapping[str, Any], ...]
    handoff_text: str | None
    handoff_source: str
    compaction_result: CompactionResult | None = None


@dataclass(frozen=True)
class FinalWindowOutcome:
    """Result of running the up-to-3-request free final submission window."""

    status: str
    accepted_submissions: int
    tool_calls: int
    requests: int
    messages: tuple[Mapping[str, Any], ...]


def _extract_handoff_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def _truncate_text_to_token_cap(
    text: str,
    *,
    max_tokens: int,
    token_counter: Callable[[str], int] | None,
) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if token_counter is None:
        # Conservative fallback when no exact tokenizer is attached.
        approx_chars = max_tokens * 4
        return text[:approx_chars].rstrip()
    if token_counter(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip()
        if token_counter(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def run_compaction_handoff(
    *,
    agent_id: str,
    messages: Sequence[Mapping[str, Any]],
    last_receipt_prompt_tokens: int | None,
    compaction_policy: CompactionPolicy,
    compactor: CompactionManager,
    request_fn: Callable[[Sequence[Mapping[str, Any]], int], Mapping[str, Any]],
    handoff_prompt_text: str = DEFAULT_NEUTRAL_HANDOFF_PROMPT,
    handoff_token_cap: int = DEFAULT_HANDOFF_TOKEN_CAP,
    trigger_tokens: int = DEFAULT_COMPACTION_TRIGGER_TOKENS,
    token_counter: Callable[[str], int] | None = None,
    prefix_message_count: int = 1,
    terminal: bool = False,
) -> CompactionOutcome:
    """Compact conversation history when receipt tokens cross the configured ceiling.

    Keeps the initial prompt prefix (``messages[:prefix_message_count]``) byte-stable
    for provider prompt caching, writes the model-authored note via ``compactor``,
    and returns the compacted message history with the fixed neutral handoff wrapper.
    """
    if not messages:
        return CompactionOutcome(
            performed=False,
            messages=(),
            handoff_text=None,
            handoff_source="not_due",
        )

    should_run = terminal
    if not should_run and last_receipt_prompt_tokens is not None:
        if last_receipt_prompt_tokens >= trigger_tokens:
            should_run = True
        elif compaction_policy.should_compact(
            used_tokens=last_receipt_prompt_tokens,
            model_context_length=trigger_tokens,
        ):
            should_run = True
    if not should_run:
        return CompactionOutcome(
            performed=False,
            messages=tuple(dict(m) for m in messages),
            handoff_text=None,
            handoff_source="not_due",
        )

    prompt_msg = {"role": "user", "content": handoff_prompt_text}
    compaction_messages = [*messages, prompt_msg]
    response_msg = dict(request_fn(compaction_messages, handoff_token_cap))
    raw_handoff = _extract_handoff_text(response_msg)
    source = "agent_compaction_turn"
    if not raw_handoff:
        source = "absent"
        capped_handoff: str | None = None
    else:
        capped_handoff = _truncate_text_to_token_cap(
            raw_handoff,
            max_tokens=handoff_token_cap,
            token_counter=token_counter,
        )

    # Preserve exact cached prefix separately; handoff wraps after prefix.
    prefix = [dict(m) for m in messages[:prefix_message_count]]
    tail_for_compactor = [*messages[prefix_message_count:], prompt_msg, response_msg]
    comp_res = compactor.compact(
        agent_id=agent_id,
        messages=tail_for_compactor,
        agent_handoff=capped_handoff,
    )
    user_handoffs = [
        dict(m) for m in comp_res.messages if m.get("role") == "user"
    ]
    if not user_handoffs:
        wrapper = (
            f"this is the note you wrote before your context checkpoint:\n\n{capped_handoff}"
            if capped_handoff
            else "this is the note you wrote before your context checkpoint: (empty note)."
        )
        user_handoffs = [{"role": "user", "content": wrapper}]

    return CompactionOutcome(
        performed=True,
        messages=tuple([*prefix, *user_handoffs]),
        handoff_text=capped_handoff,
        handoff_source=source,
        compaction_result=comp_res,
    )


def run_final_submission_window(
    *,
    messages: Sequence[Mapping[str, Any]],
    stop_reason: str,
    standing_summary: str,
    allowed_tools: Sequence[Mapping[str, Any]],
    execute_tool: Callable[[str, Mapping[str, Any] | None], Mapping[str, Any]],
    request_fn: Callable[[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]], int], Any],
    acceptance_tool_names: frozenset[str] = frozenset({"submit_decision", "submit_predictor"}),
    max_requests: int = 3,
    max_output_tokens: int = 8192,
    prompt_template: str | None = None,
    max_transport_retries: int = 3,
    is_complete_fn: Callable[[Mapping[str, Any]], bool] | None = None,
    format_reply_fn: Callable[[Mapping[str, Any]], str] | None = None,
) -> FinalWindowOutcome:
    """Execute the free terminal submission window (up to ``max_requests`` requests).

    Stops immediately once an acceptance tool succeeds or when the model emits
    no tool calls or exhausts ``max_requests``. Retries clean transient transport
    interruptions without charging extra window attempts.
    """
    template = prompt_template or (
        "Research phase closed ({reason}). Standing submission status: {standing}. "
        "You have up to {max_requests} free final requests using only {tools} to "
        "read, validate, or submit your final deliverables."
    )
    tool_names = [
        str(t["function"]["name"])
        for t in allowed_tools
        if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping)
    ]
    allowed_name_set = frozenset(tool_names)
    prompt = template.format(
        reason=stop_reason,
        standing=standing_summary,
        max_requests=max_requests,
        tools=", ".join(tool_names),
    )

    history: list[dict[str, Any]] = [dict(m) for m in messages]
    history.append({"role": "user", "content": prompt})

    accepted = 0
    calls_used = 0
    requests = 0

    for _attempt in range(max_requests):
        transport_retries = 0
        while True:
            try:
                result = request_fn(history, allowed_tools, max_output_tokens)
                break
            except Exception as exc:
                retryable = (
                    isinstance(exc, OpenRouterStreamInterrupted)
                    and not getattr(exc, "uncertain_receipt", True)
                ) or (getattr(exc, "status", None) in {404, 408, 429, 500, 502, 503, 504})
                if retryable and transport_retries < max_transport_retries:
                    transport_retries += 1
                    time.sleep(min(2.0, 0.25 * (2 ** (transport_retries - 1))))
                    continue
                raise

        requests += 1
        assistant_msg = dict(result.message)
        history.append(assistant_msg)
        tool_calls = list(getattr(result, "tool_calls", ()) or ())
        if not tool_calls:
            break

        window_done = False
        for call in tool_calls:
            if window_done or (accepted and is_complete_fn is None):
                reply: dict[str, Any] = {
                    "ok": False,
                    "error": "Final submission window closed after accepted submission.",
                }
            elif call.name not in allowed_name_set:
                reply = {
                    "ok": False,
                    "error": f"Tool {call.name!r} is not permitted in the final submission window.",
                }
            elif call.arguments is None:
                reply = {
                    "ok": False,
                    "error": f"Malformed JSON arguments for {call.name}: {getattr(call, 'arguments_json', '')!r}",
                }
            else:
                reply = dict(execute_tool(call.name, call.arguments))
                if call.name in acceptance_tool_names and reply.get("ok") is True:
                    accepted += 1
                    if is_complete_fn is None or is_complete_fn(reply):
                        window_done = True
            content = (
                format_reply_fn(reply)
                if format_reply_fn is not None
                else json.dumps(reply, allow_nan=False, sort_keys=True)
            )
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": content,
                }
            )
            calls_used += 1

        if window_done or (accepted and is_complete_fn is None):
            break

    return FinalWindowOutcome(
        status="accepted" if accepted else "closed",
        accepted_submissions=accepted,
        tool_calls=calls_used,
        requests=requests,
        messages=tuple(history),
    )
