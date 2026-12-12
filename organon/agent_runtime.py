"""Concurrent, metered conversation runtime for one ORGANON research org."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import time
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from organon.artifacts import TranscriptLogger
from organon import v03, v1
from organon.config import prompt_count_tolerance
from organon.prompt_count import (NEON, NEON_COUNT_METHOD, QWEN_NEXT, QWEN_PRIORITY_RECEIPT_METHOD,
                                  SOL, SOL_RECEIPT_METHOD, SONNET, SONNET_RECEIPT_METHOD,
                                  neon_native_window, neon_output_cap)
from organon.labos import (
    AgentSpec,
    ChatResult,
    CompactionManager,
    CompactionPolicy,
    CreditError,
    CreditMeter,
    CreditReservation,
    DirectorSpawner,
    LMStudioClient,
    ToolCall,
)
from organon.labos.openrouter import OpenRouterStreamInterrupted
from organon.labos.charter import ABSENT_HANDOFF_MESSAGE
from organon.labos.phase_spend import PhaseDrawSpendLimit, PhaseFundedSpendLimit
from organon.tool_schema import agent_tools


class RequestCapacityError(RuntimeError):
    """The request cannot be counted or fit in its declared window."""


class RenderedCountMismatch(RequestCapacityError):
    """The serving backend rendered a different prompt than its counter."""


ToolExecutor = Callable[[str, str, Mapping[str, Any]], Mapping[str, Any]]
ToolsProvider = Callable[[str], Sequence[Mapping[str, Any]]]
EventObserver = Callable[[str, str, int], None]
StatusProvider = Callable[[str], Mapping[str, Any]]


REJECTED_ARGUMENT_REPLAY = "raw-object-v1"


COMPACTION_PROMPT = """\
You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff for another
research agent that will resume this campaign with the same role and tools.

Include only information useful for continuation:
- current progress and key decisions;
- important observations, constraints, and unresolved uncertainties;
- completed actions that should not be duplicated;
- clear next steps and any critical artifact paths, experiment IDs, or references.

Return only the handoff. Do not call tools. Keep it within {max_tokens} tokens.
"""

FACTUAL_HANDOFF_PROMPT = (
    "Your working history will be replaced by the note you write now. "
    "Your files, ledger and board remain. Write the note in under {max_tokens:,} visible tokens."
)


@dataclass
class AgentState:
    agent_id: str
    model: str
    role_prompt: str
    credit_budget: Decimal
    messages: list[dict[str, Any]]
    active: bool = True
    rounds: int = 0
    total_tokens: int = 0
    last_prompt_tokens: int = 0
    compactions: int = 0
    wipes: int = 0
    finish_summary: str | None = None
    error: str | None = None
    accounting_overage: str | None = None
    capacity_failure: bool = False
    rendered_prompt_tokens: int | None = None
    stalled_rounds: int = 0
    last_transaction_start: int | None = None


@dataclass(frozen=True)
class RoundResult:
    round_index: int
    attempted: tuple[str, ...]
    completed: tuple[str, ...]
    failed: Mapping[str, str]
    tool_calls: int
    spawned: tuple[str, ...]
    active_after: tuple[str, ...]
    wall_time_seconds: float


class AgentRuntime:
    """Run director and subagents in synchronized concurrent inference rounds."""

    def __init__(
        self,
        client: LMStudioClient,
        meter: CreditMeter,
        spawner: DirectorSpawner,
        compactor: CompactionManager,
        compaction_policy: CompactionPolicy,
        transcripts: TranscriptLogger,
        tool_executor: ToolExecutor,
        *,
        max_completion_tokens: int,
        inference_meter: CreditMeter | None = None,
        tools_provider: ToolsProvider | None = None,
        max_workers: int = 4,
        temperature: float = 0.0,
        sampling: Mapping[str, float | int] | None = None,
        compaction_sampling: Mapping[str, float | int] | None = None,
        seed: int = 0,
        event_observer: EventObserver | None = None,
        tool_observer: Callable[[str, str, Mapping[str, Any], Mapping[str, Any], str], None] | None = None,
        handoff_observer: Callable[[str, str | None], None] | None = None,
        perception_observer: Callable[[str, Sequence[Mapping[str, Any]]], None] | None = None,
        cancelled_calls_observer: Callable[[Sequence[tuple[str, str]]], None] | None = None,
        status_provider: StatusProvider | None = None,
        max_stalled_turns: int | None = None,
        dev_recovery_scaffolding: bool = False,
        handoff_min_output_tokens: int | None = None,
        compaction_max_tokens: int = 512,
        compaction_reasoning_tokens: int = 0,
        transport_completion_tokens: int | None = None,
        request_limit: int | None = None,
        measurement_profile: str | None = None,
        inline_reply_bytes: int = 8192,
        charge_empty_response: Callable[[str], bool] | None = None,
    ) -> None:
        if max_completion_tokens <= 0 or not 1 <= max_workers <= 4:
            raise ValueError("completion tokens and worker count must be positive")
        if event_observer is not None and not callable(event_observer):
            raise ValueError("event_observer must be callable")
        if status_provider is not None and not callable(status_provider):
            raise ValueError("status_provider must be callable")
        if max_stalled_turns is not None and max_stalled_turns < 2:
            raise ValueError("max_stalled_turns must be at least two")
        if compaction_max_tokens <= 0:
            raise ValueError("compaction_max_tokens must be positive")
        if compaction_reasoning_tokens < 0:
            raise ValueError("compaction_reasoning_tokens cannot be negative")
        self.v1_rules = measurement_profile == v1.PROFILE
        self.client = client
        self.request_limit = request_limit
        self.requests_used = 0
        self.charge_empty_response = charge_empty_response
        self.inline_reply_bytes = inline_reply_bytes
        self.last_purchase_request = 0
        self.last_submission_request = 0
        self.meter = meter
        self.inference_meter = meter if inference_meter is None else inference_meter
        self.spawner = spawner
        self.compactor = compactor
        self.compaction_policy = compaction_policy
        self.transcripts = transcripts
        self.tool_executor = tool_executor
        self.max_completion_tokens = int(max_completion_tokens)
        self.max_workers = int(max_workers)
        self.temperature = float(temperature)
        self.sampling = dict(sampling or {})
        self.handoff_sampling = {**self.sampling, **(compaction_sampling or {})}
        self.handoff_temperature = self.handoff_sampling.pop("temperature", self.temperature)
        self.seed = int(seed)
        self.event_observer = event_observer
        self.tool_observer = tool_observer
        self.handoff_observer = handoff_observer
        self.perception_observer = perception_observer
        self.cancelled_calls_observer = cancelled_calls_observer
        self.status_provider = status_provider
        self.max_stalled_turns = (
            None if max_stalled_turns is None else int(max_stalled_turns)
        )
        self.dev_recovery_scaffolding = bool(dev_recovery_scaffolding)
        self.compaction_max_tokens = int(compaction_max_tokens)
        # `compaction_max_tokens` is the handoff's text budget; the API ceiling
        # must also cover the hidden scratchpad, or a reasoning model spends the
        # whole allowance thinking and returns no handoff at all.
        self.compaction_reasoning_tokens = int(compaction_reasoning_tokens)
        self.compaction_ceiling = (
            self.compaction_max_tokens + self.compaction_reasoning_tokens
        )
        if transport_completion_tokens is not None:
            if transport_completion_tokens < 1:
                raise ValueError("transport_completion_tokens must be positive")
            self.compaction_ceiling = min(self.compaction_ceiling, transport_completion_tokens)
        # Full-window transports keep the authored handoff target available,
        # then allow generation to use the entire remaining rendered window.
        self.full_window_output = getattr(client, "full_window_output", False)
        # V1 promises a visible handoff allowance, not an additional full-size
        # hidden-reasoning window. The combined completion is bounded at request
        # time by the actual context remaining, preserving creator reasoning settings.
        self.handoff_required_headroom = (
            self.compaction_max_tokens if self.v1_rules else
            min(self.compaction_ceiling, self.compaction_max_tokens)
            if self.full_window_output else self.compaction_ceiling
        )
        if handoff_min_output_tokens is not None:
            if not self.full_window_output or not 1 <= handoff_min_output_tokens <= self.compaction_ceiling:
                raise ValueError("handoff minimum must be deliverable by the full-window transport")
            self.handoff_required_headroom = max(self.handoff_required_headroom, handoff_min_output_tokens)
        if self.v1_rules and self.compaction_ceiling < self.compaction_max_tokens:
            raise RequestCapacityError("transport cannot deliver the declared V1 handoff ceiling")
        self._tools_provider = tools_provider or (
            lambda agent_id: agent_tools(
                director=agent_id == self.spawner.director_id,
                **({"substrate_version": "v0.2", "measurement_profile": v1.PROFILE} if self.v1_rules else {}),
            )
        )
        self._states: dict[str, AgentState] = {}
        self._round_index = 0
        self._novel_action_signatures: set[str] = set()
        self._last_novel_action: dict[str, Any] | None = None
        self._last_novel_scientific_action: dict[str, Any] | None = None

    def post_action_spend_telemetry(self) -> dict[str, Any]:
        """Return broad and strict loop-death token fractions."""

        snapshot = self.inference_meter.snapshot()
        token_charges = [
            charge
            for charge in snapshot.get("charges", [])
            if charge.get("category") == "tokens"
        ]
        total = sum(
            int(charge.get("metadata", {}).get("billed_tokens", 0))
            for charge in token_charges
        )

        def metric(last: Mapping[str, Any] | None) -> dict[str, Any]:
            last_round = None if last is None else int(last["round"])
            post = (
                total
                if last_round is None
                else sum(
                    int(charge.get("metadata", {}).get("billed_tokens", 0))
                    for charge in token_charges
                    if int(charge.get("metadata", {}).get("round", -1)) > last_round
                )
            )
            return {
                "last_action": None if last is None else dict(last),
                "post_action_tokens": post,
                "total_tokens": total,
                "fraction": 0.0 if total == 0 else post / total,
            }

        return {
            "definition": (
                "last successful action with a unique "
                "agent-tool-canonical_arguments signature; tokens in strictly "
                "later rounds"
            ),
            "broad": metric(self._last_novel_action),
            "scientific": metric(self._last_novel_scientific_action),
        }

    def _observe_event(self, agent_id: str, event: str) -> None:
        if self.event_observer is not None:
            self.event_observer(agent_id, event, self._round_index)

    @property
    def states(self) -> Mapping[str, AgentState]:
        return dict(self._states)

    @property
    def active_states(self) -> tuple[AgentState, ...]:
        return tuple(state for state in self._states.values() if state.active)

    def get_state(self, agent_id: str) -> AgentState:
        try:
            return self._states[agent_id]
        except KeyError as exc:
            raise KeyError(f"unknown agent {agent_id!r}") from exc

    def _role_messages(self, role_prompt: str) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": "ASSIGNED ROLE\n\n" + role_prompt.strip(),
            }
        ]

    def bootstrap_director(self, initial_prompt: str) -> AgentState:
        if self._states:
            raise RuntimeError("director has already been initialized")
        if not isinstance(initial_prompt, str) or not initial_prompt.strip():
            raise ValueError("initial_prompt must be non-empty text")
        role = "Direct the shared research program within the fixed laboratory perimeter."
        messages = [
            *[dict(item) for item in self.compactor.initial_messages(self.spawner.director_id)],
            *self._role_messages(role),
            {"role": "user", "content": initial_prompt.strip()},
        ]
        state = AgentState(
            agent_id=self.spawner.director_id,
            model=self.spawner.model,
            role_prompt=role,
            credit_budget=self.spawner.director_budget,
            messages=messages,
        )
        self._states[state.agent_id] = state
        for message in messages:
            self.transcripts.append(state.agent_id, "message", message)
        return state

    def _state_from_spec(self, spec: AgentSpec) -> AgentState:
        initial = (
            [dict(message) for message in spec.initial_messages]
            if spec.initial_messages
            else [dict(message) for message in self.compactor.initial_messages(spec.agent_id)]
        )
        messages = [
            *initial,
            *self._role_messages(spec.role_prompt),
            {
                "role": "user",
                "content": (
                    "Begin the assigned role. Use shared tools and durable artifacts; "
                    "your declared sub-budget is " + str(spec.credit_budget) + " credits."
                ),
            },
        ]
        state = AgentState(
            agent_id=spec.agent_id,
            model=spec.model,
            role_prompt=spec.role_prompt,
            credit_budget=spec.credit_budget,
            messages=messages,
        )
        for message in messages:
            self.transcripts.append(state.agent_id, "message", message)
        return state

    def sync_spawned_agents(self) -> tuple[AgentState, ...]:
        created: list[AgentState] = []
        for spec in self.spawner.agents:
            if spec.agent_id in self._states:
                continue
            state = self._state_from_spec(spec)
            self._states[state.agent_id] = state
            created.append(state)
        return tuple(created)

    def _agent_budget_remaining(self, state: AgentState) -> Decimal:
        spent = self.meter.total_for_agent(state.agent_id)
        if state.agent_id == self.spawner.director_id:
            cap = self.spawner.director_budget - self.spawner.allocated
        else:
            cap = state.credit_budget
        return max(cap - spent, Decimal("0"))

    def _inference_available(self, state: AgentState) -> Decimal:
        available = self.inference_meter.available
        if self.inference_meter is self.meter:
            return min(available, self._agent_budget_remaining(state))
        return available

    @staticmethod
    def _serialized_token_upper_bound(payload: Any, *, structures: int) -> int:
        """Conservatively bound prompt tokens without using it for metering.

        A tokenizer cannot produce more ordinary tokens than the UTF-8 bytes it
        consumes. The fixed per-structure allowance covers chat-template special
        tokens that are not present in the JSON representation. Actual charges
        still come exclusively from LM Studio's returned ``usage`` counters.
        """

        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return len(encoded) + 64 * max(1, structures)

    def _compaction_reasoning_extra(self) -> dict[str, Any]:
        """Select the qualified handoff behavior for the active transport."""

        if self.v1_rules or self.full_window_output:
            return {}
        if isinstance(self.client, LMStudioClient):
            return {"reasoning_effort": "none"}
        return {"reasoning": {"effort": "low"}}

    @staticmethod
    def _handoff_text(
        result: Any, assistant_message: Mapping[str, Any]
    ) -> str:
        content = assistant_message.get("content", getattr(result, "content", None))
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(
                part["text"] for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ).strip()
        return ""

    @staticmethod
    def _handoff_retry_message(*, v1_rules=False, max_tokens=6000) -> dict[str, str]:
        if v1_rules:
            return {
                "role": "user",
                "content": (
                    "Your previous turn returned no visible text. Your working history will be "
                    "replaced by the note you write now. Your files remain. "
                    f"Write the note in at most {max_tokens:,} visible tokens."
                ),
            }
        return {
            "role": "user",
            "content": (
                "Your previous turn returned no visible text. Write the handoff "
                "now as your message content. Do not analyze further and do not "
                "call tools."
            ),
        }

    def _retry_handoff(
        self, state: AgentState, compaction_messages: Sequence[Mapping[str, Any]]
    ) -> tuple[str, bool]:
        """Ask once more for visible text after a thought-only first attempt.

        The first turn already did the analysis; it simply never surfaced. A
        second call with the reasoning explicitly spent is usually enough, and
        it is cheap next to discarding the campaign.
        """

        nudge = self._handoff_retry_message(v1_rules=self.v1_rules, max_tokens=self.compaction_max_tokens)
        messages = [*compaction_messages, nudge]
        bound = self._reservation_bound_for(
            state, messages=messages, max_completion_tokens=self.compaction_ceiling
        )
        if bound > self._inference_available(state):
            return "", False
        reservation = self.inference_meter.reserve(
            agent_id=state.agent_id,
            amount=bound,
            metadata={
                "round": self._round_index,
                "kind": "compaction_retry_upper_bound",
                "compaction": state.compactions + 1,
            },
        )
        self.transcripts.append(state.agent_id, "message", nudge)
        try:
            result = self._request(
                state, model=state.model,
                messages=messages,
                tools=self._tools_provider(state.agent_id),
                tool_choice="none",
                max_tokens=self.compaction_ceiling,
                temperature=self.handoff_temperature,
                seed=self._request_seed(state) ^ 0xC04FAC8,
                extra={**self.handoff_sampling, **self._compaction_reasoning_extra()},
                require_usage=True,
            )
        except Exception as exc:
            self._account_failed_request(state, reservation, exc)
            if self.request_limit is not None and isinstance(exc, (PhaseDrawSpendLimit, PhaseFundedSpendLimit)):
                raise
            self.transcripts.append(
                state.agent_id,
                "compaction_retry_error",
                f"{type(exc).__name__}: {exc}",
            )
            if isinstance(exc, RequestCapacityError) or (
                self.inference_meter is not self.meter and isinstance(exc, OpenRouterStreamInterrupted)
            ):
                raise
            return "", True
        assistant_message = dict(result.message)
        self.transcripts.append(state.agent_id, "message", assistant_message)
        self._settle(state, reservation, result)
        return self._handoff_text(result, assistant_message), True

    def _reservation_bound_for(
        self,
        state: AgentState,
        *,
        messages: Sequence[Mapping[str, Any]],
        max_completion_tokens: int,
        tool_choice: str = "none",
    ) -> Decimal:
        # Input context is intentionally free. Reserve only the maximum output
        # the request is allowed to generate, so long prompts cannot crowd out
        # experiments or other agents before inference begins.
        maximum_tokens = max_completion_tokens
        if self.v1_rules or self.full_window_output or state.model == NEON:
            sampling = self.sampling if tool_choice == "auto" else self.handoff_sampling
            count = self._rendered_count(state, messages, tool_choice, sampling)
            if count is None:
                if not self.v1_rules:  # Historical full-window transports require their counter.
                    raise RequestCapacityError("full-window output requires a rendered counter")
                # Scripted entrants have no tokenizer and make no provider call.
                return Decimal(maximum_tokens) * self.inference_meter.prices.tokens_per_1k / Decimal(1000)
            window = self.compaction_policy.context_limit(self.client.context_length(state.model))
            if self.v1_rules and count >= window:
                raise RequestCapacityError("rendered request has no output headroom in the declared V1 window")
            if state.model == NEON and not self.v1_rules:
                maximum_tokens = neon_output_cap(maximum_tokens, window - count, handoff=tool_choice == "none")
            else:
                maximum_tokens = min(maximum_tokens, max(1, window - count))
        return (
            Decimal(maximum_tokens)
            * self.inference_meter.prices.tokens_per_1k
            / Decimal(1000)
        )

    def _reservation_bound(self, state: AgentState) -> Decimal:
        return self._reservation_bound_for(
            state,
            messages=state.messages,
            max_completion_tokens=self.max_completion_tokens,
            tool_choice="auto",
        )

    def _reserve(self, state: AgentState) -> CreditReservation | None:
        bound = self._reservation_bound(state)
        if bound > self._inference_available(state):
            self.transcripts.append(
                state.agent_id,
                "inference_deferred",
                {
                    "reservation_bound": str(bound),
                    "agent_budget_remaining": str(self._agent_budget_remaining(state)),
                    "global_available": str(self.inference_meter.available),
                },
            )
            return None
        return self.inference_meter.reserve(
            agent_id=state.agent_id,
            amount=bound,
            metadata={"round": self._round_index, "kind": "chat_upper_bound"},
        )

    def _request_seed(self, state: AgentState) -> int:
        payload = f"{self.seed}:{self._round_index}:{state.agent_id}:{state.rounds}"
        return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")

    def _count_payload(self, payload: dict[str, Any]) -> int | None:
        count = getattr(self.client, "count_rendered_prompt", None)
        if count is None:
            # Scripted test doubles have no tokenizer.
            return None
        try:
            return count(payload)
        except Exception as exc:
            raise RequestCapacityError(f"prompt counting failed: {exc}") from exc

    def _rendered_count(self, state: AgentState, messages, tool_choice, extra):
        return self._count_payload({
            "model": state.model, "messages": messages,
            "tools": self._tools_provider(state.agent_id), "tool_choice": tool_choice,
            **(extra or {}),
        })

    def _request(self, state: AgentState, **kwargs) -> ChatResult:
        payload = {key: value for key, value in kwargs.items()
                   if key not in {"extra", "require_usage"} and value is not None}
        payload.update(kwargs.get("extra") or {})
        count = self._count_payload(payload)
        state.rendered_prompt_tokens = count
        if count is not None:
            window = self.compaction_policy.context_limit(self.client.context_length(state.model))
            headroom = window - count
            requested = kwargs["max_tokens"]
            insufficient = headroom <= 0 or (kwargs["tool_choice"] == "none" and headroom < requested)
            effective = (neon_output_cap(requested, headroom, handoff=kwargs["tool_choice"] == "none")
                         if state.model == NEON and not self.v1_rules else min(headroom, requested))
            self.transcripts.append(state.agent_id, "request_capacity", {
                "prompt_tokens": count, "window": window, "output_headroom": headroom,
                "requested_output_cap": requested, "tool_choice": kwargs["tool_choice"],
                **({"prompt_count_method": getattr(self.client, "prompt_count_method", NEON_COUNT_METHOD), "effective_output_cap": effective,
                    "estimated_working_headroom_insufficient": insufficient} if state.model == NEON else {}),
            })
            if (self.v1_rules or state.model != NEON) and (headroom <= 0 or (
                kwargs["tool_choice"] == "none" and headroom < min(requested, self.handoff_required_headroom)
            )):
                raise RequestCapacityError(f"rendered request has {headroom} output tokens available for cap {kwargs['max_tokens']}")
            kwargs["max_tokens"] = effective
        result = self.client.chat(**kwargs)
        if self.perception_observer is not None:
            self.perception_observer(state.agent_id, kwargs["messages"])
        return result

    def _handoff_prompt(self):
        factual = self.request_limit is not None or getattr(self.client, "factual_handoff", False)
        prompt = (
            "Your working history will be replaced by the note you write now. "
            "Your files remain. Write the note in at most {max_tokens:,} visible tokens."
        ) if self.v1_rules else FACTUAL_HANDOFF_PROMPT if factual else COMPACTION_PROMPT
        return {"role": "user", "content": prompt.format(max_tokens=self.compaction_max_tokens)}

    def request_status(self):
        return {"requests_used": self.requests_used, "requests_remaining": self.request_limit - self.requests_used,
                "lab_credits_spent": str(self.meter.spent), "lab_credits_remaining": str(self.meter.remaining),
                "requests_since_last_purchase": self.requests_used - self.last_purchase_request,
                "requests_since_submission_changed": self.requests_used - self.last_submission_request}

    def observe_priced_progress(self, name):
        if name == "submit_predictor":
            self.last_submission_request = self.requests_used
        else:
            self.last_purchase_request = self.requests_used

    def final_submission(self, *, stop, standing, submit, max_tokens, execute=None, batched_read=None):
        if self.v1_rules:
            return self._v1_final_submission(stop=stop, standing=standing, execute=execute,
                                             batched_read=batched_read, max_tokens=max_tokens)
        """Dispatch one director response and accept only its submit_predictor calls."""
        state = self.get_state(self.spawner.director_id)
        prompt = v03.FINAL_REQUEST.format(reason=v03.STOP_LABELS[stop], standing=standing)
        tools = [tool for tool in agent_tools(director=True) if tool["function"]["name"] == "submit_predictor"]
        # Match the live schema rather than guessing which substrate amended it.
        tools = [tool for tool in self._tools_provider(state.agent_id)
                 if tool["function"]["name"] == "submit_predictor"] or tools
        request = {"role": "user", "content": prompt}
        self.transcripts.append(state.agent_id, "final_submission_request", {"prompt": prompt, "stop": stop})
        state.messages.append(request)
        final_prompt_tokens = self._count_payload({"model": state.model, "messages": state.messages,
                                                  "tools": tools, "tool_choice": "auto", **self.sampling})
        if final_prompt_tokens is not None:
            window = self.compaction_policy.context_limit(self.client.context_length(state.model))
            # Keep room for the final receipts and the separate no-tools forecast.
            forecast_headroom = min(4096, max_tokens) + 1024
            max_tokens = min(max_tokens, window - final_prompt_tokens - forecast_headroom)
            if max_tokens < 1:
                raise RequestCapacityError("final submission and forecast cannot share the retained context")
        reservation = self.inference_meter.reserve(agent_id=state.agent_id, amount=max_tokens,
                                                   metadata={"kind": "final_submission"})
        try:
            result = self._request(
                state, model=state.model, messages=state.messages, tools=tools, tool_choice="auto",
                max_tokens=max_tokens, temperature=self.temperature, extra=self.sampling or None,
                seed=self._request_seed(state), require_usage=True,
            )
        except Exception as exc:
            self._account_failed_request(state, reservation, exc)
            raise
        try:
            self._settle(state, reservation, result)
        finally:
            if reservation in self.inference_meter.reservations:
                self.inference_meter.release(reservation)
        assistant = dict(result.message)
        self.transcripts.append(state.agent_id, "final_submission_response", assistant)
        calls = []
        accepted = 0
        for call, wire_call in zip(result.tool_calls, assistant.get("tool_calls", ()), strict=True):
            arguments = call.arguments
            reply = submit(arguments) if call.name == "submit_predictor" and arguments is not None else {"ok": False}
            accepted += reply["ok"] is True
            if self.tool_observer is not None and call.name == "submit_predictor" and arguments is not None:
                self.tool_observer(state.agent_id, call.name, arguments, reply, call.arguments_json)
            if arguments is None:
                wire_call = {**wire_call, "function": {**wire_call["function"], "arguments": "{}"}}
            calls.append(wire_call)
            state.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                   "content": json.dumps(reply, allow_nan=False, sort_keys=True)})
            self.transcripts.append(state.agent_id, "final_submission_tool", state.messages[-1])
        if calls:
            assistant["tool_calls"] = calls
        state.messages.insert(len(state.messages) - len(calls), assistant)
        return {"status": "received", "accepted_submissions": accepted, "tool_calls": len(calls)}

    def _v1_final_submission(self, *, stop, standing, execute, batched_read, max_tokens):
        """Allow up to three requests, ending immediately on the first acceptance."""
        if execute is None:
            raise ValueError("V1 final window requires its restricted tool executor")
        state = self.get_state(self.spawner.director_id)
        tools = [tool for tool in self._tools_provider(state.agent_id)
                 if tool["function"]["name"] in v1.FINAL_TOOLS]
        prompt = v1.FINAL_REQUEST.format(reason=v1.STOP_LABELS[stop], standing=standing)
        final_message = {"role": "user", "content": prompt}
        terminal_start = len(state.messages)
        state.messages.append(final_message)
        accepted = calls_used = requests = 0
        terminal_handoffs = 0
        for attempt in range(3):
            cap = self._terminal_submission_cap(state, tools, max_tokens, remaining=3 - attempt)
            if cap < min(max_tokens, self.compaction_max_tokens):
                before = state.compactions
                if attempt == 0:
                    state.messages.pop()
                    previous_length = state.last_transaction_start
                    self._compact_if_due(
                        state, None, len(state.messages) if previous_length is None else previous_length,
                        terminal=True,
                    )
                    terminal_start = len(state.messages)
                    state.messages.append(final_message)
                else:
                    retained_messages = len(state.messages) - terminal_start
                    self._compact_if_due(state, None, terminal_start, terminal=True, retain_suffix=True)
                    terminal_start = len(state.messages) - retained_messages
                terminal_handoffs += state.compactions - before
                cap = self._terminal_submission_cap(state, tools, max_tokens, remaining=3 - attempt)
            if cap < 1:
                raise RequestCapacityError("final submission and forecast cannot share the retained context")
            if attempt == 0:
                self.transcripts.append(state.agent_id, "final_submission_request", {"prompt": prompt, "stop": stop})
            transport_retries = 0
            while True:
                reservation = self.inference_meter.reserve(agent_id=state.agent_id, amount=cap,
                                                           metadata={"kind": "final_submission", "attempt": attempt + 1})
                try:
                    result = self._request(
                        state, model=state.model, messages=state.messages, tools=tools, tool_choice="auto",
                        max_tokens=cap, temperature=self.temperature, extra=self.sampling or None,
                        seed=self._request_seed(state) + attempt, require_usage=True,
                    )
                    self._settle(state, reservation, result)
                    break
                except Exception as exc:
                    if reservation in self.inference_meter.reservations:
                        self._account_failed_request(state, reservation, exc)
                    retryable_drop = (
                        isinstance(exc, OpenRouterStreamInterrupted) and not getattr(exc, "uncertain_receipt", True)
                    ) or (
                        getattr(exc, "status", None) in {404, 408, 429, 500, 502, 503, 504}
                    )
                    if retryable_drop and transport_retries < 3:
                        transport_retries += 1
                        self.transcripts.append(state.agent_id, "final_submission_transport_retry", {
                            "attempt": attempt + 1, "retry": transport_retries, "error": str(exc),
                        })
                        time.sleep(min(4.0, 0.5 * (2 ** (transport_retries - 1))))
                        continue
                    raise
            requests += 1
            assistant = dict(result.message)
            state.messages.append(assistant)
            self.transcripts.append(state.agent_id, "final_submission_response", assistant)
            reads = sum(call.name == "read_file" for call in result.tool_calls)
            read_share = self.inline_reply_bytes // reads if reads > 1 else None
            for index, call in enumerate(result.tool_calls):
                arguments = call.arguments
                if arguments is None:
                    wire_calls = list(assistant.get("tool_calls", []))
                    if index < len(wire_calls):
                        wire = wire_calls[index]
                        wire_calls[index] = {**wire, "function": {**wire["function"], "arguments":
                            json.dumps({"_raw_arguments": call.arguments_json})}}
                        assistant["tool_calls"] = wire_calls
                if accepted:
                    # Resolve every wire call for valid forecast history, but freeze at acceptance.
                    message = {"role": "tool", "tool_call_id": call.id, "name": call.name,
                               "content": json.dumps({"ok": False, "error":
                                   "Final-submission window ended: a submission was accepted."})}
                    state.messages.append(message)
                    self.transcripts.append(state.agent_id, "final_submission_tool", message)
                    continue
                if call.name == "read_file" and read_share is not None and batched_read is not None:
                    reply = dict(batched_read(arguments, read_share))
                else:
                    reply = dict(execute(call.name, arguments))
                if call.name == "submit_predictor":
                    accepted += reply.get("ok") is True
                if self.tool_observer is not None and arguments is not None:
                    self.tool_observer(state.agent_id, call.name, arguments, reply, call.arguments_json)
                # Keep the validator's error string intact: no repair advice or wrapping prose.
                message = {"role": "tool", "tool_call_id": call.id, "name": call.name,
                           "content": json.dumps(reply, allow_nan=False, sort_keys=True)}
                state.messages.append(message)
                self.transcripts.append(state.agent_id, "final_submission_tool", message)
                calls_used += 1
            if accepted or not result.tool_calls:
                break
        return {"status": "received", "accepted_submissions": accepted,
                "tool_calls": calls_used, "requests": requests, "terminal_handoffs": terminal_handoffs}

    def _terminal_submission_cap(self, state, tools, max_tokens, *, remaining):
        count = self._count_payload({"model": state.model, "messages": state.messages,
                                     "tools": tools, "tool_choice": "auto", **self.sampling})
        if count is None:
            return max_tokens
        window = self.compaction_policy.context_limit(self.client.context_length(state.model))
        margin = getattr(self.client, "working_window_output_margin", 0)
        # The existing forecast output reserve also applies to the format retry.
        # Its retry prompt omits the first reply. Bound one full inline response
        # plus tool framing per remaining final request and re-check actual batches.
        replies = remaining * (self.inline_reply_bytes + 128)
        forecast = min(4096, max_tokens) + 1024
        return min(max_tokens, (window - count - margin - replies - forecast) // remaining)

    def _v1_capped_handoff(self, state, text):
        """Enforce visible text size with the rendered counter, conservatively including framing."""
        def count(value):
            payload = {"model": state.model,
                "messages": [{"role": "user", "content": value}], "tools": [], "tool_choice": "none"}
            # This is an isolated visible-note measurement, not the next request
            # in the conversation. It must not inherit a receipt history floor.
            native_count = getattr(self.client, "count_native_rendered_prompt", None)
            if callable(native_count):
                try:
                    measured = native_count(payload)
                    if type(measured) is not int or measured < 0:
                        raise ValueError("invalid native note count")
                except Exception as exc:
                    raise RequestCapacityError(f"handoff note counting failed: {exc}") from exc
            else:
                measured = self._count_payload(payload)
            # Scripted clients have no native tokenizer. UTF-8 bytes provide a conservative bound.
            return len(value.encode("utf-8")) if measured is None else measured
        if count(text) <= self.compaction_max_tokens:
            return text
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if count(text[:mid]) <= self.compaction_max_tokens:
                low = mid
            else:
                high = mid - 1
        self.transcripts.append(state.agent_id, "handoff_ceiling_enforced", {
            "visible_token_ceiling": self.compaction_max_tokens,
            "original_characters": len(text), "retained_characters": low,
        })
        return text[:low]

    def _handoff_headroom(self, state, messages, window):
        extra = {**self.handoff_sampling, **self._compaction_reasoning_extra()}
        first = self._rendered_count(state, messages, "none", extra)
        if first is None:
            return None
        retry = self._rendered_count(state, [*messages, self._handoff_retry_message(v1_rules=self.v1_rules, max_tokens=self.compaction_max_tokens)], "none", extra)
        return window - max(first, retry)

    def _chat(self, state: AgentState) -> ChatResult:
        if state.rounds == 0 or state.compactions or state.wipes:
            window = self.compaction_policy.context_limit(self.client.context_length(state.model))
            room = self._handoff_headroom(state, [*state.messages, self._handoff_prompt()], window)
            if (self.v1_rules or state.model != NEON) and room is not None and room < self.handoff_required_headroom:
                self.transcripts.append(state.agent_id, "handoff_capacity_failure", {
                    "available": room, "declared": self.handoff_required_headroom, "window": window,
                    "stage": "before_work",
                })
                raise RequestCapacityError(
                    f"even before work the admitted history leaves {room} tokens "
                    f"for a required {self.handoff_required_headroom}-token handoff"
                )
        return self._request(
            state, model=state.model,
            messages=state.messages,
            tools=self._tools_provider(state.agent_id),
            tool_choice="auto",
            max_tokens=self.max_completion_tokens,
            temperature=self.temperature,
            extra=self.sampling or None,
            seed=self._request_seed(state),
            require_usage=True,
        )

    def _status_recovery_message(self, agent_id: str) -> dict[str, str] | None:
        if self.status_provider is None:
            return None
        status = dict(self.status_provider(agent_id))
        return {
            "role": "user",
            "content": (
                "AUTHORITATIVE CAMPAIGN STATUS (harness-generated; this overrides "
                "inferences from filenames or stale handoffs):\n"
                + json.dumps(status, allow_nan=False, sort_keys=True)
                + "\nTake a new useful action. Do not repeat an unchanged read or a "
                "rejected spawn."
            ),
        }

    def _scripted_context_estimate(self, state: AgentState, result: ChatResult) -> int:
        usage = result.usage
        observed_prompt = (
            usage.prompt_tokens
            if usage is not None and usage.prompt_tokens is not None
            else state.last_prompt_tokens
        )
        tool_messages = [
            message
            for message in state.messages[-len(result.tool_calls) :]
            if result.tool_calls and message.get("role") == "tool"
        ]
        new_tool_bound = (
            self._serialized_token_upper_bound(
                tool_messages,
                structures=len(tool_messages),
            )
            if tool_messages
            else 0
        )
        completion_tokens = (
            usage.completion_tokens
            if usage is not None and usage.completion_tokens is not None
            else 0
        )
        # The API counter exactly measures the already-ingested prompt. Add the
        # returned completion and only the newly appended tool results. Applying
        # the conservative byte bound to the entire prompt would repeatedly count
        # the already-measured charter and force compaction on every turn.
        return observed_prompt + completion_tokens + new_tool_bound

    def _compact_if_due(
        self, state: AgentState, result: ChatResult | None, previous_length: int,
        *, terminal: bool = False, retain_suffix: bool = False,
    ) -> None:
        counter = getattr(self.client, "receipt_counter", None)
        pending_scope = getattr(counter, "pending_handoff", None)
        if self.v1_rules and callable(pending_scope):
            with pending_scope(
                previous_messages=state.messages[:previous_length],
                pending_messages=state.messages[previous_length:],
                handoff_message=self._handoff_prompt(),
                retry_message=self._handoff_retry_message(
                    v1_rules=True, max_tokens=self.compaction_max_tokens),
            ):
                return self._compact_with_pending_handoff(
                    state, result, previous_length, terminal=terminal, retain_suffix=retain_suffix)
        return self._compact_with_pending_handoff(
            state, result, previous_length, terminal=terminal, retain_suffix=retain_suffix)

    def _compact_with_pending_handoff(
        self, state: AgentState, result: ChatResult | None, previous_length: int,
        *, terminal: bool = False, retain_suffix: bool = False,
    ) -> None:
        """Run a charged, model-authored checkpoint turn when context is full."""

        # A terminal response has no successor context to hand off. Charging a
        # compaction after ``finish`` would waste budget and can overwrite the
        # campaign's actual terminal condition with a handoff failure.
        if not terminal and not state.active:
            return
        if not terminal and self.v1_rules and (self.requests_used >= self.request_limit or self.meter.remaining < v1.MIN_FEE):
            return

        prompt = self._handoff_prompt()
        compaction_messages = [*state.messages, prompt]
        model_window = self.client.context_length(state.model)
        window = self.compaction_policy.context_limit(model_window)
        used = self._rendered_count(state, state.messages, "auto", self.sampling)
        pending = []
        margin = getattr(self.client, "working_window_output_margin", 0) if terminal else 0
        if used is None:
            if terminal:
                raise RequestCapacityError("terminal handoff requires a verified prompt count")
            used = self._scripted_context_estimate(state, result)
            if not self.compaction_policy.should_compact(used_tokens=used, model_context_length=model_window):
                return
        else:
            available = self._handoff_headroom(state, compaction_messages, window)
            if not terminal and available > self.handoff_required_headroom and not self.compaction_policy.should_compact(
                used_tokens=used, model_context_length=model_window
            ):
                return
            if retain_suffix or available < self.handoff_required_headroom + margin:
                # The latest transaction has been produced, but the model has not yet
                # received the results. Keep its assistant message and all tool replies
                # together in volatile context. A scheduled wipe still clears them.
                pending = state.messages[previous_length:]
                compaction_messages = [*state.messages[:previous_length], prompt]
                if (self.v1_rules or state.model != NEON) and self._handoff_headroom(state, compaction_messages, window) < self.handoff_required_headroom + margin:
                    raise RequestCapacityError("prior admitted history cannot fit the declared handoff")
        reservation_bound = self._reservation_bound_for(
            state,
            messages=compaction_messages,
            max_completion_tokens=self.compaction_ceiling,
        )
        if reservation_bound > self._inference_available(state):
            self.transcripts.append(
                state.agent_id,
                "compaction_deferred",
                {
                    "reservation_bound": str(reservation_bound),
                    "agent_budget_remaining": str(
                        self._agent_budget_remaining(state)
                    ),
                    "global_available": str(self.inference_meter.available),
                },
            )
            return
        reservation = self.inference_meter.reserve(
            agent_id=state.agent_id,
            amount=reservation_bound,
            metadata={
                "round": self._round_index,
                "kind": "compaction_upper_bound",
                "compaction": state.compactions + 1,
            },
        )
        self.transcripts.append(state.agent_id, "message", prompt)
        try:
            compaction_result = self._request(
                state, model=state.model,
                messages=compaction_messages,
                tools=self._tools_provider(state.agent_id),
                tool_choice="none",
                max_tokens=self.compaction_ceiling,
                temperature=self.handoff_temperature,
                seed=self._request_seed(state) ^ 0xC04FAC7,
                # Reasoning models otherwise spend the entire bounded completion
                # on hidden analysis and return no usable handoff. LM Studio
                # exposes the OpenAI-compatible control; OpenRouter takes the
                # `reasoning` object. Neither is guaranteed to be honored -
                # DeepSeek V4 accepts only `high` and `max` - so the ceiling
                # above, the retry below, and the non-fatal fallback are what
                # actually keep a thinking model from losing its campaign.
                extra={**self.handoff_sampling, **self._compaction_reasoning_extra()},
                require_usage=True,
            )
            assistant_message = dict(compaction_result.message)
            self.transcripts.append(
                state.agent_id,
                "message",
                assistant_message,
            )
            self._settle(state, reservation, compaction_result)
        except Exception as exc:
            self._account_failed_request(state, reservation, exc)
            if isinstance(exc, RequestCapacityError) or (
                self.request_limit is not None and isinstance(exc, (PhaseDrawSpendLimit, PhaseFundedSpendLimit))
            ):
                raise
            raise RuntimeError(f"compaction request failed: {exc}") from exc

        handoff = self._handoff_text(compaction_result, assistant_message)
        handoff_source = "agent_compaction_turn"
        if not handoff:
            handoff, retried = self._retry_handoff(state, compaction_messages)
            if retried:
                handoff_source = "agent_compaction_retry"
        if not handoff:
            # Losing the context is the agent's own consequence for writing
            # nothing down, and durable notes still survive. Ending the campaign
            # is not: that discards every round already paid for and measures
            # our ceiling rather than the entrant. Record the absence instead.
            handoff = None if self.v1_rules else ABSENT_HANDOFF_MESSAGE
            handoff_source = "absent"
            self.transcripts.append(
                state.agent_id,
                "compaction_handoff_absent",
                {"compaction": state.compactions + 1},
            )
        if self.v1_rules and handoff is not None:
            handoff = self._v1_capped_handoff(state, handoff)
        compacted = self.compactor.compact(
            agent_id=state.agent_id,
            messages=[*compaction_messages, assistant_message],
            agent_handoff=handoff,
        )
        if self.handoff_observer is not None:
            self.handoff_observer(state.agent_id, None if handoff_source == "absent" else handoff)
        reinjected = [dict(message) for message in compacted.messages]
        handoff_messages = [
            message for message in reinjected if message.get("role") == "user"
        ]
        initial_context = [
            message for message in reinjected if message.get("role") != "user"
        ]
        dev_messages = (
            [
                *(
                    [status_message]
                    if (
                        status_message := self._status_recovery_message(
                            state.agent_id
                        )
                    )
                    is not None
                    else []
                ),
                {
                    "role": "user",
                    "content": (
                        "Continue the research program from the compacted durable "
                        "handoff. Use the available laboratory tools to take the next "
                        "useful action."
                    ),
                },
            ]
            if self.dev_recovery_scaffolding
            else []
        )
        state.messages = [
            *initial_context,
            *self._role_messages(state.role_prompt),
            *handoff_messages,
            *dev_messages,
            *pending,
        ]
        state.last_transaction_start = len(state.messages) - len(pending) if pending else None
        # Receipt anchors describe the discarded conversation. Reset only after
        # the authored handoff and pending transaction have actually replaced it.
        if self.v1_rules and callable(reset_anchor := getattr(self.client, "reset_prompt_count_anchor", None)):
            reset_anchor(reason="compaction")
        state.compactions += 1
        self._observe_event(state.agent_id, "history_compacted")
        self.transcripts.append(
            state.agent_id,
            "compaction",
            {
                "handoff_path": compacted.handoff_path,
                "discarded_messages": compacted.discarded_messages,
                "handoff_tokens_limit": self.compaction_max_tokens,
                "handoff_source": handoff_source,
                "pending_transaction_messages": len(pending),
                **({"stage": "terminal"} if terminal else {}),
            },
        )
        # Compaction is a paid inference turn. Flush any budget thresholds it
        # crossed before the next ordinary model request.
        self._observe_event(state.agent_id, "tokens_settled")
        self._observe_event(state.agent_id, "agent_boundary")

    @staticmethod
    def _tool_result_made_progress(
        name: str,
        arguments: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> bool:
        if payload.get("ok") is not True or payload.get("unchanged") is True:
            return False
        if name in {
            "configure_experiment",
            "run_experiment",
            "read_sensors",
            "build_instrument",
            "attach_instrument",
            "write_file",
            "post_board",
            "submit_predictor",
            "spawn_agent",
            "finish",
        }:
            return True
        if name in {"read_file", "read_csv"}:
            return True
        if name == "read_board" and arguments.get("post_id"):
            return True
        return False

    def _record_progress_or_recover(
        self,
        state: AgentState,
        *,
        made_progress: bool,
        failed: dict[str, str],
    ) -> None:
        if self.max_stalled_turns is None:
            return
        if not state.active:
            return
        if made_progress:
            state.stalled_rounds = 0
            return
        state.stalled_rounds += 1
        if state.stalled_rounds >= self.max_stalled_turns:
            state.error = (
                "stalled_no_progress: "
                f"{state.stalled_rounds} consecutive active turns without a useful tool result"
            )
            state.active = False
            failed[state.agent_id] = state.error
            self.transcripts.append(
                state.agent_id,
                "stalled_no_progress",
                {"consecutive_turns": state.stalled_rounds},
            )
            return
        recovery = {
            "role": "user",
            "content": (
                "No useful tool result was produced on the last active turn. On the "
                "next turn, take a new concrete action, correct the reported error, "
                "or call finish after satisfying its gates. Status-only calls and "
                "unchanged repeated reads do not count as progress."
            ),
        }
        state.messages.append(recovery)
        self.transcripts.append(state.agent_id, "message", recovery)
        self.transcripts.append(
            state.agent_id,
            "progress_recovery",
            {"consecutive_turns": state.stalled_rounds},
        )

    def _account_failed_request(
        self, state: AgentState, reservation: CreditReservation, error: Exception,
    ) -> None:
        usage = None
        if self.inference_meter is not self.meter and isinstance(error, OpenRouterStreamInterrupted):
            usage = error.verified_usage
        if usage is not None:
            try:
                self.inference_meter.settle_tokens(
                    reservation, total_tokens=usage.total_tokens, prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens, reasoning_tokens=usage.reasoning_tokens,
                )
            except CreditError as exc:
                state.accounting_overage = str(exc)
            else:
                state.total_tokens += usage.total_tokens
                self.transcripts.append(state.agent_id, "interrupted_usage", {
                    "request_kind": reservation.metadata.get("kind"),
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                })
                return
        try:
            self.inference_meter.release(reservation)
        except CreditError:
            # A completed response can settle successfully before a later
            # prompt-count check fails.
            pass

    def _settle(self, state: AgentState, reservation: CreditReservation, result: ChatResult) -> None:
        usage = result.usage
        if usage is None or usage.completion_tokens is None:
            self.inference_meter.release(reservation)
            raise CreditError("model response omitted required completion usage")
        self.inference_meter.settle_tokens(
            reservation,
            total_tokens=usage.total_tokens,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=getattr(usage, "reasoning_tokens", None),
        )
        state.total_tokens += usage.total_tokens
        state.last_prompt_tokens = usage.prompt_tokens or 0
        native_window = {}
        working_window = {}
        if self.v1_rules:
            working = self.compaction_policy.context_limit(self.client.context_length(state.model))
            actual_used = None if usage.prompt_tokens is None else usage.prompt_tokens + usage.completion_tokens
            working_window = {"declared_working_window_tokens": working,
                              "actual_working_window_tokens": actual_used,
                              "working_window_status": "unknown" if actual_used is None else
                                  "within" if actual_used <= working else "exceeded",
                              "prompt_count_method": getattr(self.client, "prompt_count_method", "rendered_prompt_count")}
        if state.model == NEON and not self.v1_rules:
            working = self.compaction_policy.context_limit(self.client.context_length(state.model))
            native_window = neon_native_window(state.rendered_prompt_tokens, usage.prompt_tokens,
                                               usage.completion_tokens, working)
        self.transcripts.append(
            state.agent_id,
            "usage",
            {
                **native_window,
                **working_window,
                "request_kind": reservation.metadata.get("kind"),
                "rendered_prompt_tokens": state.rendered_prompt_tokens,
                "actual_output_headroom": (
                    self.compaction_policy.context_limit(self.client.context_length(state.model)) - usage.prompt_tokens
                    if usage.prompt_tokens is not None else None
                ),
                "model_returned": result.model,
                "finish_reason": result.finish_reason,
                "provider": getattr(result, "provider", None),
                "response_cache_status": getattr(result, "response_cache_status", None),
                "cache_origin": getattr(result, "cache_origin", None),
                "cached_prompt_tokens": getattr(usage, "cached_tokens", None),
                "cache_write_tokens": getattr(usage, "cache_write_tokens", None),
                "latency_seconds": getattr(result, "latency_seconds", None),
                "cost_usd": getattr(result, "cost_usd", None),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": getattr(usage, "reasoning_tokens", None),
                "total_tokens": usage.total_tokens,
            },
        )

        if self.v1_rules and working_window["working_window_status"] != "within":
            raise RequestCapacityError(
                f"V1 declared window check {working_window['working_window_status']}: "
                f"prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, limit={working}"
            )
        if native_window:
            if native_window["native_window_status"] != "within":
                raise RequestCapacityError(f"Neon native window check {native_window['native_window_status']}: "
                                           f"prompt={usage.prompt_tokens}, completion={usage.completion_tokens}")
            return
        method = getattr(self.client, "prompt_count_method", None)
        if self.v1_rules and (state.model, method) in {
            (NEON, "google-receipt-anchored-v1"),
            (QWEN_NEXT, QWEN_PRIORITY_RECEIPT_METHOD),
            (SOL, SOL_RECEIPT_METHOD),
            (SONNET, SONNET_RECEIPT_METHOD),
        }:
            # D4 defines a conservative scheduling estimate, not a second bill.
            # Native receipts have already settled the account; the actual 128k
            # window check above still applies to every response.
            self.transcripts.append(state.agent_id, "receipt_anchored_prompt_count", {
                "scheduling_tokens": state.rendered_prompt_tokens,
                "provider_tokens": usage.prompt_tokens,
                "billing_basis": "native_receipt",
            })
            return
        if state.rendered_prompt_tokens is not None and usage.prompt_tokens != state.rendered_prompt_tokens:
            tolerance = prompt_count_tolerance(state.rendered_prompt_tokens, usage.prompt_tokens)
            if usage.prompt_tokens is not None and abs(usage.prompt_tokens - state.rendered_prompt_tokens) <= tolerance:
                self.transcripts.append(state.agent_id, "prompt_count_within_tolerance", {
                    "rendered": state.rendered_prompt_tokens, "provider": usage.prompt_tokens,
                    "tolerance_tokens": tolerance,
                })
                return
            raise RenderedCountMismatch(
                f"counted {state.rendered_prompt_tokens} prompt tokens, backend reported {usage.prompt_tokens}"
            )

    def _report_wipe_cancelled_calls(self, calls: Sequence[ToolCall], first_unexecuted: int) -> None:
        if self.cancelled_calls_observer is None or len(calls) < 2 or first_unexecuted >= len(calls):
            return
        self.cancelled_calls_observer([(call.id, call.name) for call in calls[first_unexecuted:]])

    def run_round(self) -> RoundResult:
        if not self._states:
            raise RuntimeError("bootstrap_director must be called first")
        if self.v1_rules:
            wait_for_review = getattr(self.client, "wait_for_spend_review", None)
            if wait_for_review is not None:
                wait_for_review()
        newly_created = () if self.v1_rules else self.sync_spawned_agents()
        self._round_index += 1
        started = perf_counter()
        reservations: dict[str, CreditReservation] = {}
        candidates: list[AgentState] = []
        for state in self.active_states:
            if self.request_limit is not None and self.requests_used == self.request_limit:
                break
            reservation = self._reserve(state)
            if reservation is None:
                continue
            reservations[state.agent_id] = reservation
            candidates.append(state)
            self.requests_used += 1

        completed: list[str] = []
        failed: dict[str, str] = {}
        tool_count = 0
        results: dict[str, ChatResult] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(candidates)))) as pool:
            future_agents = {pool.submit(self._chat, state): state for state in candidates}
            for future in as_completed(future_agents):
                state = future_agents[future]
                try:
                    results[state.agent_id] = future.result()
                except Exception as exc:
                    if self.request_limit is not None and isinstance(exc, (PhaseDrawSpendLimit, PhaseFundedSpendLimit)):
                        self.requests_used -= 1
                    self._account_failed_request(state, reservations[state.agent_id], exc)
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.capacity_failure = isinstance(exc, RequestCapacityError)
                    state.active = False
                    failed[state.agent_id] = state.error
                    self.transcripts.append(state.agent_id, "error", state.error)

        # Deterministic state mutation order is independent of completion order.
        for state in candidates:
            result = results.get(state.agent_id)
            if result is None:
                continue
            assistant_message = dict(result.message)
            self.transcripts.append(state.agent_id, "message", assistant_message)
            try:
                self._settle(state, reservations[state.agent_id], result)
            except Exception as exc:
                try:
                    self.inference_meter.release(reservations[state.agent_id])
                except CreditError:
                    pass
                state.error = f"{type(exc).__name__}: {exc}"
                state.capacity_failure = isinstance(exc, RequestCapacityError)
                if not isinstance(exc, RenderedCountMismatch):
                    state.accounting_overage = state.error
                state.active = False
                failed[state.agent_id] = state.error
                self.transcripts.append(state.agent_id, "prompt_count_mismatch" if isinstance(exc, RenderedCountMismatch) else "accounting_error", state.error)
                continue
            wipes_before_tokens = state.wipes
            self._observe_event(state.agent_id, "tokens_settled")
            if self.charge_empty_response is not None and not result.tool_calls:
                if self.charge_empty_response(state.agent_id):
                    self._observe_event(state.agent_id, "empty_turn_charged")
                else:
                    self.transcripts.append(state.agent_id, "empty_turn_fee_declined", {"fee": str(v03.EMPTY_TURN)})
            if state.wipes != wipes_before_tokens:
                # A director wipe triggered by token settlement invalidates
                # the still-unapplied pre-wipe assistant response and tools.
                self._report_wipe_cancelled_calls(result.tool_calls, 0)
                state.rounds += 1
                self._observe_event(state.agent_id, "agent_boundary")
                completed.append(state.agent_id)
                continue
            previous_length = len(state.messages)
            state.last_transaction_start = previous_length
            state.messages.append(assistant_message)
            wiped_during_tools = False
            made_progress = False
            for index_in_batch, call in enumerate(result.tool_calls):
                if self.v1_rules and not state.active:
                    payload = {"ok": False, "error": "Research has stopped: declared completion.",
                               **{key: payload[key] for key in ("research_status", "status_line") if key in payload}}
                    tool_message = {"role": "tool", "tool_call_id": call.id, "name": call.name,
                                    "content": json.dumps(payload)}
                    state.messages.append(tool_message)
                    self.transcripts.append(state.agent_id, "message", tool_message)
                    continue
                wipes_before_tool = state.wipes
                self._observe_event(state.agent_id, f"before_tool:{call.name}")
                if state.wipes != wipes_before_tool:
                    # Threshold events staged for the purchased response are
                    # flushed before a separately priced tool. A director wipe
                    # at that boundary invalidates the unexecuted call.
                    self._report_wipe_cancelled_calls(result.tool_calls, index_in_batch)
                    wiped_during_tools = True
                    break
                arguments = ({"_raw_arguments": call.arguments_json}
                             if self.v1_rules and call.arguments is None else call.arguments or {})
                try:
                    payload = dict(
                        self.tool_executor(state.agent_id, call.name, arguments)
                    )
                except Exception:
                    payload = {"ok": False, "error": "tool request failed"}
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": json.dumps(payload, allow_nan=False, sort_keys=True),
                }
                state.messages.append(tool_message)
                self.transcripts.append(state.agent_id, "message", tool_message)
                if self.tool_observer is not None:
                    self.tool_observer(state.agent_id, call.name, arguments, payload, call.arguments_json)
                if call.malformed_at_index is not None and payload.get("ok") is False:
                    # The transcript and tool observer keep the original call. Only the
                    # assistant history for future requests needs a valid JSON object.
                    index = call.malformed_at_index
                    replay_calls = list(assistant_message["tool_calls"])
                    original = replay_calls[index]
                    encoded = json.dumps({"_raw_arguments": call.arguments_json}, separators=(",", ":"))
                    replay_calls[index] = {
                        **original, "function": {**original["function"], "arguments": encoded},
                    }
                    assistant_message["tool_calls"] = replay_calls
                    self.transcripts.append(state.agent_id, "rejected_argument_replay", {
                        "policy": REJECTED_ARGUMENT_REPLAY, "tool_call_id": call.id,
                        "tool": call.name, "index": index, "round": self._round_index,
                    })
                tool_count += 1
                progressed = self._tool_result_made_progress(
                    call.name,
                    arguments,
                    payload,
                )
                made_progress = made_progress or progressed
                if progressed:
                    signature = json.dumps(
                        [state.agent_id, call.name, arguments],
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    if signature not in self._novel_action_signatures:
                        self._novel_action_signatures.add(signature)
                        action = {
                            "round": self._round_index,
                            "agent_id": state.agent_id,
                            "tool": call.name,
                        }
                        self._last_novel_action = action
                        if call.name in {
                            "configure_experiment",
                            "run_experiment",
                            "read_sensors",
                            "build_instrument",
                            "attach_instrument",
                            "submit_predictor",
                        }:
                            self._last_novel_scientific_action = action
                if payload.get("finished") is True:
                    state.active = False
                    state.finish_summary = str(
                        payload.get("summary") or arguments.get("summary") or ""
                    )
                wipes_after_tool = state.wipes
                self._observe_event(state.agent_id, f"after_tool:{call.name}")
                if state.wipes != wipes_after_tool:
                    # The crossing tool itself is durable, but later calls in
                    # the same pre-wipe response must not execute afterward.
                    self._report_wipe_cancelled_calls(result.tool_calls, index_in_batch + 1)
                    wiped_during_tools = True
                    break
            state.rounds += 1
            wipes_before_boundary = state.wipes
            self._observe_event(state.agent_id, "agent_boundary")
            if not wiped_during_tools and state.wipes == wipes_before_boundary:
                try:
                    self._compact_if_due(state, result, previous_length)
                except (RuntimeError, ValueError) as exc:
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.capacity_failure = isinstance(exc, RequestCapacityError)
                    state.active = False
                    failed[state.agent_id] = state.error
                    self.transcripts.append(state.agent_id, "compaction_error", state.error)
            self._record_progress_or_recover(
                state,
                made_progress=made_progress,
                failed=failed,
            )
            completed.append(state.agent_id)

        spawned = () if self.v1_rules else self.sync_spawned_agents()
        return RoundResult(
            round_index=self._round_index,
            attempted=tuple(state.agent_id for state in candidates),
            completed=tuple(completed),
            failed=failed,
            tool_calls=tool_count,
            spawned=tuple(
                state.agent_id for state in (*newly_created, *spawned)
            ),
            active_after=tuple(state.agent_id for state in self.active_states),
            wall_time_seconds=perf_counter() - started,
        )

    def wipe_director(self, summary: str | None = None) -> AgentState:
        state = self.get_state(self.spawner.director_id)
        # A scheduled wipe may discard ephemeral conversation state, but it must
        # never manufacture or overwrite durable notes.  ``summary`` remains a
        # compatibility argument; deliberately do not persist or reinject it.
        del summary
        discarded_messages = len(state.messages)
        candidate = self.compactor.handoff_directory / f"{state.agent_id}.md"
        existing_handoff = candidate if candidate.is_file() else None
        state.messages = [
            *[
                dict(message)
                for message in self.compactor.initial_messages(state.agent_id)
            ],
            *self._role_messages(state.role_prompt),
            *(
                [status_message]
                if (status_message := self._status_recovery_message(state.agent_id))
                is not None
                else []
            ),
            {
                "role": "user",
                "content": "Resume the research program from durable organizational memory.",
            },
        ]
        state.wipes += 1
        state.active = state.finish_summary is None
        self.transcripts.append(
            state.agent_id,
            "scheduled_wipe",
            {
                "handoff_path": existing_handoff,
                "discarded": discarded_messages,
            },
        )
        return state


__all__ = [
    "AgentRuntime",
    "AgentState",
    "EventObserver",
    "RoundResult",
    "StatusProvider",
]
