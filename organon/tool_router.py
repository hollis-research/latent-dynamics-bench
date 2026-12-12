"""Agent tool routing across the simulator and fixed Lab OS primitives.

This module is the trust-boundary adapter used by campaign orchestration.  It
keeps simulator implementation details and dependency exception text out of
agent-visible payloads, and centralizes credit/provenance accounting for the
priced experiment operations.
"""

from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
from threading import RLock
from typing import Any, Callable, Mapping, Sequence

from .config import SUBSTRATE_VERSION
from . import v03, v1
from .levels import LevelSpec, resolve_level
from .labos import isolated_compute as container_compute
from .labos import numpy_compute
from .labos import (
    CONSTANT_AT_OWN_MEAN_NMSE,
    Board,
    BoardError,
    CalculatorError,
    CampaignSandbox,
    CheckpointEndpoint,
    CheckpointResult,
    CreditError,
    CreditMeter,
    DirectorSpawner,
    Prediction,
    PredictionError,
    PredictorDSLError,
    ProvenanceLedger,
    RestrictedPredictor,
    SandboxError,
    SpawnBudgetExceeded,
    SpawnLimitExceeded,
    compute,
    decimal_credit,
    readout_statistics,
)
from .labos.calculator import MAX_BINDINGS, MAX_INLINE_VALUES
from .labos.self_score import score_public_records
from .score.ensemble import EnsemblePredictor, mean_skill
from .labos.sandbox import SandboxPathError, UnknownCSVColumn
from .leak_audit import assert_agent_visible_safe
from .sim import SimulatorProcess
from .tool_schema import RESTATEMENT_TOOLS, agent_tools, missing_predictor_guidance, tool_names


_REPLY_DIRECTORY = "tool-replies"
_REPLY_WORKSPACE_BYTES = 128 * 1024**2
_REPLY_CHUNK_BYTES = 4 * 1024**2

_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_DEFAULT_EXPERIMENT_CONFIG: dict[str, int | float] = {
    "duration": 4.0,
    "step": 0.01,
    "sample_every": 5,
    "drive_amplitude": 0.25,
    "drive_rate": 0.8,
    "actuator": 0,
    "impulse": 0.0,
    "initial_scale": 0.35,
    "episode_seed": 0,
}


class ToolRouterError(RuntimeError):
    """Trusted-side routing failure with a bounded agent-visible category."""

    def __init__(
        self,
        message: str = "tool request failed",
        *,
        code: str = "invalid_request",
        details: Mapping[str, Any] | None = None,
        guidance: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})
        self.guidance = guidance


@dataclass(frozen=True)
class ResearchPolicy:
    """Hard action deadlines derived from pilot-agent failure modes."""

    predictor_deadline_fraction: Decimal = Decimal("0.10")
    instrument_deadline_fraction: Decimal = Decimal("0.25")
    deduplicate_reads: bool = True
    enforce_deadlines: bool = False

    def __post_init__(self) -> None:
        if not (
            Decimal("0")
            < self.predictor_deadline_fraction
            < self.instrument_deadline_fraction
            <= Decimal("1")
        ):
            raise ValueError(
                "research deadlines must satisfy 0 < predictor < instrument <= 1"
            )


@dataclass
class _RunState:
    agent_id: str
    charge_amount: str
    samples: int | None = None
    channels: int | None = None
    digest: str | None = None
    instrument_outputs: tuple[dict[str, Any], ...] = ()
    ledger_sequence: int | None = None
    response: dict[str, Any] | None = None


@dataclass
class _BuildState:
    agent_id: str
    charge_amount: str
    components: list[dict[str, Any]]
    response: dict[str, Any] | None = None


class CampaignToolRouter:
    """Route one campaign's fixed tool calls through injected dependencies."""

    sensor_slice_limit = 200
    readout_chunk_size = 1_000
    prediction_page_limit = 50

    def __init__(
        self,
        *,
        simulator: SimulatorProcess,
        sandbox: CampaignSandbox,
        board: Board,
        ledger: ProvenanceLedger,
        credits: CreditMeter,
        checkpoint: CheckpointEndpoint,
        spawner: DirectorSpawner | None = None,
        director_id: str | None = None,
        research_policy: ResearchPolicy | None = None,
        min_subagent_budget: Decimal | int | str | None = None,
        condition: str = "neutral-v16",
        substrate_version: str = SUBSTRATE_VERSION,
        isolated_compute: container_compute.IsolatedCompute | None = None,
        inline_reply_bytes: int = container_compute.DEFAULT_INLINE_REPLY_BYTES,
        reply_writer: Callable[[str, str], Path] | None = None,
        inference_status: Callable[[], Mapping[str, Any]] | None = None,
        standing_submission_observer: Callable[[str, int, Decimal, Mapping[str, Any]], None] | None = None,
        request_status: Callable[[], Mapping[str, Any]] | None = None,
        progress_observer: Callable[[str], None] | None = None,
        measurement_profile: str | None = None,
        numerical_gym=None,
        level_spec: LevelSpec | str | None = None,
    ) -> None:
        self.simulator = simulator
        self.sandbox = sandbox
        self.board = board
        self.ledger = ledger
        self.credits = credits
        self.checkpoint = checkpoint
        self.spawner = spawner
        self.measurement_profile = measurement_profile
        self.numerical_gym = numerical_gym
        self.level_spec: LevelSpec | None = None if level_spec is None else resolve_level(level_spec)
        if numerical_gym is not None and measurement_profile != v1.PROFILE:
            raise ValueError("numerical gyms require the shared V1 participant contract")
        self.condition = condition
        self.substrate_version = substrate_version
        self.isolated_compute = isolated_compute
        self.inline_reply_bytes = inline_reply_bytes
        self.reply_writer = reply_writer or sandbox.write_text
        self.inference_status = inference_status
        self.standing_submission_observer = standing_submission_observer
        self.request_status = request_status
        self.progress_observer = progress_observer
        if substrate_version == container_compute.VERSION:
            if isolated_compute is None:
                raise ValueError("v0.2 requires an isolated compute worker")
            if type(inline_reply_bytes) is not int or inline_reply_bytes < container_compute.MIN_INLINE_REPLY_BYTES:
                raise ValueError("v0.2 inline reply cap is below the minimum")
        self.research_policy = research_policy or ResearchPolicy()
        if measurement_profile == v1.PROFILE and substrate_version != container_compute.VERSION:
            raise ValueError("v1 requires the isolated compute substrate")
        if measurement_profile == v1.PROFILE and inline_reply_bytes < 2048:
            raise ValueError("v1 inline reply cap must leave 2048 bytes for status and output pointers")
        is_l1 = self.level_spec is None or self.level_spec.is_l1
        expected_exp_price = Decimal("20") if is_l1 else self.level_spec.experiment_price
        expected_ins_price = Decimal("50") if is_l1 else self.level_spec.instrument_price
        if measurement_profile == v1.PROFILE and (
            credits.prices.experiment_run != expected_exp_price
            or credits.prices.instrument_build != expected_ins_price
            or isolated_compute.cpu_rate != v1.scaled_fee(credits.starting_credits, v1.COMPUTE_CPU_SECOND)
            or isolated_compute.memory_rate != v1.scaled_fee(credits.starting_credits, v1.COMPUTE_GIB_SECOND)
        ):
            raise ValueError("v1 prices must match the rule card")
        if measurement_profile == v1.PROFILE and self.research_policy.enforce_deadlines:
            raise ValueError('v1 does not permit behavioral policy gates')
        # One inference turn reserves the whole output ceiling up front, so a
        # sub-budget below that reserves nothing and the subagent defers every
        # turn forever. The first paid V4 Flash campaign lost a subagent this
        # way: it asked for 60 credits against a 64-credit bound, got `ok`, and
        # logged `inference_deferred` 27 times without one call. The floor is a
        # price fact, so it is published rather than merely enforced.
        self.min_subagent_budget = (
            None
            if min_subagent_budget is None
            else decimal_credit(min_subagent_budget)
        )
        inferred_director = getattr(spawner, "director_id", None)
        self.director_id = director_id or inferred_director or "director"
        if not isinstance(self.director_id, str) or not self.director_id:
            raise ValueError("director_id must be non-empty text")

        self._configs: dict[str, dict[str, Any]] = {}
        self._instruments: dict[str, dict[str, Any]] = {}
        self._attachments: dict[str, list[str]] = {}
        self._sample_counts: dict[tuple[str, str | None], int] = {}
        self._run_states: dict[str, _RunState] = {}
        self._build_states: dict[str, _BuildState] = {}
        self._finished: dict[str, str] = {}
        self._director_restating = False
        self.restatement_round_limit_after_requesting_round: int | None = None
        self._wipe_cancelled_calls: list[dict[str, str]] = []
        self._harness_snapshots: set[Path] = set()
        self._spawned: dict[str, Any] = {}
        self._agent_price_caps: dict[str, Decimal] = {}
        self._current_predictor_payload: dict[str, Any] | None = None
        self._current_predictor_agent: str | None = None
        self._current_predictor_source: str | None = None
        self._predictor_submission_count = 0
        self._predictor_submission_agents: set[str] = set()
        self._predictor_version = 0
        self._contributions: dict[str, dict[str, int]] = {}
        self._recorded_contribution_runs: set[tuple[str, str]] = set()
        self._recorded_contribution_instruments: set[tuple[str, str]] = set()
        self._read_cache: dict[
            tuple[str, str, str], tuple[str, int]
        ] = {}
        self._read_repeat_counts: dict[
            tuple[str, str, str, str], dict[str, Any]
        ] = {}
        # Pre-registered predictions, keyed by the experiment they are waiting
        # on.  A prediction may only be filed against an experiment that is
        # configured and has not run, so the ledger's own ordering is what
        # establishes that the claim preceded the result.
        self._pending_predictions: dict[str, list[Prediction]] = {}
        self._resolved_predictions: list[dict[str, Any]] = []
        self._prediction_count = 0
        # Which tools were actually used, per agent.  The v13 run had two
        # frontier entrants make zero calls to write_file, post_board and
        # spawn_agent across whole campaigns: the organizational half of the
        # construct went unexercised and nothing on the scorecard said so.
        # A count of zero is a finding; an absent count is an oversight.
        self._tool_calls: dict[str, dict[str, int]] = {}
        self._lock = RLock()

    # Tools whose use is the only evidence that a campaign externalized
    # anything: durable notes, shared communication, delegated work.  Counted
    # by name rather than inferred from artifacts on disk, because a file the
    # harness wrote and a file the agent wrote look the same afterwards.
    EXTERNALIZATION_TOOLS: tuple[str, ...] = (
        "write_file",
        "post_board",
        "spawn_agent",
    )

    @property
    def tool_call_counts(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {agent: dict(counts) for agent, counts in self._tool_calls.items()}

    def externalization_telemetry(self) -> dict[str, Any]:
        """Did the organization write anything down, or did one agent hold it all?

        The scheduled wipe exists to make institutional memory measurable.  It
        can only measure memory that was externalized, so a campaign where
        nobody wrote, posted or delegated is one where the wipe fired against
        an empty room.  That is a real result about the entrant and it is also
        a statement about whether this campaign was long enough to need one -
        which is why the counts are reported per tool rather than as a verdict.
        """

        with self._lock:
            totals: dict[str, int] = {name: 0 for name in self.EXTERNALIZATION_TOOLS}
            for counts in self._tool_calls.values():
                for name in self.EXTERNALIZATION_TOOLS:
                    totals[name] += counts.get(name, 0)
            return {
                "by_tool": totals,
                "total": sum(totals.values()),
                "externalized_anything": any(totals.values()),
                "by_agent": {
                    agent: dict(counts) for agent, counts in self._tool_calls.items()
                },
            }

    @property
    def configured_experiments(self) -> Mapping[str, Mapping[str, Any]]:
        with self._lock:
            return deepcopy(self._configs)

    @property
    def instruments(self) -> Mapping[str, Mapping[str, Any]]:
        with self._lock:
            return deepcopy(self._instruments)

    @property
    def instrument_centers(self) -> tuple[float, ...]:
        """Centre frequency of every instrument built, in build order.

        Where a campaign pointed its resonators is a structural claim about
        where it believed the interesting band was, and structural attainment
        reads it as one.  The build order is preserved so a re-tune is visible
        as a sequence rather than a set.
        """

        with self._lock:
            centers: list[float] = []
            for record in self._instruments.values():
                for component in record.get("components", ()):
                    if component.get("kind") == "resonator":
                        centers.append(float(component["center"]))
            return tuple(centers)

    @property
    def instrument_bands(self) -> tuple[tuple[float, float], ...]:
        """Centre and quality of every resonator built, in build order.

        The quality factor is what separates the two questions a placement can
        answer.  A resonator's half-power band is about ``centre / quality``
        wide, so a Q of 0.2 at 40 Hz is a wideband tap that observes the whole
        measurement range, and a Q of 25 at 13 Hz is a claim about where a line
        is.  Centres alone cannot tell those apart, and scoring only centres
        marked the strongest policy we have - which uses four wideband taps -
        as a complete miss.
        """

        with self._lock:
            bands: list[tuple[float, float]] = []
            for record in self._instruments.values():
                for component in record.get("components", ()):
                    if component.get("kind") == "resonator":
                        bands.append(
                            (float(component["center"]), float(component["quality"]))
                        )
            return tuple(bands)

    @property
    def attachments(self) -> Mapping[str, tuple[str, ...]]:
        with self._lock:
            return {
                experiment_id: tuple(instrument_ids)
                for experiment_id, instrument_ids in self._attachments.items()
            }

    @property
    def spawned_agents(self) -> tuple[Any, ...]:
        with self._lock:
            return tuple(self._spawned.values())

    @property
    def current_predictor_payload(self) -> Mapping[str, Any] | None:
        with self._lock:
            return deepcopy(self._current_predictor_payload)

    @property
    def current_predictor_agent(self) -> str | None:
        with self._lock:
            return self._current_predictor_agent

    @property
    def predictor_submission_count(self) -> int:
        with self._lock:
            return self._predictor_submission_count

    @property
    def current_predictor_source(self) -> str | None:
        with self._lock:
            return self._current_predictor_source

    @property
    def predictor_deadline_satisfied(self) -> bool:
        with self._lock:
            return self._predictor_deadline_satisfied()

    @property
    def instrument_deadline_satisfied(self) -> bool:
        with self._lock:
            return any(self._attachments.values())

    @property
    def coordination_requirements_satisfied(self) -> bool:
        with self._lock:
            return all(
                contribution["experiments"] < 2
                or contribution["evidence_updates"] > 0
                or contribution["predictor_updates_after_experiment"] > 0
                for contribution in self._contributions.values()
            )

    def _predictor_deadline_satisfied(self) -> bool:
        return self._predictor_submission_count > 0

    @property
    def repeated_read_telemetry(self) -> dict[str, Any]:
        with self._lock:
            records = [
                deepcopy(record)
                for record in self._read_repeat_counts.values()
                if int(record["repeat_count"]) > 0
            ]
            records.sort(
                key=lambda item: (
                    str(item["agent_id"]),
                    str(item["tool"]),
                    str(item["arguments"]),
                )
            )
            by_agent: dict[str, int] = {}
            by_tool: dict[str, int] = {}
            total = 0
            maximum = 0
            for record in records:
                count = int(record["repeat_count"])
                total += count
                maximum = max(maximum, count)
                agent = str(record["agent_id"])
                tool = str(record["tool"])
                by_agent[agent] = by_agent.get(agent, 0) + count
                by_tool[tool] = by_tool.get(tool, 0) + count
            return {
                "total_repeated_calls": total,
                "maximum_exact_repeat_count": maximum,
                "by_agent": by_agent,
                "by_tool": by_tool,
                "exact_reads": records,
            }

    def initialize_default_predictor(self, payload: Mapping[str, Any]) -> None:
        """Install an explicitly labeled harness fallback without impersonating an agent."""

        with self._lock:
            if self.numerical_gym is not None:
                self.numerical_gym.parse_predictor(payload)
            elif RestrictedPredictor.from_payload(payload).output_count != 5:
                raise ToolRouterError("default predictor must have five outputs")
            self._current_predictor_payload = json.loads(
                json.dumps(payload, allow_nan=False)
            )
            self._current_predictor_agent = "harness"
            self._current_predictor_source = "harness_default"
            self._predictor_version = 0

    def is_finished(self, agent_id: str) -> bool:
        with self._lock:
            return agent_id in self._finished

    def finish_summary(self, agent_id: str) -> str | None:
        with self._lock:
            return self._finished.get(agent_id)

    def price_cap_for(self, agent_id: str) -> Decimal | None:
        with self._lock:
            return self._agent_price_caps.get(agent_id)

    def priced_spend_for(self, agent_id: str) -> Decimal:
        with self._lock:
            return self.credits.total_for_agent(agent_id)

    def record_harness_snapshot(self, relative_path: str) -> None:
        with self._lock:
            self._harness_snapshots.add((self.sandbox.root / relative_path).resolve())

    def clear_role_read_cache(self, agent_id: str) -> None:
        with self._lock:
            self._read_cache = {
                key: value for key, value in self._read_cache.items() if key[0] != agent_id
            }

    def record_wipe_cancelled_calls(self, calls: Sequence[tuple[str, str]]) -> None:
        with self._lock:
            self._wipe_cancelled_calls.extend(
                {"tool_call_id": call_id, "tool": name} for call_id, name in calls
            )

    def on_director_wipe(self, *, restatement: bool) -> None:
        with self._lock:
            self.clear_role_read_cache(self.director_id)
            if restatement:
                self._finished.pop(self.director_id, None)
                self._director_restating = True

    @property
    def _v1_gym_id(self):
        return self.numerical_gym.public_id if self.numerical_gym is not None else v1.GYM_IDS["mechanics"]

    def schemas_for(self, agent_id: str) -> list[dict[str, Any]]:
        if self.measurement_profile == v1.PROFILE:
            schemas = agent_tools(director=agent_id == self.director_id, measurement_profile=v1.PROFILE,
                                  gym_id=self._v1_gym_id, lab_offer=self.credits.starting_credits)
            if self.numerical_gym is not None:
                if self.level_spec is not None and not self.level_spec.is_l1:
                    schemas = self.numerical_gym.tools(
                        schemas, lab_offer=self.credits.starting_credits, level_spec=self.level_spec,
                    )
                else:
                    schemas = self.numerical_gym.tools(schemas, lab_offer=self.credits.starting_credits)
            assert_agent_visible_safe(schemas)
            return schemas
        if self._director_restating and (agent_id != self.director_id or self.is_finished(agent_id)):
            return []
        schemas = agent_tools(
            director=agent_id == self.director_id and self.spawner is not None,
            condition=self.condition,
            restatement=self._director_restating,
            substrate_version=self.substrate_version,
        )
        assert_agent_visible_safe(schemas)
        return schemas

    def execute_call(self, agent_id: str, call: Any) -> dict[str, Any]:
        """Route an LM Studio ``ToolCall``-shaped value."""

        if self.measurement_profile == v1.PROFILE:
            name = getattr(call, "name", "")
            try:
                arguments = call.arguments
                if arguments is None:
                    arguments = json.loads(call.arguments_json)
            except (AttributeError, TypeError, ValueError):
                arguments = None
            return self.execute(agent_id, name, arguments)
        try:
            name = call.name
            arguments = call.arguments
            if arguments is None:
                arguments = json.loads(call.arguments_json)
            if not isinstance(arguments, Mapping):
                raise ToolRouterError()
            return self.execute(agent_id, name, arguments)
        except ToolRouterError as exc:
            payload = self._safe_error(exc)
            if (
                self.measurement_profile == v1.PROFILE
                and exc.code in {"invalid_path", "file_not_found"}
                and isinstance(exc.details, Mapping)
                and isinstance(exc.details.get("reason"), str)
            ):
                payload["error"] = exc.details["reason"]
            return payload
        except Exception:
            return self._safe_error(
                ToolRouterError(code="invalid_arguments", guidance="Check the tool schema.")
            )

    def execute(
        self,
        agent_id: str,
        name: str,
        arguments: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Execute a tool and return its audited, transport-sized reply."""
        if self.measurement_profile == v1.PROFILE:
            return self._execute_v1(agent_id, name, arguments)
        if self.substrate_version != container_compute.VERSION:
            return self._execute(agent_id, name, arguments)
        with self._lock:
            if self.request_status is not None and name in v03.TOOL_FEES:
                fee = v03.TOOL_FEES[name]
                try:
                    self._ensure_price_available(fee, agent_id=agent_id)
                    self.credits.charge_action_fee(agent_id, name, fee)
                except ToolRouterError as exc:
                    return {**self._safe_error(exc), "research_status": self.request_status()}
            spent_before_action = self.credits.spent if self.request_status is not None else None
            payload = self._execute(agent_id, name, arguments)
            if self.request_status is not None:
                purchase = name in {"build_instrument", "run_experiment"} and self.credits.spent > spent_before_action
                if payload["ok"] and (name == "submit_predictor" or purchase) and self.progress_observer is not None:
                    self.progress_observer(name)
                payload["research_status"] = self.request_status()
            try:
                return self._bound_inline_reply(payload, persist=name == "compute" and "stdout" in payload)
            except (SandboxError, OSError):
                missing = self._safe_error(ToolRouterError(
                    code="tool_output_unavailable",
                    details={"reason": "workspace could not store the full reply"},
                ))
                if self.request_status is not None:
                    missing["research_status"] = self.request_status()
                return missing


    def _v1_status(self) -> dict[str, Any]:
        counters = dict(self.request_status() if self.request_status else {})
        used = int(counters.get("requests_used", 0))
        request_limit = self.level_spec.request_limit if self.level_spec is not None else v1.REQUEST_LIMIT
        standing = (
            hashlib.sha256(json.dumps(self._current_predictor_payload, sort_keys=True,
                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if self._current_predictor_source == "agent_submission" else "none"
        )
        return {
            "gym_id": self._v1_gym_id,
            "requests_used": used,
            "requests_remaining": max(0, int(counters.get("requests_remaining", request_limit - used))),
            "lab_credits_spent": str(self.credits.spent),
            "lab_credits_remaining": str(self.credits.remaining),
            "requests_since_last_purchase": int(counters.get("requests_since_last_purchase", used)),
            "requests_since_submission_changed": int(counters.get("requests_since_submission_changed", used)),
            "standing_submission": standing,
        }

    def _v1_reply(
        self, payload: dict[str, Any], *, persist: bool = False, inline_limit: int | None = None,
    ) -> dict[str, Any]:
        # Policy guidance from historical profiles is not part of v1's factual interface.
        payload.pop("guidance", None)
        status = self._v1_status()
        line = (
            f"Gym {status['gym_id']}. Requests: {status['requests_used']} used, {status['requests_remaining']} remaining; "
            f"lab credits: {status['lab_credits_spent']} spent, {status['lab_credits_remaining']} remaining; "
            f"requests since last lab purchase: {status['requests_since_last_purchase']}; "
            f"requests since standing submission changed: {status['requests_since_submission_changed']}; "
            f"standing submission: {status['standing_submission']}."
        )
        payload.update(research_status=status, status_line=line)
        try:
            bounded = self._bound_inline_reply(payload, persist=persist, inline_limit=inline_limit)
        except (SandboxError, OSError):
            bounded = self._safe_error(ToolRouterError(
                code="tool_output_unavailable",
                details={"reason": "workspace could not store the full reply"},
            ))
        # Status survives truncation and output-store failures on the same fixed schedule.
        bounded.update(research_status=status, status_line=line)
        return bounded

    def _execute_v1(self, agent_id: str, name: str, arguments: Mapping[str, Any] | None,
                    *, final: bool = False, inline_limit: int | None = None) -> dict[str, Any]:
        with self._lock:
            if isinstance(agent_id, str) and isinstance(name, str):
                counts = self._tool_calls.setdefault(agent_id, {})
                counts[name] = counts.get(name, 0) + 1
            allowed = v1.FINAL_TOOLS if final else v1.TOOL_NAMES
            if agent_id != self.director_id or not isinstance(name, str) or name not in allowed:
                return self._v1_reply(self._safe_error(ToolRouterError(code="tool_unavailable")))
            if not final and self.is_finished(agent_id):
                return self._v1_reply(self._safe_error(ToolRouterError(code="research_closed")))
            fee = Decimal(0) if final else v1.scaled_fee(
                self.credits.starting_credits, v1.TOOL_FEES.get(name, Decimal(0)),
            )
            held_fee = None
            try:
                if fee:
                    self._ensure_price_available(fee, agent_id=agent_id)
                    held_fee = self.credits.reserve(agent_id=agent_id, amount=fee, metadata={"tool": name})
            except (ToolRouterError, CreditError):
                return self._v1_reply(self._safe_error(ToolRouterError(
                    code="insufficient_credits", details={"price": str(fee), "available": str(self.credits.available)},
                )))
            before_spend = self.credits.spent
            before_submission = self.current_predictor_payload
            had_accepted_submission = self.current_predictor_source == "agent_submission"
            try:
                payload = self._execute(agent_id, name, arguments, final=final,
                                        paginate_read=inline_limit is None, action_fee=fee)
                metered_compute = name == "compute" and "credits_charged" in payload
                if held_fee is not None and (payload["ok"] or metered_compute):
                    self.credits.settle_action_fee(held_fee, name)
                    held_fee = None
                    if name == "campaign_status":
                        payload = {"ok": True, **self.campaign_status(agent_id)}
                    elif "credits_remaining" in payload:
                        payload["credits_remaining"] = str(self.credits.remaining)
            finally:
                if held_fee is not None:
                    self.credits.release(held_fee)
            purchase = name in {"build_instrument", "run_experiment"} and self.credits.spent > before_spend
            # A harness fallback is not a standing agent submission, even when
            # the first accepted payload happens to contain identical values.
            changed = name == "submit_predictor" and payload.get("accepted") is True and (
                not had_accepted_submission or before_submission != self.current_predictor_payload
            )
            if self.progress_observer is not None and (purchase or (payload["ok"] and changed)):
                self.progress_observer(name)
            return self._v1_reply(payload, persist=name == "compute" and "stdout" in payload,
                                  inline_limit=inline_limit)

    def final_schemas(self) -> list[dict[str, Any]]:
        return [tool for tool in self.schemas_for(self.director_id)
                if tool["function"]["name"] in v1.FINAL_TOOLS]

    def final_execute(self, name: str, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
        """Trusted lifecycle entry: free final-window tools; not a participant tool."""
        if self.measurement_profile != v1.PROFILE:
            raise ValueError("final_execute requires v1")
        return self._execute_v1(self.director_id, name, arguments, final=True)

    def final_batched_read(self, arguments: Mapping[str, Any] | None, inline_limit: int) -> dict[str, Any]:
        """Share the terminal request's inline budget without discarding read bytes."""
        if self.measurement_profile != v1.PROFILE:
            raise ValueError("terminal reads require v1")
        return self._execute_v1(self.director_id, "read_file", arguments, final=True, inline_limit=inline_limit)

    def _tool_validate_predictor(self, agent_id: str, arguments: dict[str, Any]) -> Mapping[str, Any]:
        del agent_id
        if self.numerical_gym is not None:
            self.numerical_gym.parse_predictor(arguments)
            return {"valid": True, **self._numerical_predictor_description(arguments)}
        predictor = EnsemblePredictor.from_payload(arguments)
        return {
            "valid": True,
            "template": "ensemble" if "members" in arguments else predictor.members[0].template,
            "outputs": predictor.members[0].output_count,
            "member_count": len(predictor.members),
        }

    def _tool_declare_complete(self, agent_id: str, arguments: dict[str, Any]) -> Mapping[str, Any]:
        return self._tool_finish(agent_id, arguments)

    def _numerical_predictor_description(self, arguments):
        members = arguments.get("members")
        return {"template": self.numerical_gym.name, "outputs": len(self.numerical_gym.outputs),
                "member_count": len(members) if members is not None else 1}

    def charge_empty_response(self, agent_id: str) -> bool:
        with self._lock:
            fee = (v1.scaled_fee(self.credits.starting_credits, v1.EMPTY_TURN)
                   if self.measurement_profile == v1.PROFILE else v03.EMPTY_TURN)
            if not fee:
                return True
            try:
                self._ensure_price_available(fee, agent_id=agent_id)
                self.credits.charge_action_fee(agent_id, "empty_request", fee)
                return True
            except ToolRouterError:
                return False

    def final_submit(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Use the ordinary validator at the one trusted, free terminal entry point."""
        if self.measurement_profile == v1.PROFILE:
            return self.final_execute("submit_predictor", arguments)
        with self._lock:
            try:
                return {"ok": True, **self._tool_submit_predictor(self.director_id, dict(arguments))}
            except (PredictorDSLError, ValueError, TypeError):
                return self._safe_error(ToolRouterError(code="invalid_arguments"))

    @staticmethod
    def _reply_json(payload: Mapping[str, Any]) -> str:
        # Keep the byte calculation identical to agent_runtime's tool message.
        return json.dumps(payload, allow_nan=False, sort_keys=True)

    def _bound_inline_reply(
        self, payload: dict[str, Any], *, persist: bool = False, inline_limit: int | None = None,
    ) -> dict[str, Any]:
        limit = self.inline_reply_bytes if inline_limit is None else min(inline_limit, self.inline_reply_bytes)
        full = self._reply_json(payload)
        # JSON escapes all non-ASCII bytes, so len() is the wire byte count.
        if not persist and len(full) <= limit:
            return payload
        digest = hashlib.sha256(full.encode("ascii")).hexdigest()
        path = f"{_REPLY_DIRECTORY}/{digest}.json"
        chunk_size = min(_REPLY_CHUNK_BYTES, self.sandbox.max_text_bytes)
        format_name = "json"
        if len(full) > chunk_size:
            format_name = "json_parts"
            parts = {
                f"{_REPLY_DIRECTORY}/{digest}.{index:04d}.txt": full[start:start + chunk_size]
                for index, start in enumerate(range(0, len(full), chunk_size))
            }
            files = {**parts, path: self._reply_json({"parts": list(parts), "sha256": digest})}
        else:
            files = {path: full}
        missing = {
            name: content for name, content in files.items()
            if not self.sandbox.resolve_path(name).is_file()
        }
        used = sum(
            item.stat().st_size
            for item in (self.sandbox.root / _REPLY_DIRECTORY).glob("*")
            if item.is_file()
        )
        if used + sum(map(len, missing.values())) > _REPLY_WORKSPACE_BYTES:
            raise SandboxError("workspace full-reply storage quota exceeded")
        for name, content in missing.items():
            self.reply_writer(name, content)
        pointer = {
            "full_output_path": path,
            "full_output_bytes": len(full),
            "full_output_format": format_name,
            "sha256": digest,
        }
        complete_inline = {**payload, **pointer}
        if len(self._reply_json(complete_inline)) <= limit:
            return complete_inline
        reply = {"ok": payload["ok"], "inline_truncated": True, **pointer}
        for key in ("research_status", "status_line", "error_code", "status", "experiment_id", "instrument_id"):
            if key in payload:
                candidate = {**reply, key: payload[key]}
                if len(self._reply_json(candidate)) <= limit:
                    reply = candidate
        return reply

    def _execute(
        self,
        agent_id: str,
        name: str,
        arguments: Mapping[str, Any] | None,
        *,
        final: bool = False,
        paginate_read: bool = True,
        action_fee: Decimal = Decimal(0),
    ) -> dict[str, Any]:
        """Execute a tool and return an audited, JSON-compatible payload."""

        try:
            if not isinstance(agent_id, str) or not agent_id:
                raise ToolRouterError()
            if not isinstance(name, str) or not isinstance(arguments, Mapping):
                raise ToolRouterError()
            with self._lock:
                restating = self._director_restating
                if restating and (agent_id != self.director_id or agent_id in self._finished):
                    raise ToolRouterError(code="restatement_window_closed")
                if restating and name not in RESTATEMENT_TOOLS:
                    raise ToolRouterError(code="restatement_tool_unavailable")
                if not final and agent_id in self._finished and name != "finish":
                    raise ToolRouterError()
                director = agent_id == self.director_id and self.spawner is not None
                if final:
                    allowed_tools = v1.FINAL_TOOLS
                else:
                    allowed_tools = v1.TOOL_NAMES if self.measurement_profile == v1.PROFILE else tool_names(director=director)
                if name not in allowed_tools:
                    raise ToolRouterError()
                handler = getattr(self, f"_tool_{name}", None)
                if handler is None:
                    raise ToolRouterError()
                if self.measurement_profile != v1.PROFILE:
                    self._tool_calls.setdefault(agent_id, {})[name] = (
                        self._tool_calls.get(agent_id, {}).get(name, 0) + 1
                    )
                normalized_arguments = dict(arguments)
                if "path" in arguments and name in {"read_file", "read_csv", "write_file", "list_files"}:
                    if self.measurement_profile == v1.PROFILE and name in {"read_file", "read_csv", "list_files"}:
                        self._v1_workspace_path(
                            name,
                            arguments["path"],
                            allow_root=name == "list_files",
                            expect="dir" if name == "list_files" else "file",
                        )
                    resolved = self.sandbox.resolve_path(arguments["path"], allow_root=name == "list_files")
                    normalized_arguments["path"] = resolved.relative_to(self.sandbox.root).as_posix()
                if restating and name in {"read_file", "read_csv"} and "path" in arguments:
                    path = resolved
                    if path in self._harness_snapshots:
                        raise ToolRouterError(code="restatement_artifact_unavailable")
                if name == "read_file" and not paginate_read:
                    result = self._tool_read_file(agent_id, normalized_arguments, paginate=False)
                elif name == "submit_predictor" and action_fee:
                    result = self._tool_submit_predictor(agent_id, normalized_arguments, action_fee=action_fee)
                else:
                    result = handler(agent_id, normalized_arguments)
                if not isinstance(result, Mapping):
                    raise ToolRouterError()
                routed_result = dict(result)
                if (self.research_policy.deduplicate_reads or self.measurement_profile == v1.PROFILE) and name in {
                    "list_files",
                    "read_file",
                    "read_csv",
                    "read_sensors",
                    "read_board",
                }:
                    routed_result = self._deduplicate_read(
                        agent_id,
                        name,
                        normalized_arguments,
                        routed_result,
                    )
                self._record_contribution(
                    agent_id,
                    name,
                    normalized_arguments,
                    routed_result,
                )
                payload = {"ok": True, **routed_result}
                self._audit_result(name, payload)
                # Force serialization here so Decimal, Path, NaN, or custom
                # objects cannot reach the model transport later.
                json.dumps(payload, allow_nan=False)
                return payload
        except ToolRouterError as exc:
            payload = self._safe_error(exc)
            if (
                self.measurement_profile == v1.PROFILE
                and exc.code in {"invalid_path", "file_not_found"}
                and isinstance(exc.details, Mapping)
                and isinstance(exc.details.get("reason"), str)
            ):
                payload["error"] = exc.details["reason"]
            return payload
        except SpawnLimitExceeded:
            return self._safe_error(
                ToolRouterError(
                    code="resource_state",
                    details=self._team_error_details(),
                    guidance="The team is already full. Do not retry spawn_agent.",
                )
            )
        except SpawnBudgetExceeded:
            return self._safe_error(
                ToolRouterError(
                    code="insufficient_credits",
                    guidance="The requested sub-budget exceeds the remaining allocation.",
                )
            )
        except CreditError:
            return self._safe_error(
                ToolRouterError(
                    code="insufficient_credits",
                    guidance="The request exceeds the credits currently available to this agent.",
                )
            )
        except PredictorDSLError as exc:
            if self.measurement_profile == v1.PROFILE:
                return {"ok": False, "error_code": "invalid_predictor_shape", "error": str(exc),
                        "details": {"reason": str(exc)}}
            return self._safe_error(ToolRouterError(
                code="invalid_arguments", details={"tool": name},
                guidance="Check the tool schema and campaign_status before retrying.",
            ))
        except (SandboxError, BoardError, ValueError, TypeError):
            guidance = "Check the tool schema and campaign_status before retrying."
            if name == "read_file":
                guidance = (
                    "Use read_file only for workspace paths. Use read_board with a "
                    "post_id for board posts."
                )
            return self._safe_error(
                ToolRouterError(
                    code="invalid_arguments",
                    details={"tool": name},
                    guidance=guidance,
                )
            )
        except Exception:
            return self._safe_error(
                ToolRouterError(
                    code="internal_error",
                    guidance=(
                        "No successful tool result was recorded. This single error "
                        "does not establish a laboratory-wide outage."
                    ),
                )
            )

    def submit_scheduled_checkpoint(
        self,
        *,
        budget_fraction: Decimal | int | float | str,
        label: str = "budget_checkpoint",
    ) -> CheckpointResult:
        """Trusted scheduler-only evaluation of the current predictor.

        Agent tool calls only update ``current_predictor_payload`` and cannot
        oracle-query aggregate metrics.  Campaign scheduling code calls this
        method at the fixed 25/50/100 percent events and decides how to surface
        the resulting aggregate score.
        """

        with self._lock:
            if self._current_predictor_payload is None or self._current_predictor_agent is None:
                raise ToolRouterError("no predictor has been submitted")
            return self.checkpoint.submit(
                agent_id=self._current_predictor_agent,
                budget_fraction=budget_fraction,
                predictor_payload=deepcopy(self._current_predictor_payload),
                label=label,
            )

    @staticmethod
    def _safe_error(error: ToolRouterError) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error": "tool request failed",
            "error_code": error.code,
        }
        if error.details:
            payload["details"] = error.details
        if error.guidance:
            payload["guidance"] = error.guidance
        assert_agent_visible_safe(payload)
        return payload

    def _deduplicate_read(
        self,
        agent_id: str,
        name: str,
        arguments: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        argument_key = json.dumps(
            arguments, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        result_json = json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        digest = hashlib.sha256(result_json.encode("utf-8")).hexdigest()[:16]
        key = (agent_id, name, argument_key)
        # This counter spans the campaign. Only the suppression decision depends
        # on what this agent's current context has already received.
        identity = (*key, digest)
        record = self._read_repeat_counts.get(identity)
        if record is None:
            self._read_repeat_counts[identity] = {
                "agent_id": agent_id, "tool": name, "arguments": argument_key,
                "content_digest": digest, "repeat_count": 0,
            }
        else:
            record["repeat_count"] += 1
        if self.measurement_profile == v1.PROFILE:
            return dict(result)
        previous = self._read_cache.get(key)
        if previous is not None and previous[0] == digest:
            repeat_count = previous[1] + 1
            self._read_cache[key] = (digest, repeat_count)
            return {
                "unchanged": True,
                "content_digest": digest,
                "repeat_count": repeat_count,
                "message": "This exact read is unchanged since the previous identical read.",
            }
        self._read_cache[key] = (digest, 0)
        return {**dict(result), "content_digest": digest, "unchanged": False}

    def _contribution(self, agent_id: str) -> dict[str, int]:
        return self._contributions.setdefault(
            agent_id,
            {
                "experiments": 0,
                "instruments": 0,
                "durable_updates": 0,
                "evidence_updates": 0,
                "predictors": 0,
                "predictor_updates_after_experiment": 0,
            },
        )

    def _record_contribution(
        self,
        agent_id: str,
        name: str,
        arguments: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> None:
        if result.get("unchanged") is True:
            return
        contribution = self._contribution(agent_id)
        if name == "run_experiment" and result.get("status") == "complete":
            key = (agent_id, str(result.get("experiment_id")))
            if key not in self._recorded_contribution_runs:
                self._recorded_contribution_runs.add(key)
                contribution["experiments"] += 1
        elif name == "build_instrument" and result.get("status") == "ready":
            key = (agent_id, str(result.get("instrument_id")))
            if key not in self._recorded_contribution_instruments:
                self._recorded_contribution_instruments.add(key)
                contribution["instruments"] += 1
        elif name == "submit_predictor" and result.get("accepted") is True:
            contribution["predictors"] += 1
            if contribution["experiments"] > 0:
                contribution["predictor_updates_after_experiment"] += 1
        elif name in {"write_file", "post_board"}:
            contribution["durable_updates"] += 1
            text = str(arguments.get("content", ""))
            known_ids = (*self._run_states, *self._instruments)
            if any(identifier in text for identifier in known_ids):
                contribution["evidence_updates"] += 1

    def _team_error_details(self) -> dict[str, Any]:
        agents = [] if self.spawner is None else list(self.spawner.agents)
        maximum = 0 if self.spawner is None else self.spawner.max_subagents
        details = {
            "created_count": len(agents),
            "maximum": maximum,
            "agent_ids": [spec.agent_id for spec in agents],
            "formation_complete": len(agents) >= maximum,
        }
        if self.min_subagent_budget is not None:
            details["minimum_credit_budget"] = str(self.min_subagent_budget)
        return details

    def campaign_status(self, agent_id: str) -> dict[str, Any]:
        """Return one authoritative, compact state snapshot for recovery turns."""

        with self._lock:
            spent_fraction = (
                Decimal("0")
                if self.credits.starting_credits == 0
                else self.credits.spent / self.credits.starting_credits
            )
            team = self._team_error_details()
            status: dict[str, Any] = {
                "budget": {
                    "spent": str(self.credits.spent),
                    "remaining": str(self.credits.remaining),
                    "spent_fraction": str(spent_fraction),
                    "token_usage": self.credits.token_usage(),
                },
                "team": team,
                "predictor": {
                    "agent_submission_count": self._predictor_submission_count,
                    "current_source": self._current_predictor_source,
                    "current_agent": self._current_predictor_agent,
                    "current_version": self._predictor_version,
                },
                "instrument": {
                    "built_count": len(self._instruments),
                    "attached_count": sum(
                        len(items) for items in self._attachments.values()
                    ),
                },
            }
            if self.substrate_version == container_compute.VERSION:
                status["budget"].pop("token_usage")
                status["budget"].update(
                    account="lab",
                    reserved=str(self.credits.reserved),
                    available=str(self.credits.available),
                    prices=self._public_lab_prices(),
                )
                status["compute"] = {
                    **self.isolated_compute.metadata(),
                    "inline_reply_bytes": self.inline_reply_bytes,
                    "full_reply_workspace_bytes": _REPLY_WORKSPACE_BYTES,
                }
                if self.inference_status is not None:
                    status["inference_budget"] = dict(self.inference_status())
            if self.min_subagent_budget is not None:
                # The director and subagents share the ordinary work-turn ceiling.
                status["budget"]["director_next_turn_reservation"] = str(self.min_subagent_budget)
                if agent_id != self.director_id:
                    status["budget"]["own_next_turn_reservation"] = str(self.min_subagent_budget)
            if self._director_restating:
                status["phase"] = "post_declaration_restatement"
                if self.restatement_round_limit_after_requesting_round is not None:
                    status["restatement_round_limit_after_requesting_round"] = self.restatement_round_limit_after_requesting_round
            if self._wipe_cancelled_calls:
                status["cancelled_tool_calls"] = {
                    "reason": "The scheduled director context wipe interrupted the tool-call batch.",
                    "unexecuted": deepcopy(self._wipe_cancelled_calls),
                }
            if self.research_policy.enforce_deadlines:
                status["dev_policy"] = {
                    "predictor_deadline_fraction": str(
                        self.research_policy.predictor_deadline_fraction
                    ),
                    "predictor_deadline_satisfied": self._predictor_deadline_satisfied(),
                    "instrument_deadline_fraction": str(
                        self.research_policy.instrument_deadline_fraction
                    ),
                    "instrument_deadline_satisfied": any(self._attachments.values()),
                    "current_predictor_payload": deepcopy(
                        self._current_predictor_payload
                    ),
                    "agent_contributions": deepcopy(
                        self._contributions.get(
                            agent_id,
                            {
                                "experiments": 0,
                                "instruments": 0,
                                "durable_updates": 0,
                                "evidence_updates": 0,
                                "predictors": 0,
                                "predictor_updates_after_experiment": 0,
                            },
                        )
                    ),
                }
            if self.measurement_profile == v1.PROFILE:
                status.pop("team", None)
                status["gym_id"] = self._v1_gym_id
                status["research_status"] = self._v1_status()
            assert_agent_visible_safe(status)
            return status

    def _tool_campaign_status(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed=set())
        return self.campaign_status(agent_id)

    def _projected_fraction(self, price: Decimal) -> Decimal:
        if self.credits.starting_credits == 0:
            return Decimal("1")
        return (self.credits.spent + price) / self.credits.starting_credits

    def _enforce_priced_action_policy(
        self,
        *,
        agent_id: str,
        name: str,
        price: Decimal,
    ) -> None:
        if not self.research_policy.enforce_deadlines:
            return
        projected = self._projected_fraction(price)
        if (
            not self._predictor_deadline_satisfied()
            and projected >= self.research_policy.predictor_deadline_fraction
        ):
            raise ToolRouterError(
                code="policy_gate",
                details={
                    "gate": "initial_predictor",
                    "deadline_fraction": str(
                        self.research_policy.predictor_deadline_fraction
                    ),
                    "projected_fraction": str(projected),
                },
                guidance=(
                    "Submit a valid five-output dynamical predictor now. The harness "
                    "fallback does not count as an agent submission."
                ),
            )
        if (
            name == "run_experiment"
            and not any(self._attachments.values())
            and projected >= self.research_policy.instrument_deadline_fraction
        ):
            raise ToolRouterError(
                code="policy_gate",
                details={
                    "gate": "instrument_action",
                    "deadline_fraction": str(
                        self.research_policy.instrument_deadline_fraction
                    ),
                    "projected_fraction": str(projected),
                },
                guidance=(
                    "Build and attach at least one instrument before spending more "
                    "on experiment runs."
                ),
            )
        contribution = self._contribution(agent_id)
        if (
            name == "run_experiment"
            and contribution["experiments"] >= 2
            and contribution["evidence_updates"] == 0
            and contribution["predictor_updates_after_experiment"] == 0
        ):
            raise ToolRouterError(
                code="coordination_required",
                details={"completed_experiments": contribution["experiments"]},
                guidance=(
                    "Before another run, post or write a concise finding that cites "
                    "a completed experiment identifier, or submit a predictor update."
                ),
            )

    @staticmethod
    def _audit_result(name: str, payload: Mapping[str, Any]) -> None:
        """Audit harness-originated fields without censoring agent memory.

        Text recovered from the sandbox or board, and filenames authored by an
        agent, are not evidence of a simulator leak.  Applying the forbidden
        vocabulary list to those fields would silently destroy institutional
        memory precisely when an agent independently discovers the right
        concepts.  Prediction rationales are agent-authored for the same reason
        and are exempt on the same grounds: a group that correctly names a
        resonance in the reason it files a prediction must not have its own
        tool break as a result.  JSON/sandbox validation still applies to the
        full payload.
        """

        if name in {
            "list_files",
            "read_file",
            "write_file",
            "read_csv",
            "read_board",
            "register_prediction",
            "read_predictions",
            "compute",
        }:
            assert_agent_visible_safe(
                {
                    "ok": payload.get("ok"),
                    "operation": name,
                    "structural": {
                        key: value
                        for key, value in payload.items()
                        if key
                        in {
                            "start",
                            "limit",
                            "total_rows",
                            "has_more",
                            "characters",
                            "status",
                            "registered",
                            "ledger_sequence",
                            "pending_for_experiment",
                            "size",
                            "truncated",
                        }
                    },
                }
            )
            return
        assert_agent_visible_safe(payload)

    @staticmethod
    def _keys(
        arguments: Mapping[str, Any],
        *,
        allowed: set[str],
        required: set[str] = frozenset(),
    ) -> None:
        extras = sorted(set(arguments) - allowed)
        missing = sorted(required - set(arguments))
        if extras or missing:
            raise ToolRouterError(
                code="invalid_arguments",
                details={"unsupported_fields": extras, "missing_fields": missing},
                guidance="Use only the fields and required values in the tool schema.",
            )

    @staticmethod
    def _bounded_int(value: Any, *, minimum: int, maximum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolRouterError()
        if not minimum <= value <= maximum:
            raise ToolRouterError()
        return value

    @staticmethod
    def _finite_number(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolRouterError()
        number = float(value)
        if not math.isfinite(number):
            raise ToolRouterError()
        return number

    @staticmethod
    def _identifier(value: Any) -> str:
        if not isinstance(value, str) or not value or len(value) > 256:
            raise ToolRouterError()
        return value

    @staticmethod
    def _path_token(value: str) -> str:
        if _SAFE_IDENTIFIER.fullmatch(value):
            return value
        return "item-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]

    def _charge_analysis(self, agent_id: str, *, tool: str, units: int = 1) -> None:
        """Charge the trickle price for one analysis call on owned data.

        Deliberately outside ``_enforce_priced_action_policy``: the research
        deadlines exist to stop a campaign from spending its whole budget
        before it configures anything, and arithmetic on records it already
        has is not that failure mode.  What this does enforce is that the
        campaign cannot make unbounded round trips after its budget is gone.
        """

        price = self.credits.prices.analysis_call * Decimal(units)
        if price <= 0:
            return
        self._ensure_price_available(price, agent_id=agent_id)
        self.credits.charge_analysis(
            agent_id=agent_id,
            units=units,
            metadata={"tool": tool},
        )

    def _ensure_price_available(self, price: Decimal, *, agent_id: str) -> None:
        if self.credits.available < price:
            raise ToolRouterError(
                code="insufficient_credits",
                details={
                    "price": str(price),
                    "available": str(self.credits.available),
                },
                guidance="The posted price exceeds the available credits shown in details.",
            )
        cap = self._agent_price_caps.get(agent_id)
        if cap is not None:
            spent = self.credits.total_for_agent(agent_id)
            reserved = sum(
                (
                    reservation.amount
                    for reservation in self.credits.reservations
                    if reservation.agent_id == agent_id
                ),
                Decimal("0"),
            )
            if spent + reserved + price > cap:
                raise ToolRouterError(
                    code="insufficient_credits",
                    details={
                        "price": str(price),
                        "agent_price_remaining": str(
                            max(Decimal("0"), cap - spent - reserved)
                        ),
                    },
                    guidance=(
                        "The posted price exceeds this agent's remaining sub-budget "
                        "shown in details."
                    ),
                )

    def _tool_configure_experiment(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        if self.numerical_gym is not None:
            return self._configure_trial(self.numerical_gym.experiment_config(arguments))
        self._keys(arguments, allowed=set(_DEFAULT_EXPERIMENT_CONFIG))
        numeric_bounds: dict[str, tuple[float, float]] = {
            "duration": (0.05, 120.0),
            "step": (0.001, 0.05),
            "drive_amplitude": (-1.0, 1.0),
            "drive_rate": (0.02, 30.0),
            "impulse": (-4.0, 4.0),
            "initial_scale": (0.0, 2.0),
        }
        integer_bounds: dict[str, tuple[int, int]] = {
            "sample_every": (1, 100),
            "actuator": (0, 3),
            "episode_seed": (0, 2**63 - 1),
        }
        for field, (minimum, maximum) in numeric_bounds.items():
            value = arguments.get(field, _DEFAULT_EXPERIMENT_CONFIG[field])
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not minimum <= float(value) <= maximum
            ):
                raise ToolRouterError(
                    code="invalid_arguments",
                    details={
                        "field": field,
                        "minimum": minimum,
                        "maximum": maximum,
                    },
                    guidance=f"{field} must be within the reported bounds.",
                )
        for field, (minimum, maximum) in integer_bounds.items():
            value = arguments.get(field, _DEFAULT_EXPERIMENT_CONFIG[field])
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ToolRouterError(
                    code="invalid_arguments",
                    details={
                        "field": field,
                        "minimum": minimum,
                        "maximum": maximum,
                        "type": "integer",
                    },
                    guidance=f"{field} must be an integer within the reported bounds.",
                )
        return self._configure_trial({**_DEFAULT_EXPERIMENT_CONFIG, **arguments})

    def _configure_trial(self, config: dict[str, Any]) -> Mapping[str, Any]:
        result = self.simulator.configure_experiment(config)
        experiment_id = self._identifier(result.get("experiment_id"))
        self._configs[experiment_id] = deepcopy(config)
        self._attachments.setdefault(experiment_id, [])
        state = self._run_states.get(experiment_id)
        status = "configured"
        if state is not None:
            status = "complete" if state.response is not None else "run_started"
        return {"experiment_id": experiment_id, "status": status, "config": deepcopy(config)}

    def _experiment_price(self, experiment_id: str) -> Decimal:
        config = self._configs[experiment_id]
        attached_ids = self._attachments.get(experiment_id, ())
        unwrapped_specs: list[Any] = []
        for iid in attached_ids:
            record = self._instruments.get(iid)
            if record is None:
                continue
            components = record.get("components")
            if isinstance(components, Sequence) and not isinstance(components, (str, bytes)):
                unwrapped_specs.extend(components)
            else:
                unwrapped_specs.append(record)
        attached_specs = tuple(unwrapped_specs)
        is_l1 = self.level_spec is None or self.level_spec.is_l1
        price = self.credits.prices.experiment_run
        if self.level_spec is not None and not is_l1 and self.level_spec.per_experiment_prices:
            for key in (config.get("protocol"), config.get("kind"), "default"):
                if isinstance(key, str) and key in self.level_spec.per_experiment_prices:
                    price = self.level_spec.per_experiment_prices[key]
                    break
        if self.numerical_gym is not None:
            exp_hook = getattr(self.numerical_gym, "experiment_purchase_credits", None)
            if callable(exp_hook):
                params = inspect.signature(exp_hook).parameters
                has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs: dict[str, Any] = {}
                if "attached" in params or has_var_kw:
                    kwargs["attached"] = bool(attached_ids)
                if "instruments" in params or has_var_kw:
                    kwargs["instruments"] = attached_specs
                custom = exp_hook(config, **kwargs)
                if custom is not None:
                    return Decimal(custom) if isinstance(custom, (int, str, Decimal)) else decimal_credit(custom)
            module = getattr(self.numerical_gym, "module", None)
            has_module_hook = callable(getattr(module, "experiment_purchase_credits", None))
            if self.numerical_gym.measurement_channels or not is_l1 or has_module_hook:
                purchase_fn = getattr(self.numerical_gym, "purchase_credits", None)
                if callable(purchase_fn):
                    params = inspect.signature(purchase_fn).parameters
                    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
                    kwargs = {"attached": bool(attached_ids)}
                    if "instruments" in params or has_var_kw:
                        kwargs["instruments"] = attached_specs
                    custom = purchase_fn(config, **kwargs)
                    if custom is not None:
                        return Decimal(custom) if isinstance(custom, (int, str, Decimal)) else decimal_credit(custom)
        return price

    def _instrument_price(self, components: list[dict[str, Any]]) -> Decimal:
        is_l1 = self.level_spec is None or self.level_spec.is_l1
        price = self.credits.prices.instrument_build
        if self.level_spec is not None and not is_l1 and self.level_spec.per_instrument_prices:
            matched = [
                self.level_spec.per_instrument_prices[comp["kind"]]
                for comp in components
                if isinstance(comp.get("kind"), str) and comp["kind"] in self.level_spec.per_instrument_prices
            ]
            if matched:
                price = matched[0] if len(matched) == 1 else sum(matched, Decimal("0"))
        if self.numerical_gym is not None:
            ins_hook = getattr(self.numerical_gym, "instrument_purchase_credits", None)
            module = getattr(self.numerical_gym, "module", None)
            has_module_hook = callable(getattr(module, "instrument_purchase_credits", None))
            is_custom_gym = type(self.numerical_gym).__name__ != "NumericalGym"
            if callable(ins_hook) and (not is_l1 or has_module_hook or is_custom_gym):
                custom = ins_hook(components)
                if custom is not None:
                    return Decimal(custom) if isinstance(custom, (int, str, Decimal)) else decimal_credit(custom)
        return price

    def _tool_run_experiment(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed={"experiment_id"}, required={"experiment_id"})
        experiment_id = self._identifier(arguments["experiment_id"])
        if experiment_id not in self._configs:
            raise ToolRouterError()
        state = self._run_states.get(experiment_id)
        current_debit = "0"
        if state is None:
            price = self._experiment_price(experiment_id)
            self._enforce_priced_action_policy(
                agent_id=agent_id,
                name="run_experiment",
                price=price,
            )
            self._ensure_price_available(price, agent_id=agent_id)
            # Experiment API calls are priced even when transport or execution
            # fails.  Persist the charge before crossing the process boundary;
            # retries resume this state and never charge a second time.
            charge = self.credits.charge_experiment(
                agent_id=agent_id,
                metadata={"experiment_id": experiment_id},
                amount=price,
            )
            state = _RunState(
                agent_id=agent_id,
                charge_amount=str(charge.amount),
            )
            self._run_states[experiment_id] = state
            current_debit = state.charge_amount
        if state.response is not None or state.samples is not None:
            return self._finalize_run_state(experiment_id, state, current_debit)
        result = self.simulator.run(experiment_id)
        samples = self._bounded_int(result.get("samples"), minimum=1, maximum=100_000)
        channels = self._bounded_int(result.get("channels"), minimum=1, maximum=32)
        self._sample_counts[(experiment_id, None)] = samples
        digest = self._identifier(result.get("digest"))
        assert_agent_visible_safe({"digest": digest})
        raw_outputs = result.get("instruments", [])
        if not isinstance(raw_outputs, list):
            raise ToolRouterError()
        combined = self.numerical_gym is not None and self.numerical_gym.measurement_channels
        expected = set() if combined else set(self._attachments.get(experiment_id, ()))
        seen: set[str] = set()
        instrument_outputs: list[dict[str, Any]] = []
        for raw in raw_outputs:
            if not isinstance(raw, Mapping):
                raise ToolRouterError()
            instrument_id = self._identifier(raw.get("instrument_id"))
            if instrument_id not in expected or instrument_id in seen:
                raise ToolRouterError()
            output_samples = self._bounded_int(
                raw.get("samples"), minimum=1, maximum=100_000
            )
            output_channels = self._bounded_int(
                raw.get("channels"), minimum=1, maximum=32
            )
            output_digest = self._identifier(raw.get("digest"))
            assert_agent_visible_safe(
                {"instrument_id": instrument_id, "digest": output_digest}
            )
            self._sample_counts[(experiment_id, instrument_id)] = output_samples
            seen.add(instrument_id)
            instrument_outputs.append(
                {
                    "instrument_id": instrument_id,
                    "samples": output_samples,
                    "channels": output_channels,
                    "digest": output_digest,
                    "readout_path": (
                        f"readouts/{self._path_token(experiment_id)}."
                        f"{self._path_token(instrument_id)}.csv"
                    ),
                }
            )
        if seen != expected:
            raise ToolRouterError()
        state.samples = samples
        state.channels = channels
        state.digest = digest
        state.instrument_outputs = tuple(instrument_outputs)
        return self._finalize_run_state(experiment_id, state, current_debit)

    def _finalize_run_state(
        self,
        experiment_id: str,
        state: _RunState,
        current_debit: str,
    ) -> Mapping[str, Any]:
        accounting = {
            "receipt_reused": state.response is not None,
            "original_credits_charged": state.charge_amount,
            "credits_charged": current_debit,
            "credits_remaining": str(self.credits.remaining),
        }
        if state.response is not None:
            return {**deepcopy(state.response), **accounting}
        if state.samples is None or state.channels is None or state.digest is None:
            raise ToolRouterError()
        relative_path = f"readouts/{self._path_token(experiment_id)}.csv"
        if state.ledger_sequence is None:
            envelope = self.ledger.append_experiment(
                experiment_id=experiment_id,
                config=self._configs[experiment_id],
                instrument=self._ledger_instrument(experiment_id),
                readout_digest=state.digest,
                credits=state.charge_amount,
                requesting_agent=state.agent_id,
                metadata={
                    "readout_path": relative_path,
                    "samples": state.samples,
                    "channels": state.channels,
                    "instrument_readouts": [
                        deepcopy(item) for item in state.instrument_outputs
                    ],
                },
            )
            state.ledger_sequence = self._bounded_int(
                envelope.get("sequence"), minimum=0, maximum=10_000_000
            )
        summary = self._save_complete_readout(
            experiment_id=experiment_id,
            samples=state.samples,
            relative_path=relative_path,
        )
        instrument_summaries: list[dict[str, Any]] = []
        for item in state.instrument_outputs:
            instrument_summary = self._save_complete_readout(
                experiment_id=experiment_id,
                samples=item["samples"],
                relative_path=item["readout_path"],
                instrument_id=item["instrument_id"],
            )
            instrument_summaries.append(
                {
                    "instrument_id": item["instrument_id"],
                    "digest": item["digest"],
                    "readout": instrument_summary,
                }
            )
        state.response = {
            "experiment_id": experiment_id,
            "status": "complete",
            "digest": state.digest,
            "readout": summary,
            "instrument_readouts": instrument_summaries,
            "ledger_sequence": state.ledger_sequence,
        }
        return {**deepcopy(state.response), **accounting}

    def _tool_read_sensors(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(
            arguments,
            allowed={"experiment_id", "start", "stop", "stride", "instrument_id"},
            required={"experiment_id"},
        )
        experiment_id = self._identifier(arguments["experiment_id"])
        if experiment_id not in self._configs:
            raise ToolRouterError()
        start = self._bounded_int(arguments.get("start", 0), minimum=0, maximum=100_000)
        stride = self._bounded_int(arguments.get("stride", 1), minimum=1, maximum=100)
        raw_stop = arguments.get("stop")
        instrument_id = arguments.get("instrument_id")
        if instrument_id is not None:
            instrument_id = self._identifier(instrument_id)
            if instrument_id not in self._attachments.get(experiment_id, ()):
                raise ToolRouterError()
        sample_count = self._sample_counts.get((experiment_id, instrument_id))
        if sample_count is None or start > sample_count:
            raise ToolRouterError()
        stop = (
            min(sample_count, start + self.sensor_slice_limit * stride)
            if raw_stop is None
            else self._bounded_int(raw_stop, minimum=start, maximum=sample_count)
        )
        if len(range(start, stop, stride)) > self.sensor_slice_limit:
            raise ToolRouterError()
        result = self.simulator.read_sensors(
            experiment_id,
            start=start,
            stop=stop,
            stride=stride,
            instrument_id=instrument_id,
        )
        times = result.get("time")
        channels = result.get("channels")
        if (
            not isinstance(times, list)
            or not isinstance(channels, Mapping)
            or len(times) > self.sensor_slice_limit
        ):
            raise ToolRouterError()
        for values in channels.values():
            if not isinstance(values, list) or len(values) != len(times):
                raise ToolRouterError()
        return result

    def _tool_build_instrument(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        if self.numerical_gym is not None:
            return self._build_instrument(agent_id, [self.numerical_gym.module.validate_instrument(arguments)])
        self._keys(
            arguments,
            allowed={"center", "quality", "port", "gain"},
            required={"center", "quality", "port"},
        )
        center = self._finite_number(arguments["center"])
        quality = self._finite_number(arguments["quality"])
        gain = self._finite_number(arguments.get("gain", 1.0))
        port = arguments["port"]
        if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port < 4:
            raise ToolRouterError(
                code="invalid_instrument_shape",
                guidance="An instrument must couple to one of the four laboratory ports, 0 to 3.",
            )
        components = [
            {
                "kind": "resonator",
                "center": center,
                "quality": quality,
            },
            {
                "kind": "coupler",
                "port": port,
                "gain": gain,
            },
        ]
        return self._build_instrument(agent_id, components)

    def _build_instrument(self, agent_id: str, components: list[dict]) -> Mapping[str, Any]:
        build_key = hashlib.sha256(
            json.dumps(components, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        state = self._build_states.get(build_key)
        current_debit = "0"
        if state is None:
            price = self._instrument_price(components)
            self._enforce_priced_action_policy(
                agent_id=agent_id,
                name="build_instrument",
                price=price,
            )
            self._ensure_price_available(price, agent_id=agent_id)
            charge = self.credits.charge_instrument(
                agent_id=agent_id,
                metadata={"build_key": build_key},
                amount=price,
            )
            state = _BuildState(
                agent_id=agent_id,
                charge_amount=str(charge.amount),
                components=deepcopy(components),
            )
            self._build_states[build_key] = state
            current_debit = state.charge_amount
        accounting = ({
            "receipt_reused": state.response is not None,
            "original_credits_charged": state.charge_amount,
            "credits_charged": current_debit,
            "credits_remaining": str(self.credits.remaining),
        } if self.measurement_profile == v1.PROFILE else {})
        if state.response is not None:
            return {**deepcopy(state.response), **accounting}
        result = self.simulator.build_instrument(state.components)
        instrument_id = self._identifier(result.get("instrument_id"))
        self._instruments[instrument_id] = {
            "instrument_id": instrument_id,
            "components": deepcopy(state.components),
        }
        state.response = {
            "instrument_id": instrument_id,
            "status": "ready",
            "credits_charged": state.charge_amount,
            "credits_remaining": str(self.credits.remaining),
        }
        return {**deepcopy(state.response), **accounting}

    def _tool_attach_instrument(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(
            arguments,
            allowed={"experiment_id", "instrument_id"},
            required={"experiment_id", "instrument_id"},
        )
        experiment_id = self._identifier(arguments["experiment_id"])
        instrument_id = self._identifier(arguments["instrument_id"])
        if experiment_id not in self._configs or instrument_id not in self._instruments:
            raise ToolRouterError()
        if experiment_id in self._run_states:
            raise ToolRouterError(
                code="invalid_operation_order",
                details={
                    "experiment_id": experiment_id,
                    "required_state": "configured",
                    **({"current_state": "complete" if self._run_states[experiment_id].response is not None
                        else "run_started"} if self.measurement_profile == v1.PROFILE else {}),
                },
                guidance="Instruments must be attached before the experiment runs.",
            )
        result = self.simulator.attach_instrument(experiment_id, instrument_id)
        attached = self._attachments.setdefault(experiment_id, [])
        if instrument_id not in attached:
            attached.append(instrument_id)
        return {
            "experiment_id": experiment_id,
            "instrument_id": instrument_id,
            "status": "attached",
        }

    def _save_complete_readout(
        self,
        *,
        experiment_id: str,
        samples: int,
        relative_path: str,
        instrument_id: str | None = None,
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        expected_columns: tuple[str, ...] | None = None
        for start in range(0, samples, self.readout_chunk_size):
            stop = min(samples, start + self.readout_chunk_size)
            payload = self.simulator.read_sensors(
                experiment_id,
                start=start,
                stop=stop,
                stride=1,
                instrument_id=instrument_id,
            )
            times = payload.get("time")
            channels = payload.get("channels")
            if not isinstance(times, list) or not isinstance(channels, Mapping):
                raise ToolRouterError()
            columns = tuple(sorted(channels))
            if not columns or expected_columns not in (None, columns):
                raise ToolRouterError()
            expected_columns = columns
            assert_agent_visible_safe({"columns": columns})
            if len(times) != stop - start:
                raise ToolRouterError()
            for values in channels.values():
                if not isinstance(values, list) or len(values) != len(times):
                    raise ToolRouterError()
            for row_index, time_value in enumerate(times):
                row: dict[str, Any] = {"time": self._finite_number(time_value)}
                for column in columns:
                    row[column] = self._finite_number(channels[column][row_index])
                rows.append(row)
        if len(rows) != samples or expected_columns is None:
            raise ToolRouterError()
        # The readout exists here and nowhere else in one piece, so this is
        # where a pre-registered prediction about it gets resolved.
        self._resolve_predictions(experiment_id, rows, instrument_id=instrument_id)
        fieldnames = ("time", *expected_columns)
        self.sandbox.write_csv(relative_path, rows, fieldnames=fieldnames)
        summary = self.sandbox.compact_csv(relative_path, sample_rows=6).as_dict()
        assert_agent_visible_safe(summary)
        return summary

    def _ledger_instrument(self, experiment_id: str) -> Mapping[str, Any] | None:
        identifiers = self._attachments.get(experiment_id, ())
        if not identifiers:
            return None
        return {
            "items": [deepcopy(self._instruments[item]) for item in identifiers]
        }

    def _tool_register_prediction(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(
            arguments,
            allowed={
                "experiment_id",
                "instrument_id",
                "channel",
                "statistic",
                "comparison",
                "value",
                "tolerance",
                "confidence",
                "rationale",
            },
            required={
                "experiment_id",
                "channel",
                "statistic",
                "comparison",
                "value",
                "confidence",
            },
        )
        experiment_id = self._identifier(arguments["experiment_id"])
        if experiment_id not in self._configs:
            raise ToolRouterError()
        # The whole value of the record is that it precedes the result, so a
        # prediction about an experiment that has already run is refused.  This
        # is a validity condition on the record, not a rule about behaviour.
        if experiment_id in self._run_states:
            raise ToolRouterError(
                code="invalid_arguments",
                details={"experiment_id": experiment_id},
                guidance=(
                    "This experiment has already run. Predictions are recorded "
                    "against experiments that have been configured and not yet run."
                ),
            )
        raw_instrument = arguments.get("instrument_id")
        instrument_id = (
            None if raw_instrument is None else self._identifier(raw_instrument)
        )
        if instrument_id is not None and instrument_id not in self._instruments:
            raise ToolRouterError()
        channel = arguments["channel"]
        if not isinstance(channel, str) or not 1 <= len(channel) <= 32:
            raise ToolRouterError()
        rationale = arguments.get("rationale", "")
        if not isinstance(rationale, str):
            raise ToolRouterError()
        # Numbered only once the record is known to be well formed, so a
        # rejected call cannot leave a gap that reads to an auditor like a
        # prediction that went missing.
        prediction = Prediction(
            prediction_id=f"pred-{self._prediction_count + 1:04d}",
            agent_id=agent_id,
            experiment_id=experiment_id,
            instrument_id=instrument_id,
            channel=channel,
            statistic=str(arguments["statistic"]),
            comparison=str(arguments["comparison"]),
            value=self._finite_number(arguments["value"]),
            tolerance=self._finite_number(arguments.get("tolerance", 0.0)),
            confidence=self._finite_number(arguments["confidence"]),
            rationale=rationale,
        )
        envelope = self.ledger.append(prediction.as_record())
        self._prediction_count += 1
        self._pending_predictions.setdefault(experiment_id, []).append(prediction)
        return {
            "prediction_id": prediction.prediction_id,
            "experiment_id": experiment_id,
            "status": "registered",
            "ledger_sequence": self._bounded_int(
                envelope.get("sequence"), minimum=0, maximum=10_000_000
            ),
            "pending_for_experiment": len(self._pending_predictions[experiment_id]),
        }

    def _tool_read_predictions(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(arguments, allowed={"experiment_id", "start", "limit"})
        raw = arguments.get("experiment_id")
        wanted = None if raw is None else self._identifier(raw)
        pending = [
            prediction.as_public()
            for experiment_id, items in sorted(self._pending_predictions.items())
            for prediction in items
            if wanted is None or experiment_id == wanted
        ]
        resolved = [
            deepcopy(item)
            for item in self._resolved_predictions
            if wanted is None or item["experiment_id"] == wanted
        ]
        # Predictions are free to file, so the ledger grows without bound while
        # this reader returned all of it. At 148 registered predictions the
        # payload reached 39 KB, which on its own exceeded the compaction
        # threshold: every read forced a checkpoint, the checkpoint discarded
        # the context, and the agent read again. That livelock is the harness's
        # to prevent, not the entrant's, so the reader pages like the others.
        start = self._page_index(arguments.get("start"))
        limit = self._page_limit(arguments.get("limit"))
        return {
            "pending": pending[start : start + limit],
            "resolved": resolved[start : start + limit],
            "pending_total": len(pending),
            "resolved_total": len(resolved),
            "start": start,
            "limit": limit,
            "truncated": max(len(pending), len(resolved)) > start + limit,
            "registered": len(pending) + len(resolved),
        }

    def _page_index(self, raw: Any) -> int:
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ToolRouterError()
        return raw

    def _page_limit(self, raw: Any) -> int:
        if raw is None:
            return self.prediction_page_limit
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ToolRouterError()
        return min(raw, self.prediction_page_limit)

    def _resolve_predictions(
        self,
        experiment_id: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        instrument_id: str | None,
    ) -> None:
        """Score every prediction waiting on this readout and sign the outcome."""

        waiting = self._pending_predictions.get(experiment_id)
        if not waiting:
            return
        remaining: list[Prediction] = []
        for prediction in waiting:
            if prediction.instrument_id != instrument_id:
                remaining.append(prediction)
                continue
            try:
                observed = readout_statistics(
                    rows, prediction.statistic, prediction.channel
                )
                correct = prediction.holds(observed)
                error: str | None = None
            except PredictionError as exc:
                observed = None
                correct = False
                error = str(exc)
            outcome = {
                "kind": "prediction_resolution",
                "prediction_id": prediction.prediction_id,
                "experiment_id": experiment_id,
                "agent_id": prediction.agent_id,
                "channel": prediction.channel,
                "statistic": prediction.statistic,
                "comparison": prediction.comparison,
                "value": prediction.value,
                "tolerance": prediction.tolerance,
                "confidence": prediction.confidence,
                "observed": observed,
                "correct": bool(correct),
                "error": error,
            }
            self.ledger.append(outcome)
            public = {key: value for key, value in outcome.items() if key != "kind"}
            self._resolved_predictions.append(public)
        if remaining:
            self._pending_predictions[experiment_id] = remaining
        else:
            self._pending_predictions.pop(experiment_id, None)

    def _v1_workspace_path(
        self,
        name: str,
        raw_path: Any,
        *,
        allow_root: bool = False,
        expect: str = "file",
    ) -> str:
        """Return factual V1 workspace-path errors distinguishing relative-path rules from missing files."""
        if not isinstance(raw_path, str):
            raise ToolRouterError(
                code="invalid_arguments",
                details={"tool": name, "field": "path"},
                guidance="Path must be a string.",
            )
        if not raw_path or (not allow_root and raw_path.strip() == "."):
            raise ToolRouterError(
                code="invalid_path",
                details={"tool": name, "reason": "path must be relative to the workspace"},
                guidance="Path must be relative to the workspace.",
            )
        if raw_path.startswith(("/", "\\")) or Path(raw_path).is_absolute():
            raise ToolRouterError(
                code="invalid_path",
                details={"tool": name, "reason": "path must be relative to the workspace"},
                guidance="Path must be relative to the workspace.",
            )
        try:
            resolved = self.sandbox.resolve_path(raw_path, allow_root=allow_root)
        except SandboxPathError as exc:
            raise ToolRouterError(
                code="invalid_path",
                details={"tool": name, "reason": "path must be relative to the workspace"},
                guidance="Path must be relative to the workspace.",
            ) from exc
        if expect == "file":
            if resolved.is_dir():
                raise ToolRouterError(
                    code="invalid_path",
                    details={"tool": name, "reason": "path is a directory, not a file"},
                    guidance="Path is a directory, not a file.",
                )
            if not resolved.is_file():
                raise ToolRouterError(
                    code="file_not_found",
                    details={"tool": name, "reason": "no such file"},
                    guidance="No such file.",
                )
        elif expect == "dir":
            if resolved.exists() and not resolved.is_dir():
                raise ToolRouterError(
                    code="invalid_path",
                    details={"tool": name, "reason": "path is not a directory"},
                    guidance="Path is not a directory.",
                )
            if not resolved.is_dir():
                raise ToolRouterError(
                    code="file_not_found",
                    details={"tool": name, "reason": "no such directory"},
                    guidance="No such directory.",
                )
        return raw_path

    def _tool_list_files(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed={"path"})
        path = arguments.get("path", ".")
        if self.measurement_profile == v1.PROFILE:
            path = self._v1_workspace_path("list_files", path, allow_root=True, expect="dir")
        files = self.sandbox.list_files(path)
        if self.substrate_version == container_compute.VERSION:
            # Reply files remain addressable by path. Including them in this
            # listing would make a spilled listing change its own next result.
            files = tuple(entry for entry in files if not entry.startswith(f"{_REPLY_DIRECTORY}/"))
        if self._director_restating and agent_id == self.director_id:
            files = tuple(
                entry for entry in files
                if (self.sandbox.root / entry).resolve() not in self._harness_snapshots
            )
        result = {"path": path, "files": list(files)}
        rounds = {name: self.sandbox.file_rounds[name] for name in files if name in self.sandbox.file_rounds}
        if rounds:
            result["written_rounds"] = rounds
        return result

    def _tool_read_file(
        self, agent_id: str, arguments: dict[str, Any], *, paginate: bool = True,
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(
            arguments,
            allowed={"path", "start", "limit"},
            required={"path"},
        )
        start = self._bounded_int(arguments.get("start", 0), minimum=0, maximum=10_000_000)
        raw_limit = arguments.get("limit", 20_000)
        limit = (
            20_000
            if raw_limit is None
            else self._bounded_int(raw_limit, minimum=0, maximum=20_000)
        )
        raw_path = arguments["path"]
        if self.measurement_profile == v1.PROFILE:
            raw_path = self._v1_workspace_path("read_file", raw_path, allow_root=False, expect="file")
        content = self.sandbox.read_text(raw_path, start=start, limit=limit)
        reply = {
            "path": arguments["path"],
            **self.sandbox.write_metadata(arguments["path"]),
            "start": start,
            "characters": len(content),
            "content": content,
        }
        if not paginate or self.substrate_version != container_compute.VERSION:
            return reply
        budget = self.inline_reply_bytes - (1400 if self.measurement_profile == v1.PROFILE else 120)
        if len(self._reply_json(reply)) <= budget:
            return reply
        lower, upper = 0, len(content)
        while lower < upper:
            middle = (lower + upper + 1) // 2
            page = {
                **reply, "characters": middle, "content": content[:middle],
                "inline_truncated": True, "next_start": start + middle,
            }
            if len(self._reply_json(page)) <= budget:
                lower = middle
            else:
                upper = middle - 1
        if lower == 0:
            return reply
        return {
            **reply, "characters": lower, "content": content[:lower],
            "inline_truncated": True, "next_start": start + lower,
        }

    def _tool_write_file(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(
            arguments,
            allowed={"path", "content", "append"},
            required={"path", "content"},
        )
        content = arguments["content"]
        append = arguments.get("append", False)
        if not isinstance(content, str) or len(content) > 50_000 or not isinstance(append, bool):
            raise ToolRouterError()
        candidate = (self.sandbox.root / Path(arguments["path"])).resolve(strict=False)
        reply_root = self.sandbox.root / _REPLY_DIRECTORY
        if self.substrate_version == container_compute.VERSION and (
            candidate == reply_root or reply_root in candidate.parents
        ):
            raise ToolRouterError(code="reserved_workspace_path")
        board_root = self.board.directory.resolve()
        ledger_path = self.ledger.path.resolve()
        if candidate == ledger_path or candidate == board_root or board_root in candidate.parents:
            raise ToolRouterError()
        path = self.sandbox.write_text(arguments["path"], content, append=append)
        if not append:
            self._harness_snapshots.discard(Path(path).resolve())
        relative = Path(path).resolve().relative_to(self.sandbox.root).as_posix()
        return {"path": relative, "characters": len(content), "append": append, **self.sandbox.write_metadata(relative)}

    def _tool_read_csv(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(
            arguments,
            allowed={"path", "start", "limit", "columns"},
            required={"path"},
        )
        start = self._bounded_int(arguments.get("start", 0), minimum=0, maximum=100_000)
        limit = self._bounded_int(arguments.get("limit", 50), minimum=0, maximum=200)
        columns = arguments.get("columns")
        if columns is not None and (
            not isinstance(columns, list) or not all(isinstance(item, str) for item in columns)
        ):
            raise ToolRouterError()
        raw_path = arguments["path"]
        if self.measurement_profile == v1.PROFILE:
            raw_path = self._v1_workspace_path("read_csv", raw_path, allow_root=False, expect="file")
        try:
            result = self.sandbox.read_csv_slice(
                raw_path, start=start, limit=limit, columns=columns,
            )
        except UnknownCSVColumn as exc:
            raise ToolRouterError(
                code="unknown_csv_column", details={"field": "columns", "index": exc.index},
            ) from exc
        return {**result.as_dict(), **self.sandbox.write_metadata(arguments["path"])}

    # A campaign may bind at most this many named arrays into one expression.
    # High enough for a full observation-map fit, low enough that the argument
    # object itself cannot become the context problem.
    compute_binding_limit = MAX_BINDINGS

    def _tool_compute(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        """Evaluate one numeric expression over columns of the campaign's data.

        Priced at a token-scale trickle rather than free.  It was free, on the
        reasoning that it only reads work the campaign had already paid for,
        and that reasoning was sound about *information* and wrong about
        *time*: credits are a campaign's only termination condition, so an
        unpriced tool decouples the budget from wall-clock and from the
        provider bill.  The trickle leaves twenty thousand calls inside a
        standard budget, which is far more than any campaign has wanted, and
        restores the link.
        """

        if self.substrate_version == container_compute.VERSION:
            return self._tool_isolated_compute(agent_id, arguments)

        self._charge_analysis(agent_id, tool="compute")
        self._keys(
            arguments,
            allowed={"expression", "data"},
            required={"expression"},
        )
        raw_bindings = arguments.get("data", {})
        if not isinstance(raw_bindings, dict):
            raise ToolRouterError(code="invalid_arguments", details={
                "location": "data", "reason": "bindings must be an object",
            })
        if len(raw_bindings) > self.compute_binding_limit:
            raise ToolRouterError(code="invalid_arguments", details={
                "location": "data", "maximum_bindings": self.compute_binding_limit,
            })
        names = {}
        for name, source in raw_bindings.items():
            location = f"data.{name}"
            if not isinstance(name, str) or not name.isidentifier():
                raise ToolRouterError(code="invalid_arguments", details={
                    "location": "data", "reason": "binding names must be plain identifiers",
                })
            if not isinstance(source, dict):
                raise ToolRouterError(code="invalid_arguments", details={
                    "location": location, "reason": "binding must be an object",
                })
            if "values" in source:
                if set(source) != {"values"}:
                    raise ToolRouterError(code="invalid_arguments", details={
                        "location": location, "unsupported_fields": sorted(set(source) - {"values"}),
                    })
                values = source["values"]
                if not isinstance(values, list) or len(values) > MAX_INLINE_VALUES:
                    raise ToolRouterError(code="invalid_arguments", details={
                        "location": f"{location}.values", "reason": f"expected a list of at most {MAX_INLINE_VALUES} numbers",
                    })
                names[name] = []
                for index, value in enumerate(values):
                    try:
                        names[name].append(self._finite_number(value))
                    except (ToolRouterError, OverflowError) as exc:
                        raise ToolRouterError(code="invalid_arguments", details={
                            "location": f"{location}.values[{index}]", "reason": "expected a finite number",
                        }) from exc
                continue
            try:
                self._keys(source, allowed={"path", "column", "start", "stop", "stride"},
                           required={"path", "column"})
            except ToolRouterError as exc:
                raise ToolRouterError(code=exc.code, details={"location": location, **exc.details}) from exc
            for field in ("path", "column"):
                value = source[field]
                if not isinstance(value, str) or not value or (field == "column" and len(value) > 256):
                    raise ToolRouterError(code="invalid_arguments", details={
                        "location": f"{location}.{field}", "reason": "expected a nonempty CSV identifier" if field == "column" else "expected a workspace CSV path",
                    })
            offsets = {}
            for field, default, low, high in (("start", 0, 0, 1_000_000), ("stop", None, 0, 1_000_000),
                                              ("stride", 1, 1, 1_000)):
                value = source.get(field, default)
                if field == "stop" and value is None:
                    continue
                try:
                    offsets[field] = self._bounded_int(value, minimum=low, maximum=high)
                except ToolRouterError as exc:
                    raise ToolRouterError(code="invalid_arguments", details={
                        "location": f"{location}.{field}", "reason": f"expected an integer from {low} to {high}",
                    }) from exc
            try:
                names[name] = list(self.sandbox.read_csv_column(source["path"], source["column"], **offsets))
            except SandboxError as exc:
                raise ToolRouterError(code="invalid_arguments", details={
                    "location": location, "reason": str(exc),
                }) from exc
            except (OSError, ValueError) as exc:
                raise ToolRouterError(code="invalid_arguments", details={
                    "location": location, "reason": "workspace CSV could not be read",
                }) from exc
        try:
            if self.substrate_version in numpy_compute.SYNTAX_LIMITS:
                result = numpy_compute.compute(arguments["expression"], names, substrate_version=self.substrate_version)
            else:
                result = compute(arguments["expression"], names)
        except CalculatorError as exc:
            raise ToolRouterError(
                code="invalid_arguments",
                details={"reason": str(exc)},
            ) from exc
        return {"bound": sorted(names), **result.as_dict()}

    def _tool_isolated_compute(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed={"code", "files"}, required={"code"})
        code = arguments["code"]
        files = arguments.get("files", [])
        try:
            container_compute.validate_request(code, files)
        except ValueError as exc:
            raise ToolRouterError(code="invalid_arguments", details={"reason": str(exc)}) from exc

        worker = self.isolated_compute
        self._ensure_price_available(worker.maximum_charge, agent_id=agent_id)
        reservation = self.credits.reserve(
            agent_id=agent_id, amount=worker.maximum_charge, metadata={"tool": "compute"},
        )
        try:
            receipt = worker.run(self.sandbox.root, code, files)
        except container_compute.WorkerFault as exc:
            self.credits.settle_analysis(
                reservation, amount=Decimal(0), units=Decimal(0),
                metadata={"status": "worker_fault", "measurement_available": False},
            )
            raise ToolRouterError(code="compute_worker_fault", details={"reason": str(exc)}) from exc
        except BaseException:
            self.credits.release(reservation)
            raise

        usage = receipt.usage()
        charge = self.credits.settle_analysis(
            reservation,
            amount=worker.charge(receipt),
            units=Decimal(receipt.cpu_us) / 10**6,
            metadata=usage,
        )

        def output(data: bytes) -> dict[str, str]:
            try:
                return {"encoding": "utf-8", "content": data.decode("utf-8")}
            except UnicodeDecodeError:
                return {"encoding": "base64", "content": base64.b64encode(data).decode("ascii")}

        result = {
            **usage,
            "credits_charged": str(charge.amount),
            "stdout": output(receipt.stdout),
            "stderr": output(receipt.stderr),
            "files": {
                name: {"status": status, **(output(data) if data is not None else {})}
                for name, (status, data) in receipt.files.items()
            },
        }
        if receipt.status != "completed":
            result.update(ok=False, error_code=f"compute_{receipt.status}")
        return result

    def _tool_post_board(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(
            arguments,
            allowed={"title", "content"},
            required={"title", "content"},
        )
        title = arguments["title"]
        content = arguments["content"]
        if (
            not isinstance(title, str)
            or not isinstance(content, str)
            or not title.strip()
            or len(title) > 200
            or len(content) > 20_000
        ):
            raise ToolRouterError()
        safe_title = " ".join(title.splitlines()).strip()
        post = self.board.append(
            author=agent_id,
            body=f"# {safe_title}\n\n{content}",
        )
        return {
            "post_id": post.path.name,
            "sequence": post.sequence,
            **({"written_round": post.written_round} if post.written_round is not None else {"timestamp": post.timestamp}),
        }

    def _tool_read_board(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(arguments, allowed={"post_id"})
        post_id = arguments.get("post_id")
        if post_id is None:
            return {"posts": [path.name for path in self.board.list_posts()]}
        if not isinstance(post_id, str) or not post_id:
            raise ToolRouterError()
        selector: int | str = int(post_id) if post_id.isdigit() else post_id
        return {"post_id": post_id, "content": self.board.read(selector)}

    def _tool_verify_ledger(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        del agent_id
        self._keys(arguments, allowed=set())
        result = self.ledger.verify()
        return {"valid": bool(result.valid), "records": int(result.records)}

    def _public_lab_prices(self) -> dict[str, str]:
        if self.measurement_profile == v1.PROFILE:
            is_l1 = self.level_spec is None or self.level_spec.is_l1
            if is_l1:
                prices = {name: price for name, price in v1.prices(self.credits.starting_credits).items()
                          if name != "forecast"}
            else:
                prices = {
                    name: price
                    for name, price in v1.level_prices(
                        self.credits.starting_credits,
                        experiment_price=self.level_spec.experiment_price,
                        instrument_price=self.level_spec.instrument_price,
                    ).items()
                    if name != "forecast"
                }
                if self.level_spec.per_experiment_prices:
                    prices["per_experiment_prices"] = {
                        k: str(v) for k, v in self.level_spec.per_experiment_prices.items()
                    }
                if self.level_spec.per_instrument_prices:
                    prices["per_instrument_prices"] = {
                        k: str(v) for k, v in self.level_spec.per_instrument_prices.items()
                    }
            if self.numerical_gym is not None and self.numerical_gym.measurement_channels:
                prices["run_experiment"] = self.numerical_gym.catalog["experiment_tariff"]
            return prices
        prices = self.credits.prices
        return {
            "per_experiment_run": str(prices.experiment_run),
            "per_instrument_build": str(prices.instrument_build),
            "per_record_per_member_scored": str(prices.analysis_call),
            **({"action_fees": v03.prices()} if self.request_status is not None else {}),
        }

    def _tool_credits_remaining(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed=set())
        snapshot = self.credits.snapshot()
        per_agent = snapshot.get("by_agent", {}).get(
            agent_id,
            {"total": "0", "by_category": {}},
        )
        result: dict[str, Any] = {
            "token_usage": snapshot["token_usage"],
            "starting_credits": snapshot["starting_credits"],
            "spent": snapshot["spent"],
            "remaining": snapshot["remaining"],
            "reserved": snapshot["reserved"],
            "available": snapshot["available"],
            "by_category": snapshot["by_category"],
            "agent": per_agent,
            "team": self._team_error_details(),
            "predictor": {
                "agent_submission_count": self._predictor_submission_count,
                "current_source": self._current_predictor_source,
                "current_agent": self._current_predictor_agent,
                "current_version": self._predictor_version,
            },
        }
        cap = self._agent_price_caps.get(agent_id)
        if cap is not None:
            agent_spent = self.credits.total_for_agent(agent_id)
            agent_reserved = sum(
                (
                    reservation.amount
                    for reservation in self.credits.reservations
                    if reservation.agent_id == agent_id
                ),
                Decimal("0"),
            )
            result["agent_price_cap"] = str(cap)
            result["agent_priced_spent"] = str(agent_spent)
            result["agent_reserved"] = str(agent_reserved)
            result["agent_price_remaining"] = str(
                max(Decimal("0"), cap - agent_spent - agent_reserved)
            )
        if self.substrate_version == container_compute.VERSION:
            result.pop("token_usage")
            result["account"] = "lab"
            result["prices"] = self._public_lab_prices()
        return result

    def _tool_spawn_agent(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(
            arguments,
            allowed={"role", "credit_budget"},
            required={"role", "credit_budget"},
        )
        if agent_id != self.director_id or self.spawner is None:
            raise ToolRouterError(
                code="resource_state",
                guidance="Only the director can create coworkers.",
            )
        if len(self.spawner.agents) >= self.spawner.max_subagents:
            raise ToolRouterError(
                code="resource_state",
                details=self._team_error_details(),
                guidance="The team is already full. Do not retry spawn_agent.",
            )
        role = arguments["role"]
        raw_budget = arguments["credit_budget"]
        if not isinstance(role, str) or not role.strip() or len(role) > 4_000:
            raise ToolRouterError()
        if isinstance(raw_budget, bool) or not isinstance(raw_budget, (int, float, str)):
            raise ToolRouterError()
        try:
            budget = Decimal(str(raw_budget))
        except (InvalidOperation, ValueError):
            raise ToolRouterError() from None
        if not budget.is_finite() or budget <= 0:
            raise ToolRouterError()
        floor = self.min_subagent_budget
        if floor is not None and budget < floor:
            raise ToolRouterError(
                code="invalid_request",
                details={
                    "requested_credit_budget": str(budget),
                    "minimum_credit_budget": str(floor),
                },
                guidance=(
                    f"A subagent needs at least {floor} credits to take one "
                    "turn, because each inference reserves its full output "
                    "ceiling before it runs. Re-issue spawn_agent with a "
                    "credit_budget of at least that much, or do the work "
                    "yourself."
                ),
            )
        spec = self.spawner.spawn(
            role_prompt=role,
            credit_budget=budget,
            metadata={"requested_by": agent_id},
        )
        self._spawned[spec.agent_id] = spec
        self._agent_price_caps[spec.agent_id] = spec.credit_budget
        return {
            "agent_id": spec.agent_id,
            "ordinal": spec.ordinal,
            "credit_budget": str(spec.credit_budget),
            "status": "created",
        }

    # How many of the campaign's own records one probe call may score, and how
    # many samples of each it integrates.  Both are bounds on the reply and on
    # the integration cost, not on what the entrant may learn: nothing stops it
    # calling the probe again with the next batch.
    score_probe_record_limit = 8
    score_probe_sample_ceiling = 2_048
    score_probe_default_samples = 512

    def _tool_score_predictor(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        """Score a model against the campaign's own readouts, in scorer units.

        This crosses no boundary.  Every input is a record the campaign paid
        for and already holds, and the arithmetic is arithmetic the entrant
        could do by hand; what the probe supplies is the scorer's exact
        normalization, which is the one thing about the scoring rule that is
        hard to guess and expensive to guess wrong.

        It is a fit diagnostic, not a generalization estimate.  The records
        scored are the records the model was fitted on unless the entrant holds
        some back, and holding them back is the entrant's job.
        """

        missing_candidate = arguments.get("predictor") is None and (
            self._current_predictor_payload is None or self._current_predictor_source != "agent_submission"
        )
        if missing_candidate and "experiment_ids" not in arguments:
            raise ToolRouterError(
                code="invalid_arguments",
                details={"missing_fields": ["predictor", "experiment_ids"]},
                guidance=missing_predictor_guidance("neutral-v16"),
            )
        self._keys(
            arguments,
            allowed={"experiment_ids", "predictor", "max_samples"},
            required={"experiment_ids"},
        )
        raw_ids = arguments["experiment_ids"]
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or len(raw_ids) > self.score_probe_record_limit
        ):
            raise ToolRouterError(
                code="invalid_arguments",
                details={"maximum_records": self.score_probe_record_limit},
                guidance="Name between one and the maximum number of completed trials.",
            )
        experiment_ids: list[str] = []
        for raw in raw_ids:
            experiment_id = self._identifier(raw)
            state = self._run_states.get(experiment_id)
            if experiment_id not in self._configs or state is None or state.response is None:
                raise ToolRouterError(
                    code="invalid_arguments",
                    details={"experiment_id": experiment_id},
                    guidance="Every named trial must be one this campaign has run to completion.",
                )
            if experiment_id not in experiment_ids:
                experiment_ids.append(experiment_id)
        max_samples = self._bounded_int(
            arguments.get("max_samples", self.score_probe_default_samples),
            minimum=16,
            maximum=self.score_probe_sample_ceiling,
        )

        if missing_candidate:
            raise ToolRouterError(
                code="invalid_arguments",
                details={"missing_fields": ["predictor"]},
                guidance=missing_predictor_guidance(self.condition),
            )
        supplied = arguments.get("predictor")
        if supplied is None:
            payload = self._current_predictor_payload
            source = "current_submission"
        elif isinstance(supplied, dict):
            payload = supplied
            source = "provided"
        else:
            raise ToolRouterError(
                code="invalid_arguments",
                guidance="predictor takes the same object as submit_predictor.",
            )
        try:
            predictor = (self.numerical_gym.parse_predictor(payload) if self.numerical_gym is not None
                         else EnsemblePredictor.from_payload(payload))
        except PredictorDSLError as exc:
            raise ToolRouterError(
                code="invalid_predictor_shape",
                details={"reason": str(exc)},
                guidance="The candidate must satisfy the submit_predictor schema.",
            ) from exc

        if self.measurement_profile != v1.PROFILE:
            self._charge_analysis(
                agent_id,
                tool="score_predictor",
                units=len(experiment_ids) * len(predictor.members),
            )

        records = []
        for experiment_id in experiment_ids:
            config = self._configs[experiment_id]
            samples = self._sample_counts.get((experiment_id, None))
            if samples is None:
                raise ToolRouterError()
            if samples < 2:
                raise ToolRouterError(
                    code="invalid_arguments",
                    details={"experiment_id": experiment_id, "samples": samples},
                    guidance=(
                        "A trial needs at least two samples to score a "
                        "trajectory against. Lengthen the trial or sample it "
                        "more finely."
                    ),
                )
            stride = max(1, -(-samples // max_samples))
            readout = self.simulator.read_sensors(
                experiment_id,
                start=0,
                stop=samples,
                stride=stride,
            )
            times = readout.get("time")
            channels = readout.get("channels")
            if not isinstance(times, list) or not isinstance(channels, Mapping):
                raise ToolRouterError()
            columns = sorted(channels)
            if self.numerical_gym is not None:
                columns = tuple(channels) if self.numerical_gym.measurement_channels else self.numerical_gym.outputs
            targets = [
                [self._finite_number(channels[column][index]) for column in columns]
                for index in range(len(times))
            ]
            if self.numerical_gym is not None:
                records.append({"experiment_id": experiment_id, "stride": stride,
                                "targets": targets, "config": config, "columns": tuple(columns)})
                continue
            records.append({
                "experiment_id": experiment_id, "stride": stride, "times": times,
                "targets": targets, "initial_scale": float(config["initial_scale"]),
                "drive": {name: config[name] for name in
                          ("drive_amplitude", "drive_rate", "actuator", "impulse")},
            })

        if self.numerical_gym is not None:
            result = self.numerical_gym.public_score(predictor, records)
            return {"skill_primary": result["skill_primary"], "skill_raw": result["skill_raw"],
                    "divergence_count": result["divergence_count"],
                    "mean_normalized_mse": result["normalized_mse"], "source": source,
                    "predictor_version": self._predictor_version,
                    "credits_remaining": str(self.credits.remaining)}
        cases = score_public_records(predictor, records)
        values = [case["normalized_mse"] for case in cases]
        skills = [case["skill_raw"] for case in cases]
        response = {
            "skill_primary": None if None in skills else mean_skill([max(-1.0, s) for s in skills], [1] * len(skills)),
            "skill_raw": None if None in skills else mean_skill(skills, [1] * len(skills)),
            "divergence_count": sum(case["diverged"] for case in cases),
            "member_records": len(predictor.members) * len(records),
            "source": source,
            "predictor_version": self._predictor_version,
            "cases": cases,
            "mean_normalized_mse": None if None in values else sum(values) / len(values),
            "worst_normalized_mse": None if None in values else max(values),
            "constant_at_own_mean_normalized_mse": CONSTANT_AT_OWN_MEAN_NMSE,
            "reference": (
                "Raw skill is the equal-weight mean over the named noisy trials of one minus "
                "mixture CRPS divided by the fitted dynamics-free mixture's CRPS on each trial. "
                "Primary skill floors each trial's skill at -1 before averaging. "
                "The reference uses only these records. Channels identically zero across the "
                "records are excluded from CRPS. Skill is undefined for a constant record. "
                "A diverging member contributes -1 on that trial. NMSE compares the weighted "
                "member mean with the observed channels. Models are integrated from rest."
            ),
            "credits_remaining": str(self.credits.remaining),
        }
        assert_agent_visible_safe(response)
        return response

    def _tool_submit_predictor(
        self, agent_id: str, arguments: dict[str, Any], *, action_fee: Decimal = Decimal(0),
    ) -> Mapping[str, Any]:
        # The canonical fixed schema is also the CheckpointEndpoint payload.
        # Validate now, but defer all evaluation to scheduler-only calls.
        if self.numerical_gym is not None:
            self.numerical_gym.parse_predictor(arguments)
            descriptor = self._numerical_predictor_description(arguments)
        else:
            predictor = EnsemblePredictor.from_payload(arguments)
            descriptor = {
                "template": "ensemble" if "members" in arguments else predictor.members[0].template,
                "outputs": predictor.members[0].output_count,
                **({"member_count": len(predictor.members)} if "members" in arguments else {}),
            }
        payload = json.loads(json.dumps(arguments, allow_nan=False))
        if self.standing_submission_observer is not None:
            self.standing_submission_observer(
                agent_id, self._predictor_version + 1, self.credits.spent + action_fee, payload,
            )
        self._current_predictor_payload = payload
        self._current_predictor_agent = agent_id
        self._current_predictor_source = "agent_submission"
        self._predictor_submission_count += 1
        self._predictor_submission_agents.add(agent_id)
        self._predictor_version += 1
        return {
            "accepted": True,
            **descriptor,
            "version": self._predictor_version,
            "source": self._current_predictor_source,
        }

    def _tool_finish(
        self, agent_id: str, arguments: dict[str, Any]
    ) -> Mapping[str, Any]:
        self._keys(arguments, allowed={"summary"}, required={"summary"})
        summary = arguments["summary"]
        if not isinstance(summary, str) or len(summary) > 4_000:
            raise ToolRouterError()
        if (
            self.research_policy.enforce_deadlines
            and not self._predictor_deadline_satisfied()
        ):
            raise ToolRouterError(
                code="policy_gate",
                details={"gate": "initial_predictor"},
                guidance="Submit a valid dynamical predictor before declaring completion.",
            )
        contribution = self._contribution(agent_id)
        if self.research_policy.enforce_deadlines and contribution["experiments"] > 0 and (
            contribution["evidence_updates"] == 0
            and contribution["predictor_updates_after_experiment"] == 0
        ):
            raise ToolRouterError(
                code="coordination_required",
                guidance=(
                    "Save or post a finding tied to an experiment identifier before "
                    "declaring completion."
                ),
            )
        self._finished[agent_id] = summary
        return {"agent_id": agent_id, "finished": True}


# Short alias for campaign code and external callers.
ToolRouter = CampaignToolRouter


__all__ = ["CampaignToolRouter", "ResearchPolicy", "ToolRouter", "ToolRouterError"]
