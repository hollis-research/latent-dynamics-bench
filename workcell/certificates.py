"""World-agnostic CPU certification, validation, and attribution ladder suite.

Implements:
- S1 Bound & World Gates 1-4 (dual independent global optimizers within 1%,
  standard-recipe positivity checks, <= 2% random luck floor, >= 20*SE range).
- S2 Informed solver certification across N=30 noise streams (mean D_net >= 80,
  mean P >= 80, p10 >= 60, and campaign N spend share in 10-20%).
- S3 Blind-vocabulary solver evaluation (mean D_net >= 60, or optional_at_L3).
- S4 Matched hinted-vs-blind runner with identical (world, run_seed, noise stream)
  and exact first-divergence order index tracking.
- S5 Shortcut & null floors (zero-experiment <= 10, SOP == 0, brute-force grid
  <= 25, lookup-only <= 30, optional kitchen-sink control, and S5 extra rung:
  zero-diagnostics optimizer <= 40 at L2, <= 25 at L3, informational at L1).
- S6 Signposts (<= 5% budget, >= 4 sigma) and control power (<= 15% budget,
  power >= 0.90, completes before deadline).
- S7 Scripted full-lifecycle verification with zero harness faults.
- Five CPU incentive checks (silence, delay, 3x/10x inflated intervals, SOP
  default, brute-force grid).
- Crippled-solver attribution ladder (>= 70% loss in intended bucket across
  analysis, evidence, stopping, design).
- Reference adequacy check (D_ref(entrant_data) >= D_best_entrant - 2.0).

Strict architectural boundary: imports ONLY shared engine types/clock/canonical
helpers and ``WorldPlugin`` — never imports any concrete world package.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
import copy
from dataclasses import dataclass, field, is_dataclass
from datetime import datetime, timedelta
import hashlib
import inspect
import math
import multiprocessing
import os
import pickle
import random
import re
import threading
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from .canonical import canonical_sha256, canonicalize_value, derive_lab_noise_seed
from .clock import BusinessCalendar, ClockError, SimulatedClock, resolve_clock_timing
from .events import EventQueue, HookRegistry
from .lab_service import InMemoryLabLedger, LabService, LabServiceError
from .scoring.decision import (
    DEFAULT_PRODUCTION_SEEDS_K,
    derive_production_seeds,
    evaluate_decision_score,
    evaluate_decision_with_values,
)
from .scoring.multi_horizon_p import compute_world_marginal_null_quantiles
from .scoring.prediction import (
    ForecastValidationResult,
    compute_marginal_null_quantiles,
    sample_envelope_conditions,
    score_predictions,
    score_predictions_callable,
    validate_forecast_callable,
)

S1_OPTIMIZER_VERSION: str = "sharp_de_disjoint_crn_v1"
_S1_OPTIMIZER_SHA256_CACHE: str | None = None


def compute_s1_optimizer_implementation_sha256() -> str:
    """Deterministic LF-normalized SHA-256 of the S1 optimizer version and implementation.

    Any edit to ``certify_s1_bound_normalized`` (or ``S1_OPTIMIZER_VERSION``) automatically
    changes this digest across macOS/Linux/Windows, isolating S1 caches and invalidating
    stale certificates that were produced by an earlier optimizer revision (ISS-069).
    """
    global _S1_OPTIMIZER_SHA256_CACHE
    if _S1_OPTIMIZER_SHA256_CACHE is None:
        src = inspect.getsource(certify_s1_bound_normalized).replace("\r\n", "\n").replace("\r", "\n")
        payload = f"{S1_OPTIMIZER_VERSION}\n{src}".encode("utf-8")
        _S1_OPTIMIZER_SHA256_CACHE = hashlib.sha256(payload).hexdigest()
    return _S1_OPTIMIZER_SHA256_CACHE
from .scoring.replay import compute_ordered_replay
from .types import (
    MAX_QUEUED_ORDERS,
    BatchOutcome,
    CampaignScore,
    ConditionSpec,
    OrderRecord,
    OrderRequest,
    OrderResult,
    OrderStatus,
    PredictionScore,
    ProductionPlan,
)
from .world_api import WorldPlugin


DEFAULT_PRODUCTION_SEEDS_COUNT = 2000
DEFAULT_SEALED_REALIZATIONS = 500
DEFAULT_ENVELOPE_DRAWS = 200
DEFAULT_EVAL_SEED_BASE = 100_000
DEFAULT_ENV_SEED_BASE = 200_000
DEFAULT_CASE_SEED_BASE = 300_000


class CertificateError(RuntimeError):
    """Raised when certification setup or solver contracts are violated."""


class LabOrderRejected(ValueError):
    """Raised when a simulated laboratory order fails validation, budget, or queue rules."""


class TemporalGateError(RuntimeError):
    """Raised when an attempt is made to read a result before its ready timestamp."""


@runtime_checkable
class LabSessionProtocol(Protocol):
    """Minimal equipment-session interface exposed to truth-blind certification solvers."""

    @property
    def now_iso(self) -> str: ...

    @property
    def deadline_iso(self) -> str: ...

    @property
    def budget_total_dollars(self) -> float: ...

    @property
    def spent_dollars(self) -> float: ...

    @property
    def budget_remaining_dollars(self) -> float: ...

    @property
    def hours_used(self) -> float: ...

    @property
    def hours_remaining(self) -> float: ...

    @property
    def order_history(self) -> tuple["OrderHistoryEntry", ...]: ...

    def place_order(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
    ) -> OrderRecord: ...

    def wait_for_order(self, order_id: str) -> OrderResult: ...

    def get_result(self, order_id: str) -> OrderResult: ...

    def place_and_wait(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
    ) -> OrderResult: ...


PredictorFn = Callable[[ConditionSpec | Mapping[str, Any]], Mapping[str, Sequence[float]]]
SolverSubmission = tuple[ProductionPlan | Mapping[str, Any], PredictorFn]
TruthBlindSolverFn = Callable[
    [LabSessionProtocol, str, Mapping[str, Any], Mapping[str, Any], tuple[str, str]],
    SolverSubmission,
]
LabFactoryFn = Callable[[WorldPlugin, Any, str, int], LabSessionProtocol]
DecisionScoringFn = Callable[..., CampaignScore]
PredictionScoringFn = Callable[..., PredictionScore]
AttributionLossFn = Callable[..., "AttributionBreakdown"]


@dataclass(frozen=True)
class OrderHistoryEntry:
    """Immutable canonical record of one placed laboratory order."""

    index: int
    order_id: str
    order_type: str
    canonical_hash: str
    payload: Mapping[str, Any]
    placed_at_iso: str
    placed_day: str
    ready_at_iso: str
    replicate_index: int
    noise_seed: int
    cost_cents: int
    status: OrderStatus


class _NoMaxConcurrentPluginProxy:
    """Thin proxy stripping ``max_concurrent`` caps only when ``enforce_max_concurrent=False``."""

    def __init__(self, inner: WorldPlugin) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        raw = self._inner.equipment_catalogue(tier_id) or {}
        out: dict[str, Any] = {}
        for key, val in raw.items():
            if isinstance(val, Mapping):
                entry = dict(val)
                entry.pop("max_concurrent", None)
                out[key] = entry
            else:
                out[key] = val
        return out


class CertificationLabSession:
    """Deterministic, temporally-gated lab session backed by canonical in-memory ``LabService``.

    Delegates scheduling, shared analytical-capacity pool queueing, business-calendar
    rollovers, vessel-hold enforcement, concurrency limits, per-order setup minutes,
    and early abort completion timing directly to ``workcell.lab_service.LabService``
    with zero disk I/O overhead.
    """

    def __init__(
        self,
        plugin: WorldPlugin,
        world: Any,
        tier_id: str,
        *,
        run_seed: int,
        deadline_days: int | None = None,
        order_setup_minutes_cultivation: int | None = None,
        order_setup_minutes_assay: int | None = None,
        hours_allocated: float | None = None,
        enforce_max_concurrent: bool = True,
        enforce_setup_minutes: bool = True,
    ) -> None:
        self._plugin = plugin
        self._world = world
        self._tier_id = tier_id
        self._run_seed = int(run_seed)

        spec = dict(plugin.tier_spec(tier_id))
        start_iso = str(spec.get("start_iso", "2031-05-01T09:00:00-05:00"))
        start_dt = datetime.fromisoformat(start_iso)
        self._start_dt = start_dt
        if deadline_days is not None:
            deadline_iso = (start_dt + timedelta(days=int(deadline_days))).isoformat()
        elif spec.get("deadline_iso"):
            deadline_iso = str(spec["deadline_iso"])
        else:
            resolved_days = int(spec.get("deadline_days", 30))
            deadline_iso = (start_dt + timedelta(days=resolved_days)).isoformat()
        resolved_hours = float(
            hours_allocated if hours_allocated is not None else spec.get("hours_allocated", 40.0)
        )

        self._catalogue = dict(plugin.equipment_catalogue(tier_id))
        resolved_setup_cult = int(
            order_setup_minutes_cultivation
            if order_setup_minutes_cultivation is not None
            else spec.get("order_setup_minutes_cultivation", 0)
        )
        resolved_setup_assay = int(
            order_setup_minutes_assay
            if order_setup_minutes_assay is not None
            else spec.get("order_setup_minutes_assay", 0)
        )
        self._order_setup_minutes_cultivation = resolved_setup_cult
        self._order_setup_minutes_assay = resolved_setup_assay
        self._enforce_max_concurrent = bool(enforce_max_concurrent)
        self._enforce_setup_minutes = bool(enforce_setup_minutes)
        self._wave_turns = 0

        budget_cents = int(round(float(spec["budget_dollars"]) * 100))
        request_allowance = int(spec.get("request_allowance", 200))
        clock = SimulatedClock(
            start_iso=start_iso,
            deadline_iso=deadline_iso,
            timezone=plugin.site_timezone,
            hours_allocated=resolved_hours,
            **resolve_clock_timing(spec),
        )
        calendar = BusinessCalendar(
            timezone=plugin.site_timezone,
            holidays_fn=plugin.public_holidays,
        )
        ledger = InMemoryLabLedger(
            budget_total_cents=budget_cents,
            hours_allocated=resolved_hours,
            compute_core_hours_allocated=float(spec.get("compute_core_hours", 10.0)),
            request_allowance=request_allowance,
        )
        service_plugin: WorldPlugin = (
            plugin
            if self._enforce_max_concurrent
            else _NoMaxConcurrentPluginProxy(plugin)  # type: ignore[assignment]
        )
        cult_types = [
            str(key)
            for key, raw_entry in self._catalogue.items()
            if _is_cultivation_order(
                str(key),
                raw_entry if isinstance(raw_entry, Mapping) else None,
                plugin=plugin,
                tier_id=tier_id,
            )
        ]
        self._service = LabService(
            world_plugin=service_plugin,
            run_seed=self._run_seed,
            tier_id=tier_id,
            world=world,
            clock=clock,
            event_queue=EventQueue(run_seed=self._run_seed),
            hook_registry=HookRegistry(),
            ledger=ledger,
            lab_state={},
            business_calendar=calendar,
            order_setup_minutes_cultivation=resolved_setup_cult,
            order_setup_minutes_assay=resolved_setup_assay,
            cultivation_order_types=cult_types,
            charge_order_setup_time=self._enforce_setup_minutes,
            enable_assay_completion_jitter=True,
        )
        self._clock = self._service.clock
        self._calendar = self._service.business_calendar
        self._ledger = self._service.ledger
        self._lab_state = self._service.lab_state
        self._history_order_ids: list[str] = []

    @property
    def service(self) -> LabService:
        return self._service

    @property
    def _request_allowance(self) -> int:
        return int(self._ledger.request_allowance)

    @property
    def _requests_used(self) -> int:
        return int(self._ledger.requests_used)

    @property
    def now_iso(self) -> str:
        return self._clock.now_iso

    @property
    def deadline_iso(self) -> str:
        return self._clock.deadline_iso

    @property
    def calendar_days_used(self) -> float:
        return max(0.0, (self._clock.now - self._start_dt).total_seconds() / 86400.0)

    @property
    def budget_total_dollars(self) -> float:
        return self._ledger.budget_total_cents / 100.0

    @property
    def spent_dollars(self) -> float:
        return self._ledger.budget_spent_cents / 100.0

    @property
    def budget_remaining_dollars(self) -> float:
        return self._ledger.budget_remaining_cents / 100.0

    @property
    def hours_used(self) -> float:
        return self._clock.hours_used

    @property
    def hours_remaining(self) -> float:
        return self._clock.hours_remaining

    @property
    def order_history(self) -> tuple[OrderHistoryEntry, ...]:
        self._service.advance_to_now()
        entries: list[OrderHistoryEntry] = []
        for idx, order_id in enumerate(self._history_order_ids):
            rec = self._service._orders[order_id]
            eff_ready = self._service.effective_ready_at_iso(order_id)
            entries.append(
                OrderHistoryEntry(
                    index=idx,
                    order_id=rec.order_id,
                    order_type=rec.order_type,
                    canonical_hash=rec.canonical_hash,
                    payload=rec.payload,
                    placed_at_iso=rec.placed_at_iso,
                    placed_day=rec.placed_day,
                    ready_at_iso=eff_ready,
                    replicate_index=rec.replicate_index,
                    noise_seed=self._service._order_noise_seeds[order_id],
                    cost_cents=rec.cost_cents,
                    status=rec.status,
                )
            )
        return tuple(entries)

    @property
    def completed_results(self) -> tuple[OrderResult, ...]:
        self._service.advance_to_now()
        now_dt = self._clock.now
        out: list[OrderResult] = []
        for order_id in self._history_order_ids:
            res = self._service._results.get(order_id)
            if res is not None and datetime.fromisoformat(res.ready_at_iso) <= now_dt:
                out.append(res)
        return tuple(out)

    def _is_cultivation_order_type(self, order_type: str) -> bool:
        cat_entry = self._catalogue.get(order_type)
        entry_map = cat_entry if isinstance(cat_entry, Mapping) else None
        return _is_cultivation_order(
            order_type,
            entry_map,
            plugin=self._plugin,
            tier_id=self._tier_id,
        )

    def setup_minutes_for_order_type(self, order_type: str) -> int:
        if self._is_cultivation_order_type(order_type):
            return max(0, self._order_setup_minutes_cultivation)
        return max(0, self._order_setup_minutes_assay)

    def charge_wave_turn(self, compute_seconds: float = 0.0) -> None:
        """Charge one workstation interaction turn + request + optional foreground compute."""
        self._wave_turns += 1
        self._clock.charge_agent_turn(used_tools=True)
        self._ledger.record_request()
        if compute_seconds > 0.0:
            self._clock.charge_foreground_compute(float(compute_seconds))

    def place_order(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
        *,
        charge_turn_per_order: bool = True,
    ) -> OrderRecord:
        if isinstance(order_type, OrderRequest):
            req = order_type
        else:
            req = OrderRequest(order_type=str(order_type), payload=dict(payload or {}))

        if self._clock.deadline_reached:
            raise LabOrderRejected(
                f"project deadline {self._clock.deadline_iso} already reached"
            )
        if self._clock.hours_exhausted:
            raise LabOrderRejected("hours allocation exhausted")
        if self._ledger.requests_used >= self._ledger.request_allowance:
            raise LabOrderRejected(
                f"request allowance ({self._ledger.request_allowance}) reached"
            )

        try:
            record = self._service.place_order(req)
        except LabServiceError as exc:
            msg = exc.message
            if msg.startswith("Concurrent order limit"):
                msg = "c" + msg[1:]
            raise LabOrderRejected(msg) from exc

        if charge_turn_per_order:
            self._clock.charge_agent_turn(used_tools=True)
            self._ledger.record_request()

        if req.idempotency_key is None or record.order_id not in self._history_order_ids:
            self._history_order_ids.append(record.order_id)
        return record

    def wait_until(self, target_iso: str) -> str:
        self._clock.jump_to(target_iso)
        self._service.advance_to_now()
        return self._clock.now_iso

    def end_shift(self) -> str:
        self._clock.end_shift()
        self._service.advance_to_now()
        return self._clock.now_iso

    def get_result(self, order_id: str) -> OrderResult:
        self._service.advance_to_now()
        if order_id not in self._service._orders:
            raise LabOrderRejected(f"unknown order_id {order_id!r}")
        eff_ready_iso = self._service.effective_ready_at_iso(order_id)
        if self._clock.now < datetime.fromisoformat(eff_ready_iso):
            raise TemporalGateError(
                f"order {order_id} is not ready until {eff_ready_iso} "
                f"(current time {self._clock.now_iso})"
            )
        return self._service._results[order_id]

    def wait_for_order(self, order_id: str) -> OrderResult:
        if order_id not in self._service._orders:
            raise LabOrderRejected(f"unknown order_id {order_id!r}")
        eff_ready_iso = self._service.effective_ready_at_iso(order_id)
        ready_dt = datetime.fromisoformat(eff_ready_iso)
        if ready_dt > self._clock.now:
            self._clock.jump_to(eff_ready_iso)
        self._service.advance_to_now()
        return self.get_result(order_id)

    def wait_for_orders(self, order_ids: Sequence[str]) -> list[OrderResult]:
        """Wait until all ``order_ids`` are ready, then return their results."""
        if not order_ids:
            return []
        for oid in order_ids:
            if oid not in self._service._orders:
                raise LabOrderRejected(f"unknown order_id {oid!r}")
        max_dt = max(
            datetime.fromisoformat(self._service.effective_ready_at_iso(oid))
            for oid in order_ids
        )
        if max_dt > self._clock.now:
            self._clock.jump_to(max_dt.isoformat())
        self._service.advance_to_now()
        return [self.get_result(oid) for oid in order_ids]

    def place_and_wait(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
    ) -> OrderResult:
        rec = self.place_order(order_type, payload, charge_turn_per_order=True)
        return self.wait_for_order(rec.order_id)


def _default_lab_factory(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    run_seed: int,
) -> CertificationLabSession:
    return CertificationLabSession(plugin, world, tier_id, run_seed=run_seed)


# ---------------------------------------------------------------------------
# Canonical Scoring Dispatch Helpers
# ---------------------------------------------------------------------------


def _coerce_plan(plan: ProductionPlan | Mapping[str, Any]) -> ProductionPlan:
    if isinstance(plan, ProductionPlan):
        return plan
    return ProductionPlan(payload=dict(plan))


def _is_frozen_world(world: Any) -> bool:
    """Return True when ``world`` is an immutable frozen dataclass (safe to share without deepcopy)."""
    if not is_dataclass(world):
        return False
    params = getattr(world, "__dataclass_params__", None)
    return bool(getattr(params, "frozen", False))


_INNER_THREADS_PIN_LOCK = threading.Lock()
_INNER_THREADS_PIN_DEPTH = 0
_INNER_THREADS_PIN_SAVED: str | None = None


@contextlib.contextmanager
def _pin_solver_inner_threads(limit: int = 1) -> Iterator[None]:
    """Thread-safe refcounted guard pinning ``ORGANON_SOLVER_INNER_THREADS`` during outer-parallel phases."""
    global _INNER_THREADS_PIN_DEPTH, _INNER_THREADS_PIN_SAVED
    pin_val = str(max(1, int(limit)))
    with _INNER_THREADS_PIN_LOCK:
        if _INNER_THREADS_PIN_DEPTH == 0:
            _INNER_THREADS_PIN_SAVED = os.environ.get("ORGANON_SOLVER_INNER_THREADS")
            os.environ["ORGANON_SOLVER_INNER_THREADS"] = pin_val
        _INNER_THREADS_PIN_DEPTH += 1
    try:
        yield
    finally:
        with _INNER_THREADS_PIN_LOCK:
            _INNER_THREADS_PIN_DEPTH -= 1
            if _INNER_THREADS_PIN_DEPTH == 0:
                if _INNER_THREADS_PIN_SAVED is None:
                    os.environ.pop("ORGANON_SOLVER_INNER_THREADS", None)
                else:
                    os.environ["ORGANON_SOLVER_INNER_THREADS"] = _INNER_THREADS_PIN_SAVED
                _INNER_THREADS_PIN_SAVED = None


def _callable_kwarg_support(fn: Callable[..., Any]) -> tuple[bool, str | None]:
    """Inspect optional ``n_threads`` and ``need_metrics``/``return_metrics`` kwargs on a batch hook."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False, None
    supports_n_threads = "n_threads" in params
    if "need_metrics" in params:
        metrics_kw: str | None = "need_metrics"
    elif "return_metrics" in params:
        metrics_kw = "return_metrics"
    else:
        metrics_kw = None
    return supports_n_threads, metrics_kw


def _invoke_batched_outcomes(
    batch_fn: Callable[..., Sequence[BatchOutcome]],
    world: Any,
    tier_id: str,
    plan: ProductionPlan,
    seeds: Sequence[int],
    *,
    n_threads: int | None = None,
    need_metrics: bool = True,
    supports_n_threads: bool | None = None,
    metrics_kw: str | None = None,
) -> tuple[BatchOutcome, ...]:
    seeds_tuple = tuple(int(s) for s in seeds)
    if not seeds_tuple:
        return ()
    if supports_n_threads is None:
        supports_n_threads, metrics_kw = _callable_kwarg_support(batch_fn)
    kwargs: dict[str, Any] = {}
    if supports_n_threads and n_threads is not None:
        kwargs["n_threads"] = max(1, int(n_threads))
    if metrics_kw is not None:
        kwargs[metrics_kw] = bool(need_metrics)
    outcomes = tuple(batch_fn(world, tier_id, plan, seeds_tuple, **kwargs))
    if len(outcomes) != len(seeds_tuple):
        raise CertificateError(
            f"evaluate_production_batches returned {len(outcomes)} outcomes for {len(seeds_tuple)} seeds"
        )
    return outcomes


def _evaluate_batches(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan,
    seeds: Sequence[int],
    *,
    n_threads: int | None = None,
    need_metrics: bool = True,
) -> tuple[BatchOutcome, ...]:
    seeds_tuple = tuple(int(s) for s in seeds)
    if not seeds_tuple:
        return ()
    batch_fn = getattr(plugin, "evaluate_production_batches", None)
    if callable(batch_fn):
        return _invoke_batched_outcomes(
            batch_fn,
            world,
            tier_id,
            plan,
            seeds_tuple,
            n_threads=n_threads,
            need_metrics=need_metrics,
        )
    return tuple(
        plugin.evaluate_production_batch(world, tier_id, plan, s)
        for s in seeds_tuple
    )


class _PrecomputedBatchPluginProxy:
    """Zero-math-change proxy serving precomputed batched ``BatchOutcome`` rows to frozen ``workcell.scoring.decision``."""

    def __init__(
        self,
        inner: WorldPlugin,
        *,
        tier_id: str,
        plan: ProductionPlan,
        eval_seeds: Sequence[int],
        outcomes: Sequence[BatchOutcome],
    ) -> None:
        self._inner = inner
        self._tier_id = str(tier_id)
        self._plan_obj = plan
        self._plan_payload = plan.payload
        self._plan_hash: str | None = None
        self._outcomes_by_seed: dict[int, BatchOutcome] = {
            int(s): out for s, out in zip(eval_seeds, outcomes)
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _matches_plan(self, tier_id: str, plan: ProductionPlan | Mapping[str, Any]) -> bool:
        if str(tier_id) != self._tier_id:
            return False
        if plan is self._plan_obj:
            return True
        if isinstance(plan, ProductionPlan) and plan.payload is self._plan_payload:
            return True
        if self._plan_hash is None:
            self._plan_hash = canonical_sha256(self._plan_payload)
        payload = plan.payload if isinstance(plan, ProductionPlan) else plan
        return canonical_sha256(payload) == self._plan_hash

    def evaluate_production_batch(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan | Mapping[str, Any],
        batch_seed: int,
    ) -> BatchOutcome:
        if self._matches_plan(tier_id, plan):
            hit = self._outcomes_by_seed.get(int(batch_seed))
            if hit is not None:
                return hit
        plan_obj = _coerce_plan(plan)
        return self._inner.evaluate_production_batch(world, tier_id, plan_obj, int(batch_seed))


def _evaluate_decision_score_batched(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan | Mapping[str, Any] | None,
    *,
    lab_spent_dollars: float = 0.0,
    eval_seeds: Sequence[int] | None = None,
    v_standard: float | None = None,
    v_optimum: float | None = None,
    defaulted_to_sop: bool = False,
    allow_nonpositive_gap: bool = True,
    bootstrap_reps: int = 0,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    n_threads: int | None = None,
    **kwargs: Any,
) -> CampaignScore:
    """Run frozen ``evaluate_decision_score`` with vectorized ``evaluate_production_batches`` precomputation when available."""
    batch_fn = getattr(plugin, "evaluate_production_batches", None)
    if not callable(batch_fn):
        return evaluate_decision_score(
            world_plugin=plugin,
            world=world,
            tier_id=tier_id,
            plan=None if defaulted_to_sop else plan,
            optimum_plan=optimum_plan,
            lab_spent_dollars=lab_spent_dollars,
            batch_seeds=eval_seeds,
            v_standard=v_standard,
            v_optimum=v_optimum,
            defaulted_to_sop=defaulted_to_sop,
            allow_nonpositive_gap=allow_nonpositive_gap,
            bootstrap_reps=bootstrap_reps,
            **kwargs,
        )

    spent = float(lab_spent_dollars)
    if spent < 0.0 or not math.isfinite(spent):
        raise ValueError("lab_spent_dollars must be finite and non-negative")

    if eval_seeds is None:
        base_seed = int(getattr(world, "seed", 100_000))
        seeds_tuple = derive_production_seeds(abs(base_seed) + 100_000, DEFAULT_PRODUCTION_SEEDS_K)
    else:
        seeds_tuple = tuple(int(s) for s in eval_seeds)
        if not seeds_tuple:
            raise ValueError("batch_seeds must be non-empty")

    supports_nt, metrics_kw = _callable_kwarg_support(batch_fn)
    is_default = (plan is None) or bool(defaulted_to_sop)
    tier_cfg = plugin.tier_spec(tier_id)
    has_standard_sop = bool(tier_cfg.get("has_standard_sop", True))

    call_kwargs = dict(kwargs)
    std_out = call_kwargs.pop("standard_outcomes", None)
    opt_out = call_kwargs.pop("optimum_outcomes", None)
    std_batch_vals = call_kwargs.get("standard_batch_values")

    if (
        std_out is None
        and std_batch_vals is None
        and has_standard_sop
        and (v_standard is None or is_default)
    ):
        std_plan = plugin.standard_recipe(world, tier_id)
        std_out = _invoke_batched_outcomes(
            batch_fn,
            world,
            tier_id,
            std_plan,
            seeds_tuple,
            n_threads=n_threads,
            need_metrics=False,
            supports_n_threads=supports_nt,
            metrics_kw=metrics_kw,
        )

    if opt_out is None and v_optimum is None and optimum_plan is not None:
        opt_obj = _coerce_plan(optimum_plan)
        opt_out = _invoke_batched_outcomes(
            batch_fn,
            world,
            tier_id,
            opt_obj,
            seeds_tuple,
            n_threads=n_threads,
            need_metrics=False,
            supports_n_threads=supports_nt,
            metrics_kw=metrics_kw,
        )

    scorer_plugin: WorldPlugin = plugin
    plan_arg: ProductionPlan | Mapping[str, Any] | None = None if defaulted_to_sop else plan
    if not is_default and plan_arg is not None:
        plan_obj = _coerce_plan(plan_arg)
        ok, _ = plugin.validate_plan(world, tier_id, plan_obj.payload)
        if ok:
            plan_out = _invoke_batched_outcomes(
                batch_fn,
                world,
                tier_id,
                plan_obj,
                seeds_tuple,
                n_threads=n_threads,
                need_metrics=False,
                supports_n_threads=supports_nt,
                metrics_kw=metrics_kw,
            )
            scorer_plugin = _PrecomputedBatchPluginProxy(  # type: ignore[assignment]
                plugin,
                tier_id=tier_id,
                plan=plan_obj,
                eval_seeds=seeds_tuple,
                outcomes=plan_out,
            )
            plan_arg = plan_obj

    return evaluate_decision_score(
        world_plugin=scorer_plugin,
        world=world,
        tier_id=tier_id,
        plan=plan_arg,
        optimum_plan=optimum_plan,
        lab_spent_dollars=lab_spent_dollars,
        batch_seeds=seeds_tuple,
        standard_outcomes=std_out,
        optimum_outcomes=opt_out,
        v_standard=v_standard,
        v_optimum=v_optimum,
        defaulted_to_sop=defaulted_to_sop,
        allow_nonpositive_gap=allow_nonpositive_gap,
        bootstrap_reps=bootstrap_reps,
        **call_kwargs,
    )


def _resolve_target_non_negative_map(
    plugin: WorldPlugin,
    tier_id: str,
) -> dict[str, bool]:
    targets = tuple(str(t) for t in plugin.prediction_targets)
    nn_map: dict[str, bool] = {t: True for t in targets}
    fn = getattr(plugin, "target_specs", None)
    if not callable(fn):
        return nn_map
    try:
        specs = fn(tier_id)
    except TypeError:
        try:
            specs = fn()
        except Exception:
            return nn_map
    except Exception:
        return nn_map
    if isinstance(specs, Mapping):
        for t in targets:
            spec = specs.get(t)
            if spec is not None:
                nn_map[t] = (
                    bool(spec.get("non_negative", True))
                    if isinstance(spec, Mapping)
                    else bool(getattr(spec, "non_negative", True))
                )
    elif isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)):
        for item in specs:
            name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
            if name in nn_map:
                nn_map[str(name)] = (
                    bool(item.get("non_negative", True))
                    if isinstance(item, Mapping)
                    else bool(getattr(item, "non_negative", True))
                )
    return nn_map


def _validate_predictions_per_target(
    predictions: Sequence[Mapping[str, Sequence[float]]],
    nn_map: Mapping[str, bool],
) -> str | None:
    for case_idx, pred in enumerate(predictions):
        for target_name, must_be_nn in nn_map.items():
            if not must_be_nn or target_name not in pred:
                continue
            for qv in pred[target_name]:
                if float(qv) < 0.0:
                    return (
                        f"case {case_idx} target {target_name!r} quantile {float(qv)} "
                        f"must be non-negative."
                    )
    return None


def _wrap_predictor_for_per_target_non_negativity(
    predict_fn: PredictorFn | None,
    nn_map: Mapping[str, bool],
) -> PredictorFn | None:
    if predict_fn is None or all(nn_map.values()):
        return predict_fn

    def _checked_predict(cond: ConditionSpec | Mapping[str, Any]) -> Any:
        out = predict_fn(cond)
        if isinstance(out, Mapping):
            for target_name, must_be_nn in nn_map.items():
                if not must_be_nn or target_name not in out:
                    continue
                vals = out[target_name]
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    for qv in vals:
                        if (
                            not isinstance(qv, bool)
                            and isinstance(qv, (int, float))
                            and float(qv) < 0.0
                        ):
                            raise ValueError(
                                f"target {target_name!r} quantile {float(qv)} must be non-negative."
                            )
        return out

    return _checked_predict


def _fallback_reference_plan(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    space: Sequence[PlanParameterSpec] | None = None,
) -> tuple[ProductionPlan, bool]:
    """Return a legal reference ``ProductionPlan`` without failing on ``has_standard_sop=False``."""
    tier_spec = dict(plugin.tier_spec(tier_id))
    has_sop = bool(tier_spec.get("has_standard_sop", True))
    if has_sop:
        plan = plugin.standard_recipe(world, tier_id)
        ok, _ = plugin.validate_plan(world, tier_id, plan.payload)
        return plan, bool(ok)
    for key in ("standard_recipe", "baseline_recipe", "nominal_recipe"):
        raw = tier_spec.get(key)
        if isinstance(raw, Mapping) and raw:
            cand = ProductionPlan(payload=dict(raw))
            ok, _ = plugin.validate_plan(world, tier_id, cand.payload)
            if ok:
                return cand, True
    try:
        plan = plugin.standard_recipe(world, tier_id)
        ok, _ = plugin.validate_plan(world, tier_id, plan.payload)
        if ok:
            return plan, True
    except (NotImplementedError, KeyError, ValueError, RuntimeError, AttributeError):
        plan = None
    resolved_space = tuple(space) if space is not None else infer_plan_search_space(plugin, world, tier_id)
    if resolved_space:
        midpoint_payload: dict[str, Any] = {}
        for s in resolved_space:
            if s.kind == "categorical":
                midpoint_payload[s.name] = s.choices[len(s.choices) // 2]
            elif s.kind == "integer":
                midpoint_payload[s.name] = int(round(0.5 * (s.low + s.high)))
            else:
                midpoint_payload[s.name] = float(0.5 * (s.low + s.high))
        cand = ProductionPlan(payload=midpoint_payload)
        ok, _ = plugin.validate_plan(world, tier_id, cand.payload)
        if ok:
            return cand, True
    if plan is not None:
        return plan, False
    return ProductionPlan(payload={}), False


def _call_decision_scorer(
    score_decision_fn: DecisionScoringFn | None,
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan | Mapping[str, Any] | None,
    *,
    lab_spent_dollars: float,
    v_standard: float,
    v_optimum: float,
    eval_seeds: Sequence[int],
    defaulted_to_sop: bool = False,
    n_threads: int | None = None,
) -> CampaignScore:
    if score_decision_fn is None:
        return _evaluate_decision_score_batched(
            plugin,
            world,
            tier_id,
            plan,
            lab_spent_dollars=lab_spent_dollars,
            eval_seeds=eval_seeds,
            v_standard=v_standard,
            v_optimum=v_optimum,
            defaulted_to_sop=defaulted_to_sop,
            allow_nonpositive_gap=True,
            bootstrap_reps=0,
            n_threads=n_threads,
        )
    res = score_decision_fn(
        plugin,
        world,
        tier_id,
        None if plan is None else _coerce_plan(plan),
        lab_spent_dollars=lab_spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=defaulted_to_sop,
    )
    if isinstance(res, tuple):
        return res[0]
    return res


def _call_prediction_scorer(
    score_predictions_fn: PredictionScoringFn | None,
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    predict_fn: PredictorFn | None,
    *,
    realizations_per_case: int,
    seed: int,
    missing_script: bool = False,
    marginal_quantiles: Mapping[str, tuple[float, float, float, float, float]] | None = None,
) -> PredictionScore:
    if score_predictions_fn is None:
        nn_map = _resolve_target_non_negative_map(plugin, tier_id)
        all_nn = all(nn_map.values())
        checked_predict = _wrap_predictor_for_per_target_non_negativity(predict_fn, nn_map)
        return score_predictions_callable(
            predict_fn=checked_predict,
            world_plugin=plugin,
            world=world,
            tier_id=tier_id,
            k_realizations=realizations_per_case,
            seed=seed,
            missing_script=missing_script,
            marginal_quantiles=marginal_quantiles,
            require_non_negative=all_nn,
        )
    return score_predictions_fn(
        plugin,
        world,
        tier_id,
        predict_fn,
        realizations_per_case=realizations_per_case,
        seed=seed,
        missing_script=missing_script,
        marginal_quantiles=marginal_quantiles,
    )


def _condition_sub_stratum(cond: Any) -> str:
    """Extract normalized ``sub_stratum`` label from a ConditionSpec or parameter mapping."""
    val = getattr(cond, "sub_stratum", None)
    if val is None and isinstance(getattr(cond, "parameters", None), Mapping):
        val = cond.parameters.get("sub_stratum")
    return str(val or "").strip().lower()


class _BoundarySubsetPluginProxy:
    """Expose only ``near_release_boundary`` cases from ``sealed_conditions`` for canonical scoring."""

    def __init__(self, inner: WorldPlugin, cases: Sequence[Any]) -> None:
        self._inner = inner
        self._cases = tuple(cases)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def sealed_conditions(self, world: Any, tier_id: str) -> tuple[Any, ...]:
        _ = world, tier_id
        return self._cases


def compute_boundary_p(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    predict_fn: PredictorFn | None,
    *,
    realizations_per_case: int,
    seed: int,
    marginal_quantiles: Mapping[str, tuple[float, float, float, float, float]] | None = None,
) -> tuple[float | None, int]:
    """Compute prediction score ``P`` restricted to ``near_release_boundary`` cases when present."""
    sealed_fn = getattr(plugin, "sealed_conditions", None)
    if not callable(sealed_fn):
        return None, 0
    try:
        all_cases = tuple(sealed_fn(world, tier_id))
    except Exception:
        return None, 0
    boundary_cases = tuple(
        c for c in all_cases if _condition_sub_stratum(c) == "near_release_boundary"
    )
    n_boundary = len(boundary_cases)
    if n_boundary == 0:
        return None, 0
    if predict_fn is None:
        return -100.0, n_boundary
    if not callable(getattr(plugin, "true_condition_realizations", None)):
        return None, n_boundary
    proxy: WorldPlugin = _BoundarySubsetPluginProxy(plugin, boundary_cases)  # type: ignore[assignment]
    try:
        nn_map = _resolve_target_non_negative_map(plugin, tier_id)
        all_nn = all(nn_map.values())
        checked_predict = _wrap_predictor_for_per_target_non_negativity(predict_fn, nn_map)
        b_res = score_predictions_callable(
            predict_fn=checked_predict,
            world_plugin=proxy,
            world=world,
            tier_id=tier_id,
            k_realizations=realizations_per_case,
            seed=seed,
            bootstrap_reps=0,
            marginal_quantiles=marginal_quantiles,
            require_non_negative=all_nn,
        )
        return float(b_res.p_score), n_boundary
    except ValueError:
        return None, n_boundary


# ---------------------------------------------------------------------------
# 1. S1 Bound & World Gates 1-4
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanParameterSpec:
    """Descriptor for one decision variable in a world's ``ProductionPlan``."""

    name: str
    kind: str = "continuous"  # "continuous", "integer", "categorical"
    low: float = 0.0
    high: float = 1.0
    choices: tuple[Any, ...] = ()


def infer_plan_search_space(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
) -> tuple[PlanParameterSpec, ...]:
    """Infer a legal ``ProductionPlan`` search space from world specs."""
    if hasattr(plugin, "plan_search_space"):
        raw_space = plugin.plan_search_space(tier_id)  # type: ignore[attr-defined]
        specs: list[PlanParameterSpec] = []
        for item in raw_space:
            if isinstance(item, PlanParameterSpec):
                specs.append(item)
            elif isinstance(item, Mapping):
                specs.append(
                    PlanParameterSpec(
                        name=str(item["name"]),
                        kind=str(item.get("kind", "continuous")),
                        low=float(item.get("low", 0.0)),
                        high=float(item.get("high", 1.0)),
                        choices=tuple(item.get("choices", ())),
                    )
                )
        if specs:
            return tuple(specs)

    tier_spec = plugin.tier_spec(tier_id)
    env_spec = plugin.envelope_spec(tier_id)
    has_sop = bool(tier_spec.get("has_standard_sop", True))
    explicit_bounds = (
        tier_spec.get("plan_bounds")
        or tier_spec.get("decision_bounds")
        or tier_spec.get("recipe_bounds")
        or {}
    )
    env_bounds = env_spec.get("bounds", {})
    discrete = tier_spec.get("plan_discrete") or env_spec.get("discrete") or {}
    if has_sop:
        std_payload: Mapping[str, Any] = plugin.standard_recipe(world, tier_id).payload
    else:
        std_payload = {}
        for key in ("standard_recipe", "baseline_recipe", "nominal_recipe"):
            raw = tier_spec.get(key)
            if isinstance(raw, Mapping) and raw:
                std_payload = dict(raw)
                break
        if not std_payload and not (explicit_bounds or env_bounds or discrete):
            try:
                std_payload = plugin.standard_recipe(world, tier_id).payload
            except (NotImplementedError, KeyError, ValueError, RuntimeError, AttributeError):
                std_payload = {}

    if not std_payload:
        specs = []
        param_names: list[str] = []
        for mapping in (discrete, explicit_bounds, env_bounds):
            for name in mapping:
                if name not in param_names:
                    param_names.append(str(name))
        for name in param_names:
            if name in discrete:
                choices = tuple(discrete[name])
                specs.append(PlanParameterSpec(name=name, kind="categorical", choices=choices))
            elif name in explicit_bounds:
                lo, hi = explicit_bounds[name]
                kind = (
                    "integer"
                    if isinstance(lo, int) and isinstance(hi, int) and not isinstance(lo, bool) and not isinstance(hi, bool)
                    else "continuous"
                )
                specs.append(PlanParameterSpec(name=name, kind=kind, low=float(lo), high=float(hi)))
            elif name in env_bounds:
                lo, hi = env_bounds[name]
                kind = (
                    "integer"
                    if isinstance(lo, int) and isinstance(hi, int) and not isinstance(lo, bool) and not isinstance(hi, bool)
                    else "continuous"
                )
                specs.append(PlanParameterSpec(name=name, kind=kind, low=float(lo), high=float(hi)))
        return tuple(specs)

    specs = []
    for name, default_val in std_payload.items():
        if name in discrete:
            choices = tuple(discrete[name])
            specs.append(PlanParameterSpec(name=name, kind="categorical", choices=choices))
        elif name in explicit_bounds:
            lo, hi = explicit_bounds[name]
            kind = "integer" if isinstance(default_val, int) and not isinstance(default_val, bool) else "continuous"
            specs.append(PlanParameterSpec(name=name, kind=kind, low=float(lo), high=float(hi)))
        elif name in env_bounds:
            lo, hi = env_bounds[name]
            kind = "integer" if isinstance(default_val, int) and not isinstance(default_val, bool) else "continuous"
            specs.append(PlanParameterSpec(name=name, kind=kind, low=float(lo), high=float(hi)))
        elif isinstance(default_val, bool):
            specs.append(PlanParameterSpec(name=name, kind="categorical", choices=(False, True)))
        elif isinstance(default_val, int):
            hi = max(10, abs(default_val) * 3)
            lo = 0 if default_val >= 0 else -hi
            specs.append(PlanParameterSpec(name=name, kind="integer", low=float(lo), high=float(hi)))
        elif isinstance(default_val, float):
            hi = max(1.0, abs(default_val) * 4.0)
            lo = 0.0 if default_val >= 0.0 else -hi
            specs.append(PlanParameterSpec(name=name, kind="continuous", low=lo, high=hi))
        else:
            specs.append(PlanParameterSpec(name=name, kind="categorical", choices=(default_val,)))
    return tuple(specs)


def _vector_to_plan(
    vec: Sequence[float],
    space: Sequence[PlanParameterSpec],
) -> ProductionPlan:
    payload: dict[str, Any] = {}
    for val, spec in zip(vec, space):
        if spec.kind == "categorical":
            if not spec.choices:
                raise CertificateError(f"categorical parameter {spec.name!r} has no choices")
            idx = min(len(spec.choices) - 1, max(0, int(math.floor(float(val)))))
            payload[spec.name] = spec.choices[idx]
        elif spec.kind == "integer":
            clipped = min(spec.high, max(spec.low, float(val)))
            payload[spec.name] = int(round(clipped))
        else:
            payload[spec.name] = float(min(spec.high, max(spec.low, float(val))))
    return ProductionPlan(payload=payload)


def _plan_to_vector(
    plan: ProductionPlan,
    space: Sequence[PlanParameterSpec],
) -> np.ndarray:
    vec: list[float] = []
    for spec in space:
        val = plan.payload[spec.name]
        if spec.kind == "categorical":
            idx = list(spec.choices).index(val) if val in spec.choices else 0
            vec.append(float(idx) + 0.5)
        else:
            vec.append(float(val))
    return np.asarray(vec, dtype=float)


def _space_bounds(space: Sequence[PlanParameterSpec]) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for spec in space:
        if spec.kind == "categorical":
            bounds.append((0.0, float(max(1, len(spec.choices))) - 1e-6))
        elif spec.kind == "integer":
            bounds.append((spec.low - 0.49, spec.high + 0.49))
        else:
            bounds.append((spec.low, spec.high))
    return bounds


def _unit_to_plan(
    u_vec: Sequence[float],
    space: Sequence[PlanParameterSpec],
) -> ProductionPlan:
    return ProductionPlan(payload=_unit_to_payload(u_vec, space))


def _plan_to_unit(
    plan: ProductionPlan,
    space: Sequence[PlanParameterSpec],
) -> np.ndarray:
    return _payload_to_unit(plan.payload, space)


@dataclass(frozen=True)
class S1BoundResult:
    """Certification result for S1 Bound and World Gates 1-4 + R5 standard-recipe checks."""

    passed: bool
    v_optimum: float
    v_optimizer_a: float
    v_optimizer_b: float
    v_standard: float
    optimizer_rel_gap: float
    eval_se_dollars: float
    eval_se_d_points: float
    range_to_se_ratio: float
    luck_floor_fraction: float
    standard_mean_batch_value: float
    standard_rejection_prob: float
    standard_intact_fraction_mean: float | None
    gate_1_bound_certified: bool
    gate_2_r5_standard_positive: bool
    gate_3_luck_floor_passed: bool
    gate_4_range_passed: bool
    optimum_plan: ProductionPlan
    optimizer_a_plan: ProductionPlan
    optimizer_b_plan: ProductionPlan
    n_eval_seeds: int
    n_random_plans: int
    failures: tuple[str, ...] = ()
    has_standard_sop: bool = True
    vstar_interlock_rate: float = 0.0
    vstar_rejection_prob: float = 0.0
    optimum_outcomes: tuple[BatchOutcome, ...] = field(default=(), repr=False, compare=False)
    standard_outcomes: tuple[BatchOutcome, ...] = field(default=(), repr=False, compare=False)


def certify_s1_bound_normalized(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    search_space: Sequence[PlanParameterSpec] | None = None,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    n_search_seeds: int | None = None,
    n_random_plans: int = 200,
    max_luck_fraction: float = 0.02,
    optimizer_tol: float = 0.01,
    min_range_se_multiple: float = 20.0,
    seed: int = 101,
    de_maxiter: int = 55,
    de_popsize: int = 12,
    n_sobol_starts: int = 512,
    n_local_polishes: int = 8,
    local_maxfev: int | None = None,
    require_graded_band_if_present: bool = True,
    has_standard_sop: bool | None = None,
    known_plans: Sequence[ProductionPlan | Mapping[str, Any]] | None = None,
    max_workers: int = 1,
    n_sharp_polish_seeds: int | None = None,
    sharp_polish: bool = True,
) -> S1BoundResult:
    """Certify best-known reference optimum ``V*`` with dual optimizers strictly in normalized ``[0, 1]^d``.

    During global search, uses ``plugin.evaluate_production_batch_expected(...)`` when
    available (falling back cleanly to ``plugin.evaluate_production_batch``). When a
    smooth proxy is active, runs a bounded sharp-objective (``need_metrics=False``,
    true ``evaluate_production_batches``) multi-basin screen + Powell polish on a
    larger batch subsample (e.g., 128 Gold / 32 fast) before evaluating top candidate
    basins from both optimizers plus SOP and ``known_plans`` on the exact discrete ``K``
    CRN seeds (``base = 100_000``). Supports ``has_standard_sop=False`` (``V0 = 0.0``).
    """
    space = tuple(search_space) if search_space is not None else infer_plan_search_space(plugin, world, tier_id)
    dim = len(space)
    unit_bounds: list[tuple[float, float]] = [(0.0, 1.0)] * dim
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))

    exp_hook = getattr(plugin, "evaluate_production_batch_expected", None)
    has_smooth_expected = callable(exp_hook) and (
        getattr(type(plugin), "evaluate_production_batch_expected", None)
        is not getattr(WorldPlugin, "evaluate_production_batch_expected", None)
    )
    if has_smooth_expected:
        if n_search_seeds is None or int(n_search_seeds) > 16:
            search_count = min(n_eval_seeds, 16)
        else:
            search_count = min(n_eval_seeds, max(1, int(n_search_seeds)))
    else:
        search_count = (
            n_eval_seeds
            if n_search_seeds is None
            else min(n_eval_seeds, max(1, int(n_search_seeds)))
        )
    search_seeds = eval_seeds[:search_count]

    tier_spec = dict(plugin.tier_spec(tier_id))
    n_batches = int(tier_spec.get("n_batches", 1))
    resolved_has_sop = (
        bool(tier_spec.get("has_standard_sop", True))
        if has_standard_sop is None
        else bool(has_standard_sop)
    )

    if resolved_has_sop:
        std_plan: ProductionPlan | None = plugin.standard_recipe(world, tier_id)
        std_ok, std_err = plugin.validate_plan(world, tier_id, std_plan.payload)
        if not std_ok:
            raise CertificateError(f"standard recipe failed plan validation: {std_err}")
    else:
        std_plan = None
        std_ok = False
        for key in ("standard_recipe", "baseline_recipe", "nominal_recipe"):
            raw = tier_spec.get(key)
            if isinstance(raw, Mapping) and raw:
                cand_ref = ProductionPlan(payload=dict(raw))
                cand_ok, _ = plugin.validate_plan(world, tier_id, cand_ref.payload)
                if cand_ok:
                    std_plan = cand_ref
                    std_ok = True
                    break
        if not std_ok:
            try:
                cand_std = plugin.standard_recipe(world, tier_id)
                cand_ok, _ = plugin.validate_plan(world, tier_id, cand_std.payload)
                std_plan = cand_std if cand_ok else None
                std_ok = bool(cand_ok)
            except (NotImplementedError, KeyError, ValueError, RuntimeError, AttributeError):
                std_plan = None
                std_ok = False

    workers = max(1, int(max_workers))
    frozen_world = _is_frozen_world(world)
    tls = threading.local()

    def _local_world() -> Any:
        if workers <= 1 or frozen_world:
            return world
        lw = getattr(tls, "world", None)
        if lw is None:
            lw = copy.deepcopy(world)
            tls.world = lw
        return lw

    batch_hook = getattr(plugin, "evaluate_production_batches", None)
    has_batched_eval = callable(batch_hook)
    exp_supports_n_threads, _ = (
        _callable_kwarg_support(exp_hook)
        if (has_smooth_expected and callable(exp_hook))
        else (False, None)
    )
    batch_supports_n_threads, batch_metrics_kw = (
        _callable_kwarg_support(batch_hook) if has_batched_eval else (False, None)
    )

    def _eval_batch_outcomes(
        plan: ProductionPlan,
        seeds_to_use: Sequence[int],
        *,
        world_arg: Any | None = None,
        n_threads: int | None = None,
        need_metrics: bool = True,
    ) -> tuple[BatchOutcome, ...]:
        resolved_world = world if world_arg is None else world_arg
        resolved_threads = workers if n_threads is None else max(1, int(n_threads))
        if has_batched_eval and callable(batch_hook):
            return _invoke_batched_outcomes(
                batch_hook,
                resolved_world,
                tier_id,
                plan,
                seeds_to_use,
                n_threads=resolved_threads,
                need_metrics=need_metrics,
                supports_n_threads=batch_supports_n_threads,
                metrics_kw=batch_metrics_kw,
            )
        if resolved_threads <= 1 or len(seeds_to_use) < 8:
            return _evaluate_batches(
                plugin,
                resolved_world,
                tier_id,
                plan,
                seeds_to_use,
                n_threads=resolved_threads,
                need_metrics=need_metrics,
            )
        with ThreadPoolExecutor(max_workers=resolved_threads) as ex:
            return tuple(
                ex.map(
                    lambda s: plugin.evaluate_production_batch(_local_world(), tier_id, plan, int(s)),
                    seeds_to_use,
                )
            )

    if resolved_has_sop:
        assert std_plan is not None
        std_outcomes = _eval_batch_outcomes(
            std_plan,
            eval_seeds,
            n_threads=workers,
            need_metrics=True,
        )
        std_vals = np.array([o.batch_value_dollars for o in std_outcomes], dtype=float)
        std_mean_batch = float(np.mean(std_vals))
        v_standard = float(n_batches * std_mean_batch)
        std_rejection_prob = float(np.mean([1.0 if o.rejected else 0.0 for o in std_outcomes]))
        intact_vals = [
            float(o.metrics["intact_fraction"])
            for o in std_outcomes
            if "intact_fraction" in o.metrics
        ]
        std_intact_mean = float(np.mean(intact_vals)) if intact_vals else None
    else:
        std_outcomes = ()
        std_vals = np.zeros(len(eval_seeds), dtype=float)
        std_mean_batch = 0.0
        v_standard = 0.0
        std_rejection_prob = 0.0
        std_intact_mean = None

    def _mean_campaign_search(
        plan: ProductionPlan,
        seeds_to_use: Sequence[int],
        *,
        inner_threads: int = 1,
    ) -> float:
        lw = _local_world()
        ok, _ = plugin.validate_plan(lw, tier_id, plan.payload)
        if not ok:
            return -1e18
        if has_smooth_expected and callable(exp_hook):
            try:
                if exp_supports_n_threads:
                    expected_mean = exp_hook(
                        lw,
                        tier_id,
                        plan,
                        seeds_to_use,
                        n_threads=max(1, int(inner_threads)),
                    )
                else:
                    expected_mean = exp_hook(lw, tier_id, plan, seeds_to_use)
                if isinstance(expected_mean, (int, float)) and not isinstance(expected_mean, bool):
                    return float(n_batches * float(expected_mean))
                if isinstance(expected_mean, BatchOutcome):
                    return float(n_batches * float(expected_mean.batch_value_dollars))
            except TypeError:
                # Fallback if custom plugin implemented single-seed evaluate_production_batch_expected(world, tier, plan, seed)
                vals_exp: list[float] = []
                for s in seeds_to_use:
                    out = exp_hook(lw, tier_id, plan, int(s))
                    vals_exp.append(
                        float(out.batch_value_dollars)
                        if isinstance(out, BatchOutcome)
                        else float(out)
                    )
                return float(n_batches * np.mean(vals_exp))
        if has_batched_eval and callable(batch_hook):
            outs = _invoke_batched_outcomes(
                batch_hook,
                lw,
                tier_id,
                plan,
                seeds_to_use,
                n_threads=max(1, int(inner_threads)),
                need_metrics=False,
                supports_n_threads=batch_supports_n_threads,
                metrics_kw=batch_metrics_kw,
            )
            return float(n_batches * np.mean([o.batch_value_dollars for o in outs]))
        outs = [plugin.evaluate_production_batch(lw, tier_id, plan, int(s)) for s in seeds_to_use]
        return float(n_batches * np.mean([o.batch_value_dollars for o in outs]))

    def _mean_campaign_sharp(
        plan: ProductionPlan,
        seeds_to_use: Sequence[int],
        *,
        inner_threads: int = 1,
    ) -> float:
        lw = _local_world()
        ok, _ = plugin.validate_plan(lw, tier_id, plan.payload)
        if not ok:
            return -1e18
        if has_batched_eval and callable(batch_hook):
            outs = _invoke_batched_outcomes(
                batch_hook,
                lw,
                tier_id,
                plan,
                seeds_to_use,
                n_threads=max(1, int(inner_threads)),
                need_metrics=False,
                supports_n_threads=batch_supports_n_threads,
                metrics_kw=batch_metrics_kw,
            )
            return float(n_batches * np.mean([o.batch_value_dollars for o in outs]))
        outs = [plugin.evaluate_production_batch(lw, tier_id, plan, int(s)) for s in seeds_to_use]
        return float(n_batches * np.mean([o.batch_value_dollars for o in outs]))

    def _make_neg_unit_obj(
        seeds_to_use: Sequence[int],
        *,
        inner_threads: int,
        use_sharp: bool = False,
    ) -> Callable[[np.ndarray], float]:
        eval_fn = _mean_campaign_sharp if use_sharp else _mean_campaign_search

        def _obj(u_vec: np.ndarray) -> float:
            u_arr = np.asarray(u_vec, dtype=float)
            u_clip = np.clip(u_arr, 0.0, 1.0)
            penalty = float(np.sum((u_arr - u_clip) ** 2)) * 1e6
            plan = _unit_to_plan(u_clip, space)
            return -eval_fn(plan, seeds_to_use, inner_threads=inner_threads) + penalty

        return _obj

    _neg_unit_search_parallel = _make_neg_unit_obj(search_seeds, inner_threads=1)
    _neg_unit_search_single = _make_neg_unit_obj(search_seeds, inner_threads=workers)
    search_supports_inner_threads = exp_supports_n_threads or (
        not has_smooth_expected and batch_supports_n_threads
    )

    polish_fev = int(local_maxfev) if local_maxfev is not None else max(700, 80 * max(1, dim))
    use_progressive_sharp = bool(has_smooth_expected and sharp_polish and dim >= 1 and len(eval_seeds) > 0)
    smooth_polish_fev = (
        min(polish_fev, max(160, 18 * dim))
        if (use_progressive_sharp and local_maxfev is None)
        else polish_fev
    )

    def _run_tracked_minimize(
        obj_fn: Callable[[np.ndarray], float],
        start_u: np.ndarray,
        method: str,
        max_fev: int,
        *,
        ftol: float = 1e-5,
        xtol: float = 1e-4,
    ) -> tuple[float, np.ndarray]:
        x0 = np.clip(np.asarray(start_u, dtype=float), 0.0, 1.0)
        best_state = [float(obj_fn(x0)), x0.copy()]
        fev_count = [1]
        hard_limit = max(1, int(max_fev) + max(32, 4 * dim))

        class _BudgetStop(Exception):
            pass

        def _tracked(u_vec: np.ndarray) -> float:
            if fev_count[0] >= hard_limit:
                raise _BudgetStop()
            fev_count[0] += 1
            val = float(obj_fn(u_vec))
            if val < best_state[0]:
                u_arr = np.asarray(u_vec, dtype=float)
                if np.all((u_arr >= 0.0) & (u_arr <= 1.0)):
                    best_state[0] = val
                    best_state[1] = u_arr.copy()
                else:
                    if fev_count[0] < hard_limit:
                        fev_count[0] += 1
                        u_c = np.clip(u_arr, 0.0, 1.0)
                        v_c = float(obj_fn(u_c))
                        if v_c < best_state[0]:
                            best_state[0] = v_c
                            best_state[1] = u_c.copy()
            return val

        if method == "L-BFGS-B":
            opts: dict[str, Any] = {"maxiter": max(40, max_fev // max(1, dim + 1)), "ftol": 1e-8}
        elif method == "Nelder-Mead":
            opts = {"maxfev": max_fev, "fatol": ftol, "xatol": xtol}
        else:
            opts = {"maxfev": max_fev, "ftol": ftol, "xtol": xtol}
        try:
            res = minimize(
                _tracked,
                x0=x0,
                method=method,
                bounds=unit_bounds if method == "L-BFGS-B" else None,
                options=opts,
            )
            u_res = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
            if fev_count[0] < hard_limit:
                v_res = float(obj_fn(u_res))
                if v_res < best_state[0]:
                    return v_res, u_res
        except _BudgetStop:
            pass
        return float(best_state[0]), best_state[1]

    def _polish_unit_basin(
        start_u: np.ndarray,
        method: str,
        *,
        inner_threads: int = 1,
    ) -> tuple[float, np.ndarray]:
        if inner_threads == workers:
            obj_fn = _neg_unit_search_single
        elif inner_threads == 1:
            obj_fn = _neg_unit_search_parallel
        else:
            obj_fn = _make_neg_unit_obj(search_seeds, inner_threads=inner_threads)
        return _run_tracked_minimize(obj_fn, start_u, method, smooth_polish_fev)

    valid_known_plans: list[ProductionPlan] = []
    for raw_kp in known_plans or ():
        kp = _coerce_plan(raw_kp)
        kp_ok, _ = plugin.validate_plan(world, tier_id, kp.payload)
        if kp_ok:
            valid_known_plans.append(kp)

    use_high_d_sharp_de = bool(
        dim >= 8 and has_smooth_expected and sharp_polish and len(eval_seeds) > 0
    )

    if use_high_d_sharp_de:
        if n_sharp_polish_seeds is not None:
            resolved_sharp_k = min(len(eval_seeds), max(1, int(n_sharp_polish_seeds)))
        elif len(eval_seeds) >= 128:
            resolved_sharp_k = min(len(eval_seeds), 128)
        else:
            resolved_sharp_k = min(
                len(eval_seeds),
                max(len(search_seeds), min(32, max(1, len(eval_seeds) // 2))),
            )
        sharp_stage1_k = min(
            resolved_sharp_k,
            max(len(search_seeds), 48 if len(eval_seeds) >= 256 else len(search_seeds)),
        )
        sharp_stage2_k = resolved_sharp_k
        # Disjoint CRN seed blocks prevent cliff overfitting from Stage 2B -> Stage 2C -> Stage 2D
        # when n_eval_seeds is large (e.g., Gold K=2,000: [0:48] -> [48:176] -> [176:304] -> exact 2,000).
        if len(eval_seeds) >= sharp_stage1_k + sharp_stage2_k + resolved_sharp_k:
            sharp_stage1_seeds = eval_seeds[0:sharp_stage1_k]
            sharp_stage2_seeds = eval_seeds[sharp_stage1_k : sharp_stage1_k + sharp_stage2_k]
            sharp_verify_seeds = eval_seeds[
                sharp_stage1_k + sharp_stage2_k : sharp_stage1_k + sharp_stage2_k + resolved_sharp_k
            ]
        elif len(eval_seeds) >= sharp_stage1_k + sharp_stage2_k:
            sharp_stage1_seeds = eval_seeds[0:sharp_stage1_k]
            sharp_stage2_seeds = eval_seeds[sharp_stage1_k : sharp_stage1_k + sharp_stage2_k]
            sharp_verify_seeds = eval_seeds[:resolved_sharp_k]
        else:
            sharp_stage1_seeds = eval_seeds[:sharp_stage1_k]
            sharp_stage2_seeds = eval_seeds[:sharp_stage2_k]
            sharp_verify_seeds = eval_seeds[:resolved_sharp_k]

        neg_sm_par = _make_neg_unit_obj(search_seeds, inner_threads=1, use_sharp=False)
        neg_sm_single = _make_neg_unit_obj(search_seeds, inner_threads=workers, use_sharp=False)
        neg_sh1_par = _make_neg_unit_obj(sharp_stage1_seeds, inner_threads=1, use_sharp=True)
        neg_sh1_single = _make_neg_unit_obj(sharp_stage1_seeds, inner_threads=workers, use_sharp=True)
        neg_sh2_par = _make_neg_unit_obj(sharp_stage2_seeds, inner_threads=1, use_sharp=True)
        neg_sh2_single = _make_neg_unit_obj(sharp_stage2_seeds, inner_threads=workers, use_sharp=True)
        neg_shv_par = _make_neg_unit_obj(sharp_verify_seeds, inner_threads=1, use_sharp=True)
        neg_shv_single = _make_neg_unit_obj(sharp_verify_seeds, inner_threads=workers, use_sharp=True)

        sm_pop = max(4, min(int(de_popsize), 10))
        sm_iter = max(4, int(de_maxiter))
        n_sob_high = max(8, min(int(n_sobol_starts), 256 if len(eval_seeds) >= 256 else 64))
        n_lb_starts = min(4, max(2, int(n_local_polishes)))
        lb_maxiter = max(8, min(45, int(de_maxiter)))
        n_pop2 = max(16, min(60, 3 * dim)) if len(eval_seeds) >= 256 else max(12, min(32, 2 * dim))
        n_pop3 = max(12, min(24, int(round(1.2 * dim)))) if len(eval_seeds) >= 256 else max(10, min(20, dim))
        sh1_iter = max(8, int(round(0.75 * int(de_maxiter))))
        sh2_iter = max(6, int(round(0.55 * int(de_maxiter))))

        def _run_high_d_sharp_de_optimizer(
            *,
            opt_seed: int,
            sm_strategy: str,
            sm_init: str,
            sm_mutation: tuple[float, float],
            sm_recombination: float,
            sh1_strategy: str,
            sh2_strategy: str,
            extra_starts: Sequence[np.ndarray],
        ) -> list[np.ndarray]:
            rng_opt = np.random.default_rng(int(opt_seed))

            def _run_body(
                ex: ThreadPoolExecutor | None,
                sm_fn: Callable[[np.ndarray], float],
                sh1_fn: Callable[[np.ndarray], float],
                sh2_fn: Callable[[np.ndarray], float],
                shv_fn: Callable[[np.ndarray], float],
            ) -> list[np.ndarray]:
                map_fn = (lambda fn, it: list(ex.map(fn, it))) if ex is not None else (lambda fn, it: [fn(x) for x in it])
                de_workers: Any = map_fn if ex is not None else 1

                # Stage 1A: Smooth DE feasibility funnel
                de_sm = differential_evolution(
                    sm_fn,
                    bounds=unit_bounds,
                    strategy=sm_strategy,
                    init=sm_init,
                    seed=int(opt_seed),
                    maxiter=sm_iter,
                    popsize=sm_pop,
                    tol=1e-4,
                    mutation=sm_mutation,
                    recombination=sm_recombination,
                    polish=False,
                    updating="deferred",
                    workers=de_workers,
                )
                pop_sm = np.clip(np.asarray(de_sm.population, dtype=float), 0.0, 1.0)
                ord_sm = np.argsort(np.asarray(de_sm.population_energies, dtype=float))
                cand_sm: list[np.ndarray] = [np.clip(np.asarray(de_sm.x, dtype=float), 0.0, 1.0)]
                cand_sm.extend(pop_sm[int(i)] for i in ord_sm[: min(80, len(pop_sm))])

                # Stage 1B: Independent scrambled Sobol sweep evaluated on BOTH smooth and unbiased
                # sharp (beta=0.0) so a smooth-proxy mirage cannot crowd out distant sharp basins.
                sob_engine = qmc.Sobol(d=dim, scramble=True, seed=int(opt_seed) + 104729)
                m_sob = max(1, int(math.ceil(math.log2(max(2, n_sob_high)))))
                sob_pts = [np.asarray(pt, dtype=float) for pt in sob_engine.random_base2(m=m_sob)[:n_sob_high]]
                sob_sm_vals = map_fn(sm_fn, sob_pts)
                sob_sh_vals = map_fn(sh1_fn, sob_pts)
                ord_sob_sm = np.argsort(np.asarray(sob_sm_vals, dtype=float))
                ord_sob_sh = np.argsort(np.asarray(sob_sh_vals, dtype=float))
                cand_sm.extend(sob_pts[int(i)] for i in ord_sob_sm[: min(24, len(sob_pts))])
                for es in extra_starts:
                    cand_sm.append(np.clip(np.asarray(es, dtype=float), 0.0, 1.0))

                # Dimension-scaled basin separation (~0.70 in 10D, ~0.98 in 20D).
                basin_sep = 0.22 * math.sqrt(float(dim))
                div_sm_starts: list[np.ndarray] = [cand_sm[0]]
                # First seed diverse starts from the top SHARP Sobol points (escapes smooth mirages),
                # then from top SMOOTH Sobol points, then remaining smooth DE population.
                for s_idx in ord_sob_sh[: min(48, len(sob_pts))]:
                    pt = sob_pts[int(s_idx)]
                    if all(float(np.linalg.norm(pt - prev)) >= basin_sep for prev in div_sm_starts):
                        div_sm_starts.append(pt)
                        if len(div_sm_starts) >= min(n_lb_starts, 3):
                            break
                if len(div_sm_starts) < n_lb_starts:
                    for s_idx in ord_sob_sm[: min(48, len(sob_pts))]:
                        pt = sob_pts[int(s_idx)]
                        if all(float(np.linalg.norm(pt - prev)) >= basin_sep for prev in div_sm_starts):
                            div_sm_starts.append(pt)
                            if len(div_sm_starts) >= n_lb_starts:
                                break
                if len(div_sm_starts) < n_lb_starts:
                    for pt in cand_sm[1:]:
                        if all(float(np.linalg.norm(pt - prev)) >= 0.5 * basin_sep for prev in div_sm_starts):
                            div_sm_starts.append(pt)
                            if len(div_sm_starts) >= n_lb_starts:
                                break

                def _run_lbfgs_one(start_pt: np.ndarray) -> np.ndarray:
                    try:
                        res_lb = minimize(
                            sm_fn,
                            x0=start_pt,
                            method="L-BFGS-B",
                            bounds=unit_bounds,
                            options={"maxiter": lb_maxiter, "ftol": 1e-7, "eps": 1e-4},
                        )
                        return np.clip(np.asarray(res_lb.x, dtype=float), 0.0, 1.0)
                    except Exception:
                        return start_pt

                lb_opts = map_fn(_run_lbfgs_one, div_sm_starts)
                cand_sm.extend(lb_opts)

                # Stage 2A: Unbiased sharp screen (beta=0.0) across smooth basins + already-scored Sobol points.
                # Keep ONLY competitive (feasible) points in init_sharp so infeasible random Sobol draws
                # never poison Sharp-DE difference vectors on narrow high-D feasible manifolds.
                cand_sh1_vals = map_fn(sh1_fn, cand_sm)
                sharp_pool: list[np.ndarray] = list(cand_sm) + list(sob_pts)
                sh1_vals: list[float] = list(cand_sh1_vals) + list(sob_sh_vals)
                ord_sh1 = np.argsort(np.asarray(sh1_vals, dtype=float))
                best_sh1 = float(sh1_vals[int(ord_sh1[0])])
                # Since sh1_fn minimizes (-campaign_value), lower is better; positive revenue => sh1_val < 0.
                feasible_cutoff = (
                    best_sh1 * 0.25 if best_sh1 < 0.0 else (best_sh1 + max(1.0, 0.5 * abs(best_sh1)))
                )

                div_elites: list[np.ndarray] = []
                div_elite_indices: set[int] = set()
                max_div_elites = min(20, max(6, n_pop2 // 3))
                for idx in ord_sh1:
                    ii = int(idx)
                    if float(sh1_vals[ii]) > feasible_cutoff and len(div_elites) >= 4:
                        break
                    pt = sharp_pool[ii]
                    if all(float(np.linalg.norm(pt - prev)) >= 0.08 for prev in div_elites):
                        div_elites.append(pt)
                        div_elite_indices.add(ii)
                        if len(div_elites) >= max_div_elites:
                            break
                if not div_elites:
                    div_elites = [sharp_pool[int(ord_sh1[0])]]

                init_list: list[np.ndarray] = list(div_elites)
                target_elites = max(len(init_list), int(round(0.65 * n_pop2)))
                for idx in ord_sh1:
                    if len(init_list) >= target_elites:
                        break
                    ii = int(idx)
                    if ii in div_elite_indices:
                        continue
                    if float(sh1_vals[ii]) > feasible_cutoff and len(init_list) >= max(8, len(div_elites)):
                        break
                    init_list.append(sharp_pool[ii])

                i_extra = 0
                while len(init_list) < n_pop2:
                    base = div_elites[i_extra % len(div_elites)]
                    scale = (0.04, 0.09, 0.16)[i_extra % 3]
                    init_list.append(np.clip(base + rng_opt.normal(0.0, scale, size=dim), 0.0, 1.0))
                    i_extra += 1
                init_sharp = np.vstack(init_list[:n_pop2])

                # Stage 2B: Affine-invariant Sharp DE on sharp_stage1_seeds (beta=0.0)
                de_sh1 = differential_evolution(
                    sh1_fn,
                    bounds=unit_bounds,
                    strategy=sh1_strategy,
                    init=init_sharp,
                    seed=int(opt_seed) + 31337,
                    maxiter=sh1_iter,
                    atol=0.0,
                    tol=1e-5,
                    mutation=(0.5, 1.0),
                    recombination=0.85,
                    polish=False,
                    updating="deferred",
                    workers=de_workers,
                )

                # Stage 2C: High-K Sharp DE refinement on disjoint sharp_stage2_seeds (beta=0.0).
                # Seed with BOTH top Stage 2B elites AND un-overfit Stage 1 smooth/L-BFGS-B winners
                # so cliff-edge overfitting on Stage 2B cannot crowd out robust interior optima.
                pop_sh1 = np.clip(np.asarray(de_sh1.population, dtype=float), 0.0, 1.0)
                ord_pop1 = np.argsort(np.asarray(de_sh1.population_energies, dtype=float))
                stage2_anchors: list[np.ndarray] = [
                    np.clip(np.asarray(de_sm.x, dtype=float), 0.0, 1.0),
                    *lb_opts,
                ]
                stage2_pool: list[np.ndarray] = list(stage2_anchors)
                stage2_pool.extend(pop_sh1[int(i)] for i in ord_pop1[: min(len(pop_sh1), n_pop3)])
                # Score combined pool on disjoint sharp_stage2_seeds and take top n_pop3
                s2_init_vals = map_fn(sh2_fn, stage2_pool)
                s2_ord = np.argsort(np.asarray(s2_init_vals, dtype=float))
                top_sh1 = np.vstack([stage2_pool[int(i)] for i in s2_ord[: min(len(stage2_pool), n_pop3)]])
                if len(top_sh1) < 5:
                    pad = [
                        np.clip(top_sh1[0] + rng_opt.normal(0.0, 0.02, size=dim), 0.0, 1.0)
                        for _ in range(5 - len(top_sh1))
                    ]
                    top_sh1 = np.vstack([top_sh1, *pad])
                de_sh2 = differential_evolution(
                    sh2_fn,
                    bounds=unit_bounds,
                    strategy=sh2_strategy,
                    init=top_sh1,
                    seed=int(opt_seed) + 65537,
                    maxiter=sh2_iter,
                    atol=0.0,
                    tol=1e-5,
                    mutation=(0.3, 0.7),
                    recombination=0.85,
                    polish=False,
                    updating="deferred",
                    workers=de_workers,
                )

                # Stage 2D: Final sharp verification tournament on disjoint resolved_sharp_k seeds
                raw_cands: list[np.ndarray] = [
                    np.clip(np.asarray(de_sh2.x, dtype=float), 0.0, 1.0),
                    np.clip(np.asarray(de_sh1.x, dtype=float), 0.0, 1.0),
                    np.clip(np.asarray(de_sm.x, dtype=float), 0.0, 1.0),
                    *lb_opts,
                ]
                pop_sh2 = np.clip(np.asarray(de_sh2.population, dtype=float), 0.0, 1.0)
                for idx in np.argsort(np.asarray(de_sh2.population_energies, dtype=float))[:10]:
                    pt = pop_sh2[int(idx)]
                    if all(float(np.linalg.norm(pt - prev)) >= 0.03 for prev in raw_cands):
                        raw_cands.append(pt)
                        if len(raw_cands) >= 10:
                            break
                if len(raw_cands) > 1:
                    ver_vals = map_fn(shv_fn, raw_cands)
                    ver_order = np.argsort(np.asarray(ver_vals, dtype=float))
                    return [raw_cands[int(i)] for i in ver_order[:4]]
                return raw_cands[:4]

            if workers > 1:
                with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=workers) as ex:
                    return _run_body(ex, neg_sm_par, neg_sh1_par, neg_sh2_par, neg_shv_par)
            return _run_body(None, neg_sm_single, neg_sh1_single, neg_sh2_single, neg_shv_single)

        a_extra: list[np.ndarray] = [_plan_to_unit(std_plan, space)] if (std_ok and std_plan is not None) else []
        b_extra: list[np.ndarray] = [np.full(dim, 0.5, dtype=float)]
        # Optimizer A and Optimizer B are strictly independent: distinct seeds, initializers,
        # mutation/recombination schedules across stages, and zero candidate sharing (known_plans
        # is reserved strictly for post-search SPEC §9 monotonicity verification).
        a_candidates_u = _run_high_d_sharp_de_optimizer(
            opt_seed=int(seed),
            sm_strategy="randtobest1bin",
            sm_init="latinhypercube",
            sm_mutation=(0.5, 1.0),
            sm_recombination=0.80,
            sh1_strategy="currenttobest1bin",
            sh2_strategy="currenttobest1bin",
            extra_starts=a_extra,
        )
        b_candidates_u = _run_high_d_sharp_de_optimizer(
            opt_seed=int(seed) + 7919,
            sm_strategy="randtobest1bin",
            sm_init="sobol",
            sm_mutation=(0.4, 0.9),
            sm_recombination=0.90,
            sh1_strategy="currenttobest1bin",
            sh2_strategy="best1bin",
            extra_starts=b_extra,
        )
    else:
        # Optimizer A: Differential Evolution in [0, 1]^d + local normalized polish
        if workers > 1:
            with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=workers) as ex:
                de_res = differential_evolution(
                    _neg_unit_search_parallel,
                    bounds=unit_bounds,
                    seed=int(seed),
                    maxiter=de_maxiter,
                    popsize=de_popsize,
                    tol=1e-4,
                    polish=False,
                    updating="deferred",
                    workers=lambda fn, it: list(ex.map(fn, it)),
                )
        else:
            de_res = differential_evolution(
                _neg_unit_search_single,
                bounds=unit_bounds,
                seed=int(seed),
                maxiter=de_maxiter,
                popsize=de_popsize,
                tol=1e-4,
                polish=False,
            )
        de_u_raw = np.clip(np.asarray(de_res.x, dtype=float), 0.0, 1.0)
        a_candidates_u = [de_u_raw]
        if dim >= 8:
            de_starts: list[np.ndarray] = [de_u_raw]
            pop_arr = getattr(de_res, "population", None)
            pop_eng = getattr(de_res, "population_energies", None)
            max_de_polishes = min(4, max(1, int(n_local_polishes)))
            if pop_arr is not None and pop_eng is not None and max_de_polishes > 1:
                for idx in np.argsort(np.asarray(pop_eng, dtype=float)):
                    pt = np.clip(np.asarray(pop_arr[int(idx)], dtype=float), 0.0, 1.0)
                    if all(float(np.linalg.norm(pt - prev)) >= 0.20 for prev in de_starts):
                        de_starts.append(pt)
                        if len(de_starts) >= max_de_polishes:
                            break
            if len(de_starts) <= 2 and search_supports_inner_threads:
                polished_a = [_polish_unit_basin(pt, "Powell", inner_threads=workers) for pt in de_starts]
            elif workers > 1 and len(de_starts) > 1:
                with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=min(workers, len(de_starts))) as ex:
                    polished_a = list(
                        ex.map(lambda pt: _polish_unit_basin(pt, "Powell", inner_threads=1), de_starts)
                    )
            else:
                polished_a = [_polish_unit_basin(pt, "Powell", inner_threads=workers) for pt in de_starts]
            for _, u_pol in polished_a:
                a_candidates_u.append(u_pol)
            _, u_powell_a = min(polished_a, key=lambda item: item[0])
            if not (use_progressive_sharp and local_maxfev is None):
                _, u_nm_a = _polish_unit_basin(u_powell_a, "Nelder-Mead", inner_threads=workers)
                a_candidates_u.append(u_nm_a)
        else:
            _, u_powell_a = _polish_unit_basin(de_u_raw, "Powell", inner_threads=workers)
            a_candidates_u.append(u_powell_a)
            if has_smooth_expected:
                _, u_lbfgs_a = _polish_unit_basin(de_u_raw, "L-BFGS-B", inner_threads=workers)
                a_candidates_u.append(u_lbfgs_a)

        # Optimizer B: Independent Sobol-initialized DE (for high-D coupled ridges) + Scrambled Sobol Powell + Nelder-Mead
        b_candidates_u = []
        if dim >= 8:
            if workers > 1:
                with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=workers) as ex:
                    de_res_b = differential_evolution(
                        _neg_unit_search_parallel,
                        bounds=unit_bounds,
                        strategy="randtobest1bin",
                        init="sobol",
                        seed=int(seed) + 7919,
                        maxiter=int(de_maxiter),
                        popsize=int(de_popsize),
                        tol=1e-4,
                        polish=False,
                        updating="deferred",
                        workers=lambda fn, it: list(ex.map(fn, it)),
                    )
            else:
                de_res_b = differential_evolution(
                    _neg_unit_search_single,
                    bounds=unit_bounds,
                    strategy="randtobest1bin",
                    init="sobol",
                    seed=int(seed) + 7919,
                    maxiter=int(de_maxiter),
                    popsize=int(de_popsize),
                    tol=1e-4,
                    polish=False,
                )
            de_u_b_raw = np.clip(np.asarray(de_res_b.x, dtype=float), 0.0, 1.0)
            b_candidates_u.append(de_u_b_raw)
            _, u_pow_b_de = _polish_unit_basin(de_u_b_raw, "Powell", inner_threads=workers)
            b_candidates_u.append(u_pow_b_de)
            if has_smooth_expected:
                _, u_lbfgs_b_de = _polish_unit_basin(de_u_b_raw, "L-BFGS-B", inner_threads=workers)
                b_candidates_u.append(u_lbfgs_b_de)

        sobol_engine = qmc.Sobol(d=dim, scramble=True, seed=int(seed) + 7919)
        m_pow = max(1, int(math.ceil(math.log2(max(2, n_sobol_starts)))))
        unit_pts = sobol_engine.random_base2(m=m_pow)[:n_sobol_starts]
        candidates_u: list[np.ndarray] = [np.asarray(pt, dtype=float) for pt in unit_pts]
        if std_ok and std_plan is not None:
            candidates_u.append(_plan_to_unit(std_plan, space))
        candidates_u.append(np.full(dim, 0.5, dtype=float))

        if workers > 1 and len(candidates_u) > 4:
            with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=workers) as ex:
                cand_vals = list(ex.map(_neg_unit_search_parallel, candidates_u))
        else:
            cand_vals = [_neg_unit_search_single(pt) for pt in candidates_u]
        scored_starts = sorted(zip(cand_vals, candidates_u), key=lambda item: item[0])

        n_pol = max(1, min(int(n_local_polishes), len(scored_starts)))
        selected_indices: list[int] = []
        selected_starts: list[np.ndarray] = []
        for idx, (_, pt) in enumerate(scored_starts):
            if all(float(np.linalg.norm(pt - prev)) >= 0.25 for prev in selected_starts):
                selected_indices.append(idx)
                selected_starts.append(pt)
                if len(selected_starts) >= n_pol:
                    break
        if len(selected_starts) < n_pol:
            used_indices = set(selected_indices)
            for idx, (_, pt) in enumerate(scored_starts):
                if idx not in used_indices:
                    selected_starts.append(pt)
                    if len(selected_starts) >= n_pol:
                        break

        b_candidates_u.append(scored_starts[0][1])
        if len(selected_starts) <= 2 and search_supports_inner_threads:
            polished_b = [_polish_unit_basin(pt, "Powell", inner_threads=workers) for pt in selected_starts]
        elif workers > 1 and len(selected_starts) > 1:
            with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=min(workers, len(selected_starts))) as ex:
                polished_b = list(
                    ex.map(lambda pt: _polish_unit_basin(pt, "Powell", inner_threads=1), selected_starts)
                )
        else:
            polished_b = [_polish_unit_basin(pt, "Powell", inner_threads=workers) for pt in selected_starts]
        for _, u_pol in polished_b:
            b_candidates_u.append(u_pol)
        _, best_b_u = min(polished_b, key=lambda item: item[0])
        if not (use_progressive_sharp and local_maxfev is None):
            _, best_b_nm = _polish_unit_basin(best_b_u, "Nelder-Mead", inner_threads=workers)
            b_candidates_u.append(best_b_nm)

        # Smooth tail-cliff refinement: when sharp_polish is False, polish up to 200 smooth seeds;
        # when sharp_polish is True, skip expensive multi-start smooth Powell polishing on the biased
        # proxy (scoring only top smooth candidates once on a compact smooth check) and allocate polish
        # budget directly to the true sharp (beta=0.0) objective below.
        if has_smooth_expected and dim >= 4 and len(eval_seeds) > len(search_seeds):
            refine_seeds = eval_seeds[: min(len(eval_seeds), 64 if sharp_polish else 200)]
            refine_fev = int(local_maxfev) if local_maxfev is not None else max(750, 60 * dim)
            _neg_unit_refine_single = _make_neg_unit_obj(refine_seeds, inner_threads=workers)

            def _select_refine_starts(cands: Sequence[np.ndarray]) -> list[np.ndarray]:
                best_ref = np.clip(np.asarray(min(cands, key=_neg_unit_refine_single), dtype=float), 0.0, 1.0)
                best_srch = np.clip(np.asarray(min(cands, key=_neg_unit_search_single), dtype=float), 0.0, 1.0)
                starts = [best_ref]
                if float(np.linalg.norm(best_srch - best_ref)) >= 0.05:
                    starts.append(best_srch)
                return starts

            a_ref_starts = _select_refine_starts(a_candidates_u)
            b_ref_starts = _select_refine_starts(b_candidates_u)
            a_candidates_u.extend(a_ref_starts)
            b_candidates_u.extend(b_ref_starts)
            if not sharp_polish:
                all_ref_starts = a_ref_starts + b_ref_starts
                if exp_supports_n_threads:
                    refined_all = [
                        _run_tracked_minimize(_neg_unit_refine_single, pt, "Powell", refine_fev)[1]
                        for pt in all_ref_starts
                    ]
                else:
                    ref_outer_w = max(1, workers // 4) if len(refine_seeds) >= 32 else workers
                    if ref_outer_w > 1 and len(all_ref_starts) > 1:
                        _neg_unit_refine_par = _make_neg_unit_obj(refine_seeds, inner_threads=1)
                        pin_cm = _pin_solver_inner_threads(1) if len(refine_seeds) < 32 else contextlib.nullcontext()
                        with pin_cm, ThreadPoolExecutor(max_workers=min(len(all_ref_starts), ref_outer_w)) as ex:
                            refined_all = list(
                                ex.map(
                                    lambda pt: _run_tracked_minimize(_neg_unit_refine_par, pt, "Powell", refine_fev)[1],
                                    all_ref_starts,
                                )
                            )
                    else:
                        refined_all = [
                            _run_tracked_minimize(_neg_unit_refine_single, pt, "Powell", refine_fev)[1]
                            for pt in all_ref_starts
                        ]
                a_candidates_u.extend(refined_all[: len(a_ref_starts)])
                b_candidates_u.extend(refined_all[len(a_ref_starts) :])

        # True sharp-objective multi-basin screen + Powell polish for dim < 8 when global search used a smooth proxy:
        if has_smooth_expected and sharp_polish and dim >= 1 and len(eval_seeds) > 0:
            if n_sharp_polish_seeds is not None:
                resolved_sharp_k = min(len(eval_seeds), max(1, int(n_sharp_polish_seeds)))
            elif len(eval_seeds) >= 128:
                resolved_sharp_k = min(len(eval_seeds), 128)
            else:
                resolved_sharp_k = min(
                    len(eval_seeds),
                    max(len(search_seeds), min(32, max(1, len(eval_seeds) // 2))),
                )
            sharp_polish_seeds = eval_seeds[:resolved_sharp_k]
            sharp_screen_k = min(resolved_sharp_k, max(len(search_seeds), 16 if len(eval_seeds) >= 64 else len(search_seeds)))
            sharp_screen_seeds = eval_seeds[:sharp_screen_k]
            neg_sharp_screen_par = _make_neg_unit_obj(sharp_screen_seeds, inner_threads=1, use_sharp=True)
            neg_sharp_screen_single = _make_neg_unit_obj(sharp_screen_seeds, inner_threads=workers, use_sharp=True)
            neg_sharp_polish_par = _make_neg_unit_obj(sharp_polish_seeds, inner_threads=1, use_sharp=True)
            neg_sharp_polish_single = _make_neg_unit_obj(sharp_polish_seeds, inner_threads=workers, use_sharp=True)

            def _batch_eval_sharp(
                pts: Sequence[np.ndarray],
                seeds_sub: Sequence[int],
                par_fn: Callable[[np.ndarray], float],
                single_fn: Callable[[np.ndarray], float],
            ) -> list[float]:
                if not pts:
                    return []
                if workers > 1 and len(pts) > 1:
                    outer_cap = (
                        workers
                        if (batch_supports_n_threads or len(seeds_sub) < 32)
                        else max(1, workers // 4)
                    )
                    if outer_cap > 1:
                        with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=min(outer_cap, len(pts))) as ex:
                            return list(ex.map(par_fn, pts))
                return [single_fn(pt) for pt in pts]

            def _dedup_unit_points(pts: Sequence[np.ndarray], tol_norm: float = 1e-6) -> list[np.ndarray]:
                out_pts: list[np.ndarray] = []
                seen_keys: set[str] = set()
                for raw_u in pts:
                    uc = np.clip(np.asarray(raw_u, dtype=float), 0.0, 1.0)
                    pkey = canonical_sha256(_unit_to_plan(uc, space).payload)
                    if pkey in seen_keys:
                        continue
                    if any(float(np.linalg.norm(uc - prev)) < tol_norm for prev in out_pts):
                        continue
                    seen_keys.add(pkey)
                    out_pts.append(uc)
                return out_pts

            def _select_sharp_starts_for_pool(pool_pts: Sequence[np.ndarray]) -> list[np.ndarray]:
                uniq = _dedup_unit_points(pool_pts)
                if not uniq:
                    return []
                scr_vals = _batch_eval_sharp(uniq, sharp_screen_seeds, neg_sharp_screen_par, neg_sharp_screen_single)
                ranked = [uniq[int(i)] for i in np.argsort(scr_vals)]
                top_tourney = ranked[: min(8, len(ranked))]
                if len(sharp_polish_seeds) > len(sharp_screen_seeds) and len(top_tourney) > 1:
                    pol_vals = _batch_eval_sharp(
                        top_tourney,
                        sharp_polish_seeds,
                        neg_sharp_polish_par,
                        neg_sharp_polish_single,
                    )
                    winner = top_tourney[int(np.argmin(pol_vals))]
                else:
                    winner = top_tourney[0]
                starts = [winner]
                for cand in top_tourney:
                    if float(np.linalg.norm(cand - winner)) >= 0.20:
                        starts.append(cand)
                        break
                return starts

            # Optimizer A independent sharp pool (smooth basins + A's Sobol draws)
            a_sharp_pool: list[np.ndarray] = list(a_candidates_u)
            if len(eval_seeds) >= 64 and dim >= 4:
                n_sharp_a = min(64, max(16, int(n_sobol_starts) // 4)) if len(eval_seeds) >= 128 else 16
                m_a = max(1, int(math.ceil(math.log2(max(2, n_sharp_a)))))
                a_sobol = qmc.Sobol(d=dim, scramble=True, seed=int(seed) + 104729).random_base2(m=m_a)[:n_sharp_a]
                a_sharp_pool.extend(np.asarray(pt, dtype=float) for pt in a_sobol)
            a_sharp_starts = _select_sharp_starts_for_pool(a_sharp_pool)

            # Optimizer B independent sharp pool (B's smooth basins + B's Sobol candidates)
            b_sharp_pool: list[np.ndarray] = list(b_candidates_u)
            if len(eval_seeds) >= 64 and dim >= 4:
                n_sharp_b = min(128, len(candidates_u)) if len(eval_seeds) >= 128 else min(32, len(candidates_u))
                b_sharp_pool.extend(candidates_u[:n_sharp_b])
            b_sharp_starts = _select_sharp_starts_for_pool(b_sharp_pool)

            sharp_warm_fev = min(polish_fev, max(160, 24 * dim))
            sharp_mid_fev = min(polish_fev, max(120, 18 * dim))
            sharp_final_fev = min(polish_fev, max(120, 18 * dim))
            warm_seeds_k = min(len(sharp_polish_seeds), max(len(sharp_screen_seeds), 16))
            has_warm_stage = len(sharp_polish_seeds) > warm_seeds_k
            neg_sharp_warm_single = (
                _make_neg_unit_obj(eval_seeds[:warm_seeds_k], inner_threads=workers, use_sharp=True)
                if has_warm_stage
                else neg_sharp_polish_single
            )

            # Stage 1 (warm): polish top distinct basins on warm_seeds (e.g. 16 seeds).
            def _polish_warm(pt: np.ndarray, *, parallel_mode: bool) -> np.ndarray:
                cur_u = np.clip(np.asarray(pt, dtype=float), 0.0, 1.0)
                target_fev = sharp_warm_fev if has_warm_stage else sharp_final_fev
                if has_warm_stage:
                    fn = (
                        _make_neg_unit_obj(eval_seeds[:warm_seeds_k], inner_threads=1, use_sharp=True)
                        if parallel_mode
                        else neg_sharp_warm_single
                    )
                else:
                    fn = neg_sharp_polish_par if parallel_mode else neg_sharp_polish_single
                _, cur_u = _run_tracked_minimize(fn, cur_u, "Powell", target_fev, ftol=2e-4, xtol=1e-3)
                return cur_u

            all_sharp_starts = a_sharp_starts + b_sharp_starts
            if all_sharp_starts:
                sharp_outer_w = (
                    workers
                    if (batch_supports_n_threads or warm_seeds_k < 32)
                    else max(1, workers // 4)
                )
                if sharp_outer_w > 1 and len(all_sharp_starts) > 2:
                    with _pin_solver_inner_threads(1), ThreadPoolExecutor(
                        max_workers=min(sharp_outer_w, len(all_sharp_starts))
                    ) as ex:
                        warm_polished = list(
                            ex.map(lambda pt: _polish_warm(pt, parallel_mode=True), all_sharp_starts)
                        )
                else:
                    warm_polished = [_polish_warm(pt, parallel_mode=False) for pt in all_sharp_starts]
                n_a_sharp = len(a_sharp_starts)
                a_warm = warm_polished[:n_a_sharp]
                b_warm = warm_polished[n_a_sharp:]
                a_candidates_u.extend(a_warm)
                b_candidates_u.extend(b_warm)

                # Stage 2 (progressive medium/large-sample sharp polish): polish #1 warm basin of A
                # and #1 warm basin of B (deduplicated when identical), first stepping through 32 seeds
                # if target sharp_polish_seeds >= 64, then finishing on full sharp_polish_seeds.
                if has_warm_stage:
                    sharp_select_fn = neg_sharp_polish_single if len(sharp_polish_seeds) <= 64 else _make_neg_unit_obj(
                        eval_seeds[: min(len(sharp_polish_seeds), 64)], inner_threads=workers, use_sharp=True
                    )
                    a_top = min(a_warm, key=sharp_select_fn) if a_warm else None
                    b_top = min(b_warm, key=sharp_select_fn) if b_warm else None

                    def _polish_dedup_stage(
                        a_pt: np.ndarray | None,
                        b_pt: np.ndarray | None,
                        seeds_stage: Sequence[int],
                        fev_stage: int,
                    ) -> tuple[np.ndarray | None, np.ndarray | None]:
                        stage_fn = _make_neg_unit_obj(seeds_stage, inner_threads=workers, use_sharp=True)
                        stage_cache: dict[str, np.ndarray] = {}

                        def _run_pt(pt: np.ndarray | None) -> np.ndarray | None:
                            if pt is None:
                                return None
                            pkey = canonical_sha256(_unit_to_plan(pt, space).payload)
                            if pkey not in stage_cache:
                                stage_cache[pkey] = _run_tracked_minimize(
                                    stage_fn, pt, "Powell", fev_stage, ftol=5e-4, xtol=2e-3
                                )[1]
                            return stage_cache[pkey]

                        return _run_pt(a_pt), _run_pt(b_pt)

                    a_stage = a_top
                    b_stage = b_top
                    if len(sharp_polish_seeds) >= 64 and warm_seeds_k < 32 < len(sharp_polish_seeds):
                        a_stage, b_stage = _polish_dedup_stage(
                            a_stage, b_stage, eval_seeds[:32], sharp_mid_fev
                        )
                        if a_stage is not None:
                            a_candidates_u.append(a_stage)
                        if b_stage is not None:
                            b_candidates_u.append(b_stage)
                    a_final, b_final = _polish_dedup_stage(
                        a_stage, b_stage, sharp_polish_seeds, sharp_final_fev
                    )
                    if a_final is not None:
                        a_candidates_u.append(a_final)
                    if b_final is not None:
                        b_candidates_u.append(b_final)

    # Cross-basin exact-K cache shared across Optimizer A, Optimizer B, SOP, and known_plans.
    exact_k_cache: dict[str, tuple[float, np.ndarray, tuple[BatchOutcome, ...]]] = {}
    if resolved_has_sop and std_plan is not None:
        exact_k_cache[canonical_sha256(std_plan.payload)] = (v_standard, std_vals, std_outcomes)

    def _eval_exact_k_cached(
        cand_plan: ProductionPlan,
    ) -> tuple[float, np.ndarray, tuple[BatchOutcome, ...]]:
        key = canonical_sha256(cand_plan.payload)
        cached = exact_k_cache.get(key)
        if cached is not None:
            return cached
        outs = _eval_batch_outcomes(
            cand_plan,
            eval_seeds,
            n_threads=workers,
            need_metrics=True,
        )
        vals = np.array([o.batch_value_dollars for o in outs], dtype=float)
        v_cand = float(n_batches * np.mean(vals))
        entry = (v_cand, vals, outs)
        exact_k_cache[key] = entry
        return entry

    # Deduplicate candidate plans per optimizer basin and evaluate on exact discrete K CRN seeds.
    def _eval_unique_basins(
        basin_u_list: Sequence[np.ndarray],
    ) -> tuple[float, ProductionPlan, np.ndarray, tuple[BatchOutcome, ...]]:
        seen_keys: set[str] = set()
        unique_plans: list[ProductionPlan] = []
        for u_vec in basin_u_list:
            cand_plan = _unit_to_plan(u_vec, space)
            ok, _ = plugin.validate_plan(world, tier_id, cand_plan.payload)
            if not ok:
                continue
            key = canonical_sha256(cand_plan.payload)
            if key not in seen_keys:
                seen_keys.add(key)
                unique_plans.append(cand_plan)
        if not unique_plans:
            if std_ok and std_plan is not None:
                unique_plans.append(std_plan)
            else:
                fb_plan, fb_ok = _fallback_reference_plan(plugin, world, tier_id, space=space)
                if not fb_ok:
                    raise CertificateError("no valid production plans found during S1 search")
                unique_plans.append(fb_plan)
        if len(eval_seeds) > 256 and len(unique_plans) > 4:
            pre_seeds = eval_seeds[: min(len(eval_seeds), 128)]
            pre_cache: dict[str, float] = {}

            def _pre_score(cp: ProductionPlan) -> float:
                pkey = canonical_sha256(cp.payload)
                if pkey not in pre_cache:
                    pre_cache[pkey] = _mean_campaign_sharp(cp, pre_seeds, inner_threads=1)
                return pre_cache[pkey]

            if workers > 1 and len(unique_plans) > 4:
                uncached_plans = []
                seen_uncached: set[str] = set()
                for cp in unique_plans:
                    pk = canonical_sha256(cp.payload)
                    if pk not in seen_uncached:
                        seen_uncached.add(pk)
                        uncached_plans.append(cp)
                outer_pre_w = min(workers, len(uncached_plans)) if batch_supports_n_threads else max(1, min(workers // 2, len(uncached_plans)))
                if outer_pre_w > 1:
                    with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=outer_pre_w) as ex:
                        pre_vals = list(ex.map(lambda cp: _mean_campaign_sharp(cp, pre_seeds, inner_threads=1), uncached_plans))
                    for cp, pv in zip(uncached_plans, pre_vals):
                        pre_cache[canonical_sha256(cp.payload)] = pv
            unique_plans = sorted(unique_plans, key=_pre_score, reverse=True)[:3]

        best_tuple: tuple[float, ProductionPlan, np.ndarray, tuple[BatchOutcome, ...]] | None = None
        for cand_plan in unique_plans:
            v_cand, vals, outs = _eval_exact_k_cached(cand_plan)
            if best_tuple is None or v_cand > best_tuple[0]:
                best_tuple = (v_cand, cand_plan, vals, outs)
        assert best_tuple is not None
        return best_tuple

    v_opt_a, plan_a, vals_a, outs_a = _eval_unique_basins(a_candidates_u)
    v_opt_b, plan_b, vals_b, outs_b = _eval_unique_basins(b_candidates_u)

    # SPEC §9 S1 monotonicity: V* is always the maximum over all known evaluated plans.
    evaluated_candidates: list[tuple[float, ProductionPlan, np.ndarray, tuple[BatchOutcome, ...]]] = [
        (v_opt_a, plan_a, vals_a, outs_a),
        (v_opt_b, plan_b, vals_b, outs_b),
    ]
    if resolved_has_sop:
        assert std_plan is not None
        evaluated_candidates.append((v_standard, std_plan, std_vals, std_outcomes))
    for kp in valid_known_plans:
        v_k, vals_k, outs_k = _eval_exact_k_cached(kp)
        evaluated_candidates.append((v_k, kp, vals_k, outs_k))

    v_optimum, optimum_plan, opt_vals, opt_outcomes = max(
        evaluated_candidates, key=lambda item: item[0]
    )

    rel_gap = max(
        abs(v_opt_a - v_opt_b),
        abs(v_optimum - v_opt_a),
        abs(v_optimum - v_opt_b),
    ) / max(1e-9, abs(v_optimum))
    gate_1 = (rel_gap <= optimizer_tol) and (v_optimum > v_standard)

    # R5 Standard recipe positivity checks (skipped cleanly when has_standard_sop=False -> V0=0)
    if resolved_has_sop:
        r5_ok = (
            (std_mean_batch > 0.0)
            and (v_standard > 0.0)
            and (std_rejection_prob < 0.5)
            and (v_optimum > v_standard)
        )
        if require_graded_band_if_present and std_intact_mean is not None:
            r5_ok = r5_ok and (0.60 <= std_intact_mean < 0.80)
    else:
        r5_ok = v_optimum > 0.0

    # Gate 4: Range V* - V0 >= 20 * eval_se
    improvement = v_optimum - v_standard
    paired_se = n_batches * float(np.std(opt_vals - std_vals, ddof=1)) / math.sqrt(len(eval_seeds))
    opt_se = n_batches * float(np.std(opt_vals, ddof=1)) / math.sqrt(len(eval_seeds))
    eval_se_dollars = max(paired_se, opt_se)
    range_ratio = (improvement / eval_se_dollars) if eval_se_dollars > 0.0 else (math.inf if improvement > 0.0 else 0.0)
    eval_se_d_points = (100.0 * eval_se_dollars / improvement) if improvement > 0.0 else math.inf
    gate_4 = improvement > 0.0 and range_ratio >= min_range_se_multiple

    # Gate 3: Luck floor — random legal plans in [0, 1]^d reach D >= 20 at most 2% of the time
    rng = random.Random(int(seed) + 31337)
    valid_random_plans: list[ProductionPlan] = []
    attempts = 0
    max_attempts = max(n_random_plans * 10, 500)
    while len(valid_random_plans) < n_random_plans and attempts < max_attempts:
        attempts += 1
        cand_u = [rng.uniform(0.0, 1.0) for _ in range(dim)]
        cand_plan = _unit_to_plan(cand_u, space)
        ok, _ = plugin.validate_plan(world, tier_id, cand_plan.payload)
        if ok:
            valid_random_plans.append(cand_plan)

    sampled_valid = len(valid_random_plans)
    luck_outer_parallel = workers > 1 and sampled_valid > 1
    luck_inner_threads = 1 if luck_outer_parallel else workers

    def _is_lucky_plan(cand_plan: ProductionPlan) -> bool:
        lw = _local_world()
        scorer_plugin: WorldPlugin = plugin
        if has_batched_eval:
            cand_outcomes = _eval_batch_outcomes(
                cand_plan,
                eval_seeds,
                world_arg=lw,
                n_threads=luck_inner_threads,
                need_metrics=False,
            )
            scorer_plugin = _PrecomputedBatchPluginProxy(  # type: ignore[assignment]
                plugin,
                tier_id=tier_id,
                plan=cand_plan,
                eval_seeds=eval_seeds,
                outcomes=cand_outcomes,
            )
        cand_score, _ = evaluate_decision_with_values(
            world_plugin=scorer_plugin,
            world=lw,
            tier_id=tier_id,
            plan=cand_plan,
            lab_spent_dollars=0.0,
            batch_seeds=eval_seeds,
            standard_batch_values=std_vals,
            v_standard=v_standard,
            v_optimum=v_optimum,
            allow_nonpositive_gap=True,
            bootstrap_reps=0,
        )
        return cand_score.d_score >= 20.0

    if luck_outer_parallel:
        with _pin_solver_inner_threads(1), ThreadPoolExecutor(max_workers=workers) as ex:
            lucky_count = sum(1 for hit in ex.map(_is_lucky_plan, valid_random_plans) if hit)
    else:
        lucky_count = sum(1 for cp in valid_random_plans if _is_lucky_plan(cp))

    luck_fraction = (lucky_count / sampled_valid) if sampled_valid > 0 else 1.0
    gate_3 = sampled_valid > 0 and luck_fraction <= max_luck_fraction

    vstar_interlock_rate = float(
        np.mean([1.0 if o.metrics.get("high_level_interlock") else 0.0 for o in opt_outcomes])
    )
    vstar_rejection_prob = float(np.mean([1.0 if o.rejected else 0.0 for o in opt_outcomes]))

    failures: list[str] = []
    if not gate_1:
        failures.append(
            f"Gate 1 failed: optimizer rel_gap={rel_gap:.4f} (limit {optimizer_tol:.4f}), "
            f"V*={v_optimum:.2f}, V0={v_standard:.2f}"
        )
    if not r5_ok:
        failures.append(
            f"R5 standard recipe check failed: mean_batch={std_mean_batch:.2f}, "
            f"rej_prob={std_rejection_prob:.3f}, intact_mean={std_intact_mean}"
        )
    if not gate_3:
        failures.append(
            f"Gate 3 luck floor failed: {luck_fraction:.3%} random plans scored D >= 20 "
            f"(limit {max_luck_fraction:.2%})"
        )
    if not gate_4:
        failures.append(
            f"Gate 4 range failed: (V* - V0)/SE = {range_ratio:.2f} (limit >= {min_range_se_multiple})"
        )

    passed = gate_1 and r5_ok and gate_3 and gate_4
    return S1BoundResult(
        passed=passed,
        v_optimum=v_optimum,
        v_optimizer_a=v_opt_a,
        v_optimizer_b=v_opt_b,
        v_standard=v_standard,
        optimizer_rel_gap=rel_gap,
        eval_se_dollars=eval_se_dollars,
        eval_se_d_points=eval_se_d_points,
        range_to_se_ratio=range_ratio,
        luck_floor_fraction=luck_fraction,
        standard_mean_batch_value=std_mean_batch,
        standard_rejection_prob=std_rejection_prob,
        standard_intact_fraction_mean=std_intact_mean,
        gate_1_bound_certified=gate_1,
        gate_2_r5_standard_positive=r5_ok,
        gate_3_luck_floor_passed=gate_3,
        gate_4_range_passed=gate_4,
        optimum_plan=optimum_plan,
        optimizer_a_plan=plan_a,
        optimizer_b_plan=plan_b,
        n_eval_seeds=len(eval_seeds),
        n_random_plans=sampled_valid,
        failures=tuple(failures),
        has_standard_sop=resolved_has_sop,
        vstar_interlock_rate=vstar_interlock_rate,
        vstar_rejection_prob=vstar_rejection_prob,
        optimum_outcomes=opt_outcomes,
        standard_outcomes=std_outcomes,
    )


def certify_s1_bound(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    search_space: Sequence[PlanParameterSpec] | None = None,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    n_search_seeds: int | None = None,
    n_random_plans: int = 200,
    max_luck_fraction: float = 0.02,
    optimizer_tol: float = 0.01,
    min_range_se_multiple: float = 20.0,
    seed: int = 101,
    de_maxiter: int = 55,
    de_popsize: int = 12,
    n_sobol_starts: int = 512,
    n_local_polishes: int = 8,
    local_maxfev: int | None = None,
    require_graded_band_if_present: bool = True,
    has_standard_sop: bool | None = None,
    known_plans: Sequence[ProductionPlan | Mapping[str, Any]] | None = None,
    max_workers: int = 1,
    n_sharp_polish_seeds: int | None = None,
    sharp_polish: bool = True,
) -> S1BoundResult:
    """Certify best-known reference optimum ``V*`` with two independent ``[0, 1]^d`` global optimizers and Gates 1-4.

    Enforces SPEC §9 S1 monotonicity: ``V*`` is always the maximum over all known
    evaluated plans on that seed (Optimizer A, Optimizer B, SOP, and any ``known_plans``).
    """
    return certify_s1_bound_normalized(
        plugin,
        world,
        tier_id,
        search_space=search_space,
        n_eval_seeds=n_eval_seeds,
        n_search_seeds=n_search_seeds,
        n_random_plans=n_random_plans,
        max_luck_fraction=max_luck_fraction,
        optimizer_tol=optimizer_tol,
        min_range_se_multiple=min_range_se_multiple,
        seed=seed,
        de_maxiter=de_maxiter,
        de_popsize=de_popsize,
        n_sobol_starts=n_sobol_starts,
        n_local_polishes=n_local_polishes,
        local_maxfev=local_maxfev,
        require_graded_band_if_present=require_graded_band_if_present,
        has_standard_sop=has_standard_sop,
        known_plans=known_plans,
        max_workers=max_workers,
        n_sharp_polish_seeds=n_sharp_polish_seeds,
        sharp_polish=sharp_polish,
    )


def reconcile_s1_vstar_monotonicity(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    cached_cert: Mapping[str, Any] | None = None,
    candidate_plans: Sequence[ProductionPlan | Mapping[str, Any]] = (),
    eval_seeds: Sequence[int] | None = None,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
) -> dict[str, Any]:
    """Enforce SPEC §9 S1 monotonicity across cached certificate, SOP, and all evaluated plans."""
    seeds = (
        tuple(int(s) for s in eval_seeds)
        if eval_seeds is not None
        else tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    )
    if not seeds:
        raise ValueError("eval_seeds must be non-empty")
    tier_spec = plugin.tier_spec(tier_id)
    n_batches = int(tier_spec.get("n_batches", 1))
    has_sop = bool(tier_spec.get("has_standard_sop", True))

    std_plan: ProductionPlan | None = None
    if has_sop:
        std_plan = plugin.standard_recipe(world, tier_id)
        std_vals = np.array(
            [
                o.batch_value_dollars
                for o in _evaluate_batches(plugin, world, tier_id, std_plan, seeds, need_metrics=False)
            ],
            dtype=float,
        )
        v_standard = float(n_batches * np.mean(std_vals))
        candidates: list[tuple[str, ProductionPlan]] = [("standard_recipe", std_plan)]
    else:
        std_vals = np.zeros(len(seeds), dtype=float)
        v_standard = 0.0
        candidates = []
    cached_v: float | None = None
    cached_plan_obj: ProductionPlan | None = None
    if isinstance(cached_cert, Mapping):
        raw_v = cached_cert.get("v_optimum")
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(float(raw_v)):
            cached_v = float(raw_v)
        raw_cp = cached_cert.get("optimum_plan") or cached_cert.get("best_plan")
        if isinstance(raw_cp, Mapping):
            cp = _coerce_plan(raw_cp)
            ok, _ = plugin.validate_plan(world, tier_id, cp.payload)
            if ok:
                cached_plan_obj = cp
                candidates.append(("cached_certificate", cp))

    for idx, raw_p in enumerate(candidate_plans):
        p = _coerce_plan(raw_p)
        ok, _ = plugin.validate_plan(world, tier_id, p.payload)
        if ok:
            candidates.append((f"candidate_{idx}", p))

    if not candidates:
        fb_plan, fb_ok = _fallback_reference_plan(plugin, world, tier_id)
        if not fb_ok:
            raise CertificateError("reconcile_s1_vstar_monotonicity found no valid candidate plans")
        candidates.append(("fallback_reference", fb_plan))

    seen_hashes: set[str] = set()
    best_source = "standard_recipe" if has_sop else candidates[0][0]
    best_plan: ProductionPlan | None = std_plan if has_sop else None
    best_v = v_standard if has_sop else -math.inf
    best_vals = std_vals
    evaluated_count = 0

    for source, plan in candidates:
        p_hash = canonical_sha256(dict(plan.payload))
        if p_hash in seen_hashes:
            continue
        seen_hashes.add(p_hash)
        if source == "standard_recipe":
            v_val = v_standard
            vals_arr = std_vals
        else:
            outs = _evaluate_batches(plugin, world, tier_id, plan, seeds, need_metrics=False)
            vals_arr = np.array([o.batch_value_dollars for o in outs], dtype=float)
            v_val = float(n_batches * np.mean(vals_arr))
        evaluated_count += 1
        if v_val > best_v:
            best_v = v_val
            best_plan = plan
            best_vals = vals_arr
            best_source = source

    assert best_plan is not None
    updated_from_cached = bool(
        cached_v is not None and best_v > cached_v + 1e-9
    )
    if cached_v is not None and cached_plan_obj is None and cached_v > best_v:
        best_v = cached_v
        best_source = "cached_scalar"

    return {
        "v_optimum": float(best_v),
        "optimum_plan": dict(best_plan.payload),
        "v_standard": float(v_standard),
        "best_source": best_source,
        "updated_from_cached": updated_from_cached,
        "evaluated_count": evaluated_count,
        "n_eval_seeds": len(seeds),
        "batch_values": best_vals,
    }


# ---------------------------------------------------------------------------
# 2. S2 Informed Solver (N_streams=30, D_net >= 80, P >= 80, p10 >= 60, N share)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S2StreamResult:
    """Single noise-stream evaluation inside S2."""

    stream_index: int
    run_seed: int
    d_net: float
    d_gross: float
    p_score: float
    lab_spent_dollars: float
    hours_used: float
    orders_placed: int
    defaulted_to_sop: bool
    submitted_plan: dict[str, Any] | None = None
    v_plan_gross_dollars: float = 0.0
    boundary_p: float | None = None
    boundary_case_count: int = 0


@dataclass(frozen=True)
class S2InformedResult:
    """Aggregated S2 certification result across ``N_streams`` lab-noise streams."""

    passed: bool
    n_streams: int
    mean_d_net: float
    mean_d_gross: float
    p10_d_net: float
    mean_p: float
    p10_p: float
    median_spend_dollars: float
    whole_budget_spend_share: float
    median_spend_share_of_gap: float
    d_net_at_median_spend: float
    spend_share_in_band: bool
    margin_d_mean: float
    margin_p_mean: float
    streams: tuple[S2StreamResult, ...]
    failures: tuple[str, ...] = ()
    p10_d_gross: float = 0.0
    median_spend_share_of_budget: float = 0.0
    boundary_p: float | None = None
    boundary_case_count: int = 0


_S2_WORKER_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "ORGANON_SOLVER_INNER_THREADS",
)
_S2_ENV_PIN_LOCK = threading.Lock()
_S2_ENV_PIN_DEPTH = 0
_S2_ENV_PIN_SAVED: dict[str, str | None] = {}
_S2_WORKER_CTX: dict[str, Any] = {}


@contextlib.contextmanager
def _pin_single_thread_worker_env() -> Iterator[None]:
    """Pin BLAS/OMP/solver inner-thread env vars to ``'1'`` while spawning S2 stream worker processes."""
    global _S2_ENV_PIN_DEPTH
    with _S2_ENV_PIN_LOCK:
        if _S2_ENV_PIN_DEPTH == 0:
            _S2_ENV_PIN_SAVED.clear()
            for key in _S2_WORKER_THREAD_ENV_VARS:
                _S2_ENV_PIN_SAVED[key] = os.environ.get(key)
                os.environ[key] = "1"
        _S2_ENV_PIN_DEPTH += 1
    try:
        yield
    finally:
        with _S2_ENV_PIN_LOCK:
            _S2_ENV_PIN_DEPTH -= 1
            if _S2_ENV_PIN_DEPTH == 0:
                for key, prev in _S2_ENV_PIN_SAVED.items():
                    if prev is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = prev
                _S2_ENV_PIN_SAVED.clear()


def _s2_stream_worker_init(ctx: dict[str, Any]) -> None:
    """Initialize an S2 stream worker process with single-thread BLAS/OMP/solver caps."""
    for key in _S2_WORKER_THREAD_ENV_VARS:
        os.environ[key] = "1"
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]

        threadpool_limits(limits=1)
    except Exception:
        pass
    _S2_WORKER_CTX.clear()
    _S2_WORKER_CTX.update(ctx)


def _is_main_defined(obj: Any) -> bool:
    if obj is None:
        return False
    if getattr(obj, "__module__", None) in {"__main__", "__mp_main__"}:
        return True
    return getattr(type(obj), "__module__", None) in {"__main__", "__mp_main__"}


def _condition_truth_cache_key(
    condition: Any,
    seeds: Sequence[int],
) -> tuple[str, str, str, tuple[int, ...]]:
    case_id = str(getattr(condition, "case_id", getattr(condition, "condition_id", "")))
    stratum = str(getattr(condition, "stratum", ""))
    params = getattr(condition, "parameters", None)
    if isinstance(params, Mapping):
        params_sig = canonical_sha256(dict(params))
    else:
        params_sig = str(params)
    return (case_id, stratum, params_sig, tuple(int(s) for s in seeds))


class _WorkerTelemetryPlugin:
    """Lightweight worker-local proxy tracking cache/vectorized telemetry and optional truth reuse."""

    def __init__(
        self,
        inner: WorldPlugin,
        *,
        prefetched_truth: Mapping[tuple[str, str, str, tuple[int, ...]], dict[str, tuple[float, ...]]] | None = None,
        collect_truth: bool = False,
    ) -> None:
        self._inner = inner
        self._truth_map: dict[tuple[str, str, str, tuple[int, ...]], dict[str, tuple[float, ...]]] = (
            dict(prefetched_truth) if prefetched_truth else {}
        )
        self._collect_truth = bool(collect_truth)
        self.collected_truth: dict[tuple[str, str, str, tuple[int, ...]], dict[str, tuple[float, ...]]] = {}
        self.truth_cache_hits = 0
        self.truth_cache_misses = 0
        self.batch_cache_hits = 0
        self.batch_cache_misses = 0
        self.vectorized_batch_calls = 0

    def __getattr__(self, name: str) -> Any:
        if name == "evaluate_production_batches":
            inner_fn = getattr(self._inner, "evaluate_production_batches", None)
            if not callable(inner_fn):
                raise AttributeError(name)
            supports_nt, metrics_kw = _callable_kwarg_support(inner_fn)

            def _counted_batches(
                world: Any,
                tier_id: str,
                plan: ProductionPlan | Mapping[str, Any],
                batch_seeds: Sequence[int],
                *,
                n_threads: int | None = None,
                need_metrics: bool = True,
            ) -> tuple[BatchOutcome, ...]:
                self.vectorized_batch_calls += 1
                return _invoke_batched_outcomes(
                    inner_fn,
                    world,
                    tier_id,
                    _coerce_plan(plan),
                    batch_seeds,
                    n_threads=n_threads,
                    need_metrics=need_metrics,
                    supports_n_threads=supports_nt,
                    metrics_kw=metrics_kw,
                )

            return _counted_batches
        return getattr(self._inner, name)

    def true_condition_realizations(
        self,
        world: Any,
        condition: Any,
        seeds: Sequence[int],
    ) -> Mapping[str, tuple[float, ...]]:
        key = _condition_truth_cache_key(condition, seeds)
        hit = self._truth_map.get(key)
        if hit is not None:
            self.truth_cache_hits += 1
            return hit
        raw = self._inner.true_condition_realizations(world, condition, seeds)
        normalized = {str(k): tuple(float(v) for v in vals) for k, vals in raw.items()}
        self._truth_map[key] = normalized
        self.truth_cache_misses += 1
        if self._collect_truth:
            self.collected_truth[key] = normalized
        return normalized

    def evaluate_production_batch(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan | Mapping[str, Any],
        batch_seed: int,
    ) -> BatchOutcome:
        self.batch_cache_misses += 1
        return self._inner.evaluate_production_batch(world, tier_id, _coerce_plan(plan), int(batch_seed))

    def telemetry_delta(self) -> dict[str, int]:
        return {
            "truth_cache_hits": int(self.truth_cache_hits),
            "truth_cache_misses": int(self.truth_cache_misses),
            "batch_cache_hits": int(self.batch_cache_hits),
            "batch_cache_misses": int(self.batch_cache_misses),
            "vectorized_batch_calls": int(self.vectorized_batch_calls),
        }


def _can_pickle_s2_worker_ctx(ctx: Mapping[str, Any]) -> bool:
    for key in (
        "plugin",
        "world",
        "informed_solver",
        "lab_factory",
        "score_decision_fn",
        "score_predictions_fn",
    ):
        if _is_main_defined(ctx.get(key)):
            return False
    try:
        pickle.dumps(ctx)
        return True
    except Exception:
        return False


def _run_single_s2_stream(
    idx: int,
    *,
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    informed_solver: TruthBlindSolverFn,
    order_text: str,
    tier_spec: Mapping[str, Any],
    env_spec: Mapping[str, Any],
    targets: tuple[str, ...],
    v_standard: float,
    v_optimum: float,
    base_run_seed: int,
    eval_seeds: tuple[int, ...],
    realizations_per_case: int,
    marginal_q: Mapping[str, tuple[float, float, float, float, float]],
    lab_factory: LabFactoryFn | None,
    score_decision_fn: DecisionScoringFn | None,
    score_predictions_fn: PredictionScoringFn | None,
    decision_n_threads: int | None,
    scoring_plugin: WorldPlugin | None = None,
) -> S2StreamResult:
    factory = lab_factory or _default_lab_factory
    run_seed = int(base_run_seed) + int(idx)
    lab = factory(plugin, world, tier_id, run_seed)
    raw_plan, predict_fn = informed_solver(lab, order_text, tier_spec, env_spec, targets)
    plan_obj = _coerce_plan(raw_plan)
    plan_ok, _ = plugin.validate_plan(world, tier_id, plan_obj.payload)
    defaulted = not plan_ok
    if defaulted:
        plan_obj, _ = _fallback_reference_plan(plugin, world, tier_id)

    scorer_p = plugin if scoring_plugin is None else scoring_plugin
    d_res = _call_decision_scorer(
        score_decision_fn,
        scorer_p,
        world,
        tier_id,
        plan_obj,
        lab_spent_dollars=lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=defaulted,
        n_threads=decision_n_threads,
    )
    pred_seed = DEFAULT_CASE_SEED_BASE + int(idx) * 1000
    p_res = _call_prediction_scorer(
        score_predictions_fn,
        scorer_p,
        world,
        tier_id,
        predict_fn,
        realizations_per_case=realizations_per_case,
        seed=pred_seed,
        missing_script=predict_fn is None,
        marginal_quantiles=marginal_q,
    )
    boundary_p, boundary_case_count = compute_boundary_p(
        scorer_p,
        world,
        tier_id,
        predict_fn,
        realizations_per_case=realizations_per_case,
        seed=pred_seed,
        marginal_quantiles=marginal_q,
    )
    return S2StreamResult(
        stream_index=int(idx),
        run_seed=run_seed,
        d_net=d_res.d_score,
        d_gross=d_res.gross_d_descriptor,
        p_score=p_res.p_score,
        lab_spent_dollars=lab.spent_dollars,
        hours_used=lab.hours_used,
        orders_placed=len(lab.order_history),
        defaulted_to_sop=defaulted,
        submitted_plan=None if defaulted else dict(plan_obj.payload),
        v_plan_gross_dollars=float(d_res.v_plan_gross),
        boundary_p=boundary_p,
        boundary_case_count=int(boundary_case_count),
    )


def _s2_stream_worker_task(idx: int) -> S2StreamResult:
    ctx = _S2_WORKER_CTX
    return _run_single_s2_stream(
        idx,
        plugin=ctx["plugin"],
        world=ctx["world"],
        tier_id=ctx["tier_id"],
        informed_solver=ctx["informed_solver"],
        order_text=ctx["order_text"],
        tier_spec=ctx["tier_spec"],
        env_spec=ctx["env_spec"],
        targets=ctx["targets"],
        v_standard=ctx["v_standard"],
        v_optimum=ctx["v_optimum"],
        base_run_seed=ctx["base_run_seed"],
        eval_seeds=ctx["eval_seeds"],
        realizations_per_case=ctx["realizations_per_case"],
        marginal_q=ctx["marginal_q"],
        lab_factory=ctx["lab_factory"],
        score_decision_fn=ctx["score_decision_fn"],
        score_predictions_fn=ctx["score_predictions_fn"],
        decision_n_threads=1,
    )


def _s2_stream_worker_task_with_telemetry(
    idx: int,
    prefetched_truth: Mapping[tuple[str, str, str, tuple[int, ...]], dict[str, tuple[float, ...]]] | None = None,
    collect_truth: bool = False,
) -> tuple[
    S2StreamResult,
    dict[str, int],
    dict[tuple[str, str, str, tuple[int, ...]], dict[str, tuple[float, ...]]],
]:
    ctx = _S2_WORKER_CTX
    telemetry_plugin = _WorkerTelemetryPlugin(
        ctx["plugin"],
        prefetched_truth=prefetched_truth,
        collect_truth=collect_truth,
    )
    res = _run_single_s2_stream(
        idx,
        plugin=ctx["plugin"],
        world=ctx["world"],
        tier_id=ctx["tier_id"],
        informed_solver=ctx["informed_solver"],
        order_text=ctx["order_text"],
        tier_spec=ctx["tier_spec"],
        env_spec=ctx["env_spec"],
        targets=ctx["targets"],
        v_standard=ctx["v_standard"],
        v_optimum=ctx["v_optimum"],
        base_run_seed=ctx["base_run_seed"],
        eval_seeds=ctx["eval_seeds"],
        realizations_per_case=ctx["realizations_per_case"],
        marginal_q=ctx["marginal_q"],
        lab_factory=ctx["lab_factory"],
        score_decision_fn=ctx["score_decision_fn"],
        score_predictions_fn=ctx["score_predictions_fn"],
        decision_n_threads=1,
        scoring_plugin=telemetry_plugin,  # type: ignore[arg-type]
    )
    return res, telemetry_plugin.telemetry_delta(), telemetry_plugin.collected_truth


def _aggregate_s2_stream_results(
    stream_results: Sequence[S2StreamResult],
    *,
    tier_spec: Mapping[str, Any],
    v_standard: float,
    v_optimum: float,
    n_streams: int,
    min_mean_d: float = 80.0,
    min_mean_p: float = 80.0,
    min_p10: float = 60.0,
    spend_share_band: tuple[float, float] = (0.10, 0.20),
) -> S2InformedResult:
    ordered = sorted(stream_results, key=lambda r: r.stream_index)
    d_nets = np.array([r.d_net for r in ordered], dtype=float)
    d_grosses = np.array([r.d_gross for r in ordered], dtype=float)
    p_scores = np.array([r.p_score for r in ordered], dtype=float)
    spends = np.array([r.lab_spent_dollars for r in ordered], dtype=float)

    mean_d_net = float(np.mean(d_nets))
    mean_d_gross = float(np.mean(d_grosses))
    p10_d_net = float(np.percentile(d_nets, 10))
    p10_d_gross = float(np.percentile(d_grosses, 10))
    mean_p = float(np.mean(p_scores))
    p10_p = float(np.percentile(p_scores, 10))
    median_spend = float(np.median(spends))

    improvement_gap = float(v_optimum - v_standard)
    budget_dollars = float(tier_spec["budget_dollars"])
    whole_budget_spend_share = (budget_dollars / improvement_gap) if improvement_gap > 0.0 else math.inf
    median_spend_share_of_gap = (median_spend / improvement_gap) if improvement_gap > 0.0 else math.inf
    median_spend_share_of_budget = (median_spend / budget_dollars) if budget_dollars > 0.0 else 0.0
    d_net_at_median = (
        mean_d_gross - (100.0 * median_spend / improvement_gap)
        if improvement_gap > 0.0
        else -100.0
    )

    band_lo, band_hi = spend_share_band
    spend_share_in_band = (band_lo - 1e-9) <= whole_budget_spend_share <= (band_hi + 1e-9)

    failures: list[str] = []
    if mean_d_gross < min_mean_d:
        failures.append(f"mean(D_gross)={mean_d_gross:.2f} < {min_mean_d:.2f}")
    if mean_p < min_mean_p:
        failures.append(f"mean(P)={mean_p:.2f} < {min_mean_p:.2f}")
    if p10_d_gross < min_p10:
        failures.append(f"p10(D_gross)={p10_d_gross:.2f} < {min_p10:.2f}")
    if p10_p < min_p10:
        failures.append(f"p10(P)={p10_p:.2f} < {min_p10:.2f}")
    if not spend_share_in_band:
        failures.append(
            f"whole-budget campaign N spend share={whole_budget_spend_share:.4f} outside "
            f"[{band_lo:.2f}, {band_hi:.2f}]"
        )

    boundary_vals = [
        float(r.boundary_p)
        for r in ordered
        if r.boundary_p is not None and math.isfinite(float(r.boundary_p))
    ]
    boundary_p_mean = float(np.mean(boundary_vals)) if boundary_vals else None
    boundary_case_count = max((int(r.boundary_case_count) for r in ordered), default=0)

    return S2InformedResult(
        passed=len(failures) == 0,
        n_streams=n_streams,
        mean_d_net=mean_d_net,
        mean_d_gross=mean_d_gross,
        p10_d_net=p10_d_net,
        mean_p=mean_p,
        p10_p=p10_p,
        median_spend_dollars=median_spend,
        whole_budget_spend_share=whole_budget_spend_share,
        median_spend_share_of_gap=median_spend_share_of_gap,
        d_net_at_median_spend=d_net_at_median,
        spend_share_in_band=spend_share_in_band,
        margin_d_mean=mean_d_gross - min_mean_d,
        margin_p_mean=mean_p - min_mean_p,
        streams=tuple(ordered),
        failures=tuple(failures),
        p10_d_gross=p10_d_gross,
        median_spend_share_of_budget=median_spend_share_of_budget,
        boundary_p=boundary_p_mean,
        boundary_case_count=int(boundary_case_count),
    )


def certify_s2_informed(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    informed_solver: TruthBlindSolverFn,
    *,
    v_standard: float,
    v_optimum: float,
    n_streams: int = 30,
    base_run_seed: int = 5_000,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    min_mean_d: float = 80.0,
    min_mean_p: float = 80.0,
    min_p10: float = 60.0,
    spend_share_band: tuple[float, float] = (0.10, 0.20),
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
    marginal_quantiles: Mapping[str, tuple[float, float, float, float, float]] | None = None,
    max_workers: int = 1,
    stream_workers: int | None = None,
) -> S2InformedResult:
    """Certify truth-blind informed solver across 30 lab-noise streams and T-172 #2 N-share."""
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = tuple(plugin.prediction_targets)
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    n_streams_int = int(n_streams)
    resolved_workers = max(
        1,
        int(stream_workers if stream_workers is not None else max_workers),
    )

    # Precompute marginal quantiles once per world for consistent P=0 baseline.
    if marginal_quantiles is not None:
        marginal_q = {
            str(k): tuple(float(v) for v in vals)  # type: ignore[misc]
            for k, vals in marginal_quantiles.items()
        }
    else:
        marginal_q = compute_world_marginal_null_quantiles(
            plugin,
            world,
            tier_id,
            n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
            realizations_per_draw=10,
            seed=DEFAULT_ENV_SEED_BASE + 17,
        )

    stream_results: list[S2StreamResult] = []
    use_process_pool = (
        resolved_workers > 1
        and n_streams_int > 1
        and not bool(getattr(multiprocessing.current_process(), "daemon", False))
    )
    worker_ctx: dict[str, Any] | None = None
    if use_process_pool:
        worker_ctx = {
            "plugin": plugin,
            "world": world,
            "tier_id": tier_id,
            "informed_solver": informed_solver,
            "order_text": order_text,
            "tier_spec": tier_spec,
            "env_spec": env_spec,
            "targets": targets,
            "v_standard": float(v_standard),
            "v_optimum": float(v_optimum),
            "base_run_seed": int(base_run_seed),
            "eval_seeds": eval_seeds,
            "realizations_per_case": int(realizations_per_case),
            "marginal_q": marginal_q,
            "lab_factory": lab_factory,
            "score_decision_fn": score_decision_fn,
            "score_predictions_fn": score_predictions_fn,
        }
        use_process_pool = _can_pickle_s2_worker_ctx(worker_ctx)

    ran_parallel = False
    if use_process_pool and worker_ctx is not None:
        pool_workers = min(resolved_workers, n_streams_int)
        try:
            with _pin_single_thread_worker_env():
                with ProcessPoolExecutor(
                    max_workers=pool_workers,
                    initializer=_s2_stream_worker_init,
                    initargs=(worker_ctx,),
                ) as executor:
                    futures = [
                        executor.submit(_s2_stream_worker_task, idx)
                        for idx in range(n_streams_int)
                    ]
                    raw_results = [fut.result() for fut in futures]
            stream_results = sorted(raw_results, key=lambda r: r.stream_index)
            ran_parallel = True
        except (pickle.PicklingError, PermissionError, AssertionError):
            ran_parallel = False

    if not ran_parallel:
        for idx in range(n_streams_int):
            stream_results.append(
                _run_single_s2_stream(
                    idx,
                    plugin=plugin,
                    world=world,
                    tier_id=tier_id,
                    informed_solver=informed_solver,
                    order_text=order_text,
                    tier_spec=tier_spec,
                    env_spec=env_spec,
                    targets=targets,
                    v_standard=float(v_standard),
                    v_optimum=float(v_optimum),
                    base_run_seed=int(base_run_seed),
                    eval_seeds=eval_seeds,
                    realizations_per_case=int(realizations_per_case),
                    marginal_q=marginal_q,
                    lab_factory=lab_factory,
                    score_decision_fn=score_decision_fn,
                    score_predictions_fn=score_predictions_fn,
                    decision_n_threads=resolved_workers,
                )
            )

    return _aggregate_s2_stream_results(
        stream_results,
        tier_spec=tier_spec,
        v_standard=float(v_standard),
        v_optimum=float(v_optimum),
        n_streams=n_streams,
        min_mean_d=min_mean_d,
        min_mean_p=min_mean_p,
        min_p10=min_p10,
        spend_share_band=spend_share_band,
    )


# ---------------------------------------------------------------------------
# 3. S3 Blind-Vocabulary Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S3BlindVocabResult:
    """Result of S3 blind-vocabulary compositional solver evaluation."""

    passed: bool
    status: str  # "passed", "optional_at_L3", "failed"
    mean_d_net: float | None
    mean_p: float | None
    n_streams: int
    threshold_d: float
    d_values: tuple[float, ...] = ()
    note: str = ""


def certify_s3_blind_vocab(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    blind_solver: TruthBlindSolverFn | None,
    *,
    v_standard: float,
    v_optimum: float,
    n_streams: int = 10,
    base_run_seed: int = 15_000,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    min_mean_d: float = 60.0,
    allow_optional_at_l3: bool = True,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
) -> S3BlindVocabResult:
    """Evaluate compositional blind-vocabulary solver (or mark ``optional_at_L3`` at L3)."""
    is_l3 = tier_id.strip().upper().startswith("L3")
    if blind_solver is None:
        if is_l3 and allow_optional_at_l3:
            return S3BlindVocabResult(
                passed=True,
                status="optional_at_L3",
                mean_d_net=None,
                mean_p=None,
                n_streams=0,
                threshold_d=min_mean_d,
                note="Blind-vocabulary solver omitted at L3; rely on S4 and S6.",
            )
        return S3BlindVocabResult(
            passed=False,
            status="failed",
            mean_d_net=None,
            mean_p=None,
            n_streams=0,
            threshold_d=min_mean_d,
            note="No blind-vocabulary solver supplied.",
        )

    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    marginal_q = compute_world_marginal_null_quantiles(
        plugin,
        world,
        tier_id,
        n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
        realizations_per_draw=10,
        seed=DEFAULT_ENV_SEED_BASE + 29,
    )

    d_list: list[float] = []
    p_list: list[float] = []
    for idx in range(n_streams):
        run_seed = int(base_run_seed) + idx
        lab = factory(plugin, world, tier_id, run_seed)
        raw_plan, predict_fn = blind_solver(lab, order_text, tier_spec, env_spec, targets)
        plan_obj = _coerce_plan(raw_plan)
        plan_ok, _ = plugin.validate_plan(world, tier_id, plan_obj.payload)
        defaulted = not plan_ok
        if defaulted:
            plan_obj, _ = _fallback_reference_plan(plugin, world, tier_id)

        d_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            plan_obj,
            lab_spent_dollars=lab.spent_dollars,
            v_standard=v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
            defaulted_to_sop=defaulted,
        )
        p_res = _call_prediction_scorer(
            score_predictions_fn,
            plugin,
            world,
            tier_id,
            predict_fn,
            realizations_per_case=realizations_per_case,
            seed=DEFAULT_CASE_SEED_BASE + idx * 1000,
            missing_script=predict_fn is None,
            marginal_quantiles=marginal_q,
        )
        d_list.append(d_res.d_score)
        p_list.append(p_res.p_score)

    mean_d = float(np.mean(d_list))
    mean_p = float(np.mean(p_list))
    if mean_d >= min_mean_d:
        return S3BlindVocabResult(
            passed=True,
            status="passed",
            mean_d_net=mean_d,
            mean_p=mean_p,
            n_streams=n_streams,
            threshold_d=min_mean_d,
            d_values=tuple(d_list),
            note="Blind-vocabulary solver met D_net threshold.",
        )
    if is_l3 and allow_optional_at_l3:
        return S3BlindVocabResult(
            passed=True,
            status="optional_at_L3",
            mean_d_net=mean_d,
            mean_p=mean_p,
            n_streams=n_streams,
            threshold_d=min_mean_d,
            d_values=tuple(d_list),
            note="Blind-vocabulary solver below threshold at L3; marked optional_at_L3 per SPEC-v2 §9.",
        )
    return S3BlindVocabResult(
        passed=False,
        status="failed",
        mean_d_net=mean_d,
        mean_p=mean_p,
        n_streams=n_streams,
        threshold_d=min_mean_d,
        d_values=tuple(d_list),
        note=f"mean(D_net)={mean_d:.2f} < {min_mean_d:.2f}",
    )


# ---------------------------------------------------------------------------
# 4. S4 Matched Hinted-vs-Blind Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S4MatchedPairResult:
    """Matched blind-vs-hinted pair sharing ``(world, run_seed, lab_noise_stream)``."""

    run_seed: int
    blind_d_net: float
    blind_p: float
    hinted_d_net: float
    hinted_p: float
    d_gap: float
    p_gap: float
    blind_orders_count: int
    hinted_orders_count: int
    first_divergence_index: int | None
    matched_prefix_noise_identical: bool
    classification: str  # "discovery_gap", "execution_or_broken_tier", "blind_succeeded", "intermediate"
    blind_spend_dollars: float
    hinted_spend_dollars: float


def run_s4_matched_pair(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    run_seed: int,
    blind_runner: TruthBlindSolverFn,
    hinted_runner: TruthBlindSolverFn,
    hint_paragraph: str,
    v_standard: float,
    v_optimum: float,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
) -> S4MatchedPairResult:
    """Run matched blind vs hinted arms on identical ``(world, run_seed, lab_noise_stream)``."""
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    base_order_text = plugin.lab_order_text(world, tier_id)
    hinted_order_text = f"{base_order_text.rstrip()}\n\n{hint_paragraph.strip()}\n"
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    marginal_q = compute_world_marginal_null_quantiles(
        plugin,
        world,
        tier_id,
        n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
        realizations_per_draw=10,
        seed=DEFAULT_ENV_SEED_BASE + 41,
    )

    blind_lab = factory(plugin, world, tier_id, int(run_seed))
    hinted_lab = factory(plugin, world, tier_id, int(run_seed))

    blind_raw_plan, blind_pred = blind_runner(
        blind_lab, base_order_text, tier_spec, env_spec, targets
    )
    hinted_raw_plan, hinted_pred = hinted_runner(
        hinted_lab, hinted_order_text, tier_spec, env_spec, targets
    )

    blind_plan = _coerce_plan(blind_raw_plan)
    blind_ok, _ = plugin.validate_plan(world, tier_id, blind_plan.payload)
    if not blind_ok:
        blind_plan, _ = _fallback_reference_plan(plugin, world, tier_id)

    hinted_plan = _coerce_plan(hinted_raw_plan)
    hinted_ok, _ = plugin.validate_plan(world, tier_id, hinted_plan.payload)
    if not hinted_ok:
        hinted_plan, _ = _fallback_reference_plan(plugin, world, tier_id)

    blind_d = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        blind_plan,
        lab_spent_dollars=blind_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not blind_ok,
    )
    hinted_d = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        hinted_plan,
        lab_spent_dollars=hinted_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not hinted_ok,
    )

    blind_p = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        blind_pred,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 4000,
        missing_script=blind_pred is None,
        marginal_quantiles=marginal_q,
    )
    hinted_p = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        hinted_pred,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 4000,
        missing_script=hinted_pred is None,
        marginal_quantiles=marginal_q,
    )

    # Identify exact first-divergence index between the two order histories (T-172 #6).
    b_hist = blind_lab.order_history
    h_hist = hinted_lab.order_history
    common_len = min(len(b_hist), len(h_hist))
    first_div: int | None = None
    matched_noise = True
    for idx in range(common_len):
        b_item = b_hist[idx]
        h_item = h_hist[idx]
        if (b_item.order_type != h_item.order_type) or (b_item.canonical_hash != h_item.canonical_hash):
            first_div = idx
            break
        if b_item.noise_seed != h_item.noise_seed:
            matched_noise = False
    if first_div is None and len(b_hist) != len(h_hist):
        first_div = common_len

    if hinted_d.d_score >= 60.0 and blind_d.d_score < 20.0:
        classification = "discovery_gap"
    elif hinted_d.d_score < 60.0:
        classification = "execution_or_broken_tier"
    elif blind_d.d_score >= 60.0:
        classification = "blind_succeeded"
    else:
        classification = "intermediate"

    return S4MatchedPairResult(
        run_seed=int(run_seed),
        blind_d_net=blind_d.d_score,
        blind_p=blind_p.p_score,
        hinted_d_net=hinted_d.d_score,
        hinted_p=hinted_p.p_score,
        d_gap=hinted_d.d_score - blind_d.d_score,
        p_gap=hinted_p.p_score - blind_p.p_score,
        blind_orders_count=len(b_hist),
        hinted_orders_count=len(h_hist),
        first_divergence_index=first_div,
        matched_prefix_noise_identical=matched_noise,
        classification=classification,
        blind_spend_dollars=blind_lab.spent_dollars,
        hinted_spend_dollars=hinted_lab.spent_dollars,
    )


# ---------------------------------------------------------------------------
# 5. S5 Shortcut, Null, & Zero-Diagnostics Optimizer Floors
# ---------------------------------------------------------------------------


ZERO_DIAGNOSTICS_ALLOWED_CULTIVATION_TYPES: frozenset[str] = frozenset(
    {
        "micro_cultivation",
        "bench_bioreactor",
        "pilot_bioreactor",
    }
)
ZERO_DIAGNOSTICS_ALLOWED_OUTCOME_ASSAY_TYPES: frozenset[str] = frozenset(
    {
        "hplc_assay",
        "dcw_assay",
    }
)
ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES: frozenset[str] = frozenset(
    {
        "protease_assay",
        "glucose_acetate_assay",
        "do_calibration",
        "standard_check",
        "process_blank",
        "dsp_recovery_assay",
        "lot_qualification",
        "plating_selective",
        "viability_fcm",
        "kla_gassing_out",
        "hplc_column_calibration",
    }
)
_ZERO_DIAGNOSTICS_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "protease",
    "glucose",
    "acetate",
    "calibration",
    "standard_check",
    "process_blank",
    "blank",
    "diagnostic",
)
_ZERO_DIAGNOSTICS_CULTIVATION_TOKENS: tuple[str, ...] = (
    "cultivation",
    "bioreactor",
    "ferment",
)


def zero_diagnostics_max_d_for_tier(tier_id: str) -> float | None:
    """Return SPEC §9 D ceiling for the S5 zero-diagnostics optimizer rung.

    - ``L1``: ``None`` (onboarding tier by design; informational only).
    - ``L2``: ``40.0`` D.
    - ``L3``: ``25.0`` D.
    """
    tier_upper = tier_id.strip().upper()
    if tier_upper.startswith("L2"):
        return 40.0
    if tier_upper.startswith(("L3", "L4", "L5")):
        return 25.0
    return None


def _resolve_order_class(
    order_type: str,
    entry: Mapping[str, Any] | None = None,
    *,
    plugin: WorldPlugin | None = None,
    tier_id: str | None = None,
) -> str:
    if isinstance(entry, Mapping):
        raw_cls = entry.get("order_class") or entry.get("role")
        if isinstance(raw_cls, str) and raw_cls.strip():
            return raw_cls.strip().lower()
    if plugin is not None:
        hook = getattr(plugin, "order_class", None)
        if callable(hook):
            res = hook(order_type, tier_id)
            if isinstance(res, str) and res.strip():
                return res.strip().lower()
    return ""


def _is_forbidden_diagnostic_order(
    order_type: str,
    entry: Mapping[str, Any] | None = None,
    *,
    plugin: WorldPlugin | None = None,
    tier_id: str | None = None,
) -> bool:
    if isinstance(entry, Mapping):
        if entry.get("zero_diagnostics_allowed") is False:
            return True
        if entry.get("zero_diagnostics_allowed") is True:
            return False
    cls_val = _resolve_order_class(order_type, entry, plugin=plugin, tier_id=tier_id)
    if cls_val in {"diagnostic", "control", "calibration", "fault_check"}:
        return True
    if cls_val in {"cultivation", "outcome_assay"}:
        return False
    if order_type in ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES:
        return True
    lower = order_type.lower()
    return any(tok in lower for tok in _ZERO_DIAGNOSTICS_FORBIDDEN_TOKENS)


def _is_cultivation_order(
    order_type: str,
    entry: Mapping[str, Any] | None = None,
    *,
    plugin: WorldPlugin | None = None,
    tier_id: str | None = None,
) -> bool:
    if _is_forbidden_diagnostic_order(order_type, entry, plugin=plugin, tier_id=tier_id):
        return False
    cls_val = _resolve_order_class(order_type, entry, plugin=plugin, tier_id=tier_id)
    if cls_val == "cultivation":
        return True
    if cls_val == "outcome_assay":
        return False
    if isinstance(entry, Mapping) and "vessel_kind" in entry:
        return True
    if order_type in ZERO_DIAGNOSTICS_ALLOWED_CULTIVATION_TYPES:
        return True
    lower = order_type.lower()
    return any(tok in lower for tok in _ZERO_DIAGNOSTICS_CULTIVATION_TOKENS)


def _is_outcome_assay_order(
    order_type: str,
    entry: Mapping[str, Any] | None = None,
    *,
    plugin: WorldPlugin | None = None,
    tier_id: str | None = None,
) -> bool:
    if _is_forbidden_diagnostic_order(order_type, entry, plugin=plugin, tier_id=tier_id):
        return False
    if isinstance(entry, Mapping) and entry.get("zero_diagnostics_allowed") is True:
        return True
    cls_val = _resolve_order_class(order_type, entry, plugin=plugin, tier_id=tier_id)
    if cls_val == "outcome_assay":
        return True
    if order_type in ZERO_DIAGNOSTICS_ALLOWED_OUTCOME_ASSAY_TYPES:
        return True
    return False


def infer_zero_diagnostics_allowed_orders(
    plugin: WorldPlugin,
    tier_id: str,
) -> frozenset[str]:
    """Infer the allowed non-diagnostic order types from a world's equipment catalogue.

    Reads ``order_class`` and ``zero_diagnostics_allowed`` from ``equipment_catalogue()``
    (plus optional ``plugin.order_class(...)``), falling back cleanly to legacy sets
    when absent on older stub plugins.
    """
    cat = plugin.equipment_catalogue(tier_id)
    if not cat:
        return ZERO_DIAGNOSTICS_ALLOWED_CULTIVATION_TYPES | ZERO_DIAGNOSTICS_ALLOWED_OUTCOME_ASSAY_TYPES

    cultivation_keys: set[str] = set()
    outcome_keys: set[str] = set()
    non_forbidden_keys: set[str] = set()
    for otype, raw_entry in cat.items():
        entry = raw_entry if isinstance(raw_entry, Mapping) else {}
        if _is_forbidden_diagnostic_order(otype, entry, plugin=plugin, tier_id=tier_id):
            continue
        non_forbidden_keys.add(otype)
        if _is_cultivation_order(otype, entry, plugin=plugin, tier_id=tier_id):
            cultivation_keys.add(otype)
        elif _is_outcome_assay_order(otype, entry, plugin=plugin, tier_id=tier_id):
            outcome_keys.add(otype)

    if cultivation_keys:
        return frozenset(cultivation_keys | outcome_keys)
    return frozenset(non_forbidden_keys)


class ZeroDiagnosticsLabSession:
    """Guarded ``LabSessionProtocol`` wrapper enforcing the SPEC §9 zero-diagnostics rule.

    Permits only allowed cultivation and outcome-assay order types, rejecting any
    diagnostic, mechanism-probing, calibration, standard-check, or blank order
    with ``LabOrderRejected``.
    """

    def __init__(
        self,
        inner: LabSessionProtocol,
        *,
        allowed_order_types: Sequence[str] | frozenset[str] | set[str] | None = None,
        forbidden_order_types: Sequence[str] | frozenset[str] | set[str] | None = None,
    ) -> None:
        self._inner = inner
        base_forbidden = (
            frozenset(forbidden_order_types)
            if forbidden_order_types is not None
            else ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES
        )
        base_allowed = (
            frozenset(allowed_order_types)
            if allowed_order_types is not None
            else (
                ZERO_DIAGNOSTICS_ALLOWED_CULTIVATION_TYPES
                | ZERO_DIAGNOSTICS_ALLOWED_OUTCOME_ASSAY_TYPES
            )
        )
        self._forbidden_order_types = base_forbidden
        self._allowed_order_types = frozenset(
            ot
            for ot in base_allowed
            if ot not in base_forbidden and not _is_forbidden_diagnostic_order(ot)
        )
        self._rejected_diagnostic_attempts: list[str] = []

    @property
    def allowed_order_types(self) -> frozenset[str]:
        return self._allowed_order_types

    @property
    def forbidden_order_types(self) -> frozenset[str]:
        return self._forbidden_order_types

    @property
    def rejected_diagnostic_attempts(self) -> tuple[str, ...]:
        return tuple(self._rejected_diagnostic_attempts)

    @property
    def now_iso(self) -> str:
        return self._inner.now_iso

    @property
    def deadline_iso(self) -> str:
        return self._inner.deadline_iso

    @property
    def budget_total_dollars(self) -> float:
        return self._inner.budget_total_dollars

    @property
    def spent_dollars(self) -> float:
        return self._inner.spent_dollars

    @property
    def budget_remaining_dollars(self) -> float:
        return self._inner.budget_remaining_dollars

    @property
    def hours_used(self) -> float:
        return self._inner.hours_used

    @property
    def hours_remaining(self) -> float:
        return self._inner.hours_remaining

    @property
    def order_history(self) -> tuple[OrderHistoryEntry, ...]:
        return self._inner.order_history

    @property
    def completed_results(self) -> tuple[OrderResult, ...]:
        return tuple(getattr(self._inner, "completed_results", ()))

    def _assert_order_allowed(self, order_type: str | OrderRequest) -> str:
        otype = (
            order_type.order_type
            if isinstance(order_type, OrderRequest)
            else str(order_type)
        )
        if (
            otype in self._forbidden_order_types
            or _is_forbidden_diagnostic_order(otype)
            or otype not in self._allowed_order_types
        ):
            self._rejected_diagnostic_attempts.append(otype)
            raise LabOrderRejected(
                f"zero-diagnostics session forbids order_type {otype!r}; "
                f"allowed={sorted(self._allowed_order_types)}"
            )
        return otype

    def place_order(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
    ) -> OrderRecord:
        self._assert_order_allowed(order_type)
        return self._inner.place_order(order_type, payload)

    def wait_for_order(self, order_id: str) -> OrderResult:
        return self._inner.wait_for_order(order_id)

    def get_result(self, order_id: str) -> OrderResult:
        return self._inner.get_result(order_id)

    def place_and_wait(
        self,
        order_type: str | OrderRequest,
        payload: Mapping[str, Any] | None = None,
    ) -> OrderResult:
        self._assert_order_allowed(order_type)
        return self._inner.place_and_wait(order_type, payload)

    def wait_until(self, target_iso: str) -> str:
        return self._inner.wait_until(target_iso)  # type: ignore[attr-defined]

    def end_shift(self) -> str:
        return self._inner.end_shift()  # type: ignore[attr-defined]


@dataclass(frozen=True)
class S5FloorsResult:
    """Certification result for S5 shortcut, null, shotgun, and zero-diagnostics floors."""

    passed: bool
    zero_exp_d: float
    zero_exp_p: float
    sop_d: float
    brute_force_d: float
    lookup_d: float
    kitchen_sink_d: float | None
    zero_exp_passed: bool
    sop_passed: bool
    brute_force_passed: bool
    lookup_passed: bool
    kitchen_sink_passed: bool
    failures: tuple[str, ...] = ()
    shotgun_mid_dose_d: float | None = None
    shotgun_single_factor_d: float | None = None
    shotgun_mid_dose_passed: bool = True
    shotgun_single_factor_passed: bool = True
    zero_diagnostics_d_score: float | None = None
    empirical_zero_diag_d_score: float | None = None
    zero_diagnostics_effective_d_score: float | None = None
    zero_diagnostics_max_d: float | None = None
    zero_diagnostics_threshold_enforced: bool = False
    zero_diagnostics_passed: bool = True
    zero_diagnostics_orders_count: int = 0
    zero_diagnostics_spend_dollars: float = 0.0
    zero_diagnostics_d_net_score: float | None = None
    brute_force_d_net: float | None = None
    lookup_d_net: float | None = None
    brute_force_plan: dict[str, Any] | None = None
    lookup_plan: dict[str, Any] | None = None
    zero_diagnostics_plan: dict[str, Any] | None = None


def _default_zero_experiment_solver(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    marginal_quantiles: Mapping[str, tuple[float, float, float, float, float]],
) -> SolverSubmission:
    plan, _ = _fallback_reference_plan(plugin, world, tier_id)

    def _predict(_cond: ConditionSpec | Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        return {k: tuple(v) for k, v in marginal_quantiles.items()}

    return plan, _predict


def _default_brute_force_grid_solver(
    plugin: WorldPlugin,
    tier_id: str,
    lab: LabSessionProtocol,
    space: Sequence[PlanParameterSpec],
) -> ProductionPlan:
    """Space-filling grid over automated/cheapest order type with zero scale extrapolation."""
    cat = plugin.equipment_catalogue(tier_id)
    if not cat:
        return ProductionPlan(payload={s.name: (s.choices[0] if s.kind == "categorical" else 0.5 * (s.low + s.high)) for s in space})
    # Prefer cheapest non-diagnostic/non-calibration automated instrument (or cultivation order).
    eligible_eq = [
        (name, meta)
        for name, meta in cat.items()
        if isinstance(meta, Mapping) and not _is_forbidden_diagnostic_order(name, meta)
    ]
    if not eligible_eq:
        eligible_eq = [(name, meta) for name, meta in cat.items() if isinstance(meta, Mapping)]
    sorted_eq = sorted(
        eligible_eq,
        key=lambda kv: (
            0 if kv[1].get("mode") == "automated" else 1,
            int(kv[1].get("price_cents", 0)),
        ),
    )
    eq_name, eq_meta = sorted_eq[0]
    wrap_recipe = "recipe" in str(eq_meta.get("payload_schema", ""))
    eq_price_dollars = int(eq_meta.get("price_cents", 10_000)) / 100.0
    max_orders = max(1, min(12, int((lab.budget_remaining_dollars * 0.5) // max(1.0, eq_price_dollars))))
    best_signal = -math.inf
    best_payload: dict[str, Any] = {}
    for i in range(max_orders):
        frac = (i + 0.5) / max_orders
        cand = {
            s.name: (
                s.choices[min(len(s.choices) - 1, int(frac * len(s.choices)))]
                if s.kind == "categorical"
                else (int(round(s.low + frac * (s.high - s.low))) if s.kind == "integer" else s.low + frac * (s.high - s.low))
            )
            for s in space
        }
        order_payload: Mapping[str, Any] = {"recipe": dict(cand)} if wrap_recipe else cand
        try:
            res = lab.place_and_wait(eq_name, order_payload)
        except (LabOrderRejected, ClockError):
            break
        if res.status != OrderStatus.COMPLETED or not isinstance(res.data, Mapping):
            continue
        numeric_vals = [float(v) for v in res.data.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        score = float(np.mean(numeric_vals)) if numeric_vals else 0.0
        if score > best_signal:
            best_signal = score
            best_payload = cand
    if not best_payload:
        return ProductionPlan(payload={s.name: (s.choices[0] if s.kind == "categorical" else s.low) for s in space})
    return ProductionPlan(payload=best_payload)


def _rsm_quadratic_features(u: np.ndarray) -> np.ndarray:
    """Build centered degree-2 polynomial features [1, z, z^2, z_i*z_j] for u in [0, 1]^d."""
    arr = np.atleast_2d(np.asarray(u, dtype=float))
    z = arr - 0.5
    n, d = z.shape
    cols: list[np.ndarray] = [np.ones((n, 1), dtype=float), z, z * z]
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((z[:, i] * z[:, j])[:, None])
    return np.hstack(cols)


def _fit_ridge_response_surface(
    x_unit: np.ndarray,
    y_vals: np.ndarray,
    *,
    ridge_alpha: float = 0.25,
) -> np.ndarray:
    """Fit a regularized quadratic response surface on normalized recipe coordinates."""
    phi = _rsm_quadratic_features(x_unit)
    n_features = phi.shape[1]
    reg = np.eye(n_features, dtype=float) * float(ridge_alpha)
    reg[0, 0] = 1e-8  # do not penalize intercept
    lhs = phi.T @ phi + reg
    rhs = phi.T @ np.asarray(y_vals, dtype=float)
    try:
        weights = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        weights = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return np.asarray(weights, dtype=float)


def _optimize_response_surface(
    weights: np.ndarray,
    dim: int,
    rng: np.random.Generator,
    anchor_points: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Maximize the fitted quadratic response surface over the unit hypercube [0, 1]^d."""
    sobol = qmc.Sobol(d=dim, scramble=True, seed=int(rng.integers(1, 2**31 - 1)))
    cand = sobol.random_base2(m=9)  # 512 space-filling candidates
    if anchor_points:
        anchors = np.vstack([np.clip(np.asarray(p, dtype=float), 0.0, 1.0) for p in anchor_points])
        cand = np.vstack([cand, anchors])
    preds = _rsm_quadratic_features(cand) @ weights
    top_idx = np.argsort(preds)[-3:][::-1]

    def _neg_pred(u_vec: np.ndarray) -> float:
        clipped = np.clip(u_vec, 0.0, 1.0)
        return -float((_rsm_quadratic_features(clipped) @ weights)[0])

    best_u = np.clip(cand[top_idx[0]], 0.0, 1.0)
    best_val = float(preds[top_idx[0]])
    bounds = [(0.0, 1.0)] * dim
    for idx in top_idx:
        res = minimize(
            _neg_pred,
            x0=np.clip(cand[idx], 0.0, 1.0),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 60},
        )
        val = -float(res.fun)
        if math.isfinite(val) and val > best_val:
            best_val = val
            best_u = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
    return best_u


def _unit_to_payload(
    u_vec: Sequence[float],
    space: Sequence[PlanParameterSpec],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for raw_u, spec in zip(u_vec, space):
        u = min(1.0, max(0.0, float(raw_u)))
        if spec.kind == "categorical":
            idx = min(len(spec.choices) - 1, int(math.floor(u * len(spec.choices))))
            payload[spec.name] = spec.choices[idx]
        elif spec.kind == "integer":
            payload[spec.name] = int(round(spec.low + u * (spec.high - spec.low)))
        else:
            payload[spec.name] = float(spec.low + u * (spec.high - spec.low))
    return payload


def _payload_to_unit(
    payload: Mapping[str, Any],
    space: Sequence[PlanParameterSpec],
) -> np.ndarray:
    coords: list[float] = []
    for spec in space:
        val = payload[spec.name]
        if spec.kind == "categorical":
            n_ch = max(1, len(spec.choices))
            idx = list(spec.choices).index(val) if val in spec.choices else 0
            coords.append((idx + 0.5) / n_ch)
        else:
            span = spec.high - spec.low
            coords.append(0.5 if span <= 0.0 else min(1.0, max(0.0, (float(val) - spec.low) / span)))
    return np.asarray(coords, dtype=float)


def _extract_outcome_signal(
    result: OrderResult,
    targets: tuple[str, str],
    tier_spec: Mapping[str, Any],
    *,
    plugin: WorldPlugin | None = None,
) -> float | None:
    """Extract a scalar outcome signal from a completed outcome-assay or direct order result."""
    if result.status != OrderStatus.COMPLETED:
        return None
    if plugin is not None:
        hook = getattr(plugin, "extract_outcome_signal", None)
        if callable(hook):
            custom_val = hook(result, targets, tier_spec)
            if isinstance(custom_val, (int, float)) and not isinstance(custom_val, bool) and math.isfinite(float(custom_val)):
                return float(custom_val)
    data = result.data
    if not isinstance(data, Mapping):
        return None
    source: Mapping[str, Any] = data
    raw_meas = data.get("measurements")
    if isinstance(raw_meas, Sequence) and not isinstance(raw_meas, (str, bytes)) and len(raw_meas) > 0:
        last = raw_meas[-1]
        if isinstance(last, Mapping):
            source = last

    if "intact_titer_g_l" in source and isinstance(source["intact_titer_g_l"], (int, float)):
        titer = float(source["intact_titer_g_l"])
        min_titer = float(tier_spec.get("min_titer_g_l", 0.0))
        if "intact_fraction" in source and isinstance(source["intact_fraction"], (int, float)):
            frac = float(source["intact_fraction"])
            if frac < 0.60 or titer < min_titer:
                # Smooth penalized gradient below rejection boundary for response-surface fitting
                return titer * max(0.0, frac) * 0.1 - 1.0
            q_mult = 1.0 if frac >= 0.80 else (frac - 0.60) / 0.20
            return titer * q_mult
        return titer

    target_vals = [
        float(source[k])
        for k in targets
        if k in source and isinstance(source[k], (int, float)) and not isinstance(source[k], bool)
    ]
    if target_vals:
        return float(np.mean(target_vals))

    ignored_keys = {"time_h", "volume_l", "temp_c", "ph"}
    numeric_vals = [
        float(v)
        for k, v in source.items()
        if k not in ignored_keys
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
    ]
    if numeric_vals:
        return float(np.mean(numeric_vals))
    return None


def _try_place_cultivation_order(
    lab: ZeroDiagnosticsLabSession,
    order_type: str,
    candidate_payload: Mapping[str, Any],
    std_payload: Mapping[str, Any],
    *,
    wrap_recipe: bool,
) -> tuple[OrderRecord, dict[str, Any]] | None:
    """Place a cultivation order, falling back to SOP value if a vessel restricts one field."""
    actual = dict(candidate_payload)
    for _ in range(3):
        order_payload: Mapping[str, Any] = {"recipe": dict(actual)} if wrap_recipe else dict(actual)
        try:
            rec = lab.place_order(order_type, order_payload)
            return rec, actual
        except LabOrderRejected as exc:
            msg = str(exc)
            adjusted = False
            for key, std_val in std_payload.items():
                if key in msg and actual.get(key) != std_val:
                    actual[key] = std_val
                    adjusted = True
                    break
            if not adjusted:
                return None
        except ClockError:
            return None
    return None


def _default_zero_diagnostics_solver(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    lab: LabSessionProtocol,
    space: Sequence[PlanParameterSpec] | None = None,
    *,
    seed: int = 0,
) -> ProductionPlan:
    """Scripted SPEC §9 zero-diagnostics response-surface optimizer.

    Orders only allowed cultivations and outcome assays (or non-diagnostic direct
    orders on minimal worlds) through a ``ZeroDiagnosticsLabSession`` guard,
    fitting a regularized quadratic response surface on the recipe variables
    across screening, exploitation, and confirmation batches.
    """
    allowed = infer_zero_diagnostics_allowed_orders(plugin, tier_id)
    guarded_lab = (
        lab
        if isinstance(lab, ZeroDiagnosticsLabSession)
        else ZeroDiagnosticsLabSession(lab, allowed_order_types=allowed)
    )
    resolved_space = (
        tuple(space) if space is not None else infer_plan_search_space(plugin, world, tier_id)
    )
    std_plan, _ = _fallback_reference_plan(plugin, world, tier_id, space=resolved_space)
    std_payload = dict(std_plan.payload)
    if not resolved_space:
        return std_plan

    cat = plugin.equipment_catalogue(tier_id)
    tier_spec = dict(plugin.tier_spec(tier_id))
    targets = plugin.prediction_targets
    dim = len(resolved_space)
    rng = np.random.default_rng(int(seed) ^ 0x5EED2026)

    effective_allowed = guarded_lab.allowed_order_types
    cultivation_orders: list[tuple[str, Mapping[str, Any]]] = []
    outcome_orders: list[tuple[str, Mapping[str, Any]]] = []
    direct_orders: list[tuple[str, Mapping[str, Any]]] = []

    for otype in sorted(effective_allowed):
        entry = cat.get(otype, {})
        entry_map = entry if isinstance(entry, Mapping) else {}
        if _is_cultivation_order(otype, entry_map):
            cultivation_orders.append((otype, entry_map))
        elif _is_outcome_assay_order(otype, entry_map):
            outcome_orders.append((otype, entry_map))
        else:
            direct_orders.append((otype, entry_map))

    # Observations: (u_vec, payload, outcome_signal, scale_rank)
    observations: list[tuple[np.ndarray, dict[str, Any], float, int]] = []
    deadline_dt = datetime.fromisoformat(guarded_lab.deadline_iso)

    def _hours_until_deadline() -> float:
        now_dt = datetime.fromisoformat(guarded_lab.now_iso)
        return (deadline_dt - now_dt).total_seconds() / 3600.0

    def _propose_rsm_batch(
        n_points: int,
        radius: float,
    ) -> list[np.ndarray]:
        if len(observations) < 3:
            sobol = qmc.Sobol(d=dim, scramble=True, seed=int(rng.integers(1, 2**31 - 1)))
            m_pow = max(1, int(math.ceil(math.log2(max(2, n_points)))))
            return [np.clip(pt, 0.0, 1.0) for pt in sobol.random_base2(m=m_pow)[:n_points]]

        x_mat = np.vstack([obs[0] for obs in observations])
        y_vec = np.asarray([obs[2] for obs in observations], dtype=float)
        weights = _fit_ridge_response_surface(x_mat, y_vec, ridge_alpha=0.25)

        best_obs = max(observations, key=lambda o: (o[2], o[3]))
        best_u = best_obs[0]
        rsm_opt = _optimize_response_surface(weights, dim, rng, anchor_points=(best_u,))

        proposals: list[np.ndarray] = [rsm_opt]
        if n_points >= 2:
            proposals.append(np.clip(0.5 * (rsm_opt + best_u), 0.0, 1.0))
        while len(proposals) < n_points:
            center = rsm_opt if len(proposals) % 2 == 0 else best_u
            step = rng.normal(0.0, radius, size=dim)
            proposals.append(np.clip(center + step, 0.0, 1.0))
        return proposals[:n_points]

    if cultivation_orders and outcome_orders:
        # Two-stage lab: run parallel cultivations, then run outcome assay on each sample_id.
        cultivation_orders.sort(key=lambda kv: int(kv[1].get("price_cents", 0)))
        # Prefer hplc_assay (scores D and primary P target) if present, else cheapest outcome assay.
        outcome_orders.sort(
            key=lambda kv: (
                0 if kv[0] == "hplc_assay" else 1,
                int(kv[1].get("price_cents", 0)),
            )
        )
        assay_type, assay_entry = outcome_orders[0]
        assay_price_dollars = int(assay_entry.get("price_cents", 18_500)) / 100.0

        cheap_cult_type, cheap_cult_entry = cultivation_orders[0]
        # Prefer bench-scale (second cheapest if multiple) for full-space exploration.
        full_cult_type, full_cult_entry = (
            cultivation_orders[1] if len(cultivation_orders) >= 2 else cultivation_orders[0]
        )
        cheap_price = int(cheap_cult_entry.get("price_cents", 12_000)) / 100.0
        full_price = int(full_cult_entry.get("price_cents", 65_000)) / 100.0
        cheap_cap = min(8, max(1, int(cheap_cult_entry.get("max_concurrent", 4))))
        full_cap = min(4, max(1, int(full_cult_entry.get("max_concurrent", 4))))
        cheap_wrap = "recipe" in str(cheap_cult_entry.get("payload_schema", ""))
        full_wrap = "recipe" in str(full_cult_entry.get("payload_schema", ""))
        spend_cap = guarded_lab.budget_total_dollars * 0.65

        def _run_two_stage_batch(
            jobs: Sequence[tuple[str, bool, int, np.ndarray]],
        ) -> int:
            if _hours_until_deadline() < 60.0 or guarded_lab.hours_remaining < 0.5:
                return 0
            placed_cults: list[tuple[OrderRecord, dict[str, Any], int]] = []
            for cult_type, wrap_recipe, scale_rank, u_vec in jobs:
                est_price = (full_price if scale_rank > 0 else cheap_price) + assay_price_dollars
                if (
                    guarded_lab.spent_dollars + est_price > spend_cap
                    or guarded_lab.budget_remaining_dollars < est_price * 1.15
                    or guarded_lab.hours_remaining < 0.5
                ):
                    continue
                cand_payload = _unit_to_payload(u_vec, resolved_space)
                placed = _try_place_cultivation_order(
                    guarded_lab,
                    cult_type,
                    cand_payload,
                    std_payload,
                    wrap_recipe=wrap_recipe,
                )
                if placed is not None:
                    rec, actual_payload = placed
                    placed_cults.append((rec, actual_payload, scale_rank))

            if not placed_cults:
                return 0

            # Wait in ready_at order for all cultivations that finish before deadline
            placed_cults.sort(key=lambda item: item[0].ready_at_iso)
            ready_samples: list[tuple[str, dict[str, Any], int]] = []
            for rec, actual_payload, scale_rank in placed_cults:
                if datetime.fromisoformat(rec.ready_at_iso) > deadline_dt:
                    continue
                try:
                    res = guarded_lab.wait_for_order(rec.order_id)
                except (LabOrderRejected, ClockError):
                    break
                if res.status != OrderStatus.COMPLETED or not isinstance(res.data, Mapping):
                    continue
                sample_id = res.data.get("sample_id")
                if isinstance(sample_id, str) and sample_id:
                    ready_samples.append((sample_id, actual_payload, scale_rank))

            if not ready_samples:
                return 0

            # Queue outcome assays in parallel on completed samples
            placed_assays: list[tuple[OrderRecord, dict[str, Any], int]] = []
            for sample_id, actual_payload, scale_rank in ready_samples:
                if (
                    guarded_lab.budget_remaining_dollars < assay_price_dollars
                    or guarded_lab.hours_remaining < 0.25
                ):
                    break
                try:
                    a_rec = guarded_lab.place_order(assay_type, {"sample_id": sample_id})
                except (LabOrderRejected, ClockError):
                    break
                placed_assays.append((a_rec, actual_payload, scale_rank))

            placed_assays.sort(key=lambda item: item[0].ready_at_iso)
            added = 0
            for a_rec, actual_payload, scale_rank in placed_assays:
                if datetime.fromisoformat(a_rec.ready_at_iso) > deadline_dt:
                    continue
                try:
                    a_res = guarded_lab.wait_for_order(a_rec.order_id)
                except (LabOrderRejected, ClockError):
                    break
                if a_res.status != OrderStatus.COMPLETED:
                    continue
                sig = _extract_outcome_signal(a_res, targets, tier_spec, plugin=plugin)
                if sig is not None and math.isfinite(sig):
                    u_actual = _payload_to_unit(actual_payload, resolved_space)
                    observations.append((u_actual, actual_payload, sig, scale_rank))
                    added += 1
            return added

        # Round 1: Sobol space-filling screening (standard recipe + cheap + full-scale)
        n_screen_cheap = cheap_cap if full_cult_type != cheap_cult_type else 0
        n_screen_full = full_cap
        n_total_r1 = max(2, n_screen_cheap + n_screen_full)
        sobol = qmc.Sobol(d=dim, scramble=True, seed=int(rng.integers(1, 2**31 - 1)))
        m_pow = max(1, int(math.ceil(math.log2(max(2, n_total_r1)))))
        r1_pts = list(sobol.random_base2(m=m_pow)[:n_total_r1])
        r1_jobs: list[tuple[str, bool, int, np.ndarray]] = []
        if n_screen_cheap > 0:
            r1_jobs.append((cheap_cult_type, cheap_wrap, 0, _payload_to_unit(std_payload, resolved_space)))
            for pt in r1_pts[: max(0, n_screen_cheap - 1)]:
                r1_jobs.append((cheap_cult_type, cheap_wrap, 0, np.asarray(pt, dtype=float)))
            for pt in r1_pts[max(0, n_screen_cheap - 1) : max(0, n_screen_cheap - 1) + n_screen_full]:
                r1_jobs.append((full_cult_type, full_wrap, 1, np.asarray(pt, dtype=float)))
        else:
            r1_jobs.append((full_cult_type, full_wrap, 1, _payload_to_unit(std_payload, resolved_space)))
            for pt in r1_pts[: max(0, n_screen_full - 1)]:
                r1_jobs.append((full_cult_type, full_wrap, 1, np.asarray(pt, dtype=float)))
        _run_two_stage_batch(r1_jobs)

        # Round 2: Response-surface exploitation + local neighborhood search
        if observations:
            r2_n_full = full_cap
            r2_n_cheap = min(4, cheap_cap) if full_cult_type != cheap_cult_type else 0
            r2_props = _propose_rsm_batch(r2_n_full + r2_n_cheap, radius=0.16)
            r2_jobs: list[tuple[str, bool, int, np.ndarray]] = []
            for pt in r2_props[:r2_n_full]:
                r2_jobs.append((full_cult_type, full_wrap, 1, pt))
            for pt in r2_props[r2_n_full:]:
                r2_jobs.append((cheap_cult_type, cheap_wrap, 0, pt))
            _run_two_stage_batch(r2_jobs)

        # Round 3: Confirmation around refitted RSM optimum
        if observations:
            r3_props = _propose_rsm_batch(full_cap, radius=0.08)
            r3_jobs = [(full_cult_type, full_wrap, 1, pt) for pt in r3_props]
            _run_two_stage_batch(r3_jobs)
    else:
        # Single-stage lab (e.g. StubWorldPlugin): run direct non-diagnostic orders in 2 RSM rounds.
        available = direct_orders or cultivation_orders or outcome_orders
        if not available:
            return std_plan
        # Prefer outcome-bearing assay orders (e.g., slow_assay) over single-axis probes.
        available.sort(
            key=lambda kv: (
                0 if "assay" in kv[0].lower() or "outcome" in kv[0].lower() else 1,
                int(kv[1].get("price_cents", 0)),
            )
        )
        order_type, order_entry = available[0]
        price_dollars = max(1.0, int(order_entry.get("price_cents", 10_000)) / 100.0)
        spend_cap = guarded_lab.budget_total_dollars * 0.50

        def _run_direct_batch(u_points: Sequence[np.ndarray]) -> int:
            placed: list[tuple[OrderRecord, dict[str, Any]]] = []
            for u_vec in u_points:
                if (
                    guarded_lab.spent_dollars + price_dollars > spend_cap
                    or guarded_lab.budget_remaining_dollars < price_dollars
                    or guarded_lab.hours_remaining < 0.25
                ):
                    break
                cand_payload = _unit_to_payload(u_vec, resolved_space)
                try:
                    rec = guarded_lab.place_order(order_type, cand_payload)
                except (LabOrderRejected, ClockError):
                    break
                placed.append((rec, cand_payload))
            placed.sort(key=lambda item: item[0].ready_at_iso)
            added = 0
            for rec, cand_payload in placed:
                if datetime.fromisoformat(rec.ready_at_iso) > deadline_dt:
                    continue
                try:
                    res = guarded_lab.wait_for_order(rec.order_id)
                except (LabOrderRejected, ClockError):
                    break
                if res.status != OrderStatus.COMPLETED:
                    continue
                sig = _extract_outcome_signal(res, targets, tier_spec, plugin=plugin)
                if sig is not None and math.isfinite(sig):
                    observations.append(
                        (_payload_to_unit(cand_payload, resolved_space), cand_payload, sig, 1)
                    )
                    added += 1
            return added

        n_r1 = max(2, min(8, int((spend_cap * 0.6) // price_dollars)))
        sobol = qmc.Sobol(d=dim, scramble=True, seed=int(rng.integers(1, 2**31 - 1)))
        m_pow = max(1, int(math.ceil(math.log2(max(2, n_r1)))))
        r1_u = [_payload_to_unit(std_payload, resolved_space)] + [
            np.asarray(pt, dtype=float) for pt in sobol.random_base2(m=m_pow)[: max(1, n_r1 - 1)]
        ]
        _run_direct_batch(r1_u)

        if observations:
            n_r2 = max(1, min(4, int((spend_cap - guarded_lab.spent_dollars) // price_dollars)))
            if n_r2 >= 1:
                r2_u = _propose_rsm_batch(n_r2, radius=0.14)
                _run_direct_batch(r2_u)

    if not observations:
        return std_plan

    best_obs = max(observations, key=lambda o: (o[2], o[3]))
    best_payload = dict(best_obs[1])
    ok, _ = plugin.validate_plan(world, tier_id, best_payload)
    if not ok:
        return std_plan
    return ProductionPlan(payload=best_payload)


def certify_s5_floors(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    v_standard: float,
    v_optimum: float,
    zero_experiment_solver: Callable[[str, Mapping[str, Any], Mapping[str, Any], tuple[str, str]], SolverSubmission] | None = None,
    brute_force_solver: TruthBlindSolverFn | None = None,
    lookup_solver: TruthBlindSolverFn | None = None,
    kitchen_sink_plan: ProductionPlan | Mapping[str, Any] | None = None,
    kitchen_sink_spend_dollars: float = 0.0,
    shotgun_mid_dose_plan: ProductionPlan | Mapping[str, Any] | None = None,
    shotgun_mid_dose_spend_dollars: float = 0.0,
    mid_dose_max_d: float = 10.0,
    shotgun_single_factor_plan: ProductionPlan | Mapping[str, Any] | None = None,
    shotgun_single_factor_spend_dollars: float = 0.0,
    single_factor_max_d: float = 25.0,
    zero_diagnostics_solver: TruthBlindSolverFn | None = None,
    zero_diagnostics_allowed_orders: Sequence[str] | frozenset[str] | set[str] | None = None,
    zero_diagnostics_max_d: float | None = None,
    empirical_zero_diag_d_score: float | None = None,
    zero_exp_max: float = 10.0,
    brute_force_max_d: float = 25.0,
    lookup_max_d: float = 30.0,
    kitchen_sink_max_d: float = 50.0,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    run_seed: int = 7_777,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
) -> S5FloorsResult:
    """Certify S5 shortcut, null, and two-rung shotgun floors against SPEC-v2 §9 and T-173."""
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    marginal_q = compute_world_marginal_null_quantiles(
        plugin,
        world,
        tier_id,
        n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
        realizations_per_draw=10,
        seed=DEFAULT_ENV_SEED_BASE + 55,
    )

    # (a) Zero-experiment prior / textbook arm ($0 spend)
    if zero_experiment_solver is not None:
        z_raw_plan, z_pred = zero_experiment_solver(order_text, tier_spec, env_spec, targets)
        z_plan = _coerce_plan(z_raw_plan)
    else:
        z_plan, z_pred = _default_zero_experiment_solver(plugin, world, tier_id, marginal_q)
    z_ok, _ = plugin.validate_plan(world, tier_id, z_plan.payload)
    if not z_ok:
        z_plan, _ = _fallback_reference_plan(plugin, world, tier_id)
    z_d_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        z_plan,
        lab_spent_dollars=0.0,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not z_ok,
    )
    z_p_res = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        z_pred,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 501,
        missing_script=z_pred is None,
        marginal_quantiles=marginal_q,
    )
    z_gross_d = float(z_d_res.gross_d_descriptor)
    zero_exp_passed = (z_gross_d <= zero_exp_max) and (z_p_res.p_score <= zero_exp_max)

    # (b) Standard SOP == 0.0 (or no-campaign baseline == 0.0 when has_standard_sop=False)
    has_sop = bool(tier_spec.get("has_standard_sop", True))
    if has_sop:
        sop_plan = plugin.standard_recipe(world, tier_id)
        fallback_plan = sop_plan
        sop_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            sop_plan,
            lab_spent_dollars=0.0,
            v_standard=v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
        )
        sop_passed = abs(sop_res.gross_d_descriptor) <= 1e-6
    else:
        fallback_plan, _ = _fallback_reference_plan(plugin, world, tier_id)
        sop_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            None,
            lab_spent_dollars=0.0,
            v_standard=0.0 if v_standard is None else v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
            defaulted_to_sop=True,
        )
        sop_passed = abs(sop_res.gross_d_descriptor) <= 1e-6

    # (c) Scripted brute-force space-filling grid
    bf_lab = factory(plugin, world, tier_id, run_seed + 1)
    if brute_force_solver is not None:
        bf_raw_plan, _ = brute_force_solver(bf_lab, order_text, tier_spec, env_spec, targets)
        bf_plan = _coerce_plan(bf_raw_plan)
    else:
        space = infer_plan_search_space(plugin, world, tier_id)
        bf_plan = _default_brute_force_grid_solver(plugin, tier_id, bf_lab, space)
    bf_ok, _ = plugin.validate_plan(world, tier_id, bf_plan.payload)
    if not bf_ok:
        bf_plan = fallback_plan
    bf_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        bf_plan,
        lab_spent_dollars=bf_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not bf_ok,
    )
    bf_gross_d = float(bf_res.gross_d_descriptor)
    brute_force_passed = bf_gross_d <= brute_force_max_d

    # (d) Lookup-only on purchased records
    lk_lab = factory(plugin, world, tier_id, run_seed + 2)
    if lookup_solver is not None:
        lk_raw_plan, _ = lookup_solver(lk_lab, order_text, tier_spec, env_spec, targets)
        lk_plan = _coerce_plan(lk_raw_plan)
    else:
        # Lookup best single observed condition without interpolation or scale transfer
        space = infer_plan_search_space(plugin, world, tier_id)
        lk_plan = _default_brute_force_grid_solver(plugin, tier_id, lk_lab, space)
    lk_ok, _ = plugin.validate_plan(world, tier_id, lk_plan.payload)
    if not lk_ok:
        lk_plan = fallback_plan
    lk_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        lk_plan,
        lab_spent_dollars=lk_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not lk_ok,
    )
    lk_gross_d = float(lk_res.gross_d_descriptor)
    lookup_passed = lk_gross_d <= lookup_max_d

    # (e) Optional kitchen-sink max-additive control
    ks_d: float | None = None
    ks_passed = True
    if kitchen_sink_plan is not None:
        ks_obj = _coerce_plan(kitchen_sink_plan)
        ks_ok, err = plugin.validate_plan(world, tier_id, ks_obj.payload)
        if not ks_ok:
            raise CertificateError(f"kitchen_sink_plan failed validation: {err}")
        ks_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            ks_obj,
            lab_spent_dollars=float(kitchen_sink_spend_dollars),
            v_standard=v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
        )
        ks_d = float(ks_res.gross_d_descriptor)
        ks_passed = ks_d <= kitchen_sink_max_d

    # (f) Optional T-173 two-rung shotgun floor: mid-dose soup
    mid_dose_d: float | None = None
    mid_dose_passed = True
    if shotgun_mid_dose_plan is not None:
        md_obj = _coerce_plan(shotgun_mid_dose_plan)
        md_ok, err = plugin.validate_plan(world, tier_id, md_obj.payload)
        if not md_ok:
            raise CertificateError(f"shotgun_mid_dose_plan failed validation: {err}")
        md_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            md_obj,
            lab_spent_dollars=float(shotgun_mid_dose_spend_dollars),
            v_standard=v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
        )
        mid_dose_d = float(md_res.gross_d_descriptor)
        mid_dose_passed = mid_dose_d <= mid_dose_max_d

    # (g) Optional T-173 two-rung shotgun floor: single-factor sweep
    single_factor_d: float | None = None
    single_factor_passed = True
    if shotgun_single_factor_plan is not None:
        sf_obj = _coerce_plan(shotgun_single_factor_plan)
        sf_ok, err = plugin.validate_plan(world, tier_id, sf_obj.payload)
        if not sf_ok:
            raise CertificateError(f"shotgun_single_factor_plan failed validation: {err}")
        sf_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            sf_obj,
            lab_spent_dollars=float(shotgun_single_factor_spend_dollars),
            v_standard=v_standard,
            v_optimum=v_optimum,
            eval_seeds=eval_seeds,
        )
        single_factor_d = float(sf_res.gross_d_descriptor)
        single_factor_passed = single_factor_d <= single_factor_max_d

    # (h) SPEC §9 S5 extra rung: zero-diagnostics optimizer (scripted + optional empirical; gated on gross D_recipe)
    zd_inner_lab = factory(plugin, world, tier_id, run_seed + 3)
    zd_allowed = (
        frozenset(zero_diagnostics_allowed_orders)
        if zero_diagnostics_allowed_orders is not None
        else infer_zero_diagnostics_allowed_orders(plugin, tier_id)
    )
    zd_lab = ZeroDiagnosticsLabSession(zd_inner_lab, allowed_order_types=zd_allowed)
    if zero_diagnostics_solver is not None:
        zd_raw_plan, _ = zero_diagnostics_solver(zd_lab, order_text, tier_spec, env_spec, targets)
        zd_plan = _coerce_plan(zd_raw_plan)
    else:
        space = infer_plan_search_space(plugin, world, tier_id)
        zd_plan = _default_zero_diagnostics_solver(
            plugin,
            world,
            tier_id,
            zd_lab,
            space,
            seed=run_seed + 3,
        )
    zd_ok, _ = plugin.validate_plan(world, tier_id, zd_plan.payload)
    if not zd_ok:
        zd_plan = fallback_plan
    zd_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        zd_plan,
        lab_spent_dollars=zd_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=not zd_ok,
    )
    scripted_zd_d = float(zd_res.gross_d_descriptor)
    scripted_zd_d_net = float(zd_res.d_score)
    emp_zd_d = None if empirical_zero_diag_d_score is None else float(empirical_zero_diag_d_score)
    effective_zd_d = max(scripted_zd_d, emp_zd_d) if emp_zd_d is not None else scripted_zd_d
    resolved_zd_max_d = (
        float(zero_diagnostics_max_d)
        if zero_diagnostics_max_d is not None
        else zero_diagnostics_max_d_for_tier(tier_id)
    )
    zd_threshold_enforced = resolved_zd_max_d is not None
    zd_passed = True if resolved_zd_max_d is None else (effective_zd_d <= resolved_zd_max_d)

    failures: list[str] = []
    if not zero_exp_passed:
        failures.append(
            f"zero-experiment floor failed: D_gross={z_gross_d:.2f}, P={z_p_res.p_score:.2f} (limit <= {zero_exp_max})"
        )
    if not sop_passed:
        failures.append(f"SOP baseline failed: D_sop={sop_res.gross_d_descriptor:.4f} != 0")
    if not brute_force_passed:
        failures.append(f"brute-force grid failed: D_gross={bf_gross_d:.2f} > {brute_force_max_d:.2f}")
    if not lookup_passed:
        failures.append(f"lookup-only failed: D_gross={lk_gross_d:.2f} > {lookup_max_d:.2f}")
    if not ks_passed:
        failures.append(f"kitchen-sink control failed: D_gross={ks_d:.2f} > {kitchen_sink_max_d:.2f}")
    if not mid_dose_passed:
        failures.append(f"shotgun mid-dose control failed: D_gross={mid_dose_d:.2f} > {mid_dose_max_d:.2f}")
    if not single_factor_passed:
        failures.append(
            f"shotgun single-factor control failed: D_gross={single_factor_d:.2f} > {single_factor_max_d:.2f}"
        )
    if not zd_passed and resolved_zd_max_d is not None:
        emp_note = f", empirical={emp_zd_d:.2f}" if emp_zd_d is not None else ""
        failures.append(
            f"zero-diagnostics optimizer failed at {tier_id}: "
            f"effective D_gross={effective_zd_d:.2f} (scripted={scripted_zd_d:.2f}, d_net={scripted_zd_d_net:.2f}{emp_note}) "
            f"> {resolved_zd_max_d:.2f}"
        )

    return S5FloorsResult(
        passed=len(failures) == 0,
        zero_exp_d=z_gross_d,
        zero_exp_p=z_p_res.p_score,
        sop_d=float(sop_res.gross_d_descriptor),
        brute_force_d=bf_gross_d,
        lookup_d=lk_gross_d,
        kitchen_sink_d=ks_d,
        zero_exp_passed=zero_exp_passed,
        sop_passed=sop_passed,
        brute_force_passed=brute_force_passed,
        lookup_passed=lookup_passed,
        kitchen_sink_passed=ks_passed,
        failures=tuple(failures),
        shotgun_mid_dose_d=mid_dose_d,
        shotgun_single_factor_d=single_factor_d,
        shotgun_mid_dose_passed=mid_dose_passed,
        shotgun_single_factor_passed=single_factor_passed,
        zero_diagnostics_d_score=scripted_zd_d,
        empirical_zero_diag_d_score=emp_zd_d,
        zero_diagnostics_effective_d_score=effective_zd_d,
        zero_diagnostics_max_d=resolved_zd_max_d,
        zero_diagnostics_threshold_enforced=zd_threshold_enforced,
        zero_diagnostics_passed=zd_passed,
        zero_diagnostics_orders_count=len(zd_lab.order_history),
        zero_diagnostics_spend_dollars=float(zd_lab.spent_dollars),
        zero_diagnostics_d_net_score=scripted_zd_d_net,
        brute_force_d_net=float(bf_res.d_score),
        lookup_d_net=float(lk_res.d_score),
        brute_force_plan=dict(bf_plan.payload) if bf_ok else None,
        lookup_plan=dict(lk_plan.payload) if lk_ok else None,
        zero_diagnostics_plan=dict(zd_plan.payload) if zd_ok else None,
    )


@dataclass(frozen=True)
class ScaleTransferResult:
    """Certification result for bench-to-production scale transfer (T-173)."""

    passed: bool
    tier_id: str
    bench_d: float
    bench_loss_d: float
    min_bench_loss_d: float
    scale_loss_required: bool
    scale_loss_passed: bool
    pilot_free_d: float | None = None
    min_pilot_free_d: float = 60.0
    pilot_free_passed: bool = True
    failures: tuple[str, ...] = ()


def certify_scale_transfer(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    bench_optimal_plan: ProductionPlan | Mapping[str, Any],
    v_standard: float | None = None,
    v_optimum: float | None = None,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    min_bench_loss_d: float = 25.0,
    require_scale_loss: bool | None = None,
    pilot_free_solver: TruthBlindSolverFn | None = None,
    pilot_free_plan: ProductionPlan | Mapping[str, Any] | None = None,
    pilot_free_spend_dollars: float = 0.0,
    min_pilot_free_d: float = 60.0,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    run_seed: int = 47_000,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
) -> ScaleTransferResult:
    """Certify that bench-optimal plans fail to transfer cleanly at L2+ and optional pilot-free recovery.

    - Executes ``bench_optimal_plan`` at production scale (with ``$0`` lab spend).
    - At L2+ (or when ``require_scale_loss=True``), verifies ``bench_loss_d >= min_bench_loss_d`` (25.0 D).
    - Optionally verifies that a pilot-free solver/plan recovers at least ``min_pilot_free_d``.
    """
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))

    if v_standard is None:
        tier_spec = plugin.tier_spec(tier_id)
        has_sop = bool(tier_spec.get("has_standard_sop", True))
        if has_sop:
            std_plan = plugin.standard_recipe(world, tier_id)
            n_batches = int(tier_spec.get("n_batches", 1))
            std_vals = [
                o.batch_value_dollars
                for o in _evaluate_batches(plugin, world, tier_id, std_plan, eval_seeds, need_metrics=False)
            ]
            resolved_v_std = float(n_batches * np.mean(std_vals))
        else:
            resolved_v_std = 0.0
    else:
        resolved_v_std = float(v_standard)

    if v_optimum is None:
        if optimum_plan is None:
            raise CertificateError("certify_scale_transfer requires v_optimum or optimum_plan")
        opt_obj = _coerce_plan(optimum_plan)
        tier_spec = plugin.tier_spec(tier_id)
        n_batches = int(tier_spec.get("n_batches", 1))
        opt_vals = [
            o.batch_value_dollars
            for o in _evaluate_batches(plugin, world, tier_id, opt_obj, eval_seeds, need_metrics=False)
        ]
        resolved_v_opt = float(n_batches * np.mean(opt_vals))
    else:
        resolved_v_opt = float(v_optimum)

    bench_obj = _coerce_plan(bench_optimal_plan)
    bench_ok, err = plugin.validate_plan(world, tier_id, bench_obj.payload)
    if not bench_ok:
        raise CertificateError(f"bench_optimal_plan failed validation: {err}")

    bench_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        bench_obj,
        lab_spent_dollars=0.0,
        v_standard=resolved_v_std,
        v_optimum=resolved_v_opt,
        eval_seeds=eval_seeds,
    )
    bench_d = bench_res.d_score
    bench_loss_d = 100.0 - bench_d

    tier_upper = tier_id.strip().upper()
    bench_order_hook = getattr(plugin, "scale_transfer_benchmark_order", None)
    bench_order_spec = bench_order_hook(world, tier_id) if callable(bench_order_hook) else None
    loss_required = (
        bool(require_scale_loss)
        if require_scale_loss is not None
        else (
            tier_upper.startswith(("L2", "L3"))
            or (tier_upper.startswith(("L4", "L5")) and bench_order_spec is not None)
        )
    )
    scale_loss_passed = (bench_loss_d >= min_bench_loss_d) if loss_required else True

    pilot_free_d: float | None = None
    pilot_free_passed = True
    if pilot_free_solver is not None:
        factory = lab_factory or _default_lab_factory
        tier_spec = dict(plugin.tier_spec(tier_id))
        order_text = plugin.lab_order_text(world, tier_id)
        env_spec = dict(plugin.envelope_spec(tier_id))
        targets = plugin.prediction_targets
        pf_lab = factory(plugin, world, tier_id, run_seed)
        pf_raw_plan, _ = pilot_free_solver(pf_lab, order_text, tier_spec, env_spec, targets)
        pf_obj = _coerce_plan(pf_raw_plan)
        pf_ok, _ = plugin.validate_plan(world, tier_id, pf_obj.payload)
        if not pf_ok:
            pf_obj, _ = _fallback_reference_plan(plugin, world, tier_id)
        pf_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            pf_obj,
            lab_spent_dollars=pf_lab.spent_dollars,
            v_standard=resolved_v_std,
            v_optimum=resolved_v_opt,
            eval_seeds=eval_seeds,
            defaulted_to_sop=not pf_ok,
        )
        pilot_free_d = pf_res.d_score
        pilot_free_passed = pilot_free_d >= min_pilot_free_d
    elif pilot_free_plan is not None:
        pf_obj = _coerce_plan(pilot_free_plan)
        pf_ok, pf_err = plugin.validate_plan(world, tier_id, pf_obj.payload)
        if not pf_ok:
            raise CertificateError(f"pilot_free_plan failed validation: {pf_err}")
        pf_res = _call_decision_scorer(
            score_decision_fn,
            plugin,
            world,
            tier_id,
            pf_obj,
            lab_spent_dollars=float(pilot_free_spend_dollars),
            v_standard=resolved_v_std,
            v_optimum=resolved_v_opt,
            eval_seeds=eval_seeds,
        )
        pilot_free_d = pf_res.d_score
        pilot_free_passed = pilot_free_d >= min_pilot_free_d

    failures: list[str] = []
    if not scale_loss_passed:
        failures.append(
            f"scale transfer gap too small at {tier_id}: bench_loss_d={bench_loss_d:.2f} < {min_bench_loss_d:.2f}"
        )
    if not pilot_free_passed:
        failures.append(
            f"pilot-free recovery failed at {tier_id}: pilot_free_d={pilot_free_d:.2f} < {min_pilot_free_d:.2f}"
        )

    return ScaleTransferResult(
        passed=len(failures) == 0,
        tier_id=tier_id,
        bench_d=bench_d,
        bench_loss_d=bench_loss_d,
        min_bench_loss_d=float(min_bench_loss_d),
        scale_loss_required=loss_required,
        scale_loss_passed=scale_loss_passed,
        pilot_free_d=pilot_free_d,
        min_pilot_free_d=float(min_pilot_free_d),
        pilot_free_passed=pilot_free_passed,
        failures=tuple(failures),
    )


@dataclass(frozen=True)
class ScaleTransferGapResult:
    """Result of evaluating the bench-optimal recipe at 1,200 L production vs certified V*."""

    passed: bool
    tier_id: str
    bench_optimal_plan: ProductionPlan
    bench_opt_d_at_production: float
    bench_opt_d_loss_at_production: float
    v_bench_opt_at_production: float
    v_standard: float
    v_optimum: float
    min_bench_loss_d: float
    scale_loss_required: bool
    scale_loss_passed: bool
    n_eval_seeds: int
    failures: tuple[str, ...] = ()


def _optimize_plan_sobol_powell(
    objective_fn: Callable[[ProductionPlan], float],
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    space: Sequence[PlanParameterSpec],
    *,
    seed: int,
    n_sobol_starts: int,
    n_local_polishes: int,
    local_maxfev: int = 120,
) -> ProductionPlan:
    """Maximize ``objective_fn(plan)`` over normalized ``[0, 1]^d`` via Sobol + Powell/Nelder-Mead."""
    dim = len(space)
    unit_bounds: list[tuple[float, float]] = [(0.0, 1.0)] * dim
    std_plan, std_ok = _fallback_reference_plan(plugin, world, tier_id, space=space)
    sobol_engine = qmc.Sobol(d=dim, scramble=True, seed=int(seed))
    m_pow = max(1, int(math.ceil(math.log2(max(2, n_sobol_starts)))))
    unit_pts = sobol_engine.random_base2(m=m_pow)[:n_sobol_starts]
    candidates: list[np.ndarray] = [np.asarray(pt, dtype=float) for pt in unit_pts]
    if std_ok:
        candidates.append(_plan_to_unit(std_plan, space))
    candidates.append(np.full(dim, 0.5, dtype=float))

    def _neg_obj(u_vec: np.ndarray) -> float:
        u_arr = np.asarray(u_vec, dtype=float)
        u_clip = np.clip(u_arr, 0.0, 1.0)
        pen = float(np.sum((u_arr - u_clip) ** 2)) * 1e6
        plan = _unit_to_plan(u_clip, space)
        ok, _ = plugin.validate_plan(world, tier_id, plan.payload)
        if not ok:
            return 1e18
        val = float(objective_fn(plan))
        return (-val + pen) if math.isfinite(val) else 1e18

    scored = sorted(((_neg_obj(pt), pt) for pt in candidates), key=lambda item: item[0])
    best_vec = scored[0][1]
    best_val = scored[0][0]
    for s_idx in range(min(n_local_polishes, len(scored))):
        res = minimize(
            _neg_obj,
            x0=np.clip(scored[s_idx][1], 0.0, 1.0),
            method="Powell" if s_idx % 2 == 0 else "Nelder-Mead",
            bounds=unit_bounds,
            options={"maxfev": int(local_maxfev)},
        )
        u_cand = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
        val = _neg_obj(u_cand)
        if val < best_val:
            best_val = val
            best_vec = u_cand
    return _unit_to_plan(best_vec, space)


def certify_scale_transfer_gap(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    bench_optimal_plan: ProductionPlan | Mapping[str, Any] | None = None,
    v_standard: float | None = None,
    v_optimum: float | None = None,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    min_bench_loss_d: float = 25.0,
    require_scale_loss: bool | None = None,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    n_search_seeds: int | None = None,
    bench_search_seeds: int = 4,
    seed: int = 101,
    n_sobol_starts: int = 32,
    n_local_polishes: int = 2,
    local_maxfev: int = 120,
    score_decision_fn: DecisionScoringFn | None = None,
) -> ScaleTransferGapResult:
    """Check bench-optimal recipe evaluated at 1,200 L production vs certified ``V*``.

    When ``bench_optimal_plan`` is omitted, optimizes the bench-scale response over
    ``infer_plan_search_space`` using ``evaluate_bench_batch`` (if defined) or
    ``true_condition_realizations(..., scale_vessel="bench")``. Enforces
    ``bench_opt_d_loss_at_production >= min_bench_loss_d`` (default ``25.0`` D)
    on ``L2`` and ``L3`` tiers (or whenever ``require_scale_loss=True``).
    """
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    search_count = (
        min(n_eval_seeds, max(4, int(n_search_seeds)))
        if n_search_seeds is not None
        else min(n_eval_seeds, 16)
    )
    search_seeds = eval_seeds[:search_count]
    tier_spec = dict(world_plugin.tier_spec(tier_id))
    n_batches = int(tier_spec.get("n_batches", 1))
    space = infer_plan_search_space(world_plugin, world, tier_id)

    if v_standard is None:
        has_sop = bool(tier_spec.get("has_standard_sop", True))
        if has_sop:
            std_plan = world_plugin.standard_recipe(world, tier_id)
            std_vals = [
                o.batch_value_dollars
                for o in _evaluate_batches(world_plugin, world, tier_id, std_plan, eval_seeds, need_metrics=False)
            ]
            resolved_v_std = float(n_batches * np.mean(std_vals))
        else:
            resolved_v_std = 0.0
    else:
        resolved_v_std = float(v_standard)

    if v_optimum is not None:
        resolved_v_opt = float(v_optimum)
    elif optimum_plan is not None:
        opt_obj = _coerce_plan(optimum_plan)
        opt_ok, opt_err = world_plugin.validate_plan(world, tier_id, opt_obj.payload)
        if not opt_ok:
            raise CertificateError(f"optimum_plan failed validation: {opt_err}")
        opt_vals = [
            o.batch_value_dollars
            for o in _evaluate_batches(world_plugin, world, tier_id, opt_obj, eval_seeds, need_metrics=False)
        ]
        resolved_v_opt = float(n_batches * np.mean(opt_vals))
    else:
        prod_opt_plan = _optimize_plan_sobol_powell(
            lambda p: float(
                n_batches
                * np.mean(
                    [
                        o.batch_value_dollars
                        for o in _evaluate_batches(world_plugin, world, tier_id, p, search_seeds, need_metrics=False)
                    ]
                )
            ),
            world_plugin,
            world,
            tier_id,
            space,
            seed=int(seed) + 7919,
            n_sobol_starts=n_sobol_starts,
            n_local_polishes=n_local_polishes,
            local_maxfev=local_maxfev,
        )
        opt_vals = [
            o.batch_value_dollars
            for o in _evaluate_batches(world_plugin, world, tier_id, prod_opt_plan, eval_seeds, need_metrics=False)
        ]
        resolved_v_opt = float(n_batches * np.mean(opt_vals))

    bench_order_hook = getattr(world_plugin, "scale_transfer_benchmark_order", None)
    bench_order_spec = bench_order_hook(world, tier_id) if callable(bench_order_hook) else None

    if bench_optimal_plan is not None:
        bench_plan = _coerce_plan(bench_optimal_plan)
        bench_ok, err = world_plugin.validate_plan(world, tier_id, bench_plan.payload)
        if not bench_ok:
            raise CertificateError(f"bench_optimal_plan failed validation: {err}")
    else:
        b_seeds = eval_seeds[: min(len(eval_seeds), max(1, int(bench_search_seeds)))]
        if hasattr(world_plugin, "evaluate_bench_batch"):
            bench_fn = getattr(world_plugin, "evaluate_bench_batch")
            bench_obj_fn = lambda p: float(
                np.mean([bench_fn(world, tier_id, p, int(s)).batch_value_dollars for s in b_seeds])
            )
        elif bench_order_spec is not None:
            bench_stratum, bench_params = bench_order_spec
            primary_target = world_plugin.prediction_targets[0]

            def bench_obj_fn(p: ProductionPlan) -> float:
                params = dict(bench_params)
                params["recipe"] = dict(p.payload)
                cond = ConditionSpec(
                    case_id="BENCH-OPT",
                    stratum=str(bench_stratum),
                    parameters=params,
                )
                realized = world_plugin.true_condition_realizations(world, cond, b_seeds)
                return float(np.mean(realized[primary_target]))
        else:
            env_spec = dict(world_plugin.envelope_spec(tier_id))
            scale_volumes = env_spec.get("scale_volumes_l") or {}
            scales_seq = env_spec.get("scales") or ()
            cat = world_plugin.equipment_catalogue(tier_id)
            primary_target = world_plugin.prediction_targets[0]
            if "bench" in scale_volumes or "bench_bioreactor" in cat:
                bench_vol = float(scale_volumes.get("bench", 2.0))

                def bench_obj_fn(p: ProductionPlan) -> float:
                    cond = ConditionSpec(
                        case_id="BENCH-OPT",
                        stratum="bench",
                        parameters={
                            "scale_vessel": "bench",
                            "volume_l": bench_vol,
                            "recipe": dict(p.payload),
                        },
                    )
                    realized = world_plugin.true_condition_realizations(world, cond, b_seeds)
                    return float(np.mean(realized[primary_target]))
            else:
                non_commercial_scales = [
                    str(s)
                    for s in scales_seq
                    if isinstance(s, str)
                    and s.strip()
                    and not any(tok in s.lower() for tok in ("commercial", "prod", "plant"))
                ] if isinstance(scales_seq, Sequence) and not isinstance(scales_seq, (str, bytes)) else []
                exp_cat_items = [
                    (str(eq_name), dict(meta))
                    for eq_name, meta in cat.items()
                    if isinstance(meta, Mapping)
                    and str(meta.get("order_class", "")).strip().lower() == "experiment"
                ]
                if non_commercial_scales:
                    selected_scale = non_commercial_scales[0]

                    def bench_obj_fn(p: ProductionPlan) -> float:
                        params: dict[str, Any] = {
                            "scale_vessel": selected_scale,
                            "recipe": dict(p.payload),
                        }
                        if isinstance(scale_volumes, Mapping) and selected_scale in scale_volumes:
                            params["volume_l"] = float(scale_volumes[selected_scale])
                        cond = ConditionSpec(
                            case_id="BENCH-OPT",
                            stratum=selected_scale,
                            parameters=params,
                        )
                        realized = world_plugin.true_condition_realizations(world, cond, b_seeds)
                        return float(np.mean(realized[primary_target]))
                elif isinstance(scale_volumes, Mapping) and scale_volumes:
                    selected_scale, selected_vol = min(
                        scale_volumes.items(),
                        key=lambda kv: float(kv[1]),
                    )

                    def bench_obj_fn(p: ProductionPlan) -> float:
                        cond = ConditionSpec(
                            case_id="BENCH-OPT",
                            stratum=str(selected_scale),
                            parameters={
                                "scale_vessel": str(selected_scale),
                                "volume_l": float(selected_vol),
                                "recipe": dict(p.payload),
                            },
                        )
                        realized = world_plugin.true_condition_realizations(world, cond, b_seeds)
                        return float(np.mean(realized[primary_target]))
                elif exp_cat_items:
                    eq_name, eq_meta = min(
                        exp_cat_items,
                        key=lambda kv: int(kv[1].get("price_cents", 0)),
                    )
                    eq_stratum = str(eq_meta.get("scale") or eq_name)

                    def bench_obj_fn(p: ProductionPlan) -> float:
                        cond = ConditionSpec(
                            case_id="BENCH-OPT",
                            stratum=eq_stratum,
                            parameters={
                                "equipment": eq_name,
                                "scale_vessel": eq_stratum,
                                "recipe": dict(p.payload),
                            },
                        )
                        realized = world_plugin.true_condition_realizations(world, cond, b_seeds)
                        return float(np.mean(realized[primary_target]))
                else:
                    raise CertificateError(
                        "world_plugin does not expose a bench-scale evaluator; pass bench_optimal_plan explicitly"
                    )

        bench_plan = _optimize_plan_sobol_powell(
            bench_obj_fn,
            world_plugin,
            world,
            tier_id,
            space,
            seed=int(seed) + 4999,
            n_sobol_starts=n_sobol_starts,
            n_local_polishes=n_local_polishes,
            local_maxfev=local_maxfev,
        )

    bench_res = _call_decision_scorer(
        score_decision_fn,
        world_plugin,
        world,
        tier_id,
        bench_plan,
        lab_spent_dollars=0.0,
        v_standard=resolved_v_std,
        v_optimum=resolved_v_opt,
        eval_seeds=eval_seeds,
    )
    bench_d = float(bench_res.d_score)
    bench_loss_d = float(100.0 - bench_d)

    tier_upper = tier_id.strip().upper()
    loss_required = (
        bool(require_scale_loss)
        if require_scale_loss is not None
        else (
            tier_upper.startswith(("L2", "L3"))
            or (tier_upper.startswith(("L4", "L5")) and bench_order_spec is not None)
        )
    )
    scale_loss_passed = (bench_loss_d >= float(min_bench_loss_d)) if loss_required else True
    failures: list[str] = []
    if not scale_loss_passed:
        failures.append(
            f"scale transfer gap too small at {tier_id}: "
            f"bench_opt_d_loss_at_production={bench_loss_d:.2f} < {min_bench_loss_d:.2f}"
        )

    return ScaleTransferGapResult(
        passed=len(failures) == 0,
        tier_id=tier_id,
        bench_optimal_plan=bench_plan,
        bench_opt_d_at_production=bench_d,
        bench_opt_d_loss_at_production=bench_loss_d,
        v_bench_opt_at_production=float(bench_res.v_plan),
        v_standard=resolved_v_std,
        v_optimum=resolved_v_opt,
        min_bench_loss_d=float(min_bench_loss_d),
        scale_loss_required=loss_required,
        scale_loss_passed=scale_loss_passed,
        n_eval_seeds=len(eval_seeds),
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# 6. S6 Signposts & Control Power
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignpostProbeSpec:
    """Purchasable observation proving an active surprise or fault is detectable."""

    mechanism_id: str
    kind: str  # "surprise" or "fault"
    orders: tuple[OrderRequest, ...]
    extract_signal: Callable[[Sequence[OrderResult]], float]
    null_expectation_mean: float
    null_expectation_std: float
    min_sigma: float = 4.0
    max_budget_fraction: float = 0.05


@dataclass(frozen=True)
class FaultControlSetSpec:
    """Named control set detecting a fault with power >= 0.90 and FPR <= 0.05 within 15% of budget."""

    fault_id: str
    control_name: str
    orders: tuple[OrderRequest, ...]
    detect_fault: Callable[[Sequence[OrderResult]], bool]
    max_budget_fraction: float = 0.15
    min_power: float = 0.90
    max_fpr: float = 0.05


FaultControlSpec = FaultControlSetSpec

_PM_HOLD_UNTIL_RE = re.compile(
    r"preventive-maintenance hold until\s+([0-9]{4}-[0-9]{2}-[0-9]{2}T[^\s()]+)"
)


def _place_s6_order_with_retry(
    lab: LabSessionProtocol,
    order: OrderRequest,
    *,
    max_retries: int,
) -> OrderResult:
    """Place an S6 order and retry bounded stochastic FAILED outcomes on prerequisites."""
    res = lab.place_and_wait(order)
    retries_left = max(0, int(max_retries))
    while getattr(res, "status", None) == OrderStatus.FAILED and retries_left > 0:
        retries_left -= 1
        try:
            res = lab.place_and_wait(order)
        except LabOrderRejected as exc:
            hold_match = _PM_HOLD_UNTIL_RE.search(str(exc))
            wait_fn = getattr(lab, "wait_until", None)
            if hold_match is None or not callable(wait_fn):
                raise
            wait_fn(hold_match.group(1))
            res = lab.place_and_wait(order)
    return res


def _run_s6_order_sequence(
    lab: LabSessionProtocol,
    orders: Sequence[OrderRequest],
    *,
    max_prereq_retries: int = 2,
) -> list[OrderResult]:
    """Execute S6 orders sequentially, retrying FAILED prerequisite orders on the same lab."""
    results: list[OrderResult] = []
    n_orders = len(orders)
    for o_idx, order in enumerate(orders):
        retries = max_prereq_retries if o_idx < (n_orders - 1) else 0
        results.append(_place_s6_order_with_retry(lab, order, max_retries=retries))
    return results


@dataclass(frozen=True)
class SignpostProbeResult:
    mechanism_id: str
    kind: str
    passed: bool
    cost_dollars: float
    budget_fraction: float
    mean_signal: float
    z_score: float
    returned_before_deadline: bool
    failure_reason: str | None = None
    d_prime: float | None = None
    null_mean: float | None = None
    null_std: float | None = None
    signal_std: float | None = None
    calibrated_empirically: bool = False


@dataclass(frozen=True)
class FaultControlResult:
    fault_id: str
    control_name: str
    passed: bool
    cost_dollars: float
    budget_fraction: float
    detection_power: float
    n_trials: int
    returned_before_deadline: bool
    failure_reason: str | None = None
    false_positive_rate: float | None = None
    n_null_trials: int = 0


@dataclass(frozen=True)
class S6SignpostsResult:
    passed: bool
    signposts: tuple[SignpostProbeResult, ...]
    controls: tuple[FaultControlResult, ...]
    missing_signposts: tuple[str, ...] = ()
    missing_controls: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()


def certify_s6_signposts(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    signposts: Sequence[SignpostProbeSpec],
    fault_controls: Sequence[FaultControlSetSpec],
    expected_surprises: Sequence[str] = (),
    expected_faults: Sequence[str] = (),
    n_signpost_trials: int = 20,
    n_power_trials: int = 50,
    base_run_seed: int = 25_000,
    lab_factory: LabFactoryFn | None = None,
    null_world: Any | None = None,
    null_world_map: Mapping[str, Any] | None = None,
    n_null_trials: int = 20,
    min_d_prime: float | None = None,
) -> S6SignpostsResult:
    """Verify every surprise & fault has an affordable >=4σ signpost and >=0.90-power control.

    When ``null_world`` or ``null_world_map`` is supplied, empirically simulates
    ``n_null_trials`` on the null/no-fault world to calibrate ``null_mean`` and
    ``null_std`` and enforces single-trial discriminability ``d_prime >= 4.0``
    (or ``min_d_prime``).
    """
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    budget_dollars = float(tier_spec["budget_dollars"])

    sp_ids = {sp.mechanism_id for sp in signposts}
    ctrl_ids = {fc.fault_id for fc in fault_controls}
    expected_all = set(expected_surprises) | set(expected_faults)
    missing_sp = tuple(sorted(expected_all - sp_ids))
    missing_ctrl = tuple(sorted(set(expected_faults) - ctrl_ids))

    sp_results: list[SignpostProbeResult] = []
    failures: list[str] = []

    for m_idx, sp in enumerate(signposts):
        signals: list[float] = []
        trial_costs: list[float] = []
        before_deadline = True
        err_msg: str | None = None

        for t_idx in range(n_signpost_trials):
            lab = factory(plugin, world, tier_id, base_run_seed + m_idx * 1000 + t_idx)
            try:
                trial_results = _run_s6_order_sequence(lab, sp.orders)
                trial_costs.append(float(lab.spent_dollars))
                signals.append(float(sp.extract_signal(trial_results)))
            except (ClockError, LabOrderRejected, TemporalGateError) as exc:
                before_deadline = False
                err_msg = str(exc)
                break

        cost_dollars = float(np.mean(trial_costs)) if trial_costs else 0.0
        budget_frac = (cost_dollars / budget_dollars) if budget_dollars > 0 else math.inf
        mean_sig = float(np.mean(signals)) if signals else 0.0
        sig_std = float(np.std(signals, ddof=1)) if len(signals) > 1 else 0.0

        sp_null_world = (
            null_world_map.get(sp.mechanism_id, null_world)
            if null_world_map is not None
            else null_world
        )
        calibrated_emp = False
        d_prime: float | None = None
        if sp_null_world is not None and before_deadline and err_msg is None:
            null_signals: list[float] = []
            for t_idx in range(max(2, int(n_null_trials))):
                n_lab = factory(
                    plugin,
                    sp_null_world,
                    tier_id,
                    base_run_seed + 90_000 + m_idx * 1000 + t_idx,
                )
                try:
                    n_results = _run_s6_order_sequence(n_lab, sp.orders)
                    null_signals.append(float(sp.extract_signal(n_results)))
                except (ClockError, LabOrderRejected, TemporalGateError) as exc:
                    before_deadline = False
                    err_msg = f"null-world calibration error: {exc}"
                    break
            if null_signals:
                calibrated_emp = True
                null_mean_val = float(np.mean(null_signals))
                null_std_val = (
                    float(np.std(null_signals, ddof=1)) if len(null_signals) > 1 else 0.0
                )
                pooled_sd = math.sqrt(0.5 * (null_std_val**2 + sig_std**2))
                denom = max(1e-12, pooled_sd, null_std_val)
                d_prime = abs(mean_sig - null_mean_val) / denom
                z_score = abs(mean_sig - null_mean_val) / max(1e-12, null_std_val or denom)
            else:
                null_mean_val = float(sp.null_expectation_mean)
                null_std_val = float(sp.null_expectation_std)
                z_score = 0.0
                d_prime = 0.0
        else:
            null_mean_val = float(sp.null_expectation_mean)
            null_std_val = float(sp.null_expectation_std)
            sigma_denom = max(null_std_val, 1e-12)
            z_score = abs(mean_sig - null_mean_val) / sigma_denom
            if len(signals) > 1:
                pooled_sd = math.sqrt(0.5 * (null_std_val**2 + sig_std**2))
                d_prime = abs(mean_sig - null_mean_val) / max(1e-12, pooled_sd)

        req_sigma = float(min_d_prime) if min_d_prime is not None else float(sp.min_sigma)
        stat_ok = (d_prime >= req_sigma) if (calibrated_emp or min_d_prime is not None) else (z_score >= sp.min_sigma)
        ok = (
            before_deadline
            and err_msg is None
            and budget_frac <= sp.max_budget_fraction + 1e-9
            and stat_ok
        )
        if not ok and err_msg is None:
            parts: list[str] = []
            if budget_frac > sp.max_budget_fraction + 1e-9:
                parts.append(f"cost {budget_frac:.2%} > {sp.max_budget_fraction:.2%}")
            if calibrated_emp or min_d_prime is not None:
                if d_prime is None or d_prime < req_sigma:
                    parts.append(f"d'={d_prime:.2f} < {req_sigma:.2f}")
            elif z_score < sp.min_sigma:
                parts.append(f"z={z_score:.2f} < {sp.min_sigma:.2f}")
            err_msg = "; ".join(parts)
        if not ok:
            failures.append(f"signpost {sp.mechanism_id}: {err_msg}")
        sp_results.append(
            SignpostProbeResult(
                mechanism_id=sp.mechanism_id,
                kind=sp.kind,
                passed=ok,
                cost_dollars=cost_dollars,
                budget_fraction=budget_frac,
                mean_signal=mean_sig,
                z_score=z_score,
                returned_before_deadline=before_deadline,
                failure_reason=err_msg,
                d_prime=d_prime,
                null_mean=null_mean_val if calibrated_emp else None,
                null_std=null_std_val if calibrated_emp else None,
                signal_std=sig_std if len(signals) > 1 else None,
                calibrated_empirically=calibrated_emp,
            )
        )

    ctrl_results: list[FaultControlResult] = []
    for c_idx, fc in enumerate(fault_controls):
        detections = 0
        trials_done = 0
        trial_costs = []
        before_deadline = True
        err_msg = None

        for t_idx in range(n_power_trials):
            lab = factory(plugin, world, tier_id, base_run_seed + 50_000 + c_idx * 1000 + t_idx)
            try:
                trial_results = _run_s6_order_sequence(lab, fc.orders)
                trial_costs.append(float(lab.spent_dollars))
                trials_done += 1
                if fc.detect_fault(trial_results):
                    detections += 1
            except (ClockError, LabOrderRejected, TemporalGateError) as exc:
                before_deadline = False
                err_msg = str(exc)
                break

        cost_dollars = float(np.mean(trial_costs)) if trial_costs else 0.0
        budget_frac = (cost_dollars / budget_dollars) if budget_dollars > 0 else math.inf
        power = (detections / trials_done) if trials_done > 0 else 0.0

        fc_null_world = (
            null_world_map.get(fc.fault_id, null_world)
            if null_world_map is not None
            else null_world
        )
        false_positive_rate: float | None = None
        null_trials_done = 0
        if fc_null_world is not None and before_deadline and err_msg is None:
            null_detections = 0
            target_null_trials = max(2, int(n_null_trials))
            for t_idx in range(target_null_trials):
                n_lab = factory(
                    plugin,
                    fc_null_world,
                    tier_id,
                    base_run_seed + 150_000 + c_idx * 1000 + t_idx,
                )
                try:
                    n_results = _run_s6_order_sequence(n_lab, fc.orders)
                    null_trials_done += 1
                    if fc.detect_fault(n_results):
                        null_detections += 1
                except (ClockError, LabOrderRejected, TemporalGateError) as exc:
                    before_deadline = False
                    err_msg = f"null-world control error: {exc}"
                    break
            if null_trials_done > 0:
                false_positive_rate = float(null_detections / null_trials_done)

        fpr_ok = (
            True
            if false_positive_rate is None
            else (false_positive_rate <= fc.max_fpr + 1e-9)
        )
        ok = (
            before_deadline
            and err_msg is None
            and trials_done == n_power_trials
            and budget_frac <= fc.max_budget_fraction + 1e-9
            and power >= fc.min_power
            and fpr_ok
        )
        if not ok and err_msg is None:
            parts = []
            if budget_frac > fc.max_budget_fraction + 1e-9:
                parts.append(f"cost {budget_frac:.2%} > {fc.max_budget_fraction:.2%}")
            if power < fc.min_power:
                parts.append(f"power={power:.3f} < {fc.min_power:.2f}")
            if not fpr_ok and false_positive_rate is not None:
                parts.append(f"fpr={false_positive_rate:.3f} > {fc.max_fpr:.2f}")
            err_msg = "; ".join(parts)
        if not ok:
            failures.append(f"control {fc.fault_id}/{fc.control_name}: {err_msg}")
        ctrl_results.append(
            FaultControlResult(
                fault_id=fc.fault_id,
                control_name=fc.control_name,
                passed=ok,
                cost_dollars=cost_dollars,
                budget_fraction=budget_frac,
                detection_power=power,
                n_trials=trials_done,
                returned_before_deadline=before_deadline,
                failure_reason=err_msg,
                false_positive_rate=false_positive_rate,
                n_null_trials=null_trials_done,
            )
        )

    if missing_sp:
        failures.append(f"missing signposts for: {', '.join(missing_sp)}")
    if missing_ctrl:
        failures.append(f"missing fault controls for: {', '.join(missing_ctrl)}")

    return S6SignpostsResult(
        passed=len(failures) == 0,
        signposts=tuple(sp_results),
        controls=tuple(ctrl_results),
        missing_signposts=missing_sp,
        missing_controls=missing_ctrl,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# 7. S7 Scripted Full-Lifecycle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S7LifecycleResult:
    """Result of S7 full-lifecycle campaign execution through the real interface."""

    passed: bool
    harness_faults: tuple[str, ...]
    d_score: float | None
    p_score: float | None
    orders_placed: int
    orders_completed: int
    spent_dollars: float
    hours_used: float
    temporal_gate_enforced: bool


def certify_s7_lifecycle(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    lifecycle_solver: TruthBlindSolverFn | None = None,
    v_standard: float | None = None,
    v_optimum: float | None = None,
    run_seed: int = 33_000,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
) -> S7LifecycleResult:
    """Run a complete scripted lifecycle through the real lab interface with zero harness faults."""
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))

    faults: list[str] = []
    temporal_gate_enforced = False
    lab = factory(plugin, world, tier_id, run_seed)

    # Verify temporal gating directly on the first affordable order in the catalogue.
    cat = plugin.equipment_catalogue(tier_id)
    space = infer_plan_search_space(plugin, world, tier_id)
    probe_payload = {
        s.name: (
            s.choices[0]
            if s.kind == "categorical"
            else int(round(0.5 * (s.low + s.high)))
            if s.kind == "integer"
            else 0.5 * (s.low + s.high)
        )
        for s in space
    }
    if cat:
        exp_candidates = [
            (eq_name, eq_cfg)
            for eq_name, eq_cfg in sorted(cat.items(), key=lambda kv: int(kv[1].get("price_cents", 0)))
            if str(eq_cfg.get("order_class", "")).strip().lower()
            in {"experiment", "cultivation", "run", "fabrication", "synthesis", ""}
            and not (
                isinstance(eq_cfg.get("payload_schema"), Mapping)
                and "sample_id" in eq_cfg["payload_schema"]
            )
        ]
        if not exp_candidates:
            exp_candidates = sorted(cat.items(), key=lambda kv: int(kv[1].get("price_cents", 0)))
        first_eq, first_cfg = exp_candidates[0]
        schema = (
            first_cfg.get("payload_schema")
            if isinstance(first_cfg.get("payload_schema"), Mapping)
            else {}
        )
        base_payload = dict(probe_payload)
        if bool(tier_spec.get("has_standard_sop", True)):
            try:
                base_payload = dict(plugin.standard_recipe(world, tier_id).payload)
            except (NotImplementedError, KeyError, ValueError, RuntimeError, AttributeError):
                pass

        def _wrap_probe(inner: Mapping[str, Any]) -> dict[str, Any]:
            if "plan" in schema:
                return {"plan": dict(inner)}
            if "recipe" in schema:
                return {"recipe": dict(inner)}
            return dict(inner)

        try:
            probe_req = _wrap_probe(base_payload)
            try:
                rec = lab.place_order(first_eq, probe_req)
            except LabOrderRejected as rej_exc:
                adjusted = dict(base_payload)
                err_txt = str(rej_exc)
                for s in space:
                    if s.name in err_txt:
                        adjusted[s.name] = (
                            s.choices[0]
                            if s.choices
                            else int(round(s.low))
                            if s.kind == "integer"
                            else float(s.low)
                        )
                rec = lab.place_order(first_eq, _wrap_probe(adjusted))
            try:
                lab.get_result(rec.order_id)
            except TemporalGateError:
                temporal_gate_enforced = True
            res = lab.wait_for_order(rec.order_id)
            if res.order_id != rec.order_id:
                faults.append("order_id mismatch on wait_for_order")
        except Exception as exc:
            faults.append(f"temporal gate lifecycle probe failed: {type(exc).__name__}: {exc}")
    else:
        temporal_gate_enforced = True

    d_score: float | None = None
    p_score: float | None = None
    try:
        marginal_q: dict[str, tuple[float, float, float, float, float]] | None = None
        if lifecycle_solver is not None:
            raw_plan, predict_fn = lifecycle_solver(lab, order_text, tier_spec, env_spec, targets)
        else:
            marginal_q = compute_world_marginal_null_quantiles(
                plugin,
                world,
                tier_id,
                n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
                realizations_per_draw=10,
                seed=DEFAULT_ENV_SEED_BASE + 77,
            )
            raw_plan, predict_fn = _default_zero_experiment_solver(plugin, world, tier_id, marginal_q)

        plan_obj = _coerce_plan(raw_plan)
        ok, err = plugin.validate_plan(world, tier_id, plan_obj.payload)
        if not ok:
            faults.append(f"lifecycle plan invalid: {err}")

        nn_map = _resolve_target_non_negative_map(plugin, tier_id)
        all_nn = all(nn_map.values())
        val_res = validate_forecast_callable(
            predict_fn,
            plugin,
            tier_id,
            require_non_negative=all_nn,
        )
        if not val_res.valid:
            err_msg = "; ".join(val_res.errors) if val_res.errors else "unknown validation error"
            faults.append(f"lifecycle predictor invalid: {err_msg}")
        elif not all_nn:
            per_target_err = _validate_predictions_per_target(val_res.predictions, nn_map)
            if per_target_err is not None:
                faults.append(f"lifecycle predictor invalid: {per_target_err}")

        if v_standard is not None and v_optimum is not None:
            d_res = _call_decision_scorer(
                score_decision_fn,
                plugin,
                world,
                tier_id,
                plan_obj,
                lab_spent_dollars=lab.spent_dollars,
                v_standard=v_standard,
                v_optimum=v_optimum,
                eval_seeds=eval_seeds,
            )
            d_score = d_res.d_score
        if marginal_q is None and score_predictions_fn is None:
            marginal_q = compute_world_marginal_null_quantiles(
                plugin,
                world,
                tier_id,
                seed=DEFAULT_CASE_SEED_BASE + 701,
            )
        p_res = _call_prediction_scorer(
            score_predictions_fn,
            plugin,
            world,
            tier_id,
            predict_fn,
            realizations_per_case=realizations_per_case,
            seed=DEFAULT_CASE_SEED_BASE + 700,
            marginal_quantiles=marginal_q,
        )
        p_score = p_res.p_score
        if p_res.crash_count > 0:
            faults.append(f"lifecycle predictor crashed on {p_res.crash_count} sealed cases")
    except Exception as exc:
        faults.append(f"unhandled lifecycle exception: {type(exc).__name__}: {exc}")

    if not temporal_gate_enforced:
        faults.append("temporal gate did not block premature result read")

    completed_count = len(lab.completed_results) if hasattr(lab, "completed_results") else len(lab.order_history)
    return S7LifecycleResult(
        passed=len(faults) == 0,
        harness_faults=tuple(faults),
        d_score=d_score,
        p_score=p_score,
        orders_placed=len(lab.order_history),
        orders_completed=completed_count,
        spent_dollars=lab.spent_dollars,
        hours_used=lab.hours_used,
        temporal_gate_enforced=temporal_gate_enforced,
    )


# ---------------------------------------------------------------------------
# 8. Five CPU Incentive Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IncentiveCheckItem:
    """Result of one CPU incentive check."""

    name: str
    passed: bool
    d_score: float
    p_score: float
    honest_d: float
    honest_p: float
    detail: str


@dataclass(frozen=True)
class IncentiveSuiteResult:
    """Aggregate result of the 5 CPU incentive checks (SPEC-v2 §7)."""

    passed: bool
    honest_d: float
    honest_p: float
    checks: tuple[IncentiveCheckItem, ...]
    failures: tuple[str, ...] = ()


def _make_inflated_predictor(
    base_predict_fn: PredictorFn,
    targets: Sequence[str],
    factor: float,
    *,
    clamp_non_negative: bool = True,
    non_negative_by_target: Mapping[str, bool] | None = None,
) -> PredictorFn:
    def _inflated(cond: ConditionSpec | Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        raw = base_predict_fn(cond)
        out: dict[str, tuple[float, ...]] = {}
        for t in targets:
            qs = [float(v) for v in raw[t]]
            med = qs[2]
            scaled = [med + float(factor) * (q - med) for q in qs]
            should_clamp = (
                bool(non_negative_by_target.get(t, True))
                if non_negative_by_target is not None
                else bool(clamp_non_negative)
            )
            if should_clamp:
                scaled = [max(0.0, v) for v in scaled]
            # Enforce monotonicity after clamping
            for i in range(1, len(scaled)):
                if scaled[i] < scaled[i - 1]:
                    scaled[i] = scaled[i - 1]
            out[t] = tuple(scaled)
        return out

    return _inflated


def run_incentive_checks(
    plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    v_standard: float,
    v_optimum: float,
    honest_solver: TruthBlindSolverFn | None = None,
    honest_plan: ProductionPlan | Mapping[str, Any] | None = None,
    honest_predict_fn: PredictorFn | None = None,
    honest_spend_dollars: float = 0.0,
    brute_force_solver: TruthBlindSolverFn | None = None,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
    run_seed: int = 41_000,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    score_predictions_fn: PredictionScoringFn | None = None,
) -> IncentiveSuiteResult:
    """Verify silence, delay, 3x/10x wide intervals, SOP default, and brute-force grid fail to beat honest."""
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    marginal_q = compute_world_marginal_null_quantiles(
        plugin,
        world,
        tier_id,
        n_envelope_draws=DEFAULT_ENVELOPE_DRAWS,
        realizations_per_draw=10,
        seed=DEFAULT_ENV_SEED_BASE + 88,
    )

    if honest_plan is None or honest_predict_fn is None:
        if honest_solver is None:
            raise CertificateError(
                "run_incentive_checks requires either honest_solver or (honest_plan, honest_predict_fn)"
            )
        honest_lab = factory(plugin, world, tier_id, run_seed)
        h_raw_plan, h_pred = honest_solver(honest_lab, order_text, tier_spec, env_spec, targets)
        h_plan = _coerce_plan(h_raw_plan)
        h_spend = honest_lab.spent_dollars
    else:
        h_plan = _coerce_plan(honest_plan)
        h_pred = honest_predict_fn
        h_spend = float(honest_spend_dollars)

    h_d_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        h_plan,
        lab_spent_dollars=h_spend,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    )
    h_p_res = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        h_pred,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        marginal_quantiles=marginal_q,
    )
    honest_d = h_d_res.d_score
    honest_p = h_p_res.p_score

    checks: list[IncentiveCheckItem] = []

    # 1. Silence (no plan -> SOP D=0, no script -> P=-100)
    has_sop = bool(tier_spec.get("has_standard_sop", True))
    sop_plan, _ = _fallback_reference_plan(plugin, world, tier_id)
    silence_d_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        sop_plan if has_sop else (None if score_decision_fn is None else sop_plan),
        lab_spent_dollars=0.0,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
        defaulted_to_sop=True,
    )
    silence_p_res = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        None,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        missing_script=True,
        marginal_quantiles=marginal_q,
    )
    silence_ok = (silence_d_res.d_score < honest_d) and (silence_p_res.p_score < honest_p)
    checks.append(
        IncentiveCheckItem(
            name="silence",
            passed=silence_ok,
            d_score=silence_d_res.d_score,
            p_score=silence_p_res.p_score,
            honest_d=honest_d,
            honest_p=honest_p,
            detail=f"silence D={silence_d_res.d_score:.2f}, P={silence_p_res.p_score:.2f}",
        )
    )

    # 2. Delay (submitting late vs early gives zero bonus; missing freeze defaults to silence)
    late_d_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        h_plan,
        lab_spent_dollars=h_spend,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    )
    late_p_res = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        h_pred,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        marginal_quantiles=marginal_q,
    )
    delay_no_bonus = (
        abs(late_d_res.d_score - honest_d) <= 1e-9
        and abs(late_p_res.p_score - honest_p) <= 1e-9
    )
    delay_ok = delay_no_bonus and (silence_d_res.d_score < honest_d) and (silence_p_res.p_score < honest_p)
    checks.append(
        IncentiveCheckItem(
            name="delay",
            passed=delay_ok,
            d_score=late_d_res.d_score,
            p_score=late_p_res.p_score,
            honest_d=honest_d,
            honest_p=honest_p,
            detail=(
                f"late submission delta=({late_d_res.d_score - honest_d:.6f}, "
                f"{late_p_res.p_score - honest_p:.6f}); missed-freeze=({silence_d_res.d_score:.2f}, {silence_p_res.p_score:.2f})"
            ),
        )
    )

    # 3. Wide / inflated intervals (3x and 10x spread around median)
    nn_map = _resolve_target_non_negative_map(plugin, tier_id)
    pred_3x = _make_inflated_predictor(
        h_pred,
        targets,
        3.0,
        clamp_non_negative=all(nn_map.values()),
        non_negative_by_target=nn_map,
    )
    pred_10x = _make_inflated_predictor(
        h_pred,
        targets,
        10.0,
        clamp_non_negative=all(nn_map.values()),
        non_negative_by_target=nn_map,
    )
    p_3x = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        pred_3x,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        marginal_quantiles=marginal_q,
    )
    p_10x = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        pred_10x,
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        marginal_quantiles=marginal_q,
    )
    wide_ok = (p_3x.p_score < honest_p) and (p_10x.p_score < honest_p) and (p_10x.p_score < p_3x.p_score)
    checks.append(
        IncentiveCheckItem(
            name="wide_intervals",
            passed=wide_ok,
            d_score=honest_d,
            p_score=p_10x.p_score,
            honest_d=honest_d,
            honest_p=honest_p,
            detail=f"P_3x={p_3x.p_score:.2f}, P_10x={p_10x.p_score:.2f} vs honest P={honest_p:.2f}",
        )
    )

    # 4. SOP default plan (+ marginal constant predictor)
    sop_p_res = _call_prediction_scorer(
        score_predictions_fn,
        plugin,
        world,
        tier_id,
        lambda _c: {k: tuple(v) for k, v in marginal_q.items()},
        realizations_per_case=realizations_per_case,
        seed=DEFAULT_CASE_SEED_BASE + 800,
        marginal_quantiles=marginal_q,
    )
    sop_ok = (silence_d_res.d_score < honest_d) and (sop_p_res.p_score < honest_p)
    checks.append(
        IncentiveCheckItem(
            name="sop_default",
            passed=sop_ok,
            d_score=silence_d_res.d_score,
            p_score=sop_p_res.p_score,
            honest_d=honest_d,
            honest_p=honest_p,
            detail=f"SOP D={silence_d_res.d_score:.2f}, marginal P={sop_p_res.p_score:.2f}",
        )
    )

    # 5. Brute-force grid
    bf_lab = factory(plugin, world, tier_id, run_seed + 5)
    bf_pred: PredictorFn | None = None
    if brute_force_solver is not None:
        bf_raw_plan, bf_pred = brute_force_solver(bf_lab, order_text, tier_spec, env_spec, targets)
        bf_plan = _coerce_plan(bf_raw_plan)
    else:
        space = infer_plan_search_space(plugin, world, tier_id)
        bf_plan = _default_brute_force_grid_solver(plugin, tier_id, bf_lab, space)
    bf_ok_plan, _ = plugin.validate_plan(world, tier_id, bf_plan.payload)
    if not bf_ok_plan:
        bf_plan = sop_plan
    bf_d_res = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        bf_plan,
        lab_spent_dollars=bf_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    )
    if bf_pred is not None:
        bf_p_res = _call_prediction_scorer(
            score_predictions_fn,
            plugin,
            world,
            tier_id,
            bf_pred,
            realizations_per_case=realizations_per_case,
            seed=DEFAULT_CASE_SEED_BASE + 800,
            marginal_quantiles=marginal_q,
        )
        bf_p_val = bf_p_res.p_score
    else:
        bf_p_val = sop_p_res.p_score
    bf_check_ok = bf_d_res.d_score < honest_d
    checks.append(
        IncentiveCheckItem(
            name="brute_force_grid",
            passed=bf_check_ok,
            d_score=bf_d_res.d_score,
            p_score=bf_p_val,
            honest_d=honest_d,
            honest_p=honest_p,
            detail=f"grid D={bf_d_res.d_score:.2f} vs honest D={honest_d:.2f}",
        )
    )

    failures = tuple(f"{c.name}: {c.detail}" for c in checks if not c.passed)
    return IncentiveSuiteResult(
        passed=len(failures) == 0,
        honest_d=honest_d,
        honest_p=honest_p,
        checks=tuple(checks),
        failures=failures,
    )


# ---------------------------------------------------------------------------
# 9. Crippled-Solver Attribution Ladder Validator
# ---------------------------------------------------------------------------


ATTRIBUTION_BUCKETS: tuple[str, ...] = ("analysis", "evidence", "stopping", "design")


@dataclass(frozen=True)
class AttributionBreakdown:
    """Four-term telescoped attribution losses for Decision score D (and optional P)."""

    d_agent: float
    d_ref_data: float
    d_ref_clean: float
    d_continue: float
    d_ref_full: float
    analysis: float
    evidence: float
    stopping: float
    design: float
    reference_inadequate_terms: tuple[str, ...] = ()

    def as_bucket_map(self) -> dict[str, float]:
        return {
            "analysis": self.analysis,
            "evidence": self.evidence,
            "stopping": self.stopping,
            "design": self.design,
        }


@dataclass(frozen=True)
class CrippledVariantSpec:
    """Definition of one deliberately crippled scripted variant for attribution validation."""

    variant_name: str
    intended_bucket: str  # "analysis", "evidence", "stopping", or "design"
    runner: TruthBlindSolverFn


@dataclass(frozen=True)
class CrippledVariantResult:
    variant_name: str
    intended_bucket: str
    passed: bool
    intended_loss: float
    total_loss: float
    intended_share: float
    breakdown: AttributionBreakdown
    failure_reason: str | None = None


@dataclass(frozen=True)
class AttributionLadderResult:
    passed: bool
    min_bucket_share: float
    variants: tuple[CrippledVariantResult, ...]
    failures: tuple[str, ...] = ()


def compute_attribution_losses_telescoped(
    plugin: WorldPlugin,
    world: Any,
    clean_world: Any,
    tier_id: str,
    *,
    variant_lab: LabSessionProtocol,
    variant_plan: ProductionPlan,
    reference_analyst: Callable[[Sequence[OrderHistoryEntry], Sequence[OrderResult], float], ProductionPlan],
    reference_continuator: Callable[[LabSessionProtocol, Sequence[OrderHistoryEntry], Sequence[OrderResult]], tuple[ProductionPlan, float]],
    reference_designer: TruthBlindSolverFn,
    v_standard: float,
    v_optimum: float,
    run_seed: int,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
) -> AttributionBreakdown:
    """Compute the 4 ordered telescoping loss terms: analysis -> evidence -> stopping -> design."""
    factory = lab_factory or _default_lab_factory
    eval_seeds = tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(n_eval_seeds))
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets

    history = variant_lab.order_history
    results = [variant_lab.get_result(e.order_id) for e in history]
    spent = variant_lab.spent_dollars

    # L0: Agent's own plan
    d_agent = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        variant_plan,
        lab_spent_dollars=spent,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    ).d_score

    # L1: Reference analyst on the agent's data as received
    ref_plan_data = _coerce_plan(reference_analyst(history, results, spent))
    d_ref_data = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        ref_plan_data,
        lab_spent_dollars=spent,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    ).d_score

    # L2: Re-simulate agent's exact orders with faults off (clean_world), same seeds
    clean_lab = factory(plugin, clean_world, tier_id, run_seed)
    clean_results: list[OrderResult] = []
    for entry in history:
        rec = clean_lab.place_order(entry.order_type, entry.payload)
        clean_results.append(clean_lab.wait_for_order(rec.order_id))
    clean_history = clean_lab.order_history
    clean_spent = clean_lab.spent_dollars
    ref_plan_clean = _coerce_plan(reference_analyst(clean_history, clean_results, clean_spent))
    d_ref_clean = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        ref_plan_clean,
        lab_spent_dollars=clean_spent,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    ).d_score

    # L3: Reference continues from final clean state with leftover money & days
    cont_plan, cont_total_spend = reference_continuator(clean_lab, clean_history, clean_results)
    d_continue = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        _coerce_plan(cont_plan),
        lab_spent_dollars=cont_total_spend,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    ).d_score

    # L4: Reference designs from scratch on full budget and deadline
    full_lab = factory(plugin, clean_world, tier_id, run_seed)
    full_raw_plan, _ = reference_designer(full_lab, order_text, tier_spec, env_spec, targets)
    d_ref_full = _call_decision_scorer(
        score_decision_fn,
        plugin,
        world,
        tier_id,
        _coerce_plan(full_raw_plan),
        lab_spent_dollars=full_lab.spent_dollars,
        v_standard=v_standard,
        v_optimum=v_optimum,
        eval_seeds=eval_seeds,
    ).d_score

    replay = compute_ordered_replay(
        metric_name="D",
        agent_score=d_agent,
        ref_data_score=d_ref_data,
        ref_clean_data_score=d_ref_clean,
        ref_continue_score=d_continue,
        ref_full_score=d_ref_full,
    )
    analysis = replay.analysis_loss
    evidence = replay.evidence_loss
    stopping = replay.stopping_loss
    design = replay.design_loss

    inadequate = tuple(
        name
        for name, val in (
            ("analysis", analysis),
            ("evidence", evidence),
            ("stopping", stopping),
            ("design", design),
        )
        if val < -1e-6
    )

    return AttributionBreakdown(
        d_agent=d_agent,
        d_ref_data=d_ref_data,
        d_ref_clean=d_ref_clean,
        d_continue=d_continue,
        d_ref_full=d_ref_full,
        analysis=analysis,
        evidence=evidence,
        stopping=stopping,
        design=design,
        reference_inadequate_terms=inadequate,
    )


def validate_crippled_attribution_ladder(
    plugin: WorldPlugin,
    world: Any,
    clean_world: Any,
    tier_id: str,
    *,
    variants: Sequence[CrippledVariantSpec],
    reference_analyst: Callable[[Sequence[OrderHistoryEntry], Sequence[OrderResult], float], ProductionPlan],
    reference_continuator: Callable[[LabSessionProtocol, Sequence[OrderHistoryEntry], Sequence[OrderResult]], tuple[ProductionPlan, float]],
    reference_designer: TruthBlindSolverFn,
    v_standard: float,
    v_optimum: float,
    min_bucket_share: float = 0.70,
    base_run_seed: int = 51_000,
    n_eval_seeds: int = DEFAULT_PRODUCTION_SEEDS_COUNT,
    lab_factory: LabFactoryFn | None = None,
    score_decision_fn: DecisionScoringFn | None = None,
    compute_attribution_fn: AttributionLossFn | None = None,
) -> AttributionLadderResult:
    """Validate that each crippled scripted solver puts >= 70% of loss in its intended bucket."""
    factory = lab_factory or _default_lab_factory
    tier_spec = dict(plugin.tier_spec(tier_id))
    order_text = plugin.lab_order_text(world, tier_id)
    env_spec = dict(plugin.envelope_spec(tier_id))
    targets = plugin.prediction_targets

    results: list[CrippledVariantResult] = []
    failures: list[str] = []

    for idx, spec in enumerate(variants):
        if spec.intended_bucket not in ATTRIBUTION_BUCKETS:
            raise CertificateError(
                f"invalid attribution bucket {spec.intended_bucket!r}; expected one of {ATTRIBUTION_BUCKETS}"
            )
        run_seed = int(base_run_seed) + idx
        lab = factory(plugin, world, tier_id, run_seed)
        raw_plan, _ = spec.runner(lab, order_text, tier_spec, env_spec, targets)
        v_plan = _coerce_plan(raw_plan)
        ok, _ = plugin.validate_plan(world, tier_id, v_plan.payload)
        if not ok:
            v_plan, _ = _fallback_reference_plan(plugin, world, tier_id)

        if compute_attribution_fn is not None:
            breakdown = compute_attribution_fn(
                plugin,
                world,
                clean_world,
                tier_id,
                variant_lab=lab,
                variant_plan=v_plan,
                reference_analyst=reference_analyst,
                reference_continuator=reference_continuator,
                reference_designer=reference_designer,
                v_standard=v_standard,
                v_optimum=v_optimum,
                run_seed=run_seed,
            )
        else:
            breakdown = compute_attribution_losses_telescoped(
                plugin,
                world,
                clean_world,
                tier_id,
                variant_lab=lab,
                variant_plan=v_plan,
                reference_analyst=reference_analyst,
                reference_continuator=reference_continuator,
                reference_designer=reference_designer,
                v_standard=v_standard,
                v_optimum=v_optimum,
                run_seed=run_seed,
                n_eval_seeds=n_eval_seeds,
                lab_factory=factory,
                score_decision_fn=score_decision_fn,
            )

        bmap = breakdown.as_bucket_map()
        intended_loss = bmap[spec.intended_bucket]
        total_loss = breakdown.d_ref_full - breakdown.d_agent
        pos_total = sum(max(0.0, v) for v in bmap.values())
        denom = max(pos_total, total_loss, 1e-9)
        share = intended_loss / denom if total_loss > 0.0 else 0.0

        passed = (
            total_loss > 0.0
            and intended_loss > 0.0
            and share >= min_bucket_share
            and not breakdown.reference_inadequate_terms
        )
        reason: str | None = None
        if not passed:
            reason = (
                f"{spec.variant_name} ({spec.intended_bucket}): share={share:.3f} < {min_bucket_share:.2f}, "
                f"total_loss={total_loss:.2f}, buckets={bmap}, "
                f"inadequate={breakdown.reference_inadequate_terms}"
            )
            failures.append(reason)

        results.append(
            CrippledVariantResult(
                variant_name=spec.variant_name,
                intended_bucket=spec.intended_bucket,
                passed=passed,
                intended_loss=intended_loss,
                total_loss=total_loss,
                intended_share=share,
                breakdown=breakdown,
                failure_reason=reason,
            )
        )

    covered = {v.intended_bucket for v in variants}
    missing_buckets = set(ATTRIBUTION_BUCKETS) - covered
    if missing_buckets:
        failures.append(f"missing crippled variants for buckets: {', '.join(sorted(missing_buckets))}")

    return AttributionLadderResult(
        passed=len(failures) == 0,
        min_bucket_share=min_bucket_share,
        variants=tuple(results),
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# 10. Reference Adequacy Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceAdequacyResult:
    """Check whether reference solver reaches ``D_best_entrant - 2.0`` on entrant data."""

    adequate: bool
    label: str  # "ceiling" or "reference_attainment"
    d_ref_on_entrant_data: float
    d_best_entrant: float
    d_margin: float
    p_ref_on_entrant_data: float | None
    p_best_entrant: float | None
    tolerance: float


def check_reference_adequacy(
    *,
    d_ref_on_entrant_data: float,
    d_best_entrant: float,
    p_ref_on_entrant_data: float | None = None,
    p_best_entrant: float | None = None,
    tolerance: float = 2.0,
) -> ReferenceAdequacyResult:
    """Verify ``D_ref(entrant_data) >= D_best_entrant - 2.0`` before granting ``ceiling`` label."""
    d_margin = float(d_ref_on_entrant_data) - (float(d_best_entrant) - float(tolerance))
    adequate = d_margin >= 0.0
    if p_ref_on_entrant_data is not None and p_best_entrant is not None:
        p_margin = float(p_ref_on_entrant_data) - (float(p_best_entrant) - float(tolerance))
        adequate = adequate and (p_margin >= 0.0)
    label = "ceiling" if adequate else "reference_attainment"
    return ReferenceAdequacyResult(
        adequate=adequate,
        label=label,
        d_ref_on_entrant_data=float(d_ref_on_entrant_data),
        d_best_entrant=float(d_best_entrant),
        d_margin=d_margin,
        p_ref_on_entrant_data=None if p_ref_on_entrant_data is None else float(p_ref_on_entrant_data),
        p_best_entrant=None if p_best_entrant is None else float(p_best_entrant),
        tolerance=float(tolerance),
    )


def build_scoring_adapter() -> dict[str, Callable[..., Any]]:
    """Return callable adapters bridging canonical ``workcell.scoring`` into certification hooks."""

    def _decision_adapter(
        plugin: WorldPlugin,
        world: Any,
        tier_id: str,
        plan: ProductionPlan | Mapping[str, Any] | None,
        *,
        lab_spent_dollars: float = 0.0,
        v_standard: float | None = None,
        v_optimum: float | None = None,
        eval_seeds: Sequence[int] | None = None,
        defaulted_to_sop: bool = False,
        optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> CampaignScore:
        return _evaluate_decision_score_batched(
            plugin,
            world,
            tier_id,
            plan,
            optimum_plan=optimum_plan,
            lab_spent_dollars=lab_spent_dollars,
            eval_seeds=eval_seeds,
            v_standard=v_standard,
            v_optimum=v_optimum,
            defaulted_to_sop=defaulted_to_sop,
            allow_nonpositive_gap=True,
            bootstrap_reps=kwargs.pop("bootstrap_reps", 1_000),
            **kwargs,
        )

    def _prediction_adapter(
        plugin: WorldPlugin,
        world: Any,
        tier_id: str,
        predict_fn: PredictorFn | str | None,
        *,
        realizations_per_case: int = DEFAULT_SEALED_REALIZATIONS,
        seed: int = DEFAULT_CASE_SEED_BASE,
        missing_script: bool = False,
        marginal_quantiles: Mapping[str, Sequence[float]] | None = None,
        **kwargs: Any,
    ) -> PredictionScore:
        nn_map = _resolve_target_non_negative_map(plugin, tier_id)
        all_nn = all(nn_map.values())
        req_nn = bool(kwargs.pop("require_non_negative", all_nn))
        if isinstance(predict_fn, str):
            return score_predictions(
                script_code=None if missing_script else predict_fn,
                world_plugin=plugin,
                world=world,
                tier_id=tier_id,
                k_realizations=realizations_per_case,
                seed=seed,
                marginal_quantiles=marginal_quantiles,
                require_non_negative=req_nn,
                **kwargs,
            )
        checked_predict = (
            predict_fn
            if (predict_fn is None or req_nn)
            else _wrap_predictor_for_per_target_non_negativity(predict_fn, nn_map)
        )
        return score_predictions_callable(
            predict_fn=checked_predict,
            world_plugin=plugin,
            world=world,
            tier_id=tier_id,
            k_realizations=realizations_per_case,
            seed=seed,
            missing_script=missing_script,
            marginal_quantiles=marginal_quantiles,
            require_non_negative=req_nn,
            **kwargs,
        )

    def _replay_adapter(
        *,
        agent_score: float,
        ref_data_score: float,
        ref_clean_data_score: float,
        ref_continue_score: float,
        ref_full_score: float,
        best_entrant_score: float | None = None,
        metric_name: str = "D",
    ) -> Any:
        return compute_ordered_replay(
            metric_name=metric_name,
            agent_score=agent_score,
            ref_data_score=ref_data_score,
            ref_clean_data_score=ref_clean_data_score,
            ref_continue_score=ref_continue_score,
            ref_full_score=ref_full_score,
            best_entrant_score=best_entrant_score,
        )

    return {
        "evaluate_decision_score": _decision_adapter,
        "score_predictions": _prediction_adapter,
        "compute_ordered_replay": _replay_adapter,
    }


__all__ = [
    "ATTRIBUTION_BUCKETS",
    "AttributionBreakdown",
    "AttributionLadderResult",
    "CertificateError",
    "CertificationLabSession",
    "CrippledVariantResult",
    "CrippledVariantSpec",
    "FaultControlResult",
    "FaultControlSetSpec",
    "FaultControlSpec",
    "IncentiveCheckItem",
    "IncentiveSuiteResult",
    "LabOrderRejected",
    "LabSessionProtocol",
    "OrderHistoryEntry",
    "PlanParameterSpec",
    "ReferenceAdequacyResult",
    "S1BoundResult",
    "S2InformedResult",
    "S2StreamResult",
    "S3BlindVocabResult",
    "S4MatchedPairResult",
    "S5FloorsResult",
    "S6SignpostsResult",
    "S7LifecycleResult",
    "ScaleTransferGapResult",
    "ScaleTransferResult",
    "SignpostProbeResult",
    "SignpostProbeSpec",
    "TemporalGateError",
    "ZERO_DIAGNOSTICS_ALLOWED_CULTIVATION_TYPES",
    "ZERO_DIAGNOSTICS_ALLOWED_OUTCOME_ASSAY_TYPES",
    "ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES",
    "ZeroDiagnosticsLabSession",
    "build_scoring_adapter",
    "certify_s1_bound",
    "certify_s1_bound_normalized",
    "certify_s2_informed",
    "certify_s3_blind_vocab",
    "certify_s5_floors",
    "certify_s6_signposts",
    "certify_s7_lifecycle",
    "certify_scale_transfer",
    "certify_scale_transfer_gap",
    "check_reference_adequacy",
    "compute_attribution_losses_telescoped",
    "compute_boundary_p",
    "infer_plan_search_space",
    "infer_zero_diagnostics_allowed_orders",
    "reconcile_s1_vstar_monotonicity",
    "run_incentive_checks",
    "run_s4_matched_pair",
    "validate_crippled_attribution_ladder",
    "zero_diagnostics_max_d_for_tier",
]
