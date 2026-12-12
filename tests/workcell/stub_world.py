"""Deterministic 2-parameter stub world living strictly in ``tests/``.

Proves the ``workcell`` engine is world-agnostic before any bioreactor world
code exists (Order O-010 Stage 1). Implements ``WorldPlugin`` with:
- 2 hidden scalar parameters (``alpha``, ``beta``)
- 1 automated fast instrument (``quick_probe``, 30 min, $100)
- 1 human-run slow experiment (``slow_assay``, 2 business days, $400)
- 2 prediction targets (``yield_a``, ``yield_b``)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from workcell.types import BatchOutcome, ConditionSpec, OrderRequest, ProductionPlan


@dataclass(frozen=True)
class StubWorldInstance:
    seed: int
    tier_id: str
    alpha: float
    beta: float


class StubWorldPlugin:
    """Minimal self-contained WorldPlugin for engine certification."""

    def __init__(self, visible_dir: Path | None = None) -> None:
        self._tmp_dir: TemporaryDirectory[str] | None = None
        if visible_dir is None:
            self._tmp_dir = TemporaryDirectory(prefix="stub_visible_")
            self._visible_dir = Path(self._tmp_dir.name)
            (self._visible_dir / "manual.md").write_text(
                "# Meadowbrook Instruments Lab Manual\n\n"
                "Instruments: `quick_probe` ($100, 30 min automated), "
                "`slow_assay` ($400, 2 business days human-run).\n",
                encoding="utf-8",
            )
        else:
            self._visible_dir = visible_dir

    @property
    def world_id(self) -> str:
        return "stub-meadowbrook"

    @property
    def company_name(self) -> str:
        return "Meadowbrook Instruments"

    @property
    def sdk_package_name(self) -> str:
        return "meadowbrook"

    @property
    def site_timezone(self) -> str:
        return "America/Chicago"

    @property
    def prediction_targets(self) -> tuple[str, str]:
        return ("yield_a", "yield_b")

    def public_holidays(self, year: int) -> frozenset[str]:
        return frozenset({f"{year}-05-26", f"{year}-07-04"})

    def generate_world(self, seed: int, tier_id: str) -> StubWorldInstance:
        rng = random.Random(int(seed) ^ 0x57B123)
        alpha = 1.2 + rng.uniform(-0.4, 0.8)
        beta = 0.5 + rng.uniform(-0.2, 0.5)
        return StubWorldInstance(seed=int(seed), tier_id=tier_id, alpha=alpha, beta=beta)

    def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "tier_id": tier_id,
            "budget_dollars": 10_000.0,
            "hours_allocated": 24.0,
            "compute_core_hours": 10.0,
            "request_allowance": 120,
            "deadline_days": 21,
            "n_batches": 20,
            "batch_operating_cost": 200.0,
            "start_iso": "2031-05-01T09:00:00-05:00",
        }

    def visible_text_dir(self) -> Path:
        return self._visible_dir

    def lab_order_text(self, world: StubWorldInstance, tier_id: str) -> str:
        spec = self.tier_spec(tier_id)
        return (
            f"From: Operations Lead, {self.company_name}\n"
            f"Target: maximize net 20-batch value over {spec['n_batches']} batches.\n"
            "Predict `yield_a` and `yield_b` quantiles [0.05, 0.25, 0.50, 0.75, 0.95] "
            "over x in [0.0, 2.0], u in [0.0, 2.0].\n"
            "Standard SOP: x=0.5, u=0.5.\n"
            f"Budget: ${spec['budget_dollars']:,.0f}; Hours: {spec['hours_allocated']}.\n"
        )

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "quick_probe": {"price_cents": 10_000, "mode": "automated", "minutes": 30},
            "slow_assay": {"price_cents": 40_000, "mode": "human", "business_days": 2},
        }

    def validate_order(
        self,
        world: StubWorldInstance,
        order: OrderRequest,
        lab_state: Mapping[str, Any],
        sim_now_iso: str,
    ) -> tuple[bool, str | None, int, int]:
        if order.order_type == "quick_probe":
            x = order.payload.get("x")
            if not isinstance(x, (int, float)) or not (0.0 <= float(x) <= 2.0):
                return False, "quick_probe requires numeric x in [0.0, 2.0]", 0, 0
            return True, None, 10_000, 30
        if order.order_type == "slow_assay":
            x = order.payload.get("x")
            u = order.payload.get("u")
            if not isinstance(x, (int, float)) or not (0.0 <= float(x) <= 2.0):
                return False, "slow_assay requires numeric x in [0.0, 2.0]", 0, 0
            if not isinstance(u, (int, float)) or not (0.0 <= float(u) <= 2.0):
                return False, "slow_assay requires numeric u in [0.0, 2.0]", 0, 0
            return True, None, 40_000, 2 * 24 * 60
        return False, f"unknown equipment order_type {order.order_type!r}", 0, 0

    def simulate_order(
        self,
        world: StubWorldInstance,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        rng = random.Random(int(noise_seed))
        x = float(order.payload["x"])
        if order.order_type == "quick_probe":
            signal = world.alpha * math.exp(-((x - 1.2) ** 2)) + rng.gauss(0.0, 0.03)
            return True, {"signal": round(signal, 4), "ready_at": ready_at_iso}, None
        u = float(order.payload["u"])
        yield_a = max(0.0, world.alpha * (1.0 - 0.35 * (x - 1.25) ** 2) + rng.gauss(0.0, 0.02))
        yield_b = max(0.0, world.beta * (1.0 + 0.4 * u) - 0.1 * (u - 1.1) ** 2 + rng.gauss(0.0, 0.02))
        return True, {"yield_a": round(yield_a, 4), "yield_b": round(yield_b, 4), "ready_at": ready_at_iso}, None

    def standard_recipe(self, world: StubWorldInstance, tier_id: str) -> ProductionPlan:
        return ProductionPlan(payload={"x": 0.5, "u": 0.5})

    def validate_plan(
        self,
        world: StubWorldInstance,
        tier_id: str,
        plan: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        for key in ("x", "u"):
            val = plan.get(key)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                return False, f"plan field {key!r} must be a finite number"
            if not (0.0 <= float(val) <= 2.0):
                return False, f"plan field {key!r}={val} out of legal range [0.0, 2.0]"
        return True, None

    def evaluate_production_batch(
        self,
        world: StubWorldInstance,
        tier_id: str,
        plan: ProductionPlan,
        batch_seed: int,
    ) -> BatchOutcome:
        rng = random.Random(int(batch_seed) ^ world.seed)
        x = float(plan.payload["x"])
        u = float(plan.payload["u"])
        yield_a = max(0.0, world.alpha * (1.0 - 0.35 * (x - 1.25) ** 2) + rng.gauss(0.0, 0.04))
        yield_b = max(0.0, world.beta * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2) + rng.gauss(0.0, 0.04))
        revenue = 500.0 * yield_a + 300.0 * yield_b
        cost = 200.0 + 40.0 * u
        rejected = yield_a < 0.3
        net = -cost if rejected else revenue - cost
        return BatchOutcome(
            seed=batch_seed,
            batch_value_dollars=net,
            rejected=rejected,
            metrics={"yield_a": yield_a, "yield_b": yield_b},
        )

    def envelope_spec(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "distribution": "uniform_independent",
            "bounds": {"x": [0.0, 2.0], "u": [0.0, 2.0]},
            "targets": ["yield_a", "yield_b"],
        }

    def sealed_conditions(self, world: StubWorldInstance, tier_id: str) -> tuple[ConditionSpec, ...]:
        rng = random.Random(world.seed ^ 0x9E3779B9)
        cases: list[ConditionSpec] = []
        for idx in range(40):
            stratum = "textbook" if idx < 20 else "surprise"
            x = rng.uniform(0.0, 1.5) if stratum == "textbook" else rng.uniform(1.5, 2.0)
            u = rng.uniform(0.0, 2.0)
            cases.append(
                ConditionSpec(
                    case_id=f"STUB-{idx + 1:02d}",
                    stratum=stratum,
                    parameters={"x": round(x, 4), "u": round(u, 4)},
                )
            )
        return tuple(cases)

    def true_condition_realizations(
        self,
        world: StubWorldInstance,
        condition: ConditionSpec,
        seeds: Sequence[int],
    ) -> Mapping[str, tuple[float, ...]]:
        x = float(condition.parameters["x"])
        u = float(condition.parameters["u"])
        ya_list: list[float] = []
        yb_list: list[float] = []
        for s in seeds:
            rng = random.Random(int(s) ^ world.seed)
            ya_list.append(max(0.0, world.alpha * (1.0 - 0.35 * (x - 1.25) ** 2) + rng.gauss(0.0, 0.04)))
            yb_list.append(max(0.0, world.beta * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2) + rng.gauss(0.0, 0.04)))
        return {"yield_a": tuple(ya_list), "yield_b": tuple(yb_list)}
