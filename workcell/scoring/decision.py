"""Campaign Decision score ``D``, CRN production evaluation, and seed aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
import random
from statistics import fmean, stdev
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from organon.seeds import derive_seeds

from ..types import BatchOutcome, CampaignScore, ProductionPlan
from ..world_api import WorldPlugin


DEFAULT_PRODUCTION_SEEDS_K = 2_000


@dataclass(frozen=True)
class SeedSpread:
    """One metric observed across seeds."""

    count: int
    mean: float
    stdev: float
    minimum: float
    maximum: float
    spread: float
    by_seed: dict[int, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
            "spread": self.spread,
            "by_seed": {str(seed): value for seed, value in sorted(self.by_seed.items())},
        }

    def format(self) -> str:
        def display(value: float) -> str:
            return format(Decimal(value), ".6E") if abs(value) > 1e100 else format(value, ".6f")

        return (
            f"{display(self.mean)} \u00b1 {display(self.stdev)} "
            f"[{display(self.minimum)}, {display(self.maximum)}] n={self.count}"
        )


def summarize(values: Mapping[int, float]) -> SeedSpread:
    """Summarize one seed-keyed metric with sample standard deviation."""
    if not values:
        raise ValueError("at least one seed value is required")
    materialized = {
        int(seed): value if isinstance(value, int) else float(value)
        for seed, value in values.items()
    }
    observations = list(materialized.values())
    if any(abs(value) > 1e280 for value in observations):
        wide = [Decimal(value) for value in observations]
        center = sum(wide) / len(wide)
        mean = float(center)
        deviation = float(stdev(wide)) if len(wide) > 1 else 0.0
        width = float(max(wide) - min(wide))
    else:
        mean = fmean(observations)
        deviation = stdev(observations) if len(observations) > 1 else 0.0
        width = max(observations) - min(observations)
    return SeedSpread(
        count=len(observations),
        mean=mean,
        stdev=deviation,
        minimum=min(observations),
        maximum=max(observations),
        spread=width,
        by_seed=materialized,
    )


def intact_fraction_quality_factor(intact_fraction: float) -> float:
    """Compute graded quality multiplier for intact product fraction (SPEC-v2 §7).

    - ``>= 0.80`` -> ``1.0``
    - ``0.60 .. 0.80`` -> linear ramp ``0.0 .. 1.0``
    - ``< 0.60`` -> ``0.0`` (rejected)
    """
    frac = float(intact_fraction)
    if not math.isfinite(frac):
        raise ValueError("intact_fraction must be finite")
    if frac >= 0.80:
        return 1.0
    if frac >= 0.60:
        return (frac - 0.60) / 0.20
    return 0.0


def graded_batch_value(
    *,
    intact_titer_g_l: float,
    intact_fraction: float,
    batch_volume_l: float,
    price_per_gram: float,
    operating_cost_dollars: float,
    min_titer_g_l: float = 0.5,
) -> tuple[float, bool]:
    """Compute net batch value ($) and rejection flag under the graded price rule.

    Batches below ``0.60`` intact fraction or below ``min_titer_g_l`` are rejected
    and earn ``$0`` revenue, while ``operating_cost_dollars`` is charged either way.
    """
    titer = float(intact_titer_g_l)
    frac = float(intact_fraction)
    vol = float(batch_volume_l)
    price = float(price_per_gram)
    op_cost = float(operating_cost_dollars)
    min_titer = float(min_titer_g_l)
    for name, val in (
        ("intact_titer_g_l", titer),
        ("intact_fraction", frac),
        ("batch_volume_l", vol),
        ("price_per_gram", price),
        ("operating_cost_dollars", op_cost),
        ("min_titer_g_l", min_titer),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")

    rejected = frac < 0.60 or titer < min_titer
    if rejected:
        return -op_cost, True

    quality = intact_fraction_quality_factor(frac)
    intact_grams = max(0.0, titer) * max(0.0, vol)
    revenue = price * intact_grams * quality
    return revenue - op_cost, False


def derive_production_seeds(
    base_seed: int = 100_000,
    k: int = DEFAULT_PRODUCTION_SEEDS_K,
) -> tuple[int, ...]:
    """Return ``k`` deterministic consecutive common-random-numbers (CRN) batch seeds."""
    return derive_seeds(int(base_seed), int(k))


def _coerce_plan(plan: ProductionPlan | Mapping[str, Any]) -> ProductionPlan:
    if isinstance(plan, ProductionPlan):
        return plan
    if isinstance(plan, Mapping):
        return ProductionPlan(payload=dict(plan))
    raise TypeError(f"plan must be ProductionPlan or Mapping, got {type(plan).__name__}")


def _evaluate_plan_outcomes(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan,
    batch_seeds: Sequence[int],
) -> tuple[BatchOutcome, ...]:
    return tuple(
        world_plugin.evaluate_production_batch(world, tier_id, plan, int(seed))
        for seed in batch_seeds
    )


def _bootstrap_d_se(
    plan_vals: np.ndarray,
    std_vals: np.ndarray,
    opt_vals: np.ndarray | None = None,
    *,
    v_optimum: float | None = None,
    n_batches: int,
    lab_spent_dollars: float,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> float:
    """Paired bootstrap SE across plan and SOP batch values with ``V*`` held fixed (SPEC §7)."""
    if opt_vals is None and v_optimum is None:
        raise ValueError("either opt_vals or v_optimum is required")
    if bootstrap_reps < 2 or len(plan_vals) < 2:
        return 0.0
    v_opt_fixed = (
        float(v_optimum)
        if v_optimum is not None
        else float(n_batches * np.mean(opt_vals))  # type: ignore[arg-type]
    )
    rng = np.random.default_rng(int(bootstrap_seed))
    k = len(plan_vals)
    idx = rng.integers(0, k, size=(bootstrap_reps, k))
    v_plan_b = n_batches * plan_vals[idx].mean(axis=1) - lab_spent_dollars
    v_std_b = n_batches * std_vals[idx].mean(axis=1)
    gaps = v_opt_fixed - v_std_b
    valid = gaps > 0.0
    if not np.any(valid):
        return 0.0
    d_b = 100.0 * (v_plan_b[valid] - v_std_b[valid]) / gaps[valid]
    if len(d_b) < 2:
        return 0.0
    return float(np.std(d_b, ddof=1))


def compute_p_luck(
    *,
    d_score: float,
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    random_plan_sampler: Callable[[random.Random], ProductionPlan | Mapping[str, Any]],
    batch_seeds: Sequence[int],
    n_samples: int = 200,
    seed: int = 2026,
    standard_outcomes: Sequence[BatchOutcome] | None = None,
    optimum_outcomes: Sequence[BatchOutcome] | None = None,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    v_standard: float | None = None,
) -> float:
    """Estimate ``p_luck``, the share of random legal plans scoring at least ``d_score``."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    tier_cfg = world_plugin.tier_spec(tier_id)
    n_batches = int(tier_cfg["n_batches"])
    has_standard_sop = bool(tier_cfg.get("has_standard_sop", True))
    if v_standard is not None:
        v_std = float(v_standard)
    elif standard_outcomes is not None:
        std_out = tuple(standard_outcomes)
        v_std = n_batches * float(np.mean([o.batch_value_dollars for o in std_out]))
    elif not has_standard_sop:
        v_std = 0.0
    else:
        std_plan = world_plugin.standard_recipe(world, tier_id)
        std_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, std_plan, batch_seeds)
        v_std = n_batches * float(np.mean([o.batch_value_dollars for o in std_out]))

    if optimum_outcomes is not None:
        opt_out = tuple(optimum_outcomes)
    elif optimum_plan is not None:
        opt_out = _evaluate_plan_outcomes(
            world_plugin, world, tier_id, _coerce_plan(optimum_plan), batch_seeds
        )
    else:
        raise ValueError("either optimum_outcomes or optimum_plan is required")

    v_opt = n_batches * float(np.mean([o.batch_value_dollars for o in opt_out]))
    gap = v_opt - v_std
    if gap <= 0.0:
        raise ValueError("v_optimum must exceed v_standard")

    rng = random.Random(int(seed))
    hits = 0
    for _ in range(n_samples):
        cand = _coerce_plan(random_plan_sampler(rng))
        ok, err = world_plugin.validate_plan(world, tier_id, cand.payload)
        if not ok:
            raise ValueError(f"random_plan_sampler produced illegal plan: {err}")
        cand_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, cand, batch_seeds)
        v_cand = n_batches * float(np.mean([o.batch_value_dollars for o in cand_out]))
        cand_d = max(-100.0, 100.0 * (v_cand - v_std) / gap)
        if cand_d >= d_score:
            hits += 1
    return hits / float(n_samples)


def evaluate_decision_with_values(
    *,
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan | Mapping[str, Any] | None,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    lab_spent_dollars: float = 0.0,
    batch_seeds: Sequence[int] | None = None,
    n_batches: int | None = None,
    standard_outcomes: Sequence[BatchOutcome] | None = None,
    optimum_outcomes: Sequence[BatchOutcome] | None = None,
    standard_batch_values: Sequence[float] | np.ndarray | None = None,
    v_standard: float | None = None,
    v_optimum: float | None = None,
    defaulted_to_sop: bool = False,
    allow_nonpositive_gap: bool = False,
    bootstrap_reps: int = 1_000,
    bootstrap_seed: int = 42,
    random_plan_sampler: Callable[[random.Random], ProductionPlan | Mapping[str, Any]] | None = None,
    luck_samples: int = 200,
    luck_seed: int = 2026,
) -> tuple[CampaignScore, np.ndarray]:
    """Evaluate campaign Decision score ``D`` and return ``(CampaignScore, batch_values)``."""
    spent = float(lab_spent_dollars)
    if spent < 0.0 or not math.isfinite(spent):
        raise ValueError("lab_spent_dollars must be finite and non-negative")

    tier_cfg = world_plugin.tier_spec(tier_id)
    has_standard_sop = bool(tier_cfg.get("has_standard_sop", True))
    resolved_n_batches = int(n_batches if n_batches is not None else tier_cfg["n_batches"])
    if resolved_n_batches < 1:
        raise ValueError("n_batches must be >= 1")

    if batch_seeds is None:
        base_seed = int(getattr(world, "seed", 100_000))
        seeds = derive_production_seeds(abs(base_seed) + 100_000, DEFAULT_PRODUCTION_SEEDS_K)
    else:
        seeds = tuple(int(s) for s in batch_seeds)
        if not seeds:
            raise ValueError("batch_seeds must be non-empty")

    std_plan: ProductionPlan | None = None
    std_out: tuple[BatchOutcome, ...] | None = None
    std_vals: np.ndarray | None = None
    if not has_standard_sop and v_standard is None:
        std_vals = np.zeros(len(seeds), dtype=float)
        v_std = 0.0
    else:
        if standard_outcomes is not None:
            std_out = tuple(standard_outcomes)
            if len(std_out) != len(seeds):
                raise ValueError("precomputed standard_outcomes must match len(batch_seeds)")
            std_vals = np.asarray([o.batch_value_dollars for o in std_out], dtype=float)
        elif standard_batch_values is not None:
            std_vals = np.asarray(standard_batch_values, dtype=float)
            if len(std_vals) != len(seeds):
                raise ValueError("standard_batch_values must match len(batch_seeds)")
        elif has_standard_sop and (v_standard is None or plan is None or defaulted_to_sop):
            std_plan = world_plugin.standard_recipe(world, tier_id)
            std_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, std_plan, seeds)
            std_vals = np.asarray([o.batch_value_dollars for o in std_out], dtype=float)

        v_std = (
            float(v_standard)
            if v_standard is not None
            else resolved_n_batches * float(np.mean(std_vals))  # type: ignore[arg-type]
        )

    opt_out: tuple[BatchOutcome, ...] | None = None
    opt_vals: np.ndarray | None = None
    if optimum_outcomes is not None:
        opt_out = tuple(optimum_outcomes)
        if len(opt_out) != len(seeds):
            raise ValueError("precomputed optimum_outcomes must match len(batch_seeds)")
        opt_vals = np.asarray([o.batch_value_dollars for o in opt_out], dtype=float)
    elif v_optimum is None and optimum_plan is not None:
        opt_plan = _coerce_plan(optimum_plan)
        opt_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, opt_plan, seeds)
        opt_vals = np.asarray([o.batch_value_dollars for o in opt_out], dtype=float)
    elif v_optimum is None and not allow_nonpositive_gap:
        raise ValueError("either optimum_plan, optimum_outcomes, or v_optimum is required")

    is_default = (plan is None) or bool(defaulted_to_sop)
    if is_default:
        if std_vals is None:
            if not has_standard_sop:
                std_vals = np.zeros(len(seeds), dtype=float)
            else:
                if std_plan is None:
                    std_plan = world_plugin.standard_recipe(world, tier_id)
                std_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, std_plan, seeds)
                std_vals = np.asarray([o.batch_value_dollars for o in std_out], dtype=float)
        assert std_vals is not None
        plan_out: tuple[BatchOutcome, ...] = std_out if std_out is not None else ()
        plan_vals = std_vals
        v_plan_gross = v_std
        v_plan = v_std
    else:
        plan_obj = _coerce_plan(plan)  # type: ignore[arg-type]
        ok, err = world_plugin.validate_plan(world, tier_id, plan_obj.payload)
        if not ok:
            raise ValueError(err or "invalid production plan")
        plan_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, plan_obj, seeds)
        plan_vals = np.asarray([o.batch_value_dollars for o in plan_out], dtype=float)
        v_plan_gross = resolved_n_batches * float(np.mean(plan_vals))
        v_plan = v_plan_gross - spent

    if v_optimum is not None:
        v_opt = float(v_optimum)
    elif opt_vals is not None:
        v_opt = resolved_n_batches * float(np.mean(opt_vals))
    else:
        v_opt = v_plan_gross

    gap = v_opt - v_std
    if gap <= 0.0 and not allow_nonpositive_gap:
        raise ValueError(
            f"clairvoyant optimum value ({v_opt:.4f}) must exceed standard recipe value ({v_std:.4f})"
        )

    if is_default:
        d_score = 0.0
        gross_d = 0.0
        d_net_unclipped = 0.0
        d_recipe_unclipped = 0.0
        eval_se = 0.0
        d_recipe_eval_se = 0.0
    elif gap <= 0.0:
        d_score = 0.0 if abs(v_plan - v_std) <= 1e-12 else -100.0
        gross_d = 0.0 if abs(v_plan_gross - v_std) <= 1e-12 else -100.0
        d_net_unclipped = float(d_score)
        d_recipe_unclipped = float(gross_d)
        eval_se = 0.0
        d_recipe_eval_se = 0.0
    else:
        raw_d_net = 100.0 * (v_plan - v_std) / gap
        raw_d_recipe = 100.0 * (v_plan_gross - v_std) / gap
        d_net_unclipped = float(raw_d_net)
        d_recipe_unclipped = float(raw_d_recipe)
        d_score = max(-100.0, raw_d_net)
        gross_d = max(-100.0, raw_d_recipe)
        if std_vals is not None and bootstrap_reps >= 2 and len(plan_vals) >= 2:
            eval_se = _bootstrap_d_se(
                plan_vals,
                std_vals,
                opt_vals,
                v_optimum=v_opt,
                n_batches=resolved_n_batches,
                lab_spent_dollars=spent,
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed,
            )
            d_recipe_eval_se = _bootstrap_d_se(
                plan_vals,
                std_vals,
                opt_vals,
                v_optimum=v_opt,
                n_batches=resolved_n_batches,
                lab_spent_dollars=0.0,
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed,
            )
        elif len(plan_vals) > 1:
            unpaired_se = resolved_n_batches * float(np.std(plan_vals, ddof=1)) / math.sqrt(len(plan_vals))
            if std_vals is not None:
                paired_se = (
                    resolved_n_batches
                    * float(np.std(plan_vals - std_vals, ddof=1))
                    / math.sqrt(len(plan_vals))
                )
                se_dollars = max(paired_se, unpaired_se)
            else:
                se_dollars = unpaired_se
            eval_se = 100.0 * se_dollars / gap
            d_recipe_eval_se = eval_se
        else:
            eval_se = 0.0
            d_recipe_eval_se = 0.0

    d_recipe_score = float(gross_d)
    d_net_score = float(d_score)
    lab_spend_drag_d = float(d_recipe_unclipped - d_net_unclipped)
    rd_roi_multiple = float((v_plan_gross - v_std) / spent) if spent > 0.0 else None
    raw_budget = tier_cfg.get("budget_dollars")
    budget_cap = float(raw_budget) if raw_budget is not None else 0.0
    budget_normalized_net_gain = (
        float((v_plan_gross - spent - v_std) / budget_cap)
        if budget_cap > 0.0
        else None
    )

    batch_rejection_prob = (
        float(np.mean([1.0 if o.rejected else 0.0 for o in plan_out])) if plan_out else 0.0
    )
    campaign_all_pass_prob = float((1.0 - batch_rejection_prob) ** resolved_n_batches)
    decile_count = max(1, int(math.ceil(0.10 * len(plan_vals))))
    worst_decile_mean = float(np.mean(np.sort(plan_vals)[:decile_count]))

    p_luck: float | None = None
    if random_plan_sampler is not None and (opt_out is not None or optimum_plan is not None):
        if has_standard_sop and std_out is None and v_standard is None and standard_batch_values is None:
            if std_plan is None:
                std_plan = world_plugin.standard_recipe(world, tier_id)
            std_out = _evaluate_plan_outcomes(world_plugin, world, tier_id, std_plan, seeds)
        p_luck = compute_p_luck(
            d_score=d_score,
            world_plugin=world_plugin,
            world=world,
            tier_id=tier_id,
            random_plan_sampler=random_plan_sampler,
            batch_seeds=seeds,
            n_samples=luck_samples,
            seed=luck_seed,
            standard_outcomes=std_out,
            optimum_outcomes=opt_out,
            optimum_plan=optimum_plan,
            v_standard=v_std,
        )

    score = CampaignScore(
        d_score=float(d_score),
        gross_d_descriptor=float(gross_d),
        v_plan=float(v_plan),
        v_standard=float(v_std),
        v_optimum=float(v_opt),
        eval_se=float(eval_se),
        batch_rejection_prob=batch_rejection_prob,
        worst_decile_mean=worst_decile_mean,
        lab_spent_dollars=spent,
        n_batches=resolved_n_batches,
        defaulted_to_sop=is_default,
        p_luck=p_luck,
        d_recipe_score=d_recipe_score,
        d_recipe_eval_se=float(d_recipe_eval_se),
        v_plan_gross=float(v_plan_gross),
        d_net_score=d_net_score,
        lab_spend_drag_d=lab_spend_drag_d,
        rd_roi_multiple=rd_roi_multiple,
        campaign_all_pass_prob=campaign_all_pass_prob,
        d_recipe_unclipped=d_recipe_unclipped,
        d_net_unclipped=d_net_unclipped,
        budget_normalized_net_gain=budget_normalized_net_gain,
    )
    return score, plan_vals


def evaluate_decision_score(
    *,
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    plan: ProductionPlan | Mapping[str, Any] | None,
    optimum_plan: ProductionPlan | Mapping[str, Any] | None = None,
    lab_spent_dollars: float = 0.0,
    batch_seeds: Sequence[int] | None = None,
    n_batches: int | None = None,
    standard_outcomes: Sequence[BatchOutcome] | None = None,
    optimum_outcomes: Sequence[BatchOutcome] | None = None,
    standard_batch_values: Sequence[float] | np.ndarray | None = None,
    v_standard: float | None = None,
    v_optimum: float | None = None,
    defaulted_to_sop: bool = False,
    allow_nonpositive_gap: bool = False,
    bootstrap_reps: int = 1_000,
    bootstrap_seed: int = 42,
    random_plan_sampler: Callable[[random.Random], ProductionPlan | Mapping[str, Any]] | None = None,
    luck_samples: int = 200,
    luck_seed: int = 2026,
) -> CampaignScore:
    """Compute campaign Decision score ``D`` over CRN production seeds (SPEC-v2 §7).

    Evaluates ``V(plan) = n_batches * mean_batch_value - lab_spent_dollars`` across
    shared CRN ``batch_seeds`` (default ``K = 2,000``). Standard SOP (``V0``) and
    clairvoyant optimum (``V*``) spend ``$0`` lab money. If ``plan is None`` or
    ``defaulted_to_sop=True``, defaults to the standard recipe with ``D = 0.0``.
    """
    score, _ = evaluate_decision_with_values(
        world_plugin=world_plugin,
        world=world,
        tier_id=tier_id,
        plan=plan,
        optimum_plan=optimum_plan,
        lab_spent_dollars=lab_spent_dollars,
        batch_seeds=batch_seeds,
        n_batches=n_batches,
        standard_outcomes=standard_outcomes,
        optimum_outcomes=optimum_outcomes,
        standard_batch_values=standard_batch_values,
        v_standard=v_standard,
        v_optimum=v_optimum,
        defaulted_to_sop=defaulted_to_sop,
        allow_nonpositive_gap=allow_nonpositive_gap,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        random_plan_sampler=random_plan_sampler,
        luck_samples=luck_samples,
        luck_seed=luck_seed,
    )
    return score


def summarize_campaign_scores(scores_by_seed: Mapping[int, CampaignScore]) -> SeedSpread:
    """Summarize ``D`` across multiple world seeds."""
    return summarize({seed: score.d_score for seed, score in scores_by_seed.items()})


__all__ = [
    "DEFAULT_PRODUCTION_SEEDS_K",
    "SeedSpread",
    "compute_p_luck",
    "derive_production_seeds",
    "derive_seeds",
    "evaluate_decision_score",
    "evaluate_decision_with_values",
    "graded_batch_value",
    "intact_fraction_quality_factor",
    "summarize",
    "summarize_campaign_scores",
]
