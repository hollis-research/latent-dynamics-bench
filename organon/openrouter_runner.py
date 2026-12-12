"""Run ORGANON campaigns against hosted models through OpenRouter.

The LM Studio suite in :mod:`organon.matrix` exists to manage exclusive local
model residency: load one model, measure its concurrency knee, campaign, unload.
None of that applies to a hosted API, so this runner is deliberately smaller. It
queues entrants against one shared universe and baseline, reuses a single client
so every campaign shares the prompt, response, and local caches, and reports
dollars alongside scores.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

from organon.baselines import run_random_experimenter_baseline
from organon.campaign import CampaignMode, ModelCampaignResult, condition_metadata, run_model_campaign
from organon.config import OrganonConfig, load_config
from organon.labos import (
    BATCH_PRICE_MULTIPLIER,
    BatchCoordinator,
    OpenRouterClient,
    OpenRouterSettings,
    MEASURED_TOKENS_PER_CREDIT,
    MIN_OBSERVED_TOKENS_PER_CREDIT,
    WORST_OBSERVED_TOKENS_PER_CREDIT,
    estimate_campaign_cost_usd,
    standard_slug,
)
from organon.score import MultiSeedReport, SeedAggregate, aggregate_scorecards
from organon.throughput import _atomic_write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_slug(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "._-" else "-"
        for character in value
    ).strip("-.")[:80] or "model"


@dataclass
class OpenRouterSuiteReport:
    report_path: Path
    entries: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> int:
        return sum(1 for entry in self.entries if entry.get("status") != "completed")


def estimate_suite_cost_usd(
    client: OpenRouterClient,
    models: Sequence[str],
    *,
    config: OrganonConfig | None = None,
    cache_hit_rate: float = 0.7,
) -> dict[str, Any]:
    """Price a planned suite before spending anything.

    This is a calibrated estimate, not a bound, and the difference matters.  The
    credit budget bounds *billed* tokens, and billed tokens are a small and
    variable fraction of the tokens a provider meters, because free round trips
    re-send the whole prefix.  The v14 suite estimated $1.31 for a campaign that
    billed $7.15.  Both figures below now scale by measured tokens-per-credit
    multipliers - the middle of the observed range for the expectation, the
    worst observed for the upper figure - and neither replaces
    ``--max-spend-usd``, which is the only hard ceiling in the system.

    ``cache_hit_rate`` reflects that an ORGANON transcript is append-only: most
    of every prompt after the first turn is a prefix the provider has cached.
    """

    selected = config or load_config()
    credits = float(selected.campaign.initial_credits)
    price = float(selected.prices.token_per_1k)
    per_model: list[dict[str, Any]] = []
    total = 0.0
    for model_id in models:
        info = client.model_info(model_id)
        if info is None:
            per_model.append({"model": model_id, "error": "not in catalogue"})
            continue
        def priced(tokens_per_credit: float, hits: float) -> float:
            return estimate_campaign_cost_usd(
                info,
                credits=credits,
                token_price_per_1k=price,
                cache_hit_rate=hits,
                tokens_per_credit=tokens_per_credit,
            )

        # Three measured rates, three figures.  The interval is the honest
        # answer; the midpoint alone would repeat the old error in the other
        # direction, since v14's quietest and loudest arms differ ninefold in
        # tokens per credit and no single multiplier fits both.
        cheapest = priced(MIN_OBSERVED_TOKENS_PER_CREDIT, cache_hit_rate)
        worst = priced(WORST_OBSERVED_TOKENS_PER_CREDIT, 0.0)
        expected = priced(MEASURED_TOKENS_PER_CREDIT, cache_hit_rate)
        total += expected
        per_model.append(
            {
                "model": model_id,
                "context_length": client.context_length(model_id),
                "prompt_usd_per_million": info.prompt_usd_per_million,
                "completion_usd_per_million": info.completion_usd_per_million,
                "cache_read_usd_per_million": info.cache_read_usd_per_million,
                "supports_tools": info.supports_tools,
                "quiet_campaign_usd": round(cheapest, 4),
                "upper_bound_usd": round(worst, 4),
                "expected_usd": round(expected, 4),
            }
        )
    return {
        "assumed_cache_hit_rate": cache_hit_rate,
        "credits_per_campaign": credits,
        "models": per_model,
        "expected_total_usd": round(total, 4),
    }


def run_openrouter_suite(
    output_root: Path | str,
    *,
    models: Sequence[str],
    config: OrganonConfig | None = None,
    settings: OpenRouterSettings | None = None,
    client: OpenRouterClient | None = None,
    universe_seed: int | None = None,
    max_rounds: int | None = None,
    run_baseline: bool = True,
    keep_going: bool = True,
    mode: CampaignMode = "benchmark",
    run_observability_attainment: bool = True,
) -> OpenRouterSuiteReport:
    """Run one campaign per model on a shared universe and write a report."""

    if not models:
        raise ValueError("at least one model is required")
    duplicates = {model for model in models if list(models).count(model) > 1}
    if duplicates:
        raise ValueError(f"duplicate models in suite: {sorted(duplicates)}")

    selected_config = (config or load_config()).for_mode(mode)
    disclosure = condition_metadata(selected_config, mode)
    seed = (
        selected_config.campaign.universe_seed
        if universe_seed is None
        else int(universe_seed)
    )
    # One client for the whole suite: entrants sharing the immutable charter
    # share its cached prefix, so later models pay cache-read rates on it.
    active = client or OpenRouterClient(settings=settings or OpenRouterSettings())
    catalogue = {model.id for model in active.discover_models()}
    unknown = [model for model in models if model not in catalogue]
    if unknown:
        raise ValueError(f"models not in the OpenRouter catalogue: {unknown}")

    output = Path(output_root)
    report_path = output / "openrouter-suite.json"
    entries: list[dict[str, Any]] = []

    baseline_checkpoints = None
    if run_baseline:
        baseline = run_random_experimenter_baseline(
            output,
            campaign_id="baseline",
            config=selected_config,
            universe_seed=seed,
        )
        baseline_checkpoints = baseline.scorecard.checkpoints
        entries.append(
            {
                "model": "scripted-baseline",
                "status": baseline.scorecard.status,
                "scorecard": str(baseline.artifacts.scorecard),
                "cost_usd": 0.0,
            }
        )

    def write() -> OpenRouterSuiteReport:
        report = OpenRouterSuiteReport(
            report_path=report_path,
            entries=entries,
            cost=active.cost_report(),
        )
        _atomic_write_json(
            {
                "generated_at": _utc_now(),
                "universe_seed": seed,
                "mode": mode,
                **disclosure,
                "config_digest": selected_config.digest,
                "openrouter_settings_digest": active.settings.digest,
                "openrouter_settings": active.settings.canonical_dict(),
                "entries": entries,
                "cost": report.cost,
            },
            report_path,
        )
        return report

    report = write()
    for model_id in models:
        started = _utc_now()
        before = active.cost_report()
        entry: dict[str, Any] = {
            "model": model_id,
            "status": "running",
            "started_at": started,
        }
        entries.append(entry)
        report = write()
        try:
            result: ModelCampaignResult = run_model_campaign(
                output,
                model=model_id,
                campaign_id=f"model-{_safe_slug(model_id)}",
                config=selected_config,
                universe_seed=seed,
                client=active,
                max_rounds=max_rounds,
                mode=mode,
                run_observability_attainment=run_observability_attainment,
                baseline_checkpoints=baseline_checkpoints,
            )
        except Exception as exc:
            entry.update(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": _utc_now(),
                }
            )
            report = write()
            if keep_going:
                continue
            raise
        after = active.cost_report()
        entry.update(
            {
                "status": result.scorecard.status,
                "abort_reason": result.scorecard.abort_reason,
                "scorecard": str(result.artifacts.scorecard),
                "rounds": len(result.rounds),
                "ledger_verified": result.ledger_verification.valid,
                "cost_usd": round(after["cost_usd"] - before["cost_usd"], 6),
                "avoided_usd": round(after["avoided_usd"] - before["avoided_usd"], 6),
                "cached_prompt_tokens": after["cached_prompt_tokens"]
                - before["cached_prompt_tokens"],
                "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
                "finished_at": _utc_now(),
            }
        )
        report = write()
    return report


@dataclass
class SeedSweepReport:
    report_path: Path
    entries: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    batch: dict[str, Any] = field(default_factory=dict)
    aggregate: MultiSeedReport | None = None

    @property
    def failed(self) -> int:
        return sum(1 for entry in self.entries if entry.get("status") != "completed")


def run_openrouter_seed_sweep(
    output_root: Path | str,
    *,
    model: str,
    seeds: Sequence[int],
    config: OrganonConfig | None = None,
    settings: OpenRouterSettings | None = None,
    client: OpenRouterClient | None = None,
    max_rounds: int | None = None,
    run_baseline: bool = True,
    mode: CampaignMode = "benchmark",
    run_observability_attainment: bool = True,
    batched: bool = True,
    poll_interval_seconds: float = 15.0,
    max_wait_seconds: float = 86_400.0,
    barrier_timeout_seconds: float = 300.0,
) -> SeedSweepReport:
    """Run one model over several universe seeds, batching turns across seeds.

    A single campaign's turns are strictly sequential, so they cannot be
    batched. Independent seeds can: each seed runs in its own thread, and when
    every live campaign is waiting for a completion, their pending turns are
    submitted together at the Batch API's half price.

    ``batched=False`` runs the same sweep concurrently over the ordinary
    synchronous endpoint, which is far faster and full price.
    """

    if not seeds:
        raise ValueError("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")

    selected_config = (config or load_config()).for_mode(mode)
    disclosure = condition_metadata(selected_config, mode)
    active = client or OpenRouterClient(settings=settings or OpenRouterSettings())
    resolved_model = standard_slug(model)
    catalogue = {entry.id for entry in active.discover_models()}
    if resolved_model not in catalogue:
        raise ValueError(f"model {resolved_model!r} is not in the OpenRouter catalogue")

    output = Path(output_root)
    report_path = output / "openrouter-seed-sweep.json"
    entries: list[dict[str, Any]] = []
    # Only campaigns that have already returned are registered here, so the
    # aggregate never reads a scorecard another thread is still appending to.
    finished: dict[int, Any] = {}
    lock = Lock()

    coordinator: BatchCoordinator | None = None
    if batched:
        coordinator = BatchCoordinator(
            active,
            model=resolved_model,
            participants=len(seeds),
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
            barrier_timeout_seconds=barrier_timeout_seconds,
        )
        active.attach_batch_coordinator(coordinator)

    def aggregate() -> MultiSeedReport | None:
        entrants: dict[str, SeedAggregate] = {}
        if finished:
            entrants["model"] = aggregate_scorecards(dict(finished), label=resolved_model)
        if baseline_cards:
            entrants["baseline"] = aggregate_scorecards(
                dict(baseline_cards), label="baseline"
            )
        if not entrants:
            return None
        return MultiSeedReport(
            command="openrouter-sweep",
            seeds=tuple(seeds),
            config_digest=selected_config.digest,
            entrants=entrants,
            context={"model": resolved_model, "mode": mode, "batched": batched, **disclosure},
            generated_at=_utc_now(),
        )

    def write() -> SeedSweepReport:
        with lock:
            summary = aggregate()
            report = SeedSweepReport(
                report_path=report_path,
                entries=list(entries),
                cost=active.cost_report(),
                batch=coordinator.stats.as_dict() if coordinator else {},
                aggregate=summary,
            )
            _atomic_write_json(
                {
                    "generated_at": _utc_now(),
                    "model": resolved_model,
                    "seeds": list(seeds),
                    "mode": mode,
                    **disclosure,
                    "batched": batched,
                    "batch_price_multiplier": (
                        BATCH_PRICE_MULTIPLIER if batched else 1.0
                    ),
                    "config_digest": selected_config.digest,
                    "openrouter_settings_digest": active.settings.digest,
                    "entries": report.entries,
                    "cost": report.cost,
                    "batch": report.batch,
                    "aggregate": None if summary is None else summary.as_dict(),
                },
                report_path,
            )
            return report

    def run_seed(seed: int) -> None:
        entry: dict[str, Any] = {
            "seed": seed,
            "status": "running",
            "started_at": _utc_now(),
        }
        with lock:
            entries.append(entry)
        try:
            result = run_model_campaign(
                output,
                model=resolved_model,
                campaign_id=f"seed-{seed}",
                config=selected_config,
                universe_seed=seed,
                client=active,
                max_rounds=max_rounds,
                mode=mode,
                run_observability_attainment=run_observability_attainment,
                baseline_checkpoints=baselines.get(seed),
            )
        except Exception as exc:
            entry.update(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": _utc_now(),
                }
            )
            return
        finally:
            # Leave the barrier so the remaining seeds are not held waiting on
            # a campaign that has already stopped issuing turns.
            if coordinator is not None:
                coordinator.release()
        entry.update(
            {
                "status": result.scorecard.status,
                "abort_reason": result.scorecard.abort_reason,
                "scorecard": str(result.artifacts.scorecard),
                "rounds": len(result.rounds),
                "ledger_verified": result.ledger_verification.valid,
                "finished_at": _utc_now(),
            }
        )
        with lock:
            finished[seed] = result.scorecard

    baselines: dict[int, Any] = {}
    baseline_cards: dict[int, Any] = {}
    if run_baseline:
        for seed in seeds:
            baseline = run_random_experimenter_baseline(
                output,
                campaign_id=f"baseline-{seed}",
                config=selected_config,
                universe_seed=seed,
            )
            baselines[seed] = baseline.scorecard.checkpoints
            baseline_cards[seed] = baseline.scorecard

    write()
    try:
        with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
            list(pool.map(run_seed, seeds))
    finally:
        if coordinator is not None:
            coordinator.close()
            active.attach_batch_coordinator(None)
    return write()
