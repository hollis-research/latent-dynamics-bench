"""Command-line entry point for ORGANON setup, controls, and campaigns."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

from organon.baselines import run_calibration_ladder, run_random_experimenter_baseline
from organon.config import BENCHMARK_CONDITIONS, DEFAULT_CONFIG_PATH, OrganonConfig, load_config
from organon.labos import (
    CachePolicy,
    LMStudioClient,
    LMStudioModel,
    OpenRouterClient,
    OpenRouterModel,
    OpenRouterSettings,
)
from organon.labos.local_client import local_client
from organon.score import (
    COMPOSITION_STRATA,
    MultiSeedReport,
    SeedAggregate,
    aggregate_ladder_rungs,
    aggregate_scorecards,
    survey_difficulty,
)
from organon.seeds import derive_seeds, seed_output_root
from organon.throughput import _atomic_write_json, benchmark_throughput


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return (normalized or "model")[:80]


def _config(args: argparse.Namespace) -> OrganonConfig:
    config = load_config(args.config, condition=getattr(args, "condition", None))
    return config.for_mode(getattr(args, "mode", "benchmark"))


def _seed_plan(args: argparse.Namespace, config: OrganonConfig) -> tuple[int, ...] | None:
    """The seeds a `--seeds N` run covers, or ``None`` for a single-seed run.

    ``--seed`` keeps its meaning as the universe seed; with ``--seeds`` it
    becomes the first seed of a consecutive plan.
    """

    count = getattr(args, "seeds", None)
    if count is None:
        return None
    base = config.campaign.universe_seed if args.seed is None else int(args.seed)
    return derive_seeds(base, count)


def _add_seeds_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--seeds",
        type=int,
        metavar="N",
        help=(
            "run N consecutive universe seeds starting at --seed, writing each "
            "under seed-<n>/ plus an aggregated seed-aggregate.json"
        ),
    )


def _seed_report(
    output_root: Path,
    *,
    command: str,
    seeds: Sequence[int],
    config: OrganonConfig,
    entrants: dict[str, SeedAggregate],
    context: dict[str, Any] | None = None,
) -> Path:
    report = MultiSeedReport(
        command=command,
        seeds=tuple(seeds),
        config_digest=config.digest,
        entrants=entrants,
        context=dict(context or {}),
        generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
    return _atomic_write_json(report.as_dict(), output_root / "seed-aggregate.json")


def _print_seed_aggregate(entrants: dict[str, SeedAggregate], *, metrics: Sequence[str]) -> None:
    """Print mean ± sample stdev and range for the headline metrics."""

    for name, aggregate in sorted(entrants.items()):
        print(f"  {name} over {len(aggregate.seeds)} seeds:")
        for metric in metrics:
            spread = aggregate.metrics.get(metric)
            if spread is not None:
                print(f"    {metric}: {spread.format()}")
        for tally, counts in sorted(aggregate.counts.items()):
            rendered = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
            print(f"    {tally}: {rendered}")


def _report_seed_failure(seed: int, exc: Exception) -> None:
    print(f"organon: seed {seed} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def _openrouter_settings(args: argparse.Namespace) -> OpenRouterSettings:
    """Layer CLI overrides over the optional ``[openrouter]`` config table."""

    settings = OpenRouterSettings.from_config_file(args.config or DEFAULT_CONFIG_PATH)
    overrides: dict[str, Any] = {}
    if getattr(args, "base_url", None):
        overrides["base_url"] = args.base_url
    if getattr(args, "model", None):
        overrides["default_model"] = args.model
    if getattr(args, "context_cap", None) is not None:
        overrides["context_cap"] = args.context_cap or None
    if getattr(args, "cache_dir", None):
        overrides["local_cache_dir"] = str(args.cache_dir)
    if getattr(args, "no_response_cache", False):
        overrides["response_cache"] = False
    if getattr(args, "no_prompt_cache", False):
        overrides["prompt_cache"] = False
    if getattr(args, "cache_ttl", None):
        overrides["prompt_cache_ttl"] = args.cache_ttl
    if getattr(args, "max_spend_usd", None) is not None:
        overrides["max_spend_usd"] = args.max_spend_usd
    if getattr(args, "provider_only", None):
        overrides["provider_only"] = tuple(args.provider_only)
    if getattr(args, "provider_sort", None):
        overrides["provider_sort"] = args.provider_sort
    if not overrides:
        return settings
    data = dict(settings.__dict__)
    data.update(overrides)
    return OpenRouterSettings(**data)


def _openrouter_client(args: argparse.Namespace) -> OpenRouterClient:
    settings = _openrouter_settings(args)
    return OpenRouterClient(
        settings=settings,
        cache_policy=CachePolicy(
            enabled=settings.prompt_cache,
            ttl=settings.prompt_cache_ttl,
            max_breakpoints=settings.prompt_cache_breakpoints,
        ),
    )


def _client(config: OrganonConfig, base_url: str | None = None) -> LMStudioClient:
    return local_client(config.model, base_url=base_url)


def _resolve_client(
    args: argparse.Namespace,
    config: OrganonConfig,
    base_url: str | None = None,
) -> LMStudioClient | OpenRouterClient:
    if getattr(args, "provider", "lmstudio") == "openrouter":
        return _openrouter_client(args)
    return _client(config, base_url)


def _add_openrouter_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("openrouter")
    group.add_argument(
        "--provider",
        choices=("lmstudio", "openrouter"),
        default="lmstudio",
        help="model backend (default: lmstudio)",
    )
    group.add_argument(
        "--context-cap",
        type=int,
        help=(
            "campaign context ceiling in tokens; 0 disables the cap "
            "(default: the declared working_context_tokens, 128000)"
        ),
    )
    group.add_argument(
        "--cache-dir",
        type=Path,
        help="replay identical requests from this directory at zero cost",
    )
    group.add_argument(
        "--cache-ttl",
        choices=("5m", "1h"),
        help="provider prompt-cache lifetime (default: provider default of 5m)",
    )
    group.add_argument(
        "--no-prompt-cache",
        action="store_true",
        help="disable provider cache breakpoints",
    )
    group.add_argument(
        "--no-response-cache",
        action="store_true",
        help="disable OpenRouter's zero-cost replay of identical requests",
    )
    group.add_argument(
        "--max-spend-usd",
        type=float,
        help="refuse further requests once this much has been billed",
    )
    group.add_argument(
        "--provider-only",
        nargs="+",
        help="restrict routing to these upstream provider slugs",
    )
    group.add_argument(
        "--provider-sort",
        choices=("price", "throughput", "latency"),
        help="upstream endpoint preference",
    )


def _model_dict(model: LMStudioModel) -> dict[str, Any]:
    if isinstance(model, OpenRouterModel):
        return model.as_dict()
    return {
        "id": model.id,
        "display_name": model.display_name,
        "kind": model.kind,
        "chat_capable": model.chat_capable,
        "loaded": model.loaded,
        "context_length": model.context_length,
        "max_context_length": model.max_context_length,
        "max_parallel": model.max_parallel,
        "parameters": model.parameters,
        "quantization": model.quantization,
        "trained_for_tool_use": model.trained_for_tool_use,
        "source": model.source,
    }


def _print_models(models: Sequence[LMStudioModel], selected: str | None = None) -> None:
    openrouter = bool(models) and isinstance(models[0], OpenRouterModel)
    print("OpenRouter models:" if openrouter else "LM Studio models:")
    for model in models:
        marker = "*" if selected == model.id else " "
        capability = "chat" if model.chat_capable else model.kind
        context = model.context_length or model.max_context_length or "unknown"
        if isinstance(model, OpenRouterModel):
            price = (
                "free"
                if model.is_free
                else "${:.2f}/${:.2f} per 1M in/out".format(
                    model.prompt_usd_per_million or 0.0,
                    model.completion_usd_per_million or 0.0,
                )
            )
            cached = (
                ", cache read ${:.2f}/1M".format(model.cache_read_usd_per_million)
                if model.cache_read_usd_per_million is not None
                else ""
            )
            tools = "tools" if model.supports_tools else "no tools"
            print(
                f" {marker} {model.id} [{capability}, context={context}, "
                f"{price}{cached}, {tools}]"
            )
            continue
        loaded = "loaded" if model.loaded else "not loaded"
        detail = ", ".join(
            item
            for item in (model.parameters, model.quantization)
            if item is not None
        )
        suffix = f", {detail}" if detail else ""
        print(
            f" {marker} {model.id} [{capability}, {loaded}, context={context}{suffix}]"
        )


def _filter_models(
    models: Sequence[LMStudioModel], args: argparse.Namespace
) -> list[LMStudioModel]:
    filtered = list(models)
    needle = getattr(args, "filter", None)
    if needle:
        lowered = needle.lower()
        filtered = [
            model
            for model in filtered
            if lowered in model.id.lower() or lowered in model.display_name.lower()
        ]
    if getattr(args, "free_only", False):
        filtered = [
            model
            for model in filtered
            if isinstance(model, OpenRouterModel) and model.is_free
        ]
    if getattr(args, "tools_only", False):
        filtered = [
            model
            for model in filtered
            if not isinstance(model, OpenRouterModel) or model.supports_tools
        ]
    return filtered


def _cmd_models(args: argparse.Namespace) -> int:
    config = _config(args)
    client = _resolve_client(args, config, args.base_url)
    models = _filter_models(client.discover_models(refresh=True), args)
    if args.provider == "openrouter":
        # OpenRouter has no meaningful default entrant; the campaign must name one.
        selected = args.model if args.model in {model.id for model in models} else None
    else:
        selected = (
            client.first_chat_model(models).id
            if any(model.chat_capable for model in models)
            else None
        )
    if args.json:
        print(
            json.dumps(
                {
                    "models": [_model_dict(model) for model in models],
                    "default_chat_model": selected,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        _print_models(models, selected)
        if selected:
            print(f"Default chat model: {selected}")
    return 0


def _cmd_throughput(args: argparse.Namespace) -> int:
    config = _config(args)
    output = (
        Path(args.output)
        if args.output
        else Path("results") / f"throughput-{_slug(args.model)}-{_timestamp()}.json"
    )
    report = benchmark_throughput(
        args.model,
        base_url=args.base_url or config.model.base_url,
        concurrency_levels=args.concurrency,
        sampling=config.model.work_sampling,
        max_tokens=args.max_tokens,
        repeats=args.repeats,
        timeout=args.timeout or config.model.timeout_seconds,
        output_path=output,
    )
    print(f"Throughput report: {output.resolve()}")
    for run in report["runs"]:
        print(
            "  concurrency={concurrency} repeat={repeat} successes={successes} "
            "errors={errors} wall={wall_time_seconds:.3f}s aggregate={aggregate_completion_tokens_per_second:.3f} tok/s".format(
                **run
            )
        )
    return 0 if all(run["errors"] == 0 for run in report["runs"]) else 2


def _cmd_baseline(args: argparse.Namespace) -> int:
    config = _config(args)
    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"baseline-{_timestamp()}"
    )
    seeds = _seed_plan(args, config)
    if seeds is None:
        result = run_random_experimenter_baseline(
            output_root,
            campaign_id=args.campaign_id,
            config=config,
            universe_seed=args.seed,
        )
        print(f"Baseline scorecard: {result.artifacts.scorecard}")
        print(
            f"Experiments: {result.experiment_count}; instruments: {result.instrument_count}; "
            f"ledger verified: {result.ledger_verification.valid}"
        )
        return 0

    scorecards: dict[int, Any] = {}
    failures = 0
    for seed in seeds:
        try:
            result = run_random_experimenter_baseline(
                seed_output_root(output_root, seed),
                campaign_id=args.campaign_id,
                config=config,
                universe_seed=seed,
            )
        except Exception as exc:
            failures += 1
            _report_seed_failure(seed, exc)
            continue
        scorecards[seed] = result.scorecard
        print(f"Baseline scorecard (seed {seed}): {result.artifacts.scorecard}")
    if not scorecards:
        print("organon: every seed failed; no aggregate written", file=sys.stderr)
        return 2
    entrants = {"baseline": aggregate_scorecards(scorecards, label="baseline")}
    report = _seed_report(
        output_root,
        command="baseline",
        seeds=seeds,
        config=config,
        entrants=entrants,
        context={"failed_seeds": failures},
    )
    print(f"Seed aggregate: {report}")
    _print_seed_aggregate(
        entrants,
        metrics=(
            "terminal.log10_normalized_mse",
            "terminal.normalized_mse",
            "terminal.rfs",
            "credits.spent",
        ),
    )
    return 0 if failures == 0 else 2


def _write_ladder_report(output_root: Path, result: Any) -> Path:
    report = output_root / "calibration-ladder.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report.resolve()


def _print_ladder_rungs(result: Any) -> None:
    for rung in result.rungs:
        print(
            f"  {rung.name}: RFS={rung.rfs:.6f} "
            f"NMSE={rung.normalized_mse:.6f} "
            f"L0={rung.l0_nmse:.6f} L1={rung.l1_nmse:.6f} "
            f"l1_passed={rung.l1_passed} "
            f"experiments={rung.experiments} instruments={rung.instruments} "
            f"spent={rung.credits_spent}"
        )
    print(
        f"  raw-layer information ceiling: RFS={result.raw_layer_ceiling_rfs:.6f} "
        f"L1={result.raw_layer_ceiling_l1_nmse:.6f}"
    )
    attained = result.instrument_free_attainment
    print(
        f"  instrument-free attainment (hidden block granted): "
        f"RFS={attained.rfs:.6f} L0={attained.l0_nmse:.6f} L1={attained.l1_nmse:.6f}"
    )
    lines = result.line_identifiability
    print(
        f"  hidden band in the sensors: envelope SNR={lines.envelope_snr:.0f}, "
        f"composition SNR={lines.composition_snr:.2f} "
        f"(difficulty stratum: {lines.stratum or 'OUTSIDE ANY STRATUM'})"
    )
    print(
        f"    periodogram attainment only, not a cost of the sensor route: "
        f"{lines.periodogram_records_attained} averaged records, "
        f"{result.diagnostics['periodogram_composition_cost_multiple_attained']:.1f}x "
        f"the instrument path"
    )
    envelope = result.envelope_only_attainment
    print(
        f"  envelope-only adversary: predictive RFS={envelope.predictive_rfs:.6f} "
        f"(L1={envelope.predictive_l1_nmse:.3f}); the same envelope fitted "
        f"against each case's own target reaches {envelope.peeking_rfs:.4f}"
    )
    visibility = result.mode_visibility
    print(
        f"  hidden mode visibility: {visibility.minimum:.2%} to "
        f"{visibility.maximum:.2%} ({visibility.spread:.1f}x spread)"
    )
    verdict = "ACCEPTED" if result.accepted else "REJECTED"
    print(f"  universe as scored substrate: {verdict}")
    if not result.accepted:
        failed = sorted(
            name for name, passed in result.diagnostics["checks"].items() if not passed
        )
        print(f"    failed checks: {', '.join(failed)}")


def _cmd_strata(args: argparse.Namespace) -> int:
    """Report which difficulty stratum each universe falls in.

    Difficulty here is a draw rather than a setting, so it has to be measured
    before it can be controlled.  Choosing one seed per stratum and reporting
    per stratum is what makes two entrants on two universes comparable.
    """

    survey = survey_difficulty(args.seed, args.count)
    print(f"Universe difficulty survey: seeds {args.seed} to {args.seed + args.count - 1}")
    for entry in survey:
        print(
            f"  seed {entry['seed']}: modes={entry['mode_count']} "
            f"composition SNR={entry['composition_snr']:7.3f} "
            f"envelope SNR={entry['envelope_snr']:8.1f} "
            f"-> {entry['stratum'] or 'rejected'}"
        )
    grouped: dict[str, list[int]] = {}
    for entry in survey:
        grouped.setdefault(entry["stratum"] or "rejected", []).append(entry["seed"])
    print("  by stratum:")
    for name in [item[0] for item in COMPOSITION_STRATA] + ["rejected"]:
        seeds = grouped.get(name, [])
        print(f"    {name}: {', '.join(str(seed) for seed in seeds) or '(none)'}")
    if args.output:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        report = output / "difficulty-survey.json"
        report.write_text(
            json.dumps(
                {
                    "schema_version": "organon.difficulty-survey.v1",
                    "base_seed": int(args.seed),
                    "count": int(args.count),
                    "strata": [list(item) for item in COMPOSITION_STRATA],
                    "universes": [dict(entry) for entry in survey],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"  report: {report.resolve()}")
    return 0


def _cmd_ladder(args: argparse.Namespace) -> int:
    config = _config(args)
    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"calibration-ladder-{_timestamp()}"
    )
    seeds = _seed_plan(args, config)
    if seeds is None:
        result = run_calibration_ladder(
            output_root,
            config=config,
            universe_seed=args.seed,
        )
        print(f"Calibration ladder: {_write_ladder_report(output_root, result)}")
        _print_ladder_rungs(result)
        return 0

    results: dict[int, Any] = {}
    failures = 0
    for seed in seeds:
        seed_root = seed_output_root(output_root, seed)
        try:
            result = run_calibration_ladder(seed_root, config=config, universe_seed=seed)
        except Exception as exc:
            failures += 1
            _report_seed_failure(seed, exc)
            continue
        results[seed] = result
        print(f"Calibration ladder (seed {seed}): {_write_ladder_report(seed_root, result)}")
        _print_ladder_rungs(result)
    if not results:
        print("organon: every seed failed; no aggregate written", file=sys.stderr)
        return 2
    entrants = aggregate_ladder_rungs(results)
    # Difficulty varies enough between seeds that a mean across them is not a
    # like-for-like average, so the strata travel with the aggregate and a run
    # that mixed them says so out loud rather than reading as one number.
    strata = {
        str(seed): getattr(result, "difficulty_stratum", None)
        for seed, result in sorted(results.items())
    }
    report = _seed_report(
        output_root,
        command="ladder",
        seeds=seeds,
        config=config,
        entrants=entrants,
        context={
            "failed_seeds": failures,
            "difficulty_stratum_by_seed": strata,
            "mixes_difficulty_strata": len(set(strata.values())) > 1,
        },
    )
    print(f"Seed aggregate: {report}")
    if len(set(strata.values())) > 1:
        print(
            "  note: these seeds span "
            f"{', '.join(sorted(str(item) for item in set(strata.values())))} "
            "difficulty; per-rung means below average across different tests"
        )
    _print_seed_aggregate(
        entrants,
        metrics=("normalized_mse", "rfs", "l1_nmse", "credits_spent"),
    )
    return 0 if failures == 0 else 2


def _print_cost_report(client: Any) -> None:
    report = getattr(client, "cost_report", None)
    if report is None:
        return
    cost = report()
    print(
        "OpenRouter cost: ${cost_usd:.4f} billed, ${avoided_usd:.4f} avoided by "
        "caching ({cache_hit_rate:.0%} of prompt tokens cached, "
        "{free_request_rate:.0%} of requests free)".format(**cost)
    )


def _cmd_smoke(args: argparse.Namespace) -> int:
    from organon.campaign import condition_metadata, run_smoke

    config = _config(args)
    client = _resolve_client(args, config)
    if args.provider == "openrouter" and not args.model:
        print(
            "organon: --model is required with --provider openrouter; list "
            "candidates with `organon models --provider openrouter --tools-only`",
            file=sys.stderr,
        )
        return 2
    discovered = client.discover_models(refresh=True)
    selected = (
        args.model
        if args.model is not None
        else client.first_chat_model(discovered).id
    )
    if args.provider == "openrouter":
        info = next((model for model in discovered if model.id == selected), None)
        if info is None:
            raise ValueError(f"model {selected!r} is not in the OpenRouter catalogue")
        _print_models([info], selected)
    else:
        _print_models(discovered, selected)
    print(f"Selected chat model: {selected}")
    print(f"Campaign mode: {args.mode}")
    sys.stdout.flush()
    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"smoke-{_timestamp()}"
    )
    seeds = _seed_plan(args, config)
    if seeds is None:
        result = run_smoke(
            output_root,
            config=config,
            universe_seed=args.seed,
            model=selected,
            max_rounds=args.max_rounds,
            run_baseline=not args.no_baseline,
            mode=args.mode,
            client=client,
        )
        print(f"Model scorecard: {result.model_result.artifacts.scorecard}")
        if result.baseline_result is not None:
            print(f"Baseline scorecard: {result.baseline_result.artifacts.scorecard}")
        _print_cost_report(client)
        return 0 if result.model_result.scorecard.status == "completed" else 2

    print(f"Seed plan: {', '.join(str(seed) for seed in seeds)}")
    sys.stdout.flush()
    model_cards: dict[int, Any] = {}
    baseline_cards: dict[int, Any] = {}
    failures = 0
    for seed in seeds:
        try:
            result = run_smoke(
                seed_output_root(output_root, seed),
                config=config,
                universe_seed=seed,
                model=selected,
                max_rounds=args.max_rounds,
                run_baseline=not args.no_baseline,
                mode=args.mode,
                client=client,
            )
        except Exception as exc:
            failures += 1
            _report_seed_failure(seed, exc)
            continue
        model_cards[seed] = result.model_result.scorecard
        print(
            f"Model scorecard (seed {seed}): {result.model_result.artifacts.scorecard} "
            f"[{result.model_result.scorecard.status}]"
        )
        if result.model_result.scorecard.status != "completed":
            failures += 1
        if result.baseline_result is not None:
            baseline_cards[seed] = result.baseline_result.scorecard
            print(f"Baseline scorecard (seed {seed}): {result.baseline_result.artifacts.scorecard}")
        sys.stdout.flush()
    _print_cost_report(client)
    if not model_cards:
        print("organon: every seed failed; no aggregate written", file=sys.stderr)
        return 2
    entrants = {"model": aggregate_scorecards(model_cards, label=selected)}
    if baseline_cards:
        entrants["baseline"] = aggregate_scorecards(baseline_cards, label="baseline")
    report = _seed_report(
        output_root,
        command="smoke",
        seeds=seeds,
        config=config,
        entrants=entrants,
        context={
            "model": selected, "mode": args.mode, "failed_seeds": failures,
            **condition_metadata(config, args.mode),
        },
    )
    print(f"Seed aggregate: {report}")
    _print_seed_aggregate(
        entrants,
        metrics=(
            "terminal.skill_raw",
            "terminal.log10_normalized_mse",
            "terminal.normalized_mse",
            "terminal.rfs",
            "terminal.baseline_relative_score",
            "credits.spent",
        ),
    )
    return 0 if failures == 0 else 2


def _cmd_openrouter_suite(args: argparse.Namespace) -> int:
    from organon.openrouter_runner import estimate_suite_cost_usd, run_openrouter_suite

    config = _config(args)
    args.provider = "openrouter"
    client = _openrouter_client(args)
    client.discover_models(refresh=True)

    estimate = estimate_suite_cost_usd(
        client, args.models, config=config, cache_hit_rate=args.assumed_cache_hit_rate
    )
    print("Planned OpenRouter suite:")
    for row in estimate["models"]:
        if "error" in row:
            print(f"  {row['model']}: {row['error']}")
            continue
        print(
            "  {model}: ${quiet_campaign_usd:.3f} to ${upper_bound_usd:.3f} "
            "(midpoint ${expected_usd:.3f}), context={context_length}, "
            "tools={supports_tools}".format(
                **row
            )
        )
    print(
        f"Expected total: ${estimate['expected_total_usd']:.3f} "
        f"(assuming {args.assumed_cache_hit_rate:.0%} prompt-cache hits)"
    )
    # Both figures scale by tokens-per-credit multipliers measured on v14, not
    # by an accounting identity.  Neither is a bound: the credit budget bounds
    # billed tokens, and free round trips still re-send the prefix.
    print(
        "The interval spans the quietest and loudest campaigns v14 measured "
        "(1,800 to 16,600 tokens per credit). All three figures are calibrated "
        "estimates, not ceilings. --max-spend-usd is the only hard stop."
    )
    if args.dry_run:
        return 0
    if client.settings.max_spend_usd is None:
        print(
            "Note: no --max-spend-usd ceiling is set; the suite will run to "
            "completion at whatever it costs.",
            file=sys.stderr,
        )
    sys.stdout.flush()

    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"openrouter-suite-{_timestamp()}"
    )
    report = run_openrouter_suite(
        output_root,
        models=args.models,
        config=config,
        client=client,
        universe_seed=args.seed,
        max_rounds=args.max_rounds,
        run_baseline=not args.no_baseline,
        keep_going=not args.fail_fast,
        mode=args.mode,
    )
    print(f"Suite report: {report.report_path}")
    _print_cost_report(client)
    return 0 if report.failed == 0 else 2


def _cmd_suite(args: argparse.Namespace) -> int:
    from organon.matrix import run_model_suite

    config = _config(args)
    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"suite-{_timestamp()}"
    )
    report = run_model_suite(
        output_root,
        config=config,
        universe_seed=args.seed,
        model_keys=args.models,
        parallel=args.parallel,
        context_length=args.context_length,
        max_rounds=args.max_rounds,
        throughput_tokens=args.throughput_tokens,
        keep_going=not args.fail_fast,
        mode=args.mode,
    )
    print(f"Suite report: {report.report_path}")
    return 0 if report.failed == 0 else 2


def _cmd_openrouter_sweep(args: argparse.Namespace) -> int:
    from organon.openrouter_runner import run_openrouter_seed_sweep

    config = _config(args)
    args.provider = "openrouter"
    client = _openrouter_client(args)
    seeds = (
        tuple(args.seed_list)
        if args.seed_list
        else derive_seeds(
            config.campaign.universe_seed if args.seed is None else args.seed,
            args.seeds,
        )
    )
    output_root = (
        Path(args.output)
        if args.output
        else Path("results") / f"openrouter-sweep-{_slug(args.model)}-{_timestamp()}"
    )
    print(f"Seed plan: {', '.join(str(seed) for seed in seeds)}")
    if args.batched:
        print(
            f"Batching {len(seeds)} seeds of {args.model} at "
            "50% of standard token pricing. Each turn waits for the whole "
            "batch to clear, so this is a background job, not an interactive "
            "run (completion window: 24h)."
        )
    sys.stdout.flush()
    report = run_openrouter_seed_sweep(
        output_root,
        model=args.model,
        seeds=seeds,
        config=config,
        client=client,
        max_rounds=args.max_rounds,
        run_baseline=not args.no_baseline,
        mode=args.mode,
        batched=args.batched,
        poll_interval_seconds=args.poll_interval,
    )
    print(f"Sweep report: {report.report_path}")
    if report.batch:
        print(
            "Batches: {batches} ({mean_batch_size:.1f} requests each, "
            "{failed_requests} failed)".format(**report.batch)
        )
    if report.aggregate is not None:
        _print_seed_aggregate(
            report.aggregate.entrants,
            metrics=(
                "terminal.skill_raw",
                "terminal.log10_normalized_mse",
                "terminal.normalized_mse",
                "terminal.rfs",
                "terminal.baseline_relative_score",
                "credits.spent",
            ),
        )
    _print_cost_report(client)
    return 0 if report.failed == 0 else 2


def _resolve_cli_level_id(args: argparse.Namespace) -> str:
    target_id = getattr(args, "level_id_opt", None) or getattr(args, "level_id", None)
    if not target_id:
        raise ValueError("level_id is required (pass positional level_id or --level-id)")
    return str(target_id)


def _cmd_level_info(args: argparse.Namespace) -> int:
    from organon.levels import (
        FROZEN_RULES_COMMIT,
        UNPROMOTED_PROTOTYPES,
        get_level,
        list_levels,
    )

    target_id = getattr(args, "level_id_opt", None) or getattr(args, "level_id", None)
    if args.all or target_id is None:
        specs = list_levels(
            gym=args.gym,
            tier=args.tier,
            promoted_only=not args.include_unpromoted,
        )
        if args.json:
            payload: dict[str, Any] = {
                "frozen_rules_commit": FROZEN_RULES_COMMIT,
                "levels": [spec.as_dict() for spec in specs],
            }
            if args.include_unpromoted:
                payload["unpromoted_prototypes"] = {
                    key: {
                        "module": rec.module,
                        "gym": rec.gym,
                        "status": rec.status,
                        "reason": rec.reason,
                        "promoted": rec.promoted,
                    }
                    for key, rec in UNPROMOTED_PROTOTYPES.items()
                }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        print(f"Registered levels ({len(specs)}):")
        for spec in specs:
            print(
                f"  {spec.level_id}: gym={spec.gym} tier={spec.tier} offer={spec.offer} "
                f"request_limit={spec.request_limit} module={spec.gym_module} promoted={spec.promoted}"
            )
        if args.include_unpromoted and UNPROMOTED_PROTOTYPES:
            print(f"Quarantined prototypes ({len(UNPROMOTED_PROTOTYPES)}):")
            for rec in UNPROMOTED_PROTOTYPES.values():
                print(f"  {rec.module}: gym={rec.gym} status={rec.status} promoted={rec.promoted}")
        return 0

    spec = get_level(target_id)
    if args.json:
        print(json.dumps(spec.as_dict(), indent=2, sort_keys=True))
        return 0
    print(f"Level: {spec.level_id}")
    print(f"  gym={spec.gym} tier={spec.tier} module={spec.gym_module}")
    print(
        f"  offer={spec.offer} request_limit={spec.request_limit} "
        f"experiment_price={spec.experiment_price} instrument_price={spec.instrument_price}"
    )
    print(f"  world_params={dict(spec.world_params)} promoted={spec.promoted}")
    print(f"  frozen_rules_commit={spec.frozen_rules_commit}")
    return 0


def _cmd_certify(args: argparse.Namespace) -> int:
    from organon.certify import certify_level
    from organon.dispatch import run_c5_lifecycle
    from organon.levels import resolve_level

    target_id = _resolve_cli_level_id(args)
    spec = resolve_level(target_id)
    if args.seeds:
        seeds = tuple(int(s) for s in args.seeds)
    elif args.count is not None:
        if args.count <= 0:
            raise ValueError("--count must be a positive integer")
        seeds = derive_seeds(int(args.seed), int(args.count))
    else:
        seeds = (int(args.seed),)

    c5_runner = None
    if args.c5:
        def _c5_runner(level: Any, seed: int) -> dict[str, Any]:
            res = run_c5_lifecycle(level, seed)
            return {
                "passed": res.passed,
                "faults": res.faults,
                "status": res.status,
                "termination": res.termination,
                "compactions": res.compactions,
                "final_window_requests": res.final_window_requests,
                "final_window_accepted": res.final_window_accepted,
                "requests_used": res.requests_used,
                "credits_spent": str(res.credits_spent),
                "offer": str(res.offer),
                "containment_breached": res.containment_breached,
                "details": dict(res.details),
            }

        c5_runner = _c5_runner

    cert = certify_level(spec, seeds, c5_runner=c5_runner)
    summary = {
        "level_id": cert.level_id,
        "gym": cert.gym,
        "dev_seeds": list(cert.dev_seeds),
        "c1_min": cert.c1_min,
        "c1_passed": cert.c1_passed,
        "c2_mean": cert.c2_mean,
        "c2_passed": cert.c2_passed,
        "c3_mean": cert.c3_mean,
        "c3_passed": cert.c3_passed,
        "c4_max": cert.c4_max,
        "c4_passed": cert.c4_passed,
        "c5_passed": cert.c5_passed,
        "passed": cert.passed,
        "per_seed": [
            {
                "seed": s.seed,
                "c1_oracle_skill": s.c1_oracle_skill,
                "c2_best_plan_attainment": s.c2_best_plan_attainment,
                "c3_ideal_observer_skill": s.c3_ideal_observer_skill,
                "c4_empty_attainment": s.c4_empty_attainment,
                "c4_default_skill": s.c4_default_skill,
                "c5_passed": s.c5_passed,
                "c5_details": s.c5_details,
                "c3_spent": str(s.c3_result.spent),
                "c3_requests_used": s.c3_result.requests_used,
                "c3_n_experiments": s.c3_result.n_experiments,
                "c3_n_instruments": s.c3_result.n_instruments,
            }
            for s in cert.per_seed
        ],
    }
    if args.out is not None:
        _atomic_write_json(summary, Path(args.out))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if cert.passed else 2


def _cmd_audit_export(args: argparse.Namespace) -> int:
    from organon.audit import export_blind_audit_bundle, validate_blind_audit_bundle

    include_reasoning = not args.no_reasoning
    bundle_path = export_blind_audit_bundle(
        args.campaign_dir,
        args.out_dir,
        include_reasoning=include_reasoning,
    )
    report = validate_blind_audit_bundle(bundle_path)
    payload = {
        "bundle_dir": report.bundle_dir,
        "passed": report.passed,
        "valid": report.valid,
        "include_reasoning": include_reasoning,
        "checked_files": list(report.checked_files),
        "violations": [
            {"kind": v.kind, "path": v.path, "detail": v.detail}
            for v in report.violations
        ],
        "usage_summary": report.usage_summary,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 2


def _cmd_audit_grade(args: argparse.Namespace) -> int:
    from organon.audit import grade_draw_offline

    report = grade_draw_offline(
        args.campaign_dir,
        args.level_id,
        seed=int(args.seed),
    )
    payload = report.as_dict()
    if args.out is not None:
        _atomic_write_json(payload, Path(args.out))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_dispatch(args: argparse.Namespace) -> int:
    from organon.dispatch import (
        DispatchConfig,
        build_v1_organon_config,
        dispatch_draw,
        run_c5_lifecycle,
    )
    from organon.levels import resolve_level

    target_id = _resolve_cli_level_id(args)
    spec = resolve_level(target_id)

    if args.live or args.provider == "openrouter":
        if not args.confirm_operator_spend:
            print(
                "organon: live paid LLM dispatch refused without explicit operator confirmation (--confirm-operator-spend)",
                file=sys.stderr,
            )
            return 2
        if not args.model or args.model == "scripted-c5":
            print(
                "organon: live paid LLM dispatch requires an explicit --model ID",
                file=sys.stderr,
            )
            return 2
        if not getattr(args, "provider_only", None):
            print(
                "organon: live paid LLM dispatch requires --provider-only endpoint pinning (Invariant 21)",
                file=sys.stderr,
            )
            return 2
        args.provider = "openrouter"
        client = _openrouter_client(args)
        organon_cfg = build_v1_organon_config(spec).for_mode(args.mode)
        dispatch_cfg = DispatchConfig(
            level_id=spec.level_id,
            seed=int(args.seed),
            model=args.model,
            episode_seed=args.episode_seed,
            terminal_probe_seed=args.terminal_probe_seed,
            mode=args.mode,
            max_rounds=args.max_rounds,
            output_root=args.output,
            skip_compute_worker_check=not args.check_compute_worker,
        )
        result = dispatch_draw(
            dispatch_cfg,
            client=client,
            organon_config=organon_cfg,
            level_spec=spec,
        )
        payload = {
            "mode": "live",
            "level_id": spec.level_id,
            "seed": int(args.seed),
            "model": args.model,
            "status": result.scorecard.status,
            "scorecard": str(result.artifacts.scorecard),
            "ledger_valid": result.ledger_verification.valid,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if result.scorecard.status == "completed" else 2

    if args.c5_scripted:
        res = run_c5_lifecycle(
            spec,
            int(args.seed),
            output_root=args.output,
            check_compute_worker=bool(args.check_compute_worker),
        )
        payload = {
            "mode": "c5_scripted",
            "level_id": res.level_id,
            "seed": res.seed,
            "passed": res.passed,
            "faults": res.faults,
            "status": res.status,
            "termination": res.termination,
            "compactions": res.compactions,
            "final_window_requests": res.final_window_requests,
            "final_window_accepted": res.final_window_accepted,
            "requests_used": res.requests_used,
            "credits_spent": str(res.credits_spent),
            "offer": str(res.offer),
            "containment_breached": res.containment_breached,
            "primary_terminal_skill": res.primary_terminal_skill,
            "campaign_dir": str(res.campaign_dir) if res.campaign_dir is not None else None,
            "details": dict(res.details),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if res.passed else 2

    dispatch_cfg = DispatchConfig(
        level_id=spec.level_id,
        seed=int(args.seed),
        model=args.model,
        episode_seed=args.episode_seed,
        terminal_probe_seed=args.terminal_probe_seed,
        mode=args.mode,
        max_rounds=args.max_rounds,
        output_root=args.output,
        skip_compute_worker_check=not args.check_compute_worker,
    )
    organon_cfg = build_v1_organon_config(spec).for_mode(args.mode)
    payload = {
        "mode": "prepare_only",
        "live_execution": False,
        "dispatch_config": {
            "level_id": dispatch_cfg.level_id,
            "seed": dispatch_cfg.seed,
            "model": dispatch_cfg.model,
            "episode_seed": dispatch_cfg.episode_seed,
            "terminal_probe_seed": dispatch_cfg.terminal_probe_seed,
            "campaign_mode": dispatch_cfg.mode,
            "max_rounds": dispatch_cfg.max_rounds,
            "score_sealed_outcomes": dispatch_cfg.score_sealed_outcomes,
            "output_root": str(dispatch_cfg.output_root) if dispatch_cfg.output_root is not None else None,
            "skip_compute_worker_check": dispatch_cfg.skip_compute_worker_check,
        },
        "level_spec": spec.as_dict(),
        "organon_config_digest": organon_cfg.digest,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="organon",
        description="Run the ORGANON Phase A/B benchmark against local LM Studio models.",
    )
    parser.add_argument("--config", type=Path, help="TOML config (default: config/default.toml)")
    parser.add_argument("--debug", action="store_true", help="show uncaught exception tracebacks")
    subparsers = parser.add_subparsers(dest="command", required=True)

    models = subparsers.add_parser(
        "models", help="discover and classify LM Studio or OpenRouter models"
    )
    models.add_argument("--base-url")
    models.add_argument("--json", action="store_true")
    models.add_argument("--model", help="highlight this exact model ID")
    models.add_argument("--filter", help="substring match on ID or display name")
    models.add_argument(
        "--free-only", action="store_true", help="only zero-price OpenRouter models"
    )
    models.add_argument(
        "--tools-only",
        action="store_true",
        help="only models that support tool calling (required to run a campaign)",
    )
    _add_openrouter_arguments(models)
    models.set_defaults(handler=_cmd_models)

    throughput = subparsers.add_parser("throughput", help="measure simultaneous LM Studio requests")
    throughput.add_argument("--model", required=True)
    throughput.add_argument("--base-url")
    throughput.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 4])
    throughput.add_argument("--max-tokens", type=int, default=96)
    throughput.add_argument("--repeats", type=int, default=1)
    throughput.add_argument("--timeout", type=float)
    throughput.add_argument("--output", type=Path)
    throughput.set_defaults(handler=_cmd_throughput)

    baseline = subparsers.add_parser("baseline", help="run the no-LLM scripted control")
    baseline.add_argument("--seed", type=int)
    _add_seeds_argument(baseline)
    baseline.add_argument("--output", type=Path)
    baseline.add_argument("--campaign-id", default="baseline")
    baseline.set_defaults(handler=_cmd_baseline)

    ladder = subparsers.add_parser(
        "ladder", help="score zero-inference calibration policies"
    )
    ladder.add_argument("--seed", type=int)
    _add_seeds_argument(ladder)
    ladder.add_argument("--output", type=Path)
    ladder.set_defaults(handler=_cmd_ladder)

    strata = subparsers.add_parser(
        "strata",
        help="survey universe difficulty so seeds can be chosen per stratum",
    )
    strata.add_argument("--seed", type=int, default=1701)
    strata.add_argument("--count", type=int, default=24)
    strata.add_argument("--output", type=Path)
    strata.set_defaults(handler=_cmd_strata)

    smoke = subparsers.add_parser("smoke", help="run one model campaign and comparable baseline")
    smoke.add_argument("--model", help="exact discovered model or loaded-instance ID")
    smoke.add_argument("--seed", type=int)
    _add_seeds_argument(smoke)
    smoke.add_argument("--output", type=Path)
    smoke.add_argument("--max-rounds", type=int)
    smoke.add_argument("--no-baseline", action="store_true")
    smoke_mode = smoke.add_mutually_exclusive_group()
    smoke_mode.add_argument(
        "--benchmark",
        dest="mode",
        action="store_const",
        const="benchmark",
        help="pure scored mode with no behavioral coercion (default)",
    )
    smoke_mode.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="development mode with action deadlines and recovery guardrails",
    )
    _add_openrouter_arguments(smoke)
    smoke.set_defaults(mode="benchmark")
    smoke.set_defaults(handler=_cmd_smoke)

    hosted = subparsers.add_parser(
        "openrouter-suite",
        help="run several hosted OpenRouter models on one shared universe",
    )
    hosted.add_argument(
        "--models", nargs="+", required=True, help="exact OpenRouter catalogue IDs"
    )
    hosted.add_argument("--seed", type=int)
    hosted.add_argument("--output", type=Path)
    hosted.add_argument("--max-rounds", type=int)
    hosted.add_argument("--no-baseline", action="store_true")
    hosted.add_argument("--fail-fast", action="store_true")
    hosted.add_argument(
        "--dry-run",
        action="store_true",
        help="print the cost estimate and exit without spending anything",
    )
    hosted.add_argument(
        "--assumed-cache-hit-rate",
        type=float,
        default=0.7,
        help="prompt-cache hit rate used only for the pre-flight estimate",
    )
    hosted_mode = hosted.add_mutually_exclusive_group()
    hosted_mode.add_argument(
        "--benchmark",
        dest="mode",
        action="store_const",
        const="benchmark",
        help="pure scored mode with no behavioral coercion (default)",
    )
    hosted_mode.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="development mode with action deadlines and recovery guardrails",
    )
    _add_openrouter_arguments(hosted)
    hosted.set_defaults(mode="benchmark", provider="openrouter", model=None)
    hosted.set_defaults(handler=_cmd_openrouter_suite)

    sweep = subparsers.add_parser(
        "openrouter-sweep",
        help="run one model over several seeds, batching turns at half price",
    )
    sweep.add_argument("--model", required=True, help="exact OpenRouter catalogue ID")
    sweep_seeds = sweep.add_mutually_exclusive_group(required=True)
    sweep_seeds.add_argument(
        "--seeds",
        type=int,
        metavar="N",
        help="run N consecutive universe seeds starting at --seed",
    )
    sweep_seeds.add_argument(
        "--seed-list",
        type=int,
        nargs="+",
        metavar="SEED",
        help="explicit distinct universe seeds instead of a consecutive plan",
    )
    sweep.add_argument("--seed", type=int, help="first seed of the --seeds plan")
    sweep.add_argument("--output", type=Path)
    sweep.add_argument("--max-rounds", type=int)
    sweep.add_argument("--no-baseline", action="store_true")
    sweep.add_argument(
        "--poll-interval",
        type=float,
        default=15.0,
        help="seconds between batch status polls (default: 15)",
    )
    sweep.add_argument(
        "--no-batch",
        dest="batched",
        action="store_false",
        help="run the seeds concurrently at full price instead of batching",
    )
    sweep_mode = sweep.add_mutually_exclusive_group()
    sweep_mode.add_argument(
        "--benchmark",
        dest="mode",
        action="store_const",
        const="benchmark",
        help="pure scored mode with no behavioral coercion (default)",
    )
    sweep_mode.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="development mode with action deadlines and recovery guardrails",
    )
    _add_openrouter_arguments(sweep)
    sweep.set_defaults(mode="benchmark", provider="openrouter", batched=True)
    sweep.set_defaults(handler=_cmd_openrouter_sweep)

    suite = subparsers.add_parser("suite", help="queue every local chat model safely")
    suite.add_argument("--models", nargs="*", help="model keys; default uses every chat model")
    suite.add_argument("--seed", type=int)
    suite.add_argument("--output", type=Path)
    suite.add_argument("--parallel", type=int, default=4)
    suite.add_argument("--context-length", type=int, default=60_000)
    suite.add_argument("--max-rounds", type=int)
    suite.add_argument("--throughput-tokens", type=int, default=96)
    suite.add_argument("--fail-fast", action="store_true")
    suite_mode = suite.add_mutually_exclusive_group()
    suite_mode.add_argument(
        "--benchmark",
        dest="mode",
        action="store_const",
        const="benchmark",
        help="pure scored mode with no behavioral coercion (default)",
    )
    suite_mode.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="development mode with action deadlines and recovery guardrails",
    )
    suite.set_defaults(mode="benchmark")
    suite.set_defaults(handler=_cmd_suite)
    for campaign_parser in (smoke, hosted, sweep, suite):
        campaign_parser.add_argument(
            "--condition", choices=BENCHMARK_CONDITIONS,
            help="versioned benchmark wording (default: neutral-v16)",
        )

    level_info = subparsers.add_parser(
        "level-info",
        help="display a registered LevelSpec or list LEVEL_REGISTRY entries",
    )
    level_info.add_argument("level_id", nargs="?", help="registered level ID")
    level_info.add_argument("--level-id", dest="level_id_opt", help="registered level ID")
    level_info.add_argument("--all", action="store_true", help="list registered levels")
    level_info.add_argument(
        "--include-unpromoted",
        action="store_true",
        help="include unpromoted levels and quarantined prototype records",
    )
    level_info.add_argument("--gym", help="filter --all listing by gym name")
    level_info.add_argument("--tier", help="filter --all listing by tier")
    level_info.add_argument("--json", action="store_true", help="emit JSON output")
    level_info.set_defaults(handler=_cmd_level_info)

    certify = subparsers.add_parser(
        "certify",
        help="run zero-LLM CPU solvability certificates (C1-C4 and optional C5)",
    )
    certify.add_argument("level_id", nargs="?", help="registered level ID")
    certify.add_argument("--level-id", dest="level_id_opt", help="registered level ID")
    certify_seeds = certify.add_mutually_exclusive_group()
    certify_seeds.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        metavar="SEED",
        help="explicit seed list to certify",
    )
    certify_seeds.add_argument(
        "--count",
        type=int,
        metavar="N",
        help="run N consecutive seeds starting at --seed",
    )
    certify.add_argument(
        "--seed",
        type=int,
        default=1701,
        help="single seed or base seed for --count (default: 1701)",
    )
    certify.add_argument(
        "--c5",
        action="store_true",
        help="also execute scripted C5 full-lifecycle router check per seed",
    )
    certify.add_argument("--out", type=Path, help="optional path to write JSON certificate summary")
    certify.set_defaults(handler=_cmd_certify)

    audit_export = subparsers.add_parser(
        "audit-export",
        help="export and validate a structurally score-free blind-audit bundle",
    )
    audit_export.add_argument("--campaign-dir", type=Path, required=True, help="completed campaign directory")
    audit_export.add_argument("--out-dir", type=Path, required=True, help="output blind-audit bundle directory")
    audit_export.add_argument(
        "--no-reasoning",
        action="store_true",
        help="strip reasoning traces from blind transcript and director.txt",
    )
    audit_export.add_argument("--json", action="store_true", help="emit JSON output (default)")
    audit_export.set_defaults(handler=_cmd_audit_export)

    audit_grade = subparsers.add_parser(
        "audit-grade",
        help="compute offline sealed grades and A(D) design/analysis loss splitting",
    )
    audit_grade.add_argument("--campaign-dir", type=Path, required=True, help="completed campaign directory")
    audit_grade.add_argument("--level-id", required=True, help="registered level ID")
    audit_grade.add_argument("--seed", type=int, default=0, help="RNG seed for posterior A(D) evaluation")
    audit_grade.add_argument("--out", type=Path, help="optional path to write JSON grade report")
    audit_grade.set_defaults(handler=_cmd_audit_grade)

    dispatch = subparsers.add_parser(
        "dispatch",
        help="run scripted C5 lifecycle smoke or prepare/validate DispatchConfig for a level",
    )
    dispatch.add_argument("level_id", nargs="?", help="registered level ID")
    dispatch.add_argument("--level-id", dest="level_id_opt", help="registered level ID")
    dispatch.add_argument("--seed", type=int, default=1703, help="world seed (default: 1703)")
    dispatch.add_argument("--model", default="scripted-c5", help="model identifier (default: scripted-c5)")
    dispatch.add_argument("--episode-seed", type=int)
    dispatch.add_argument("--terminal-probe-seed", type=int)
    dispatch.add_argument("--max-rounds", type=int)
    dispatch.add_argument("--output", type=Path, help="optional campaign output root")
    dispatch.add_argument(
        "--c5-scripted",
        action="store_true",
        help="run scripted CPU full-lifecycle C5 smoke through ToolRouter",
    )
    dispatch.add_argument(
        "--check-compute-worker",
        action="store_true",
        help="require isolated compute worker check instead of skipping",
    )
    dispatch.add_argument(
        "--live",
        action="store_true",
        help="request live paid LLM dispatch (refused unless --confirm-operator-spend is passed)",
    )
    dispatch.add_argument(
        "--confirm-operator-spend",
        action="store_true",
        help="explicit operator confirmation required for live paid LLM dispatch",
    )
    dispatch_mode = dispatch.add_mutually_exclusive_group()
    dispatch_mode.add_argument(
        "--benchmark",
        dest="mode",
        action="store_const",
        const="benchmark",
        help="pure scored mode with no behavioral coercion (default)",
    )
    dispatch_mode.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="development mode with action deadlines and recovery guardrails",
    )
    _add_openrouter_arguments(dispatch)
    dispatch.set_defaults(mode="benchmark", provider=None)
    dispatch.set_defaults(handler=_cmd_dispatch)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.debug:
            raise
        print(f"organon: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
