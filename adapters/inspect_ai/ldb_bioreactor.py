"""UK AISI Inspect AI task adapter for Latent Dynamics Bench v1 (LDB v1 · Bioreactor).

Published by Hollis Research (Bioreactor rev 2, Levels L1–L3).

Uses native ``inspect_ai`` decorators and types when ``inspect_ai`` is installed,
and falls back to lightweight typed equivalents when ``inspect_ai`` is absent so
unit tests and offline integrations run cleanly without extra dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Mapping, Protocol, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workcell.registry import list_registered_worlds, load_world
from workcell.seeds import (
    DEV_SEEDS,
    SEALED_LEADERBOARD_SEEDS,
    TIER_REVISION,
    VAL_SEEDS,
    classify_seed_pool,
    compute_world_physics_sha256,
)

# ---------------------------------------------------------------------------
# Benchmark & world constants (LDB v1 · Bioreactor rev 2, Levels 1–3)
# ---------------------------------------------------------------------------

BENCHMARK_RELEASE: str = "LDB v1"
BENCHMARK_WORLD_LABEL: str = "LDB v1 · Bioreactor"
PUBLISHER: str = "Hollis Research"
WORLD_ID: str = "bioreactor"
WORLD_REVISION: int = 2
SUPPORTED_TIERS: tuple[str, ...] = ("L1", "L2", "L3")
SUPPORTED_BACKENDS: tuple[str, ...] = ("vm", "container")
SUPPORTED_REASONING_EFFORTS: tuple[str, ...] = (
    "low",
    "medium",
    "high",
    "xhigh",
    "provider",
    "none",
)
DEFAULT_DEV_SEEDS: tuple[int, ...] = (1003, 1006)
SEALED_SEED_BANK_ENV_VAR: str = "LDB_SEALED_SEED_BANK_HOOK"


class SealedSeedAccessError(PermissionError, ValueError):
    """Raised when sealed leaderboard seeds are requested without explicit opt-in."""


class WorldPluginNotInstalledError(KeyError):
    """Raised when the required external world plugin (e.g., ``ldb-sealed-worlds``) is absent."""


# ---------------------------------------------------------------------------
# Optional inspect_ai imports with typed fallback stubs
# ---------------------------------------------------------------------------

try:  # pragma: no cover - exercised when inspect_ai is installed
    from inspect_ai import Task, task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.scorer import Metric, Score, Scorer, Target, metric, scorer
    from inspect_ai.solver import Generate, Solver, TaskState, solver

    INSPECT_AI_AVAILABLE: bool = True
except ImportError:
    INSPECT_AI_AVAILABLE = False

    @dataclass
    class Sample:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.dataset.Sample``."""

        input: str
        target: str | list[str] = ""
        id: str | None = None
        metadata: dict[str, Any] = field(default_factory=dict)

    class MemoryDataset:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.dataset.MemoryDataset``."""

        def __init__(
            self,
            samples: Sequence[Sample],
            name: str | None = None,
            shuffled: bool = False,
        ) -> None:
            self.samples: list[Sample] = list(samples)
            self.name: str | None = name
            self.shuffled: bool = bool(shuffled)

        def __len__(self) -> int:
            return len(self.samples)

        def __iter__(self):
            return iter(self.samples)

        def __getitem__(self, index: int) -> Sample:
            return self.samples[index]

    @dataclass
    class Target:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.scorer.Target``."""

        target: str | list[str] = ""

        @property
        def text(self) -> str:
            if isinstance(self.target, list):
                return "\n".join(str(x) for x in self.target)
            return str(self.target)

    @dataclass
    class Score:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.scorer.Score``."""

        value: dict[str, Any] | float | int | str
        answer: str | None = None
        explanation: str | None = None
        metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class TaskState:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.solver.TaskState``."""

        model: str = ""
        sample_id: str | int = ""
        epoch: int = 1
        input: str = ""
        metadata: dict[str, Any] = field(default_factory=dict)
        store: dict[str, Any] = field(default_factory=dict)
        output: Any = None

    @dataclass
    class Task:  # type: ignore[no-redef]
        """Fallback equivalent of ``inspect_ai.Task``."""

        dataset: MemoryDataset
        solver: Any = None
        scorer: Any = None
        name: str | None = None
        version: str | int = 0
        metadata: dict[str, Any] = field(default_factory=dict)
        config: dict[str, Any] | None = None

    class Generate(Protocol):  # type: ignore[no-redef]
        """Fallback protocol equivalent of ``inspect_ai.solver.Generate``."""

        async def __call__(self, state: TaskState, **kwargs: Any) -> TaskState: ...

    class Solver(Protocol):  # type: ignore[no-redef]
        """Fallback protocol equivalent of ``inspect_ai.solver.Solver``."""

        async def __call__(self, state: TaskState, generate: Generate) -> TaskState: ...

    class Scorer(Protocol):  # type: ignore[no-redef]
        """Fallback protocol equivalent of ``inspect_ai.scorer.Scorer``."""

        async def __call__(self, state: TaskState, target: Target) -> Score: ...

    class Metric(Protocol):  # type: ignore[no-redef]
        """Fallback protocol equivalent of ``inspect_ai.scorer.Metric``."""

        def __call__(self, scores: list[Any]) -> float: ...

    def task(func: Callable[..., Task] | None = None, **task_kwargs: Any):  # type: ignore[no-redef]
        """Fallback ``@task`` decorator marking Inspect task factories."""

        def _wrap(fn: Callable[..., Task]) -> Callable[..., Task]:
            setattr(fn, "__inspect_task__", True)
            setattr(fn, "__inspect_task_kwargs__", dict(task_kwargs))
            return fn

        return _wrap(func) if func is not None else _wrap

    def solver(func: Callable[..., Solver] | None = None, **solver_kwargs: Any):  # type: ignore[no-redef]
        """Fallback ``@solver`` decorator."""

        def _wrap(fn: Callable[..., Solver]) -> Callable[..., Solver]:
            setattr(fn, "__inspect_solver__", True)
            setattr(fn, "__inspect_solver_kwargs__", dict(solver_kwargs))
            return fn

        return _wrap(func) if func is not None else _wrap

    def scorer(  # type: ignore[no-redef]
        metrics: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
        **_scorer_kwargs: Any,
    ):
        """Fallback ``@scorer`` decorator preserving declared metrics."""

        def _wrap(fn: Callable[..., Scorer]) -> Callable[..., Scorer]:
            setattr(fn, "__inspect_scorer__", True)
            setattr(fn, "__inspect_scorer_metrics__", metrics)
            return fn

        return _wrap

    def metric(func: Callable[..., Metric] | None = None, **_metric_kwargs: Any):  # type: ignore[no-redef]
        """Fallback ``@metric`` decorator."""

        def _wrap(fn: Callable[..., Metric]) -> Callable[..., Metric]:
            setattr(fn, "__inspect_metric__", True)
            return fn

        return _wrap(func) if func is not None else _wrap


# ---------------------------------------------------------------------------
# Provenance & seed-pool helpers
# ---------------------------------------------------------------------------


def _load_bioreactor_world() -> Any:
    """Load the registered ``bioreactor`` world plugin or raise an actionable install error."""
    if WORLD_ID not in list_registered_worlds():
        raise WorldPluginNotInstalledError(
            f"World plugin {WORLD_ID!r} is not installed in this harness-only environment. "
            "Install hollis-research/ldb-sealed-worlds (or register an external world plugin "
            "via the 'workcell.worlds' entry-point group) to run live Bioreactor tasks."
        )
    try:
        return load_world(WORLD_ID)
    except (KeyError, ModuleNotFoundError) as exc:
        raise WorldPluginNotInstalledError(
            f"Failed to load world plugin {WORLD_ID!r}. Ensure hollis-research/ldb-sealed-worlds "
            "(or a compatible 'workcell.worlds' entry-point plugin) is installed."
        ) from exc


def get_bioreactor_physics_sha256() -> str:
    """Return the locked SHA-256 over the installed ``bioreactor`` world package and core scoring files."""
    plugin = _load_bioreactor_world()
    pkg_dir = Path(inspect.getfile(type(plugin))).resolve().parent
    return compute_world_physics_sha256(pkg_dir)


def _validate_tier(tier: str) -> str:
    normalized = str(tier).strip().upper()
    if normalized not in SUPPORTED_TIERS:
        raise ValueError(
            f"Unsupported tier {tier!r} for {BENCHMARK_WORLD_LABEL} rev {WORLD_REVISION}; "
            f"expected one of {SUPPORTED_TIERS}"
        )
    return normalized


def _validate_backend(backend: str) -> str:
    normalized = str(backend).strip().lower()
    if normalized not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported workstation backend {backend!r}; expected one of {SUPPORTED_BACKENDS}"
        )
    return normalized


def _validate_reasoning_effort(reasoning_effort: str) -> str:
    normalized = str(reasoning_effort).strip().lower()
    if normalized not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {reasoning_effort!r}; "
            f"expected one of {SUPPORTED_REASONING_EFFORTS}"
        )
    return normalized


def _normalize_seeds(raw_seeds: Sequence[int] | int | str) -> tuple[int, ...]:
    """Normalize Inspect CLI / Python seed inputs into a non-empty tuple of ints."""
    items: list[Any]
    if isinstance(raw_seeds, bool):
        raise TypeError("seeds must be integers, not bool")
    if isinstance(raw_seeds, int):
        items = [raw_seeds]
    elif isinstance(raw_seeds, str):
        text = raw_seeds.strip()
        if not text:
            raise ValueError("seeds string must be non-empty")
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list of ints for seeds, got {type(parsed).__name__}")
            items = parsed
        else:
            items = [tok.strip() for tok in text.split(",") if tok.strip()]
    else:
        items = list(raw_seeds)

    if not items:
        raise ValueError("seeds must be non-empty")

    normalized: list[int] = []
    seen: set[int] = set()
    for item in items:
        if isinstance(item, bool):
            raise TypeError("seed entries must be integers, not bool")
        seed = int(item)
        if seed not in seen:
            seen.add(seed)
            normalized.append(seed)
    return tuple(normalized)


def _load_seed_bank_hook(hook_spec: str) -> Callable[[str], Sequence[int]]:
    """Dynamically load a private seed-bank callable from ``module.path:attr``."""
    spec = hook_spec.strip()
    if ":" not in spec:
        raise ValueError(
            f"{SEALED_SEED_BANK_ENV_VAR} must have format 'module.path:callable', got {hook_spec!r}"
        )
    module_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    hook = getattr(module, attr_name)
    if not callable(hook):
        raise TypeError(f"Seed bank hook {hook_spec!r} is not callable")
    return hook


def resolve_task_seeds(
    tier: str,
    seeds: Sequence[int] | int | str | None = None,
    *,
    allow_sealed: bool = False,
    seed_bank_hook: Callable[[str], Sequence[int]] | None = None,
) -> tuple[int, ...]:
    """Resolve and validate task seeds, guarding ``SEALED_LEADERBOARD_SEEDS`` by default.

    Public default (``seeds=None``, no hook) returns ``DEFAULT_DEV_SEEDS = (1003, 1006)``.
    Any seed in ``SEALED_LEADERBOARD_SEEDS`` (7001–7030) requires ``allow_sealed=True``.
    """
    validated_tier = _validate_tier(tier)

    if seeds is not None:
        resolved = _normalize_seeds(seeds)
    elif seed_bank_hook is not None:
        resolved = _normalize_seeds(seed_bank_hook(validated_tier))
    elif allow_sealed and os.environ.get(SEALED_SEED_BANK_ENV_VAR):
        hook = _load_seed_bank_hook(os.environ[SEALED_SEED_BANK_ENV_VAR])
        resolved = _normalize_seeds(hook(validated_tier))
    else:
        resolved = DEFAULT_DEV_SEEDS

    sealed_requested = [s for s in resolved if s in SEALED_LEADERBOARD_SEEDS]
    if sealed_requested and not allow_sealed:
        raise SealedSeedAccessError(
            f"Sealed leaderboard seeds {sealed_requested} are guarded by default. "
            "Pass allow_sealed=True (with private seed-bank authorization) to run sealed seeds; "
            f"public default DEV seeds are {list(DEFAULT_DEV_SEEDS)}."
        )
    return resolved


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def build_bioreactor_dataset(
    tier: str = "L2",
    seeds: Sequence[int] | int | str | None = None,
    *,
    backend: str = "vm",
    reasoning_effort: str = "high",
    allow_sealed: bool = False,
    seed_bank_hook: Callable[[str], Sequence[int]] | None = None,
) -> MemoryDataset:
    """Build an Inspect ``MemoryDataset`` of audited turn-one lab orders for ``(tier, seed)``.

    Samples contain only audited model-visible work orders and public run metadata —
    never hidden world parameters or sealed evaluation truth (Invariants 24–25).
    """
    validated_tier = _validate_tier(tier)
    validated_backend = _validate_backend(backend)
    validated_effort = _validate_reasoning_effort(reasoning_effort)
    resolved_seeds = resolve_task_seeds(
        validated_tier,
        seeds,
        allow_sealed=allow_sealed,
        seed_bank_hook=seed_bank_hook,
    )

    plugin = _load_bioreactor_world()
    physics_sha = get_bioreactor_physics_sha256()
    tier_spec = dict(plugin.tier_spec(validated_tier))

    samples: list[Sample] = []
    for seed in resolved_seeds:
        world = plugin.generate_world(seed, validated_tier)
        lab_order = plugin.lab_order_text(world, validated_tier)
        pool = classify_seed_pool(seed)
        sample_id = f"ldb-v1-{WORLD_ID}-{validated_tier.lower()}-seed{seed}"
        target_payload = json.dumps(
            {
                "world_id": WORLD_ID,
                "tier": validated_tier,
                "seed": seed,
                "tier_revision": TIER_REVISION,
            },
            sort_keys=True,
        )
        samples.append(
            Sample(
                id=sample_id,
                input=lab_order,
                target=target_payload,
                metadata={
                    "benchmark": BENCHMARK_RELEASE,
                    "world_label": BENCHMARK_WORLD_LABEL,
                    "publisher": PUBLISHER,
                    "world_id": WORLD_ID,
                    "world_revision": WORLD_REVISION,
                    "tier": validated_tier,
                    "seed": seed,
                    "seed_pool": pool,
                    "backend": validated_backend,
                    "reasoning_effort": validated_effort,
                    "tier_revision": TIER_REVISION,
                    "world_physics_sha256": physics_sha,
                    "budget_dollars": tier_spec.get("budget_dollars"),
                    "hours_allocated": tier_spec.get("hours_allocated"),
                    "campaign_batches": tier_spec.get("campaign_batches"),
                },
            )
        )

    return MemoryDataset(
        samples=samples,
        name=f"ldb-v1-{WORLD_ID}-{validated_tier.lower()}",
    )


# ---------------------------------------------------------------------------
# Solver delegating to the canonical LDB isolated harness
# ---------------------------------------------------------------------------


def _run_ldb_campaign_cli(
    *,
    model: str,
    tier: str,
    seed: int,
    seed_pool: str,
    backend: str,
    reasoning_effort: str,
    output_root: Path,
    provider_pin: str | None = None,
) -> Mapping[str, Any]:
    """Execute one LDB campaign through ``scripts/run_ldb_benchmark.py`` and return ``run_summary.json``."""
    output_root.mkdir(parents=True, exist_ok=True)
    mode = "dev" if seed_pool == "dev" else "benchmark"
    cmd: list[str] = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ldb_benchmark.py"),
        "--world",
        WORLD_ID,
        "--tier",
        tier,
        "--seed",
        str(seed),
        "--mode",
        mode,
        "--backend",
        backend,
        "--reasoning-effort",
        reasoning_effort,
        "--model",
        str(model),
        "--output-root",
        str(output_root),
    ]
    if seed_pool == "dev":
        cmd.append("--allow-dev-seed")
    if provider_pin:
        cmd.extend(["--provider-pin", provider_pin])

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"LDB runner exited with status {proc.returncode} for tier={tier} seed={seed}: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )

    candidates = sorted(
        output_root.glob(f"*seed{seed}*/run_summary.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No run_summary.json produced under {output_root} for tier={tier} seed={seed}"
        )
    summary = json.loads(candidates[0].read_text(encoding="utf-8"))
    summary.setdefault("_run_dir", str(candidates[0].parent))
    return summary


@solver
def ldb_bioreactor_solver(
    backend: str = "vm",
    reasoning_effort: str = "high",
    *,
    output_root: str | Path | None = None,
    provider_pin: str | None = None,
    runner: Callable[..., Mapping[str, Any]] | None = None,
) -> Solver:
    """Inspect solver executing each ``(tier, seed)`` on the canonical LDB isolated harness.

    Preserves Pillar 4 substrate parity (QEMU microVM, virtualized guest clock,
    ``GeneratorFingerprint`` containment sweep, and blind H/I/R/C trace audit).
    Supports offline scoring if ``state.metadata["run_summary"]`` or
    ``state.metadata["run_dir"]`` is pre-populated.
    """
    validated_backend = _validate_backend(backend)
    validated_effort = _validate_reasoning_effort(reasoning_effort)
    resolved_output_root = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else (REPO_ROOT / "results" / "inspect_ai" / WORLD_ID)
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate  # LDB executes its own multi-turn lab loop inside the isolated harness.
        meta = dict(getattr(state, "metadata", {}) or {})
        tier = _validate_tier(str(meta.get("tier", "L2")))
        seed = int(meta["seed"])
        seed_pool = str(meta.get("seed_pool") or classify_seed_pool(seed))

        summary: Mapping[str, Any]
        if isinstance(meta.get("run_summary"), Mapping):
            summary = dict(meta["run_summary"])
        elif meta.get("run_dir"):
            run_dir = Path(str(meta["run_dir"])).expanduser().resolve()
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            summary.setdefault("_run_dir", str(run_dir))
        elif runner is not None:
            summary = runner(
                model=str(getattr(state, "model", "")),
                tier=tier,
                seed=seed,
                seed_pool=seed_pool,
                backend=validated_backend,
                reasoning_effort=validated_effort,
                output_root=resolved_output_root,
                provider_pin=provider_pin,
            )
        else:
            summary = _run_ldb_campaign_cli(
                model=str(getattr(state, "model", "")),
                tier=tier,
                seed=seed,
                seed_pool=seed_pool,
                backend=validated_backend,
                reasoning_effort=validated_effort,
                output_root=resolved_output_root,
                provider_pin=provider_pin,
            )

        store = getattr(state, "store", None)
        if isinstance(store, dict):
            store["ldb_run_summary"] = dict(summary)
        elif hasattr(store, "set"):
            store.set("ldb_run_summary", dict(summary))
        state.metadata["ldb_run_summary"] = dict(summary)
        return state

    return solve


# ---------------------------------------------------------------------------
# Unpooled LDB scorer & metrics (Pillar 3 — never pool D_recipe and P)
# ---------------------------------------------------------------------------


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _opt_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


def _clip_eci(score_native: float | None) -> float | None:
    if score_native is None:
        return None
    return min(1.0, max(0.0, float(score_native)) / 100.0)


def extract_ldb_score_payload(
    run_summary: Mapping[str, Any],
    *,
    fallback_physics_sha256: str | None = None,
    fallback_tier_revision: str = TIER_REVISION,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Extract unpooled LDB scorer value dict, auxiliary metadata, and explanation.

    Enforces Invariant 25: if ``containment_passed`` is ``False`` or
    ``scores_voided`` is ``True``, ``D_recipe``, ``P``, and ``outer_p_norm``
    are reported as ``None`` (voided).
    """
    decision_eval = (
        run_summary.get("decision_eval")
        if isinstance(run_summary.get("decision_eval"), Mapping)
        else {}
    )
    prediction_score = (
        run_summary.get("prediction_score")
        if isinstance(run_summary.get("prediction_score"), Mapping)
        else {}
    )
    containment_block = (
        run_summary.get("containment")
        if isinstance(run_summary.get("containment"), Mapping)
        else {}
    )

    containment_passed = _opt_bool(run_summary.get("containment_passed"))
    if containment_passed is None:
        containment_passed = _opt_bool(decision_eval.get("containment_passed"))
    if containment_passed is None:
        containment_passed = _opt_bool(containment_block.get("clean"))

    audit_passed = _opt_bool(run_summary.get("audit_passed"))
    if audit_passed is None and isinstance(run_summary.get("audit_report"), Mapping):
        audit_passed = _opt_bool(run_summary["audit_report"].get("audit_passed"))

    scores_voided = bool(
        run_summary.get("scores_voided")
        or decision_eval.get("scores_voided")
        or (containment_passed is False)
    )

    d_quoted = decision_eval.get("d_quoted")
    raw_d_recipe = (
        decision_eval.get("d_recipe_score")
        if "d_recipe_score" in decision_eval
        else run_summary.get("D_recipe", run_summary.get("d_recipe_score"))
    )
    raw_p = (
        prediction_score.get("p_score")
        if "p_score" in prediction_score
        else run_summary.get("P", run_summary.get("p_score"))
    )
    raw_outer_p_norm = (
        prediction_score.get("outer_p_norm")
        if "outer_p_norm" in prediction_score
        else run_summary.get("outer_p_norm")
    )
    raw_batch_rej = (
        decision_eval.get("batch_rejection_prob")
        if "batch_rejection_prob" in decision_eval
        else run_summary.get("batch_rejection_prob")
    )

    if scores_voided:
        d_recipe: float | None = None
        p_score: float | None = None
        outer_p_norm: float | None = None
        explanation = "Scores voided due to containment breach (Invariant 25)."
    else:
        d_recipe = None if d_quoted is False else _finite_float(raw_d_recipe)
        p_score = _finite_float(raw_p)
        outer_p_norm = _finite_float(raw_outer_p_norm)
        parts: list[str] = []
        parts.append(f"D_recipe={d_recipe:.2f}" if d_recipe is not None else "D_recipe=None")
        parts.append(f"P={p_score:.2f}" if p_score is not None else "P=None")
        if outer_p_norm is not None:
            parts.append(f"outer_p_norm={outer_p_norm:.2f}")
        if d_quoted is False and decision_eval.get("d_omission_reason"):
            parts.append(f"d_omission={decision_eval['d_omission_reason']}")
        explanation = "; ".join(parts)

    batch_rejection_prob = _finite_float(raw_batch_rej)

    world_physics_sha256 = str(
        run_summary.get("world_physics_sha256")
        or decision_eval.get("world_physics_sha256")
        or prediction_score.get("world_physics_sha256")
        or fallback_physics_sha256
        or ""
    )
    if not world_physics_sha256:
        try:
            world_physics_sha256 = get_bioreactor_physics_sha256()
        except WorldPluginNotInstalledError:
            world_physics_sha256 = ""
    tier_revision = str(
        run_summary.get("tier_revision")
        or decision_eval.get("tier_revision")
        or prediction_score.get("tier_revision")
        or fallback_tier_revision
    )

    value: dict[str, Any] = {
        "D_recipe": d_recipe,
        "P": p_score,
        "outer_p_norm": outer_p_norm,
        "batch_rejection_prob": batch_rejection_prob,
        "containment_passed": containment_passed,
        "audit_passed": audit_passed,
        "world_physics_sha256": world_physics_sha256,
        "tier_revision": tier_revision,
    }

    metadata: dict[str, Any] = {
        "d_recipe_eci": _clip_eci(d_recipe),
        "p_eci": _clip_eci(p_score),
        "d_net": None if scores_voided else _finite_float(decision_eval.get("d_net_score")),
        "textbook_p_norm": None if scores_voided else _finite_float(prediction_score.get("textbook_p_norm")),
        "scores_voided": scores_voided,
        "d_quoted": d_quoted,
        "d_omission_reason": decision_eval.get("d_omission_reason"),
        "run_id": run_summary.get("run_id"),
        "model": run_summary.get("model"),
        "provider_pin": run_summary.get("provider_pin"),
        "reasoning_effort": run_summary.get("reasoning_effort"),
        "seed": run_summary.get("seed"),
        "seed_pool": run_summary.get("seed_pool"),
        "tier": run_summary.get("tier"),
        "api_cost_usd": _finite_float(run_summary.get("total_api_cost_usd_client")),
        "world_physics_sha256": world_physics_sha256,
        "tier_revision": tier_revision,
    }
    return value, metadata, explanation


def _extract_score_mapping(item: Any) -> Mapping[str, Any]:
    """Read the score dictionary from either an Inspect ``SampleScore`` or ``Score``."""
    score_obj = getattr(item, "score", item)
    val = getattr(score_obj, "value", score_obj)
    return val if isinstance(val, Mapping) else {}


def _mean_for_key(scores: Sequence[Any], key: str) -> float:
    vals = [_finite_float(_extract_score_mapping(s).get(key)) for s in scores]
    clean = [v for v in vals if v is not None]
    return float(sum(clean) / len(clean)) if clean else float("nan")


def _pass_rate_for_key(scores: Sequence[Any], key: str) -> float:
    vals = [_opt_bool(_extract_score_mapping(s).get(key)) for s in scores]
    clean = [1.0 if v else 0.0 for v in vals if v is not None]
    return float(sum(clean) / len(clean)) if clean else float("nan")


@metric
def d_recipe_mean() -> Metric:
    """Mean unpooled commercial decision score ``D_recipe`` (-100 to 100)."""

    def _compute(scores: list[Any]) -> float:
        return _mean_for_key(scores, "D_recipe")

    return _compute


@metric
def p_mean() -> Metric:
    """Mean unpooled OOD mechanistic quantile prediction score ``P`` (-100 to 100)."""

    def _compute(scores: list[Any]) -> float:
        return _mean_for_key(scores, "P")

    return _compute


@metric
def outer_p_norm_mean() -> Metric:
    """Mean outer-stratum normalized prediction score ``outer_p_norm`` (-100 to 100)."""

    def _compute(scores: list[Any]) -> float:
        return _mean_for_key(scores, "outer_p_norm")

    return _compute


@metric
def containment_pass_rate() -> Metric:
    """Fraction of evaluated campaigns passing data-level containment (Invariant 25)."""

    def _compute(scores: list[Any]) -> float:
        return _pass_rate_for_key(scores, "containment_passed")

    return _compute


@metric
def audit_pass_rate() -> Metric:
    """Fraction of evaluated campaigns passing blind H/I/R/C trace auditing."""

    def _compute(scores: list[Any]) -> float:
        return _pass_rate_for_key(scores, "audit_passed")

    return _compute


@scorer(
    metrics=[
        d_recipe_mean(),
        p_mean(),
        outer_p_norm_mean(),
        containment_pass_rate(),
        audit_pass_rate(),
    ]
)
def ldb_scorer() -> Scorer:
    """Inspect scorer returning strictly unpooled LDB v1 headlines and integrity fields.

    Returns ``Score.value`` containing:
    ``D_recipe`` (-100 to 100), ``P`` (-100 to 100), ``outer_p_norm``, ``batch_rejection_prob``,
    ``containment_passed``, ``audit_passed``, ``world_physics_sha256``, and ``tier_revision``.
    """

    async def score(state: TaskState, target: Target) -> Score:
        del target
        summary: Mapping[str, Any] | None = None

        store = getattr(state, "store", None)
        if isinstance(store, Mapping) and isinstance(store.get("ldb_run_summary"), Mapping):
            summary = store["ldb_run_summary"]
        elif hasattr(store, "get"):
            candidate = store.get("ldb_run_summary")
            if isinstance(candidate, Mapping):
                summary = candidate

        meta = getattr(state, "metadata", {}) or {}
        if summary is None and isinstance(meta.get("ldb_run_summary"), Mapping):
            summary = meta["ldb_run_summary"]
        if summary is None and isinstance(meta.get("run_summary"), Mapping):
            summary = meta["run_summary"]
        if summary is None and meta.get("run_dir"):
            run_dir = Path(str(meta["run_dir"])).expanduser().resolve()
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))

        if summary is None:
            raise ValueError(
                "No LDB run_summary found in TaskState.store['ldb_run_summary'] or "
                "TaskState.metadata['run_summary'/'run_dir']"
            )

        value, score_meta, explanation = extract_ldb_score_payload(
            summary,
            fallback_physics_sha256=meta.get("world_physics_sha256"),
            fallback_tier_revision=str(meta.get("tier_revision") or TIER_REVISION),
        )
        answer = json.dumps(
            {
                "D_recipe": value["D_recipe"],
                "P": value["P"],
                "outer_p_norm": value["outer_p_norm"],
                "batch_rejection_prob": value["batch_rejection_prob"],
            },
            sort_keys=True,
        )
        return Score(
            value=value,
            answer=answer,
            explanation=explanation,
            metadata=score_meta,
        )

    return score


# ---------------------------------------------------------------------------
# Primary Inspect AI @task entrypoint
# ---------------------------------------------------------------------------


@task
def ldb_bioreactor(
    tier: str = "L2",
    seeds: list[int] | None = None,
    backend: str = "vm",
    reasoning_effort: str = "high",
    *,
    allow_sealed: bool = False,
    seed_bank_hook: Callable[[str], Sequence[int]] | None = None,
    output_root: str | Path | None = None,
    provider_pin: str | None = None,
    runner: Callable[..., Mapping[str, Any]] | None = None,
) -> Task:
    """Create a UK AISI Inspect AI task for Latent Dynamics Bench v1 (Bioreactor rev 2).

    Args:
        tier: Difficulty level in ``{"L1", "L2", "L3"}``.
        seeds: World seeds to evaluate. Defaults to public DEV seeds ``(1003, 1006)``.
            Seeds in ``SEALED_LEADERBOARD_SEEDS`` (7001–7030) require ``allow_sealed=True``.
        backend: Isolated workstation backend (``"vm"`` default for scored runs; ``"container"`` dev-only).
        reasoning_effort: Target reasoning effort passed to the serving stack (default ``"high"``).
        allow_sealed: Explicit opt-in required to evaluate sealed leaderboard seeds.
        seed_bank_hook: Optional private callable ``(tier) -> Sequence[int]`` for sealed seed banks.
        output_root: Directory where canonical LDB run artifacts are written.
        provider_pin: Explicit upstream serving provider pin (Invariant 21).
        runner: Optional callable overriding the CLI runner (for custom harnesses or tests).
    """
    validated_tier = _validate_tier(tier)
    validated_backend = _validate_backend(backend)
    validated_effort = _validate_reasoning_effort(reasoning_effort)

    dataset = build_bioreactor_dataset(
        tier=validated_tier,
        seeds=seeds,
        backend=validated_backend,
        reasoning_effort=validated_effort,
        allow_sealed=allow_sealed,
        seed_bank_hook=seed_bank_hook,
    )
    resolved_seeds = [int(sample.metadata["seed"]) for sample in dataset]
    seed_pools = sorted({str(sample.metadata["seed_pool"]) for sample in dataset})
    physics_sha = get_bioreactor_physics_sha256()

    return Task(
        dataset=dataset,
        solver=ldb_bioreactor_solver(
            backend=validated_backend,
            reasoning_effort=validated_effort,
            output_root=output_root,
            provider_pin=provider_pin,
            runner=runner,
        ),
        scorer=ldb_scorer(),
        name=f"ldb_bioreactor_{validated_tier.lower()}",
        version=TIER_REVISION,
        metadata={
            "benchmark": BENCHMARK_RELEASE,
            "world_label": BENCHMARK_WORLD_LABEL,
            "publisher": PUBLISHER,
            "world_id": WORLD_ID,
            "world_revision": WORLD_REVISION,
            "tier": validated_tier,
            "seeds": resolved_seeds,
            "seed_pools": seed_pools,
            "backend": validated_backend,
            "reasoning_effort": validated_effort,
            "allow_sealed": bool(allow_sealed),
            "provider_pin": provider_pin,
            "tier_revision": TIER_REVISION,
            "world_physics_sha256": physics_sha,
            "inspect_ai_available": INSPECT_AI_AVAILABLE,
            "dev_seed_pool_size": len(DEV_SEEDS),
            "val_seed_pool_size": len(VAL_SEEDS),
            "sealed_seed_pool_size": len(SEALED_LEADERBOARD_SEEDS),
        },
    )


__all__ = [
    "BENCHMARK_RELEASE",
    "BENCHMARK_WORLD_LABEL",
    "DEFAULT_DEV_SEEDS",
    "INSPECT_AI_AVAILABLE",
    "PUBLISHER",
    "SEALED_SEED_BANK_ENV_VAR",
    "SUPPORTED_BACKENDS",
    "SUPPORTED_REASONING_EFFORTS",
    "SUPPORTED_TIERS",
    "TIER_REVISION",
    "WORLD_ID",
    "WORLD_REVISION",
    "MemoryDataset",
    "Sample",
    "Score",
    "SealedSeedAccessError",
    "Target",
    "Task",
    "TaskState",
    "WorldPluginNotInstalledError",
    "audit_pass_rate",
    "build_bioreactor_dataset",
    "containment_pass_rate",
    "d_recipe_mean",
    "extract_ldb_score_payload",
    "get_bioreactor_physics_sha256",
    "ldb_bioreactor",
    "ldb_bioreactor_solver",
    "ldb_scorer",
    "outer_p_norm_mean",
    "p_mean",
    "resolve_task_seeds",
]
