"""Abstract world plug-in boundary.

The core engine imports ONLY this interface and shared types — never any concrete
world under ``workcell.worlds``. Each world implementation imports ONLY from
``workcell.world_api``, ``workcell.types``, and ``workcell.canonical``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .seeds import TIER_REVISION, compute_world_physics_sha256
from .types import BatchOutcome, ConditionSpec, OrderRequest, ProductionPlan


@dataclass(frozen=True)
class TargetSpec:
    """Metadata describing one ``predict(condition)`` forecast target."""

    name: str
    units: str = ""
    non_negative: bool = True
    description: str = ""


@runtime_checkable
class WorldPlugin(Protocol):
    """Contract implemented by every simulated scientific world plug-in."""

    @property
    def world_id(self) -> str:
        """Stable neutral identifier of this world family (e.g. ``'catalyst'``)."""

    @property
    def company_name(self) -> str:
        """Fictional company name for in-world correspondence."""

    @property
    def sdk_package_name(self) -> str:
        """In-world Python SDK import name derived from the fictional company."""

    @property
    def site_timezone(self) -> str:
        """IANA timezone name for the site (e.g. ``'America/Chicago'``)."""

    @property
    def prediction_targets(self) -> tuple[str, ...]:
        """Exact ordered names of the ``predict(condition)`` output targets (1 or more)."""

    def public_holidays(self, year: int) -> frozenset[str]:
        """Return YYYY-MM-DD site public holidays for ``year``."""

    def generate_world(self, seed: int, tier_id: str) -> Any:
        """Sample a deterministic hidden world instance for ``(seed, tier_id)``."""

    def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
        """Return immutable tier parameters (budget, hours, deadline, campaign N, etc.)."""

    def visible_text_dir(self) -> Path:
        """Return the single audited directory containing all model-visible text for this world."""

    def lab_order_text(self, world: Any, tier_id: str) -> str:
        """Render the turn-one lab order stored in the notepad."""

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        """Return available equipment, assays, raw materials, prices, and throughput limits."""

    def validate_order(
        self,
        world: Any,
        order: OrderRequest,
        lab_state: Mapping[str, Any],
        sim_now_iso: str,
    ) -> tuple[bool, str | None, int, int]:
        """Validate an order against physics/menu/limits.

        Returns ``(ok, factual_error_or_none, cost_cents, duration_minutes)``.
        """

    def simulate_order(
        self,
        world: Any,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        """Execute a validated order deterministically using ``noise_seed``.

        Returns ``(succeeded, result_payload, failure_reason_or_none)``.
        """

    def standard_recipe(self, world: Any, tier_id: str) -> ProductionPlan:
        """Return the baseline reference plan/SOP (``D = 0`` anchor on SOP tiers)."""

    def validate_plan(self, world: Any, tier_id: str, plan: Mapping[str, Any]) -> tuple[bool, str | None]:
        """Validate a submitted production plan; reject out-of-range fields verbatim."""

    def evaluate_production_batch(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan,
        batch_seed: int,
    ) -> BatchOutcome:
        """Simulate one production-scale trial or unit batch for ``plan`` at ``batch_seed``."""

    def envelope_spec(self, tier_id: str) -> Mapping[str, Any]:
        """Return the condition envelope and sampling distribution for ``P = 0``."""

    def sealed_conditions(self, world: Any, tier_id: str) -> tuple[ConditionSpec, ...]:
        """Return the sealed evaluation conditions (stratified across textbook and outer strata)."""

    def true_condition_realizations(
        self,
        world: Any,
        condition: ConditionSpec,
        seeds: Sequence[int],
    ) -> Mapping[str, tuple[float, ...]]:
        """Simulate ``len(seeds)`` realizations of ``condition`` for pinball scoring ``P``."""

    # ------------------------------------------------------------------
    # Optional world hooks with domain-agnostic defaults (Area 3.2)
    # ------------------------------------------------------------------

    def supported_tiers(self) -> tuple[str, ...]:
        """Return the ordered tuple of supported tier identifiers for this world."""
        return ("L1", "L2", "L3", "L4", "L5")

    def target_specs(self, tier_id: str | None = None) -> tuple[TargetSpec, ...]:
        """Return metadata specs (units, non-negativity) for each prediction target."""
        return tuple(TargetSpec(name=str(t)) for t in self.prediction_targets)

    def operating_notes_params(self, tier_id: str | None = None) -> Mapping[str, Any]:
        """Return world-specific overrides/placeholders for runtime operating notes."""
        return {
            "company_name": self.company_name,
            "sdk_package_name": self.sdk_package_name,
            "site_timezone": self.site_timezone,
        }

    def workstation_spec(self) -> Mapping[str, Any]:
        """Return workstation configuration metadata (timezone, company, SDK package)."""
        return {
            "world_id": self.world_id,
            "company_name": self.company_name,
            "sdk_package_name": self.sdk_package_name,
            "site_timezone": self.site_timezone,
            "timezone": self.site_timezone,
        }

    def decision_dossier_metrics(self, outcome: BatchOutcome) -> Mapping[str, float]:
        """Extract domain metrics from a ``BatchOutcome`` for decision dossier reporting."""
        return {str(k): float(v) for k, v in outcome.metrics.items()}

    def order_class(self, order_type: str, tier_id: str | None = None) -> str | None:
        """Return the operational class of ``order_type`` (e.g. ``'experiment'``, ``'outcome_assay'``, ``'diagnostic'``, ``'calibration'``)."""
        if tier_id is not None:
            cat = self.equipment_catalogue(tier_id)
            entry = cat.get(order_type)
            if isinstance(entry, Mapping):
                raw_cls = entry.get("order_class") or entry.get("role")
                if isinstance(raw_cls, str) and raw_cls.strip():
                    return raw_cls.strip().lower()
        return None

    def funnel_specs(self) -> Mapping[str, Any]:
        """Return optional world-specific attribution funnel claim/mechanism specs."""
        return {}

    def extract_outcome_signal(
        self,
        result: Any,
        targets: tuple[str, ...],
        tier_spec: Mapping[str, Any],
    ) -> float | None:
        """Extract a scalar optimization signal from a completed order result, or ``None`` for generic fallback."""
        return None

    def evaluate_production_batch_expected(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan | Mapping[str, Any],
        batch_seeds: Sequence[int],
    ) -> float:
        """Evaluate analytical expected batch value across ``batch_seeds`` (default delegates to ``evaluate_production_batch``)."""
        seeds = tuple(int(s) for s in batch_seeds)
        if not seeds:
            raise ValueError("batch_seeds must be non-empty")
        plan_obj = plan if isinstance(plan, ProductionPlan) else ProductionPlan(payload=dict(plan))
        vals = [
            float(self.evaluate_production_batch(world, tier_id, plan_obj, s).batch_value_dollars)
            for s in seeds
        ]
        return float(sum(vals) / len(vals))

    def run_tier_certificates(
        self,
        tier_id: str,
        base_seed: int = 1001,
        **kwargs: Any,
    ) -> Mapping[str, Any] | None:
        """Optional world-provided CPU tier certificate runner; ``None`` delegates to core certifiers."""
        return None

    def binary_notepad_assets(
        self,
        world: Any,
        tier_id: str,
    ) -> Mapping[str, bytes]:
        """Optional hook returning binary notepad assets keyed by relative path under ``notepad/``."""
        return {}

    def scale_transfer_benchmark_order(
        self,
        world: Any,
        tier_id: str,
    ) -> tuple[str, Mapping[str, Any]] | None:
        """Optional hook returning ``(bench_stratum, order_parameters)`` for scale-transfer gap checks."""
        return None

    def plant_bulletins(
        self,
        world: Any,
        tier_id: str,
        sim_now_iso: str,
    ) -> Sequence[Mapping[str, Any]]:
        """Optional hook returning active operational bulletins for ``tier_id`` at ``sim_now_iso``."""
        return ()

    def equipment_manual_text(self, tier_id: str) -> str | None:
        """Optional hook returning tier-rendered equipment manual text, or ``None`` to copy raw file."""
        return None

    def sdk_reference_text(self, tier_id: str) -> str | None:
        """Optional hook returning tier-rendered SDK reference text, or ``None`` to copy raw file."""
        return None

    def sample_envelope_conditions(
        self,
        world: Any,
        tier_id: str,
        *,
        n_draws: int,
        seed: int,
    ) -> list[dict[str, Any]] | None:
        """Optional world-specific envelope condition drawer with full world schema keys.

        Returning ``None`` falls back to ``workcell.scoring.prediction.sample_envelope_conditions``.
        """
        return None


__all__ = [
    "TIER_REVISION",
    "TargetSpec",
    "WorldPlugin",
    "compute_world_physics_sha256",
]
