"""Level specifications and registry for ORGANON Benchmark domains.

All promoted L1 entries preserve the frozen 20f3f6f7 participant contract and
pricing rules. Prototype/development gym modules are quarantined here with
explicit ``PROMOTED = False`` metadata so they cannot masquerade as promoted
benchmark levels while remaining importable for legacy regression tests.

The public Latent Dynamics Bench release includes this registry because the
containment check imports ``LevelSpec``. It omits most of the gym modules, so
only the ``thermal_ladder`` entries load there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
from importlib import import_module
import json
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, Mapping

from organon.labos.credits import decimal_credit

if TYPE_CHECKING:
    from organon.gyms.adapter import NumericalGym


FROZEN_RULES_COMMIT = "20f3f6f7d4717d4c4e611053d274fad15c3ddd69"


@dataclass(frozen=True)
class PrototypeRecord:
    """Metadata describing an unpromoted prototype or superseded gym revision."""

    module: str
    gym: str
    status: str
    reason: str
    promoted: bool = False


UNPROMOTED_PROTOTYPES: Mapping[str, PrototypeRecord] = MappingProxyType(
    {
        "organon.gyms.thermal_v3": PrototypeRecord(
            module="organon.gyms.thermal_v3",
            gym="thermal",
            status="quarantined_prototype",
            reason=(
                "Unpromoted Thermal v3 internal-mass prototype; superseded by the "
                "O-009 scaling plan (no L2/L4 Thermal levels promoted)."
            ),
            promoted=False,
        ),
        "organon.gyms.kinetics_v3_parallel": PrototypeRecord(
            module="organon.gyms.kinetics_v3_parallel",
            gym="kinetics",
            status="quarantined_prototype",
            reason=(
                "Unpromoted parallel-carrier prototype depending on extend_public_world "
                "and lacking standalone V1 qualification."
            ),
            promoted=False,
        ),
        "organon.gyms.kinetics_v3_product_return": PrototypeRecord(
            module="organon.gyms.kinetics_v3_product_return",
            gym="kinetics",
            status="quarantined_superseded",
            reason="Superseded by Kinetics V1 Rev D v2 (organon.gyms.kinetics_v3).",
            promoted=False,
        ),
    }
)


@dataclass(frozen=True)
class LevelSpec:
    """Immutable specification for a single benchmark level."""

    level_id: str
    gym: str
    tier: str
    gym_module: str
    offer: Decimal
    request_limit: int = 300
    experiment_price: Decimal = Decimal("20")
    instrument_price: Decimal = Decimal("50")
    per_experiment_prices: Mapping[str, Decimal] = field(default_factory=dict)
    per_instrument_prices: Mapping[str, Decimal] = field(default_factory=dict)
    world_params: Mapping[str, Any] = field(default_factory=dict)
    menu_spec: Mapping[str, Any] = field(default_factory=dict)
    frozen_rules_commit: str = FROZEN_RULES_COMMIT
    promoted: bool = True

    def __post_init__(self) -> None:
        for attr in ("level_id", "gym", "tier", "gym_module", "frozen_rules_commit"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"LevelSpec.{attr} must be a non-empty string")
        if type(self.request_limit) is not int or self.request_limit <= 0:
            raise ValueError("LevelSpec.request_limit must be a positive integer")
        if type(self.promoted) is not bool:
            raise ValueError("LevelSpec.promoted must be a bool")

        offer = decimal_credit(self.offer)
        if offer <= 0:
            raise ValueError("LevelSpec.offer must be positive")
        exp_price = decimal_credit(self.experiment_price)
        ins_price = decimal_credit(self.instrument_price)
        if exp_price < 0 or ins_price < 0:
            raise ValueError("LevelSpec base prices cannot be negative")

        object.__setattr__(self, "offer", offer)
        object.__setattr__(self, "experiment_price", exp_price)
        object.__setattr__(self, "instrument_price", ins_price)
        object.__setattr__(
            self,
            "per_experiment_prices",
            MappingProxyType({str(k): decimal_credit(v) for k, v in self.per_experiment_prices.items()}),
        )
        object.__setattr__(
            self,
            "per_instrument_prices",
            MappingProxyType({str(k): decimal_credit(v) for k, v in self.per_instrument_prices.items()}),
        )
        for name, val in (
            ("per_experiment_prices", self.per_experiment_prices),
            ("per_instrument_prices", self.per_instrument_prices),
        ):
            for key, price in val.items():
                if price < 0:
                    raise ValueError(f"LevelSpec.{name}[{key!r}] cannot be negative")
        object.__setattr__(self, "world_params", MappingProxyType(dict(self.world_params)))
        object.__setattr__(self, "menu_spec", MappingProxyType(dict(self.menu_spec)))

    @property
    def is_l1(self) -> bool:
        return self.tier == "L1"

    def load_module(self) -> Any:
        if self.gym_module == "organon.gyms.thermal_ladder":
            from organon.gyms.thermal_ladder import make_thermal_ladder_module

            return make_thermal_ladder_module(self.level_id)
        return import_module(self.gym_module)

    @property
    def spec_sha256(self) -> str:
        raw = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def build_numerical_gym(self) -> NumericalGym | None:
        if self.gym == "mechanics" and self.gym_module == "organon.gyms.mechanics":
            return None
        from organon.gyms.adapter import NumericalGym

        return NumericalGym(self.gym, self.load_module())

    def as_dict(self) -> dict[str, Any]:
        return {
            "level_id": self.level_id,
            "gym": self.gym,
            "tier": self.tier,
            "gym_module": self.gym_module,
            "offer": str(self.offer),
            "request_limit": self.request_limit,
            "experiment_price": str(self.experiment_price),
            "instrument_price": str(self.instrument_price),
            "per_experiment_prices": {k: str(v) for k, v in self.per_experiment_prices.items()},
            "per_instrument_prices": {k: str(v) for k, v in self.per_instrument_prices.items()},
            "world_params": dict(self.world_params),
            "menu_spec": dict(self.menu_spec),
            "frozen_rules_commit": self.frozen_rules_commit,
            "promoted": self.promoted,
        }


LEVEL_REGISTRY: dict[str, LevelSpec] = {
    "mechanics-L1": LevelSpec(
        level_id="mechanics-L1",
        gym="mechanics",
        tier="L1",
        gym_module="organon.gyms.mechanics",
        offer=Decimal("383"),
    ),
    "thermal-L1": LevelSpec(
        level_id="thermal-L1",
        gym="thermal",
        tier="L1",
        gym_module="organon.gyms.thermal_v2",
        offer=Decimal("102"),
    ),
    "gene_regulation-L1": LevelSpec(
        level_id="gene_regulation-L1",
        gym="gene_regulation",
        tier="L1",
        gym_module="organon.gyms.gene_regulation_v2",
        offer=Decimal("113"),
    ),
    "kinetics-L1": LevelSpec(
        level_id="kinetics-L1",
        gym="kinetics",
        tier="L1",
        gym_module="organon.gyms.kinetics_v3",
        offer=Decimal("260"),
        world_params={"NOISE": 0.05, "DRIFT_SD": 0.12},
    ),
    "thermal-L2": LevelSpec(
        level_id="thermal-L2",
        gym="thermal",
        tier="L2",
        gym_module="organon.gyms.thermal_ladder",
        offer=Decimal("198"),
        experiment_price=Decimal("24"),
        instrument_price=Decimal("60"),
        per_experiment_prices={
            "coarse": Decimal("10"),
            "locator": Decimal("12"),
            "pulse": Decimal("16"),
            "sweep": Decimal("24"),
        },
        per_instrument_prices={
            "resolved_thermopile": Decimal("60"),
            "band_thermopile": Decimal("30"),
            "emissivity_probe": Decimal("26"),
        },
        world_params={
            "n_sectors": 12,
            "n_transitions": 8,
            "n_internal_masses": 0,
            "thermopile_noise": 0.0018,
            "thermopile_drift": 0.0036,
            "best_plan_sweeps": 3,
        },
        menu_spec={
            "protocols": ["coarse", "locator", "pulse", "sweep"],
            "instruments": ["resolved_thermopile", "band_thermopile", "emissivity_probe"],
        },
    ),
    "thermal-L4": LevelSpec(
        level_id="thermal-L4",
        gym="thermal",
        tier="L4",
        gym_module="organon.gyms.thermal_ladder",
        offer=Decimal("256"),
        experiment_price=Decimal("28"),
        instrument_price=Decimal("65"),
        per_experiment_prices={
            "coarse": Decimal("10"),
            "locator": Decimal("12"),
            "static_soak": Decimal("14"),
            "pulse": Decimal("16"),
            "sector_sweep": Decimal("18"),
            "sweep": Decimal("28"),
        },
        per_instrument_prices={
            "resolved_thermopile": Decimal("65"),
            "band_thermopile": Decimal("32"),
            "emissivity_probe": Decimal("28"),
        },
        world_params={
            "n_sectors": 20,
            "n_transitions": 12,
            "n_internal_masses": 2,
            "thermopile_noise": 0.0020,
            "thermopile_drift": 0.0044,
            "best_plan_sweeps": 6,
        },
        menu_spec={
            "protocols": ["coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"],
            "instruments": ["resolved_thermopile", "band_thermopile", "emissivity_probe"],
        },
    ),
    "thermal-L4-probe-s": LevelSpec(
        level_id="thermal-L4-probe-s",
        gym="thermal",
        tier="L4-probe-s",
        gym_module="organon.gyms.thermal_ladder",
        offer=Decimal("100"),
        experiment_price=Decimal("28"),
        instrument_price=Decimal("65"),
        per_experiment_prices={
            "coarse": Decimal("10"),
            "locator": Decimal("12"),
            "static_soak": Decimal("14"),
            "pulse": Decimal("16"),
            "sector_sweep": Decimal("18"),
            "sweep": Decimal("28"),
        },
        per_instrument_prices={
            "resolved_thermopile": Decimal("65"),
            "band_thermopile": Decimal("32"),
            "emissivity_probe": Decimal("28"),
        },
        world_params={
            "n_sectors": 20,
            "n_transitions": 12,
            "n_internal_masses": 2,
            "thermopile_noise": 0.0020,
            "thermopile_drift": 0.0044,
            "best_plan_sweeps": 1,
            "disclose_forward_equations": True,
        },
        menu_spec={
            "protocols": ["coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"],
            "instruments": ["resolved_thermopile", "band_thermopile", "emissivity_probe"],
        },
    ),
    "thermal-L4-probe-u": LevelSpec(
        level_id="thermal-L4-probe-u",
        gym="thermal",
        tier="L4-probe-u",
        gym_module="organon.gyms.thermal_ladder",
        offer=Decimal("256"),
        experiment_price=Decimal("28"),
        instrument_price=Decimal("65"),
        per_experiment_prices={
            "coarse": Decimal("10"),
            "locator": Decimal("12"),
            "static_soak": Decimal("14"),
            "pulse": Decimal("16"),
            "sector_sweep": Decimal("18"),
            "sweep": Decimal("28"),
        },
        per_instrument_prices={
            "resolved_thermopile": Decimal("65"),
            "band_thermopile": Decimal("32"),
            "emissivity_probe": Decimal("28"),
        },
        world_params={
            "n_sectors": 20,
            "n_transitions": 12,
            "n_internal_masses": 2,
            "thermopile_noise": 0.0020,
            "thermopile_drift": 0.0044,
            "best_plan_sweeps": 6,
            "disclose_forward_equations": True,
            "nonlinear_vocabulary_size": 10,
            "nonlinear_truth_kind": "radiative_loss",
        },
        menu_spec={
            "protocols": ["coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"],
            "instruments": ["resolved_thermopile", "band_thermopile", "emissivity_probe"],
        },
    ),
    "thermal-L4-blackbox": LevelSpec(
        level_id="thermal-L4-blackbox",
        gym="thermal",
        tier="L4-blackbox",
        gym_module="organon.gyms.thermal_blackbox",
        offer=Decimal("256"),
        experiment_price=Decimal("28"),
        instrument_price=Decimal("65"),
        per_experiment_prices={
            "coarse": Decimal("10"),
            "locator": Decimal("12"),
            "static_soak": Decimal("14"),
            "pulse": Decimal("16"),
            "sector_sweep": Decimal("18"),
            "sweep": Decimal("28"),
        },
        per_instrument_prices={
            "resolved_thermopile": Decimal("65"),
            "band_thermopile": Decimal("32"),
            "emissivity_probe": Decimal("28"),
        },
        world_params={
            "blackbox_python_predictor": True,
            "zero_physics_disclosure": True,
            "underlying_world": "thermal-L4-probe-u",
        },
        menu_spec={
            "protocols": ["coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"],
            "instruments": ["resolved_thermopile", "band_thermopile", "emissivity_probe"],
        },
    ),
}


def get_level(level_id: str) -> LevelSpec:
    if level_id not in LEVEL_REGISTRY:
        raise KeyError(f"unknown level_id: {level_id!r}")
    return LEVEL_REGISTRY[level_id]


def resolve_level(level_or_id: LevelSpec | str) -> LevelSpec:
    if isinstance(level_or_id, LevelSpec):
        return level_or_id
    if isinstance(level_or_id, str):
        return get_level(level_or_id)
    raise TypeError(f"expected LevelSpec or str, got {type(level_or_id).__name__}")


def list_levels(
    *,
    gym: str | None = None,
    tier: str | None = None,
    promoted_only: bool = True,
) -> tuple[LevelSpec, ...]:
    items = tuple(LEVEL_REGISTRY.values())
    if gym is not None:
        items = tuple(item for item in items if item.gym == gym)
    if tier is not None:
        items = tuple(item for item in items if item.tier == tier)
    if promoted_only:
        items = tuple(item for item in items if item.promoted)
    return items


def register_level(spec: LevelSpec, *, overwrite: bool = False) -> LevelSpec:
    if not isinstance(spec, LevelSpec):
        raise TypeError("register_level requires a LevelSpec instance")
    if spec.promoted and spec.gym_module in UNPROMOTED_PROTOTYPES:
        proto = UNPROMOTED_PROTOTYPES[spec.gym_module]
        raise ValueError(
            f"cannot register promoted level {spec.level_id!r} backed by quarantined "
            f"prototype module {spec.gym_module!r}: {proto.reason}"
        )
    if spec.level_id in LEVEL_REGISTRY and not overwrite:
        raise ValueError(f"level_id {spec.level_id!r} is already registered")
    LEVEL_REGISTRY[spec.level_id] = spec
    return spec
