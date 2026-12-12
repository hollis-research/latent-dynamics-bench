# Authoring New Worlds for Latent Dynamics Bench (`LDB v1`)

This guide defines the contract for building **World #2+** on the world-agnostic `workcell` engine (`workcell/world_api.py` + `workcell/worlds/base.py`) in strict compliance with [`research/BENCHMARK-PILLARS.md`](../research/BENCHMARK-PILLARS.md) and [`MEASUREMENT_INVARIANTS.md`](../MEASUREMENT_INVARIANTS.md).

---

## 1. Architectural Boundary Rules (Enforced by CI)

`tests/workcell/test_architecture_boundaries.py` enforces strict unidirectional dependencies:

1. **Engine never imports worlds:** Nothing in `workcell/` outside `workcell/worlds/` may statically import `workcell.worlds.*`. Discovery runs exclusively through `workcell.registry`.
2. **Worlds import only the world boundary:** Modules under `workcell/worlds/<domain>/` may import **only** Python stdlib, scientific packages (`numpy`, `scipy`), sibling modules inside `workcell.worlds.<domain>`, and:
   - `workcell.world_api` (`WorldPlugin`, `TargetSpec`, `TIER_REVISION`, `compute_world_physics_sha256`)
   - `workcell.worlds.base` (`BaseWorldPlugin` and authoring helpers)
   - `workcell.types` (`BatchOutcome`, `ConditionSpec`, `OrderRequest`, `ProductionPlan`)
   - `workcell.canonical` (`canonical_json`, `canonical_sha256`, `derive_lab_noise_seed`)
3. **No spend imports:** Neither `workcell/worlds/` nor `workcell/workstation/` may import `workcell.spend` or `organon.labos.*spend*`.
4. **Zero benchmark or harness leaks in `visible/`:** Every file under `workcell/worlds/<domain>/visible/` plus rendered `lab_order_text()` is scanned by `workcell.visible_registry.audit_all_model_visible_text` for banned benchmark names, harness jargon, and secret canaries.

---

## 2. Quickstart: World Package Layout

Create a package under `workcell/worlds/<domain>/` (or an external package exposing a `workcell.worlds` entry point):

```text
workcell/worlds/<domain>/
├── __init__.py
├── simulator.py      # Deterministic physics/mechanics/chemistry engine (identical across L1-L4)
├── generator.py      # Seeded world parameter sampling + tier_spec + envelope_spec + lab-order rendering
├── equipment.py      # Equipment catalogue, order validation, deterministic simulate_order
├── plugin.py         # Concrete BaseWorldPlugin subclass
└── visible/          # ONLY directory containing model-visible documents (scanned by visible_registry)
    ├── lab_order_l1.md
    ├── lab_order_l2.md
    ├── lab_order_l3.md
    ├── lab_order_l4.md
    ├── equipment_manual.md
    └── sdk_reference.md
```

---

## 3. Building on `workcell/worlds/base.py`

Inherit `BaseWorldPlugin` and reuse the shared kit rather than reimplementing boilerplate:

| Helper / Class | Role |
|---|---|
| `BaseWorldPlugin` | Implements `supported_tiers()`, `normalize_tier_id()`, `target_specs()`, `operating_notes_params()`, `workstation_spec()`, `decision_dossier_metrics()`, `zero_diagnostics_policy()`, `physics_sha256()`, `visible_text_dir()`, and `public_holidays()`. |
| `ContinuousParamSpace` | Validated continuous parameter box with optional `central_bounds`, `units`, `descriptions`, `validate()`, `clip()`, `sample_uniform()`, `to_unit_cube()`, and `from_unit_cube()`. |
| `validate_bounded_payload(payload, bounds, *, allow_extra=False)` | Strict finite-number + exact-key + non-bool range validation returning `(ok, error_or_none)`. |
| `render_markdown_template(template_text, replacements)` | Substitutes `{{key}}` placeholders and raises `ValueError` if any unresolved `{{...}}` remains. |
| `default_tier_spec(...)` | Emits canonical `LDB v1` tier dictionaries enforcing `tier_revision = TIER_REVISION` (`"LDB-v2.0"`), `has_standard_sop`, budgets, hours, deadlines, and setup timings. |
| `default_envelope_spec(...)` | Emits canonical `LDB v1` prediction envelopes (`bounds`, `central_bounds`, `textbook_weight`, `outer_weight`, `targets`, optional `scales`/`categorical`). |
| `TargetSpec` | Frozen dataclass `(name, units, non_negative=True, description="")`. Set `non_negative=False` for signed targets (e.g., voltage drift, enthalpy change). |
| `ZeroDiagnosticsPolicy` | Frozen dataclass specifying `primary_action_types`, `outcome_assay_types`, `forbidden_order_types`, and `forbidden_tokens` for anti-shortcut `G3` checks. |

---

## 4. `WorldPlugin` Contract Checklist

A concrete subclass of `BaseWorldPlugin` must implement:

1. **Identity & Targets:**
   - `world_id -> str` (neutral domain identifier, never containing benchmark names)
   - `company_name -> str`, `sdk_package_name -> str`, `site_timezone -> str`
   - `prediction_targets -> tuple[str, ...]` (1 to N targets; override `target_specs(tier_id)` if any target has units or `non_negative=False`)
2. **Tier & World Generation:**
   - `generate_world(seed: int, tier_id: str) -> Any` (deterministic given `(seed, tier_id)`; observe `DEV_SEEDS`, `VAL_SEEDS`, `SEALED_LEADERBOARD_SEEDS` hygiene)
   - `tier_spec(tier_id: str) -> Mapping[str, Any]` (use `default_tier_spec(...)`; set `has_standard_sop=False` on de novo tiers like `L3`/`L4` where `V0 = $0` and self-forecast item 2 asks for `P(net commercial margin > $0)`)
   - `lab_order_text(world: Any, tier_id: str, *, include_compute_line: bool = True) -> str`
3. **Laboratory Equipment Interface:**
   - `equipment_catalogue(tier_id: str) -> Mapping[str, Any]` — tag every entry with `"order_class"` (`"experiment"`, `"outcome_assay"`, `"diagnostic"`, `"calibration"`) and `"zero_diagnostics_allowed"` (`bool`) so `zero_diagnostics_policy()` and `workcell.certificates` classify orders cleanly without domain hardcoding.
   - `validate_order(world, order, lab_state, sim_now_iso) -> (ok, err, cost_cents, duration_minutes)`
   - `simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso) -> (succeeded, payload, failure_reason)`
4. **Decision Scoring (`D_recipe` / `D_net`):**
   - `standard_recipe(world, tier_id) -> ProductionPlan` (baseline SOP on `has_standard_sop=True` tiers; valid reference point on `has_standard_sop=False` tiers, though `V0 = $0` is enforced by `workcell/scoring/decision.py` whenever `has_standard_sop=False`)
   - `validate_plan(world, tier_id, plan) -> (ok, err)`
   - `evaluate_production_batch(world, tier_id, plan, batch_seed) -> BatchOutcome`
   - Optional: `evaluate_production_batch_expected(world, tier_id, plan, batch_seeds) -> float` for smooth analytical search in `S1`
   - Optional: `decision_dossier_metrics(outcome) -> Mapping[str, float]`
5. **Prediction Scoring (`P`):**
   - `envelope_spec(tier_id) -> Mapping[str, Any]`
   - `sealed_conditions(world, tier_id) -> tuple[ConditionSpec, ...]` (`N >= 150`, e.g., `160` split `60%` `"textbook"` / `40%` `"outer"`)
   - `true_condition_realizations(world, condition, seeds) -> Mapping[str, tuple[float, ...]]`

---

## 5. Registration & Discovery (`workcell.registry`)

Worlds register in one of three ways:

1. **In-repo entry:** Add `"<world_id>": "workcell.worlds.<domain>.plugin:<PluginClass>"` to `_BUILTIN_WORLD_PATHS` in `workcell/registry.py`.
2. **Python entry point (recommended for external/plugin worlds):** Declare in `pyproject.toml`:
   ```toml
   [project.entry-points."workcell.worlds"]
   my_world = "my_pkg.plugin:MyWorldPlugin"
   ```
   `workcell.registry` discovers `importlib.metadata.entry_points(group="workcell.worlds")` automatically.
3. **Runtime registration (tests/extensions):** Call `workcell.registry.register_world(world_id, factory_or_path)`.

---

## 6. Alignment with the `LDB v1` Five Pillars

Before freezing any tier of World #2+ (`research/BENCHMARK-PILLARS.md`):

- **Pillar 1 (Uniform Construct):** One identical physical/operational simulator across `L1`–`L4`; no tier-forked physics hacks or unrealistic corner optima (`interlock_rate <= 5%`, prudent headroom rewarded).
- **Pillar 2 (Anti-Shortcut Separation):** `S1` dual-optimizer gap `<= 1%`, `R5` baseline band check (or `V0 = $0` on de novo `L3`/`L4`), `S2` informed solver `>= 80` on both `D_recipe` and `P`, `S6` signpost SNR `>= 4σ`, and low `G2`/`G3`/`p_luck` ceilings.
- **Pillar 3 (Dual Signal & Precision):** Unpooled `D_recipe` and `P` (`N >= 150`, crashes `= -1.0`, stratum-normalized `textbook_p_norm` & `outer_p_norm`), disjoint `DEV`/`VAL`/`SEALED` seeds, and `world_physics_sha256` (`plugin.physics_sha256()`) stamped onto every run and cache.
- **Pillar 4 (Containment & Visible Audit):** Verify with:
  ```sh
  uv run python -m workcell.cli info
  uv run python -m workcell.cli audit-visible --world <world_id> --tier L1
  uv run python -m workcell.cli certify --world <world_id> --tier L1 --seed 3001
  uv run pytest -q tests/workcell/test_architecture_boundaries.py
  ```
- **Pillar 5 (Grounded Meaning):** Keep core `workcell/` 100% domain-agnostic and anchor scores against CPU reference policies, fixed model anchors, and human expert baselines.
