# Latent Dynamics Bench (`LDB v1`) — Public vs. Private Release Split

To provide **Epoch AI "Verified"** and **METR-rigorous** transparency without allowing frontier labs to locally reconstruct sealed evaluation worlds or turn **Bioreactor** into an RL training environment (Goodharting), **Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)** — published by **Hollis Research** (nonprofit) and locked at `world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1` — uses a **two-repository `harness-only` release architecture** with zero duplicated harness code:

- **Versioning Rule:** Any change to world physics, equipment, or tier specifications requires a new versioned world suite; any change affecting sealed scoring or harness rules increments the benchmark release version.

---

## 1. Repository Boundary

### Public Repository (`hollis-research/latent-dynamics-bench`, `harness-only`)
Published under Apache-2.0 for full scientific, runtime, and scoring auditability:
- **Open Harness (`workcell/`):** World-agnostic runtime, QEMU ARM64 / container workstation backends (`containers/`), `LabService`, `SimulatedClock`, `ProjectLedger`, `BaseWorldPlugin` authoring kit (`workcell/worlds/base.py`), entry-point registry (`workcell/registry.py`), containment scanner (`visible_registry.py`), deterministic + 2-LLM blind trace auditor (`audit.py`), and hardened predictor runner (`multi_horizon_p.py`).
- **Adapters, Evaluation & Methodology Protocols:** `MEASUREMENT_INVARIANTS.md`, `research/BENCHMARK-PILLARS.md`, `research/EPOCH-METR-EVAL-CARD.md`, `research/HUMAN-TIME-HORIZON-PROTOCOL.md`, `docs/WORLD_AUTHORING.md`, `adapters/inspect_ai/`, `human_baseline/`, and scoring implementations (`D_recipe` + `P`).
- **`harness-only` Public Surface:** Ships no concrete world subdirectories under `workcell/worlds/*/` (keeping only `workcell/worlds/base.py`), so concrete world simulators and sealed seeds cannot be inspected, reconstructed locally, or RL-trained against.
- **Evaluation & Export Tooling:** Official benchmark launcher (`scripts/run_ldb_benchmark.py`), Epoch AI ECI exporter (`scripts/export_epoch_eci.py`), bootstrap confidence-interval tooling (`scripts/bootstrap_leaderboard_stats.py`), public trace sanitizer (`scripts/export_public_traces.py`), and technical report directory (`paper/`).

### Private Repository (`hollis-research/ldb-sealed-worlds` — Hollis Research Internal)
Never published publicly; shared only with audited third-party evaluators under NDA (e.g., Epoch AI, METR):
- **Concrete Worlds & Sealed Evaluation Seeds:** Complete `Bioreactor` world package (`generator.py`, `simulator.py`, `equipment.py`, `plugin.py`, `visible/`), sealed leaderboard seeds (`7001+`), and `S1`/`S2`/`S6` certification scripts.
- **Operational Secrets & Spend Ledgers:** `.env`, `phase-spend-*.sqlite3`, compiled `.so` artifacts, VM disk images (`.qcow2`), and raw `results/` campaign logs.

---

## 2. How Both Repositories Work Together (Zero Code Duplication)

The private repository **never forks or copies `workcell/`**. Instead, `hollis-research/ldb-sealed-worlds` depends on the public `latent-dynamics-bench` package and exposes its private worlds via standard Python package entry points (`importlib.metadata.entry_points(group="workcell.worlds")`).

### Plugin Resolution Order (`workcell/registry.py`)
When `workcell.registry.load_world(world_id)` is called:
1. Explicit runtime registrations via `register_world(world_id, factory_or_path)`.
2. Built-in worlds in `_BUILTIN_WORLD_PATHS` — **only when that world directory is actually packaged on disk** (lazy-checked without importing).
3. Installed `workcell.worlds` entry points discovered via `importlib.metadata.entry_points(group="workcell.worlds")`.
4. Direct `module:attr` import specifications.

Because step 2 skips absent built-in directories automatically, installing `ldb-sealed-worlds` alongside the `harness-only` public package registers concrete worlds seamlessly without modifying a single line of `latent-dynamics-bench`.

### Minimal `pyproject.toml` in `hollis-research/ldb-sealed-worlds`
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "ldb-sealed-worlds"
version = "1.0.0"
requires-python = ">=3.11"
dependencies = [
  # Pin to an immutable public release tag or commit SHA in CI/production:
  "latent-dynamics-bench @ git+https://github.com/hollis-research/latent-dynamics-bench.git@ldb-v1.0.0",
]

[project.entry-points."workcell.worlds"]
# In harness-only public mode, concrete worlds resolve directly from this private package:
bioreactor = "ldb_sealed_worlds.bioreactor.plugin:BioreactorWorldPlugin"

[tool.hatch.build.targets.wheel]
packages = ["ldb_sealed_worlds"]
```

---

## 3. Step-by-Step Evaluator Workflow

### Step 1: Clone both repositories side by side
```bash
mkdir -p ~/src/hollis-research && cd ~/src/hollis-research
git clone https://github.com/hollis-research/latent-dynamics-bench.git
git clone git@github.com:hollis-research/ldb-sealed-worlds.git
```

### Step 2: Install public harness + world plugin in one editable environment
Inside `ldb-sealed-worlds`, install the local editable checkout of `latent-dynamics-bench` first, then install `ldb-sealed-worlds` without overriding the editable harness:
```bash
cd ~/src/hollis-research/ldb-sealed-worlds
uv venv
uv pip install -e ../latent-dynamics-bench -e . --no-deps
# (Or with plain pip:)
# pip install -e ../latent-dynamics-bench -e .
```

### Step 3: Verify automatic plugin discovery and containment
```bash
# Confirm worlds appear automatically via workcell.worlds entry points:
workcell info
# Or: ldb info

# Verify frozen scoring core SHA-256 digests:
workcell verify-digests

# Verify zero harness/benchmark leaks in installed world visible/ docs:
workcell audit-visible --world bioreactor --tier L1 --seed 1003

# Run CPU S1/S7 certification on an installed world:
workcell certify --world bioreactor --tier L1 --seed 1003
```

---

## 4. Clean CI Sync & Release Pinning

1. **Public Repo CI (`hollis-research/latent-dynamics-bench`):**
   - Runs `pytest -q`, `tests/workcell/test_architecture_boundaries.py`, `workcell verify-digests`, and `gitleaks` on every push/PR to `main`.
   - Cuts immutable Git tags (`ldb-v1.0.0`, `ldb-v1.0.1`, …) only when `world_physics_sha256` and scoring invariants pass.
2. **Private Repo CI (`hollis-research/ldb-sealed-worlds`):**
   - Pins `latent-dynamics-bench` to an exact public tag or commit SHA in `pyproject.toml` / lockfile (never floating `@main` for official leaderboard runs).
   - Verifies `world_physics_sha256` lock (`1a548511426a...`), `workcell audit-visible`, and `S1`/`S2`/`S6`/`S7` regression checks before executing official runs.
   - Records `harness_git_sha`, `world_git_sha`, and `world_physics_sha256` in every official scorecard manifest so every published number is bit-for-bit reproducible.
