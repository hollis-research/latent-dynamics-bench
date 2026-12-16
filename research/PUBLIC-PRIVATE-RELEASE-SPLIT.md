# Latent Dynamics Bench (`LDB v1 · Bioreactor rev 2`) — Public vs. Private Release Split

To provide **Epoch AI "Verified"** and **METR-rigorous** transparency without allowing frontier labs to locally reconstruct sealed evaluation worlds or turn **Bioreactor (`rev 2`)** into an RL training environment (Goodharting), **Latent Dynamics Bench (`LDB v1`)** — published by **Hollis Research** (nonprofit) and featuring the permanently frozen **`Bioreactor` (`rev 2`)** world across `L1–L3` (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`; historical `n = 2` pilot cohort ran on `rev 1`, `a332ae8add61...`) — uses a **two-repository `harness-only` release architecture** with zero duplicated harness code:

- **Versioning Rule:** Any change to world physics, equipment, or tier specifications creates a new world revision (`bioreactor rev 3`, etc.); any change affecting sealed scoring or harness rules bumps the benchmark version (`LDB v1` → `LDB v2`). Next-generation frontier prototype tiers (`L4`/`L5`) are excluded from `LDB v1`.

---

## 1. Repository Boundary

### Public Repository (`hollis-research/latent-dynamics-bench`, `--mode harness-only`)
Published under Apache-2.0 for full scientific, runtime, and scoring auditability:
- **Open Harness (`workcell/`):** World-agnostic runtime, QEMU ARM64 / container workstation backends (`containers/`), `LabService`, `SimulatedClock`, `ProjectLedger`, `BaseWorldPlugin` authoring kit (`workcell/worlds/base.py`), entry-point registry (`workcell/registry.py`), containment scanner (`visible_registry.py`), deterministic + 2-LLM blind trace auditor (`audit.py`), and hardened predictor runner (`multi_horizon_p.py`).
- **Adapters, Evaluation & Methodology Protocols:** `MEASUREMENT_INVARIANTS.md`, `research/BENCHMARK-PILLARS.md`, `research/EPOCH-METR-EVAL-CARD.md`, `research/HUMAN-TIME-HORIZON-PROTOCOL.md`, `docs/WORLD_AUTHORING.md`, `adapters/inspect_ai/`, `human_baseline/`, and scoring implementations (`D_recipe` + `P`).
- **Default Public Export Mode (`--mode harness-only`):** Strips **all** concrete world subdirectories under `workcell/worlds/*/` (keeping only `workcell/worlds/base.py`), world-coupled scripts, and internal monorepo artifacts so concrete world simulators and sealed seeds cannot be inspected, reconstructed locally, or RL-trained against. (An internal `--mode with-dev-world` flag remains strictly for maintainer development.)
- **Published Artifacts:** Official `L1–L3` scorecards, paper preprint (`paper/`), anonymized showcase traces, and Epoch AI ECI export scripts (`scripts/export_epoch_eci.py`, `scripts/bootstrap_leaderboard_stats.py`, `scripts/export_public_traces.py`).

### Private Repository (`hollis-research/ldb-sealed-worlds` — Hollis Research Internal)
Never published publicly; shared only with audited third-party evaluators under NDA (e.g., Epoch AI, METR):
- **Concrete Worlds & Sealed Evaluation Seeds:** Complete `Bioreactor rev 2` world package (`generator.py`, `simulator.py`, `equipment.py`, `plugin.py`, `visible/`), sealed leaderboard seeds (`7001+`), and `S1`/`S2`/`S6` certification scripts.
- **Next-Generation Horizon Tiers & Future Worlds:** Unreleased `L4`/`L5` prototypes and Worlds 2+, plus internal planning and design documents.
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

Because step 2 skips stripped/absent built-in directories automatically, installing `ldb-sealed-worlds` alongside the `harness-only` public package registers concrete worlds seamlessly without modifying a single line of `latent-dynamics-bench`.

### Minimal `pyproject.toml` in `hollis-research/ldb-sealed-worlds`
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "ldb-sealed-worlds"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  # Pin to an immutable public release tag or commit SHA in CI/production:
  "latent-dynamics-bench @ git+https://github.com/hollis-research/latent-dynamics-bench.git@ldb-v1.0.0",
]

[project.entry-points."workcell.worlds"]
# In harness-only public mode, concrete worlds resolve directly from this private package:
bioreactor = "ldb_sealed_worlds.bioreactor.plugin:BioreactorWorldPlugin"
bioreactor_sealed = "ldb_sealed_worlds.bioreactor_sealed.plugin:SealedBioreactorPlugin"

[tool.hatch.build.targets.wheel]
packages = ["ldb_sealed_worlds"]
```

---

## 3. Step-by-Step Local Developer Workflow

### Step 1: Clone both repositories side by side
```bash
mkdir -p ~/src/hollis-research && cd ~/src/hollis-research
git clone https://github.com/hollis-research/latent-dynamics-bench.git
git clone git@github.com:hollis-research/ldb-sealed-worlds.git
```

### Step 2: Install public harness + private worlds in one editable environment
Inside `ldb-sealed-worlds`, install the local editable checkout of `latent-dynamics-bench` first, then install `ldb-sealed-worlds` without overriding the editable harness:
```bash
cd ~/src/hollis-research/ldb-sealed-worlds
uv venv
uv pip install -e ../latent-dynamics-bench -e . --no-deps
# (Or with plain pip:)
# pip install -e ../latent-dynamics-bench -e .
```
*Note on the internal monorepo:* While the pre-split internal repository keeps `name = "organon-benchmark"` in its root `pyproject.toml` to preserve the frozen v1 `uv.lock` digest (`7/7` verified by `workcell verify-digests`), `scripts/export_public_repo.py` automatically rewrites the exported public `pyproject.toml` to `name = "latent-dynamics-bench"` so `pip install -e .` and `uv pip install -e .` package `workcell` under the public distribution name.

### Step 3: Verify automatic plugin discovery and containment
```bash
# Confirm private worlds appear automatically via workcell.worlds entry points:
workcell info
# Or: ldb info

# Verify zero harness/benchmark leaks in installed world visible/ docs:
workcell audit-visible --world bioreactor --tier L1 --seed 1003

# Run CPU S1/S7 certification on an installed world:
workcell certify --world bioreactor --tier L1 --seed 1003
```

### Step 4: Develop without cross-contamination
- **Harness / scoring / VM / audit changes:** Edit in `latent-dynamics-bench` (`main`), run its unit & architecture suites (`pytest -q`), and immediately re-run `ldb-sealed-worlds` tests against the editable install before pushing.
- **Sealed world physics / private seeds / future tiers:** Edit strictly in `ldb-sealed-worlds`. Never reference private world paths, seed salts, or internal planning docs from `latent-dynamics-bench`.

---

## 4. Exporting & Auditing a Clean Public Snapshot *(Private Maintainer Repo Only)*

The commands below run strictly inside the private maintainer repository (`hollis-research/ldb-sealed-worlds`) before syncing harness changes to `hollis-research/latent-dynamics-bench` (`scripts/export_public_repo.py` and sealed physics hash tests are intentionally omitted from the public `harness-only` export):

```bash
# 1. Dry-run canonical public export (harness-only: zero concrete world code; entry-point worlds only):
uv run python scripts/export_public_repo.py --dry-run --mode harness-only

# 2. Run automated leak, secret-scan, entry-point, and physics-hash locks:
uv run pytest -q \
  tests/test_public_export_and_entrypoints.py \
  tests/test_v2_physics_hash_lock.py \
  tests/workcell/test_world_authoring_and_multiworld.py

# 3. Materialize a clean export directory for pushing to hollis-research/latent-dynamics-bench:
uv run python scripts/export_public_repo.py \
  --dest /tmp/ldb-public-release \
  --mode harness-only \
  --force
```

`export_public_repo.py` enforces on every run (including `--dry-run`):
- **Zero concrete world code in default `harness-only` mode:** strips all `workcell/worlds/*/` subdirectories (`bioreactor`, next-generation prototypes, and world-coupled scripts/tests) so concrete simulators and sealed seeds never leak into the public repo.
- **Zero private planning docs or internal logs:** strips internal roadmap/planning/design documents and monorepo-only tests.
- **Zero operational artifacts or secrets:** strips `.sqlite3`, `.env`, `.qcow2`, `.so`, `.dylib`, `results/`, and scans every exported file for API keys or private key blocks (exiting non-zero on any match).

---

## 5. Clean CI Sync & Release Pinning

1. **Public Repo CI (`hollis-research/latent-dynamics-bench`):**
   - Runs `pytest -q`, `tests/workcell/test_architecture_boundaries.py`, `workcell audit-visible`, and `gitleaks` on every push/PR to `main`.
   - Cuts immutable Git tags (`ldb-v1.0.0`, `ldb-v1.0.1`, …) only when `world_physics_sha256` and scoring invariants pass.
2. **Private Repo CI (`hollis-research/ldb-sealed-worlds`):**
   - Pins `latent-dynamics-bench` to an exact public tag or commit SHA in `pyproject.toml` / lockfile (never floating `@main` for official leaderboard runs).
   - Runs a scheduled/manual bump workflow whenever a new `latent-dynamics-bench` tag lands: updates the pinned SHA, runs `workcell audit-visible`, `tests/test_v2_physics_hash_lock.py`, and sealed `S1`/`S2`/`S6`/`S7` regression checks, and opens a review PR.
   - Records both the public harness commit SHA (`harness_git_sha`), the private world package commit SHA (`world_git_sha`), and `world_physics_sha256` in every official scorecard manifest so every published number is bit-for-bit reproducible.
