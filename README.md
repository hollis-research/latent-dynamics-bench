# Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)

**Latent Dynamics Bench (`LDB`)** is an autonomous scientific discovery and decision-making benchmark published by **Hollis Research** (nonprofit). In each scored run, an AI agent executes a budgeted, deadline-bound R&D work order inside an isolated Linux workstation connected to a seeded, asynchronous simulated laboratory, delivering two unpooled outputs: a commercial production decision (**`D_recipe`**, 0–100) and a held-out quantile forecasting script (**`P`**, 0–100 across `N = 160` sealed conditions).

**`Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)`** ships with the permanently frozen **`Bioreactor`** domain suite across tiers **`L1`**, **`L2`**, and **`L3`** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`), built on the world-agnostic `workcell/` engine (`BaseWorldPlugin` + `importlib.metadata` `workcell.worlds` entry-point discovery).

## Core documentation

- [`MEASUREMENT_INVARIANTS.md`](MEASUREMENT_INVARIANTS.md) — Non-negotiable validity, containment, and accounting invariants governing every scored `benchmark` run.
- [`research/BENCHMARK-PILLARS.md`](research/BENCHMARK-PILLARS.md) — Five Guiding Pillars, construct taxonomy, versioning policy, and mandatory 10-point Post-Result Audit Bar.
- [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) — Two-repository `harness-only` release model (`hollis-research/latent-dynamics-bench` + private `hollis-research/ldb-sealed-worlds`), entry-point plugin workflow, and CI pinning.
- [`research/EPOCH-METR-EVAL-CARD.md`](research/EPOCH-METR-EVAL-CARD.md) — Evaluation card covering construct, scoring (`D_recipe` / `D_net` / `P`), `S1`–`S6` certification summary, containment, and cryptographic locks.
- [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](research/HUMAN-TIME-HORIZON-PROTOCOL.md) — Protocol for grounding model scores against human domain experts under identical substrate rules.
- [`docs/WORLD_AUTHORING.md`](docs/WORLD_AUTHORING.md) — Contract and packaging guide for authoring external or future worlds on `BaseWorldPlugin`.

## Measurement & substrate summary (`LDB v1`)

- **World & tiers:** `Bioreactor` fed-batch upstream + downstream scale-up from `10 mL` / `2 L` development vessels to an un-testable `1,200 L` commercial plant across `L1`, `L2`, and `L3` (de novo, zero-SOP).
- **Dual primary headlines:** `D_recipe` (`K = 2,000` CRN commercial batches, decoupled from lab spend) and `P` (`N = 160` sealed conditions: `96` textbook / `64` outer, crashes scored `-1.0`). Spend efficiency (`D_net`), tail risk, epistemic self-forecast calibration, and operational telemetry are reported separately.
- **Workstation & containment:** Isolated QEMU ARM64 microVM per scored run (`2.0 core-h` compute allocation, `5 min` foreground cap, `30 min` batch cap), data-level `GeneratorFingerprint` containment sweeps, and score-blind `H`/`I`/`R`/`C` trace auditing.
- **Public/private boundary (`harness-only`):** This public repository (`hollis-research/latent-dynamics-bench`) ships **only** the world-agnostic `workcell/` harness, `adapters/inspect_ai/`, `human_baseline/`, `paper/`, and evaluation/ECI tooling. Concrete world simulators (`Bioreactor`), sealed leaderboard seeds (`7001+`), and future worlds live strictly inside private `hollis-research/ldb-sealed-worlds` (shared with audited third-party evaluators under NDA) and register via `workcell.worlds` entry points so sealed worlds cannot be locally reconstructed or RL-trained against.

## Setup and quickstart

Requirements: macOS or Linux, Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/), and QEMU / Docker for sandboxed VM or container runs.

```sh
uv sync
uv run pytest -q
uv run python -m workcell.cli info
uv run python -m workcell.cli verify-digests
```

`pytest` defaults to `-ra -n auto --dist load` (see `pyproject.toml`; pass `-n0` for serial runs).

Common `workcell` CLI commands (no LLM API key required):

```sh
uv run workcell info
# After installing an external/private `workcell.worlds` plugin package (e.g., hollis-research/ldb-sealed-worlds):
uv run workcell audit-visible --world bioreactor --tier L1 --seed 1003
uv run workcell scripted-lifecycle --world bioreactor --tier L1 --seed 1003
uv run workcell certify --world bioreactor --tier L1 --seed 1003
```

## Loading external or sealed worlds

External packages (including `hollis-research/ldb-sealed-worlds`) register world plugins automatically via Python entry points:

```toml
[project.entry-points."workcell.worlds"]
my_world = "my_pkg.plugin:MyWorldPlugin"
```

Once installed alongside this package (`pip install -e .`), `workcell.registry.load_world("my_world")` and `workcell info` discover it automatically. See [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) and [`docs/WORLD_AUTHORING.md`](docs/WORLD_AUTHORING.md) for the full developer and CI workflow.

## Directory layout

- `workcell/` — World-agnostic `LDB` runtime, VM/container workstation backends, asynchronous lab service, clock, ledger, scoring, containment, blind trace auditor, CLI, `registry.py`, and `worlds/base.py`.
- `adapters/inspect_ai/` — Drop-in UK AISI Inspect AI task and unpooled scorer (`ldb_bioreactor`, `ldb_scorer`).
- `human_baseline/` — METR-style human expert time-horizon elicitation kit and Cooke/IDEA analysis tooling.
- `paper/` — Technical report placeholder (manuscript and results to be added upon completion of the official `L1–L3` evaluation).
- `organon/` — Shared transport, receipt, containment, and spend-accounting primitives.
- `containers/` — Isolated QEMU ARM64 VM builder (`vm/`) and workstation Dockerfile (`workstation/`).
- `docs/` — World authoring guide (`WORLD_AUTHORING.md`).
- `research/` — Benchmark pillars, evaluation card, release split protocol, and human time-horizon protocol.
- `tests/` — Unit, architecture-boundary, containment, red-team, adapter, and runtime suites.
- `scripts/` — Benchmark launcher, Epoch AI ECI exporter, public trace sanitizer, bootstrap stats, and supervised batch runner.

## License & citation

Licensed under Apache-2.0 ([`LICENSE`](LICENSE)). Citation metadata is in [`CITATION.cff`](CITATION.cff).
