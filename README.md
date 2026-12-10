# Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)

**Latent Dynamics Bench (`LDB`)** is an autonomous scientific discovery and decision-making benchmark published by **[Hollis Research](https://hollisresearch.org)** (nonprofit). In each scored run, an AI agent executes a budgeted, deadline-bound R&D work order inside an isolated Linux workstation connected to a seeded, asynchronous simulated laboratory, delivering two unpooled outputs: a commercial production decision (**Production, `D_recipe`**, 0–100) and a held-out quantile forecasting script (**Forecast, `P`**, 0–100 across `N = 160` sealed conditions).

**`Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)`** ships with the permanently frozen **`Bioreactor` (`rev 2`)** suite across tiers **`L1`**, **`L2`**, and **`L3`** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`), built on the world-agnostic `workcell/` engine (`BaseWorldPlugin` + `importlib.metadata` `workcell.worlds` entry-point discovery).

- **Website & interactive leaderboard:** [https://hollisresearch.org](https://hollisresearch.org)
- **Public harness repository:** [https://github.com/idlandes04/latent-dynamics-bench](https://github.com/idlandes04/latent-dynamics-bench)

## Official `Bioreactor` (`rev 2`) Results (`L1–L3`)

Certified official evaluation cohort: **84 completed runs** across **7 models** and **3 tiers** (`L1`: 21 runs over 3 sealed seeds; `L2`: 28 runs over 4 sealed seeds; `L3`: 35 runs over 4 sealed seeds with seed `7001` replicated twice per model). All runs executed in isolated QEMU ARM64 microVMs under frozen physics digest `1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`, with 0 containment breaches and 0 voided runs. Confidence intervals are seed-clustered 95% bootstrap intervals (`B = 10,000`; full tables and paired differences in [`results/`](results/)).

### L1 — Baseline Scale-Up (`21` runs, seeds `7001`, `7002`, `7004`)

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 3 (3) | 88.96 [85.53, 93.87] | 74.06 [70.59, 76.18] | $8.48 |
| GPT-6.2 Sol | 3 (3) | 75.75 [52.10, 91.39] | 64.62 [59.87, 68.45] | $2.00 |
| Gemini 4 Hydrogen\* | 3 (3) | 69.57 [61.56, 76.98] | 2.96 [-11.24, 24.76] | $1.47 |
| GPT-6.1 Terra | 3 (3) | 57.07 [33.94, 70.40] | 44.18 [18.82, 66.10] | $0.42 |
| DeepSeek V4.1 Flash | 3 (3) | 36.96 [25.26, 50.96] | 22.39 [14.53, 33.79] | $0.19 |
| Claude Sonnet 5.5 | 3 (3) | 29.39 [20.14, 36.62] | 50.73 [48.61, 52.49] | $2.46 |
| Qwen4-35B-A3B | 3 (3) | -0.65 [-10.98, 13.94] | -0.26 [-6.70, 6.14] | $0.07 |

### L2 — Process & Assay Drift (`28` runs, seeds `7001`, `7002`, `7004`, `7009`)

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 4 (4) | 71.12 [64.03, 78.14] | 69.04 [66.59, 72.09] | $9.29 |
| Gemini 4 Hydrogen\* | 4 (4) | 67.33 [56.76, 73.98] | 5.98 [-4.91, 14.83] | $1.62 |
| GPT-6.1 Terra | 4 (4) | 61.35 [55.18, 67.85] | 40.12 [29.55, 53.19] | $0.48 |
| GPT-6.2 Sol | 4 (4) | 43.15 [28.87, 57.42] | 53.64 [47.92, 58.29] | $2.40 |
| Claude Sonnet 5.5 | 4 (4) | 29.31 [17.90, 43.54] | 13.41 [-12.26, 30.12] | $2.96 |
| DeepSeek V4.1 Flash | 4 (4) | 18.81 [10.99, 24.93] | 12.78 [-0.91, 29.10] | $0.24 |
| Qwen4-35B-A3B | 4 (4) | 16.23 [9.58, 22.89] | -7.58 [-26.18, 11.02] | $0.07 |

### L3 — De Novo Zero-SOP Scale-Up (`35` runs, seeds `7001`×2, `7004`, `7007`, `7009`)

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.1 Terra | 4 (5) | 54.45 [39.87, 68.49] | 30.91 [22.31, 40.30] | $0.63 |
| GPT-6.2 Astra | 4 (5) | 50.84 [29.91, 71.77] | 59.75 [57.56, 61.53] | $9.83 |
| GPT-6.2 Sol | 4 (5) | 41.80 [24.60, 59.36] | 47.19 [40.82, 52.98] | $2.65 |
| Claude Sonnet 5.5 | 4 (5) | 39.15 [31.17, 47.80] | 14.60 [7.52, 28.57] | $2.95 |
| Gemini 4 Hydrogen\* | 4 (5) | 7.02 [-17.68, 49.25] | 9.01 [-12.29, 32.10] | $1.93 |
| Qwen4-35B-A3B | 4 (5) | 5.68 [-7.99, 20.35] | -9.36 [-14.19, -2.78] | $0.09 |
| DeepSeek V4.1 Flash | 4 (5) | 0.43 [-12.90, 13.75] | 4.24 [-2.80, 10.46] | $0.28 |

### Upstream Safety-Filter Policy (`< 5%` Interrupt Threshold)

Under the official LDB v1 evaluation policy, models whose upstream safety filter interrupts fewer than 5% of turns remain eligible with disclosure; models exceeding 5% or hitting deterministic upstream blocks are excluded from capability ranking and reported as **`Failed — safety filter triggered`**.

- **\*Gemini 4 Hydrogen:** Eligible under the `< 5%` threshold (`0.36%` upstream safety-filter interrupt rate across 12 completed runs; `3.28%` including initial blocked attempts).
- **Excluded (`Failed — safety filter triggered`):**
  - `Claude Opus 5.5` — `100%` (Failed — safety filter triggered)
  - `Claude Fable 5.2` — `40.2%` (Failed — safety filter triggered)
  - `Claude Haiku 5.5` — `32.3%` (Failed — safety filter triggered)
  - `Gemini 4 Neon` — deterministic upstream HTTP 403 block on `L2 7001` (Failed — safety filter triggered)

### Published Artifacts & Sanitized Traces

- **Epoch AI ECI & bootstrap tables:** [`results/ldb_v1_epoch_eci.json`](results/ldb_v1_epoch_eci.json), [`results/ldb_v1_epoch_eci.csv`](results/ldb_v1_epoch_eci.csv), and [`results/bootstrap_L1.md`](results/bootstrap_L1.md) / [`L2`](results/bootstrap_L2.md) / [`L3`](results/bootstrap_L3.md) (plus `.json`).
- **Sanitized public trajectories:** [`traces/`](traces/) contains 6 leak-audited official `rev 2` runs (`GPT-6.2 Astra L3`, `GPT-6.2 Sol L3`, `GPT-6.1 Terra L3`, `Gemini 4 Hydrogen L2`, `Claude Sonnet 5.5 L3`, `DeepSeek V4.1 Flash L2`, all seed `7001`) plus a zero-dependency static trace viewer at [`traces/index.html`](traces/index.html).

## Core Documentation

- [`MEASUREMENT_INVARIANTS.md`](MEASUREMENT_INVARIANTS.md) — Validity, containment, and accounting invariants governing every scored `benchmark` run.
- [`research/BENCHMARK-PILLARS.md`](research/BENCHMARK-PILLARS.md) — Five Guiding Pillars, construct taxonomy, versioning policy, and 10-point Post-Result Audit Bar.
- [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) — Two-repository `harness-only` release model ([`idlandes04/latent-dynamics-bench`](https://github.com/idlandes04/latent-dynamics-bench) + private sealed worlds package), entry-point plugin workflow, and CI pinning.
- [`research/EPOCH-METR-EVAL-CARD.md`](research/EPOCH-METR-EVAL-CARD.md) — Evaluation card covering construct, scoring (`D_recipe` / `D_net` / `P`), `S1`–`S6` certification summary, containment, and cryptographic locks.
- [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](research/HUMAN-TIME-HORIZON-PROTOCOL.md) — Protocol for grounding model scores against human domain experts under identical substrate rules.
- [`docs/WORLD_AUTHORING.md`](docs/WORLD_AUTHORING.md) — Contract and packaging guide for authoring external worlds on `BaseWorldPlugin`.

## Measurement & Substrate Summary (`LDB v1`)

- **World & tiers:** `Bioreactor` fed-batch upstream + downstream scale-up from `10 mL` / `2 L` development vessels to an un-testable `1,200 L` commercial plant across `L1`, `L2`, and `L3` (de novo, zero-SOP).
- **Dual primary headlines:** `D_recipe` (`K = 2,000` CRN commercial batches, decoupled from lab spend) and `P` (`N = 160` sealed conditions: `96` textbook / `64` outer, crashes scored `-1.0`). Spend efficiency (`D_net`), tail risk, epistemic self-forecast calibration, and operational telemetry are reported separately.
- **Workstation & containment:** Isolated QEMU ARM64 microVM per scored run (`2.0 core-h` compute allocation, `5 min` foreground cap, `30 min` batch cap), data-level `GeneratorFingerprint` containment sweeps, and score-blind `H`/`I`/`R`/`C` trace auditing.
- **Public/private boundary (`harness-only`):** This public repository ([`https://github.com/idlandes04/latent-dynamics-bench`](https://github.com/idlandes04/latent-dynamics-bench)) ships **only** the world-agnostic `workcell/` harness, `adapters/inspect_ai/`, `human_baseline/`, `results/`, `traces/`, `paper/`, and evaluation/ECI tooling. Concrete world simulators (`Bioreactor`) and sealed leaderboard seeds (`7001+`) live strictly inside the private sealed-worlds package (shared with audited third-party evaluators under NDA) and register via `workcell.worlds` entry points so sealed physics cannot be locally reconstructed or RL-trained against.

## Setup and Quickstart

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
# After installing an external/private `workcell.worlds` plugin package:
uv run workcell audit-visible --world bioreactor --tier L1 --seed 1003
uv run workcell scripted-lifecycle --world bioreactor --tier L1 --seed 1003
uv run workcell certify --world bioreactor --tier L1 --seed 1003
```

## Loading External or Sealed Worlds

External packages register world plugins automatically via Python entry points:

```toml
[project.entry-points."workcell.worlds"]
my_world = "my_pkg.plugin:MyWorldPlugin"
```

Once installed alongside this package (`pip install -e .`), `workcell.registry.load_world("my_world")` and `workcell info` discover it automatically. See [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) and [`docs/WORLD_AUTHORING.md`](docs/WORLD_AUTHORING.md) for the full developer and CI workflow.

## Directory Layout

- `workcell/` — World-agnostic `LDB` runtime, VM/container workstation backends, asynchronous lab service, clock, ledger, scoring, containment, blind trace auditor, CLI, `registry.py`, and `worlds/base.py`.
- `results/` — Official `Bioreactor` (`rev 2`) Epoch AI ECI exports (`ldb_v1_epoch_eci.{json,csv}`) and seed-clustered bootstrap reports (`bootstrap_L{1,2,3}.{json,md}`).
- `traces/` — Six leak-audited official `rev 2` run trajectories (`.trace.json`) and static viewer (`index.html`).
- `adapters/inspect_ai/` — Drop-in UK AISI Inspect AI task and unpooled scorer (`ldb_bioreactor`, `ldb_scorer`).
- `human_baseline/` — METR-style human expert time-horizon elicitation kit and Cooke/IDEA analysis tooling.
- `paper/` — Technical report notes and preprint artifact location.
- `organon/` — Shared transport, receipt, containment, and spend-accounting primitives.
- `containers/` — Isolated QEMU ARM64 VM builder (`vm/`) and workstation Dockerfile (`workstation/`).
- `docs/` — World authoring guide (`WORLD_AUTHORING.md`).
- `research/` — Benchmark pillars, evaluation card, release split protocol, and human time-horizon protocol.
- `tests/` — Unit, architecture-boundary, containment, red-team, adapter, and runtime suites.
- `scripts/` — Benchmark launcher, Epoch AI ECI exporter, public trace sanitizer, bootstrap stats, and supervised batch runner.

## License & Citation

Licensed under Apache-2.0 ([`LICENSE`](LICENSE)). Citation metadata is in [`CITATION.cff`](CITATION.cff).
