# Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)

**Latent Dynamics Bench (`LDB`)** is an autonomous scientific discovery and decision-making benchmark published by **[Hollis Research](https://hollisresearch.org)** (501(c)(3) nonprofit). In each scored run, an AI agent executes a budgeted, deadline-bound R&D work order inside an isolated Linux workstation connected to a seeded, asynchronous simulated laboratory, delivering two unpooled outputs: a commercial production decision (**Production, `D_recipe`**, `−100 to 100`; `0` = baseline, `100` = optimal, floored at `−100`) and a held-out quantile forecasting script (**Forecast, `P`**, `−100 to 100`; `0` = marginal baseline, `100` = oracle, floored at `−100` across `N = 160` sealed conditions). Clipped `[0, 1]` scores are provided only in Epoch ECI export columns.

**`Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)`** ships with the permanently frozen **`Bioreactor` (`rev 2`)** suite across tiers **`L1`**, **`L2`**, and **`L3`** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`), built on the world-agnostic `workcell/` engine (`BaseWorldPlugin` + `importlib.metadata` `workcell.worlds` entry-point discovery).

- **Website & interactive leaderboard:** [https://hollisresearch.org](https://hollisresearch.org)
- **Public harness repository:** [https://github.com/hollis-research/latent-dynamics-bench](https://github.com/hollis-research/latent-dynamics-bench)

## Independent Auditor Index (Epoch AI Rubric v1 / METR)

Direct links to every inspectable harness, scoring, statistical, and provenance artifact for external review:

| Audit Area | Public Artifact(s) | Notes |
|---|---|---|
| **Task Prompt & Workspace** | [`samples/dev_task_packet/`](samples/dev_task_packet/) | Verbatim `L2` `DEV_SEED 1001` system prompt, `work_order.md`, `equipment_manual.md`, `sdk_reference.md` (`0` audit findings; no simulator equations or sealed seeds). |
| **Sanitized Trajectories** | [`traces/`](traces/) & [`traces/index.html`](traces/index.html) | 6 leak-audited official `rev 2` trajectories (`Astra`, `Sol`, `Terra`, `Hydrogen*`, `Sonnet 5.5`, `DeepSeek V4.1 Flash`, seed `7001`). |
| **Scoring & Containment Code** | [`workcell/scoring/`](workcell/scoring/) & [`workcell/audit.py`](workcell/audit.py) | Deterministic mechanistic/quantile scoring (`0` LLM judges); `GeneratorFingerprint` containment checks; `< 5%` upstream safety-filter rule. |
| **Tier & Gate Provenance** | [`results/tier_specifications.json`](results/tier_specifications.json), [`results/pre_run_gate_summary.json`](results/pre_run_gate_summary.json), [`results/RERUN_DISCLOSURE.md`](results/RERUN_DISCLOSURE.md) | Frozen tier budgets, 12 anti-shortcut certification gates (`S1`–`S6`), exact commit hashes, and full attempt-inclusive rerun/refusal disclosure. |
| **Statistical & ECI Exports** | [`results/bootstrap_L1.md`](results/bootstrap_L1.md) / [`L2`](results/bootstrap_L2.md) / [`L3`](results/bootstrap_L3.md), [`results/ldb_v1_epoch_eci.csv`](results/ldb_v1_epoch_eci.csv) & [`.json`](results/ldb_v1_epoch_eci.json) | Seed-clustered bootstrap CIs (`B = 10,000`), primary pooled-residual Holm FWER + heteroscedastic pair-specific paired-t sensitivity, and ECI rows (`n = 9` runs per model on headline `L3`; `16` runs total per model across `L1–L3`). |
| **Preprint & Eval Card** | [`paper/ldb_v1_preprint.pdf`](paper/ldb_v1_preprint.pdf), [`research/EPOCH-METR-EVAL-CARD.md`](research/EPOCH-METR-EVAL-CARD.md), [`MEASUREMENT_INVARIANTS.md`](MEASUREMENT_INVARIANTS.md) | Full methodology, pinned serving stack (Table 4), and validity invariants. |
| **Sealed Worlds NDA Access** | Private repo `ldb-sealed-worlds` | Independent evaluation bodies (e.g., Epoch AI, METR) may request read-only NDA access to the private `workcell.worlds.bioreactor` physics simulator and sealed seeds (`7001+`) via [hollisresearch.org](https://hollisresearch.org). |

## Official `Bioreactor` (`rev 2`) Results (`L1–L3`)

Certified official evaluation cohort: **112 completed runs** across **7 models** and **3 tiers** (`L1`: 21 runs over 3 sealed seeds; `L2`: 28 runs over 4 sealed seeds; `L3`: 63 runs over 8 sealed seeds with seed `7001` replicated twice per model; `$278.60` total API spend). **`GPT-6.2 Astra`** ranks #1 on both `D_recipe` and `P` across all three tiers (`L3`: `62.26` / `62.74`), with strong `L3` cross-seed reliability (`ICC(2, k=8) = 0.894` on `D_recipe`, `0.938` on `P`; single-seed `ICC(2,1) = 0.512` / `0.655`) and `8/21` primary pooled-residual Holm–Bonferroni significant pairwise contrasts on `L3` `D_recipe` (`10/21` on `L3` `P`; under heteroscedastic paired-t sensitivity, `6/21` on `D_recipe` and `13/21` on `P`). All runs executed in isolated QEMU ARM64 microVMs under frozen physics digest `1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`, with 0 containment breaches and 0 voided runs. Confidence intervals are seed-clustered 95% bootstrap intervals (`B = 10,000`; full tables, paired differences, pre-run gate summaries, and rerun provenance in [`results/`](results/)).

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

### L3 — De Novo Zero-SOP Scale-Up (`63` runs, seeds `7001`×2, `7004`, `7007`, `7009`, `7014`, `7016`, `7027`, `7030`)

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 8 (9) | 62.26 [46.80, 74.20] | 62.74 [60.21, 65.27] | $9.53 |
| GPT-6.1 Terra | 8 (9) | 53.88 [46.01, 61.42] | 34.33 [28.40, 39.96] | $0.69 |
| GPT-6.2 Sol | 8 (9) | 46.89 [33.30, 60.42] | 50.80 [45.94, 55.03] | $2.61 |
| Claude Sonnet 5.5 | 8 (9) | 34.05 [25.51, 41.88] | 15.04 [8.43, 23.11] | $3.00 |
| Gemini 4 Hydrogen\* | 8 (9) | 14.76 [-8.99, 42.79] | -6.77 [-37.93, 18.54] | $1.99 |
| DeepSeek V4.1 Flash | 8 (9) | 7.14 [-4.05, 18.71] | 10.67 [-0.23, 21.79] | $0.29 |
| Qwen4-35B-A3B | 8 (9) | 1.54 [-8.28, 12.18] | -11.83 [-21.89, -2.10] | $0.09 |

### Upstream Safety-Filter Policy (`< 5%` Interrupt Threshold)

Under the official LDB v1 evaluation policy, we distinguish **initial eligibility probes** from **mid-run intermittent interrupts**:

- **Initial eligibility probes (excluded as `Failed — provider policy/safety block`):** Candidate models that fail their initial `rev 2` `L2 7001` eligibility probe with consecutive refusal loops or a deterministic probe abort prior to any clean completion are excluded from capability ranking:
  - `Claude Opus 5.5` — `75/75` (100%) consecutive refusals on `rev 2` L2 `7001` (`$1.61`)
  - `Claude Haiku 5.5` — `75/75` (100%) consecutive Anthropic ToS anti-reverse-engineering refusals on `rev 2` L2 `7001` (`$0.05`; `32.3%` on `rev 1`)
  - `Claude Fable 5.2` — `42/42` (100%) consecutive Anthropic ToS refusals (`$0.73`) triggering a turn-43 HTTP 403 1-hour account-level temporary suspension on `rev 2` L2 `7001` (`40.2%` on `rev 1`)
  - `Gemini 4 Neon` — deterministic upstream HTTP 403 (`content_policy_violation / OTHER`) probe abort after 55 turns on `rev 2` L2 `7001`
- **Mid-run intermittent interrupts (`*Gemini 4 Hydrogen`, eligible with full disclosure):** Passed its initial eligibility probe and completed all 16 official runs under the `< 5%` turn-level threshold, while incurring mid-run upstream `HTTP 403` interrupts reported across three explicit denominators: **`1.04%` (`16 / 1,538` API-request turns = `1,522` completed turns + `16` retried HTTP 403 turns)** across its 16 completed runs, **`3.70%` (`68 / 1,837` attempt-inclusive API-request turns)** across all 16 completed + 4 archived mid-run aborts, AND a **`20%` (`4 / 20`) attempt abort rate** (4 mid-run HTTP 403 aborts archived unscored and rerun cleanly; all 6 other ranked models recorded `0.00%` across `9,233` completed turns; see [`results/RERUN_DISCLOSURE.md`](results/RERUN_DISCLOSURE.md)).

### Seed Lifecycle & Contamination Policy

Because the 6 sanitized public trajectories in [`traces/`](traces/) disclose execution histories on Wave 1 seed **`7001`** (which also served as the `L3` within-seed replicate seed), **seed `7001` is formally retired from all future sealed evaluation pools** (`RETIRED_PUBLIC_TRACE_SEEDS = {7001}` in `workcell/seeds.py`). Going forward, sanitized trajectories are published **only** for formally retired or `DEV` seeds — never for active sealed leaderboard seeds — and every future evaluation wave is pre-registered with hash-committed seed sets drawn strictly from unexposed pools before model execution begins.

### Exploratory `2×` Shift-Budget Elicitation Ablation (`L3`, `28 h` / `452` requests)

To explore whether `Gemini 4 Hydrogen*`'s `16/16` `hours_exhausted` terminations reflected a tight harness wall, we ran a small exploratory `2×` shift-budget ablation (`28 h`, `452` requests, fixed `$75k` lab budget; `$19.47` ablation + `$0.77` uniform `rev 2` probes = `$20.24` total ledger spend) on `L3` seeds `7001`, `7009`, and `7014` alongside `GPT-6.1 Terra` as an anchor control (`0/26` compaction amnesia, `5/5` completed runs passed containment and blind audit):

- **Gemini 4 Hydrogen\* (`28 h`, exploratory `n = 2` completed seeds):** Still hit `hours_exhausted` on `2/2` completed seeds (`7001`: `28.07 h`, `D_recipe` `-7.3 -> +63.0`, rejection `88.3% -> 22.4%`, `P` `39.2 -> 20.2`; `7009`: `28.03 h` after one earlier `8.1 h` HTTP 403 abort, held `+49.4` [`0.8%` rej] at turn 227 before cutting polish `0.35 -> 0.26` unverified after an expired sample assay to finish at `-19.4` [`100.0%` HCP rejection], `P` `-16.1 -> +24.4`); both `7014` attempts hit Gemini compaction HTTP 403 interrupts at `12.0 h` and `22.7 h` before submitting.
- **GPT-6.1 Terra (`28 h` control, `n = 3` seeds):** Voluntarily declared finish on `3/3` seeds (`18.8–27.3 h`), raising 3-seed mean `D_recipe` from `45.7 -> 63.5` (`+17.8` pts; `7001`: `65.4`, `7009`: `53.3`, `7014`: `71.6`) and cutting batch rejection from `26.0% -> 2.4%` while leaving `P` nearly flat (`36.3 -> 37.4`, with `textbook` `P` `38.3 -> 44.3` and `outer` `P` `32.0 -> 27.4` due to saturating the fixed `$75k` lab budget).

### Published Artifacts & Sanitized Traces

- **Epoch AI ECI, bootstrap, gate & disclosure artifacts:** [`results/ldb_v1_epoch_eci.json`](results/ldb_v1_epoch_eci.json), [`results/ldb_v1_epoch_eci.csv`](results/ldb_v1_epoch_eci.csv), [`results/bootstrap_L1.md`](results/bootstrap_L1.md) / [`L2`](results/bootstrap_L2.md) / [`L3`](results/bootstrap_L3.md) (plus `.json`), [`results/pre_run_gate_summary.json`](results/pre_run_gate_summary.json), and [`results/RERUN_DISCLOSURE.md`](results/RERUN_DISCLOSURE.md).
- **Sanitized public trajectories:** [`traces/`](traces/) contains 6 leak-audited official `rev 2` runs (`GPT-6.2 Astra L3`, `GPT-6.2 Sol L3`, `GPT-6.1 Terra L3`, `Gemini 4 Hydrogen L2`, `Claude Sonnet 5.5 L3`, `DeepSeek V4.1 Flash L2`, all seed `7001`) plus a zero-dependency static trace viewer at [`traces/index.html`](traces/index.html).

## Core Documentation

- [`MEASUREMENT_INVARIANTS.md`](MEASUREMENT_INVARIANTS.md) — Validity, containment, and accounting invariants governing every scored `benchmark` run.
- [`research/BENCHMARK-PILLARS.md`](research/BENCHMARK-PILLARS.md) — Five Guiding Pillars, construct taxonomy, versioning policy, and 10-point Post-Result Audit Bar.
- [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) — Two-repository `harness-only` release model ([`hollis-research/latent-dynamics-bench`](https://github.com/hollis-research/latent-dynamics-bench) + private sealed worlds package), entry-point plugin workflow, and CI pinning.
- [`research/EPOCH-METR-EVAL-CARD.md`](research/EPOCH-METR-EVAL-CARD.md) — Evaluation card covering construct, scoring (`D_recipe` / `D_net` / `P`), `S1`–`S6` certification summary, containment, and cryptographic locks.
- [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](research/HUMAN-TIME-HORIZON-PROTOCOL.md) — Protocol for grounding model scores against human domain experts under identical substrate rules.
- [`docs/WORLD_AUTHORING.md`](docs/WORLD_AUTHORING.md) — Contract and packaging guide for authoring external worlds on `BaseWorldPlugin`.

## Measurement & Substrate Summary (`LDB v1`)

- **World & tiers:** `Bioreactor` fed-batch upstream + downstream scale-up from `10 mL` / `2 L` development vessels to an un-testable `1,200 L` commercial plant across `L1`, `L2`, and `L3` (de novo, zero-SOP).
- **Dual primary headlines:** `D_recipe` (`K = 2,000` CRN commercial batches, decoupled from lab spend) and `P` (`N = 160` sealed conditions: `96` textbook / `64` outer, crashes scored `-1.0`). Spend efficiency (`D_net`), tail risk, epistemic self-forecast calibration, and operational telemetry are reported separately.
- **Workstation & containment:** Isolated QEMU ARM64 microVM per scored run (`2.0 core-h` compute allocation, `5 min` foreground cap, `30 min` batch cap), frozen physics digest verification, and data-level `GeneratorFingerprint` containment sweeps.
- **Public/private boundary (`harness-only`):** This public repository ([`https://github.com/hollis-research/latent-dynamics-bench`](https://github.com/hollis-research/latent-dynamics-bench)) ships **only** the world-agnostic `workcell/` harness, `adapters/inspect_ai/`, `human_baseline/`, `results/`, `traces/`, `paper/`, and evaluation/ECI tooling. Concrete world simulators (`Bioreactor`) and sealed leaderboard seeds (`7001+`) live strictly inside the private sealed-worlds package (shared with audited third-party evaluators under NDA) and register via `workcell.worlds` entry points so sealed physics cannot be locally reconstructed or RL-trained against.

## Setup and Quickstart

Requirements: macOS or Linux, Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/), and QEMU / Docker for sandboxed VM or container runs.

```sh
uv sync --no-lock
uv run pytest -q
uv run python -m workcell.cli info
uv run python -m workcell.cli verify-digests
```

`pytest` defaults to `-ra -n auto --dist load` (see `pyproject.toml`; pass `-n0` for serial runs). `verify-digests` checks the frozen LDB v1 `workcell/scoring/` core files (`decision.py`, `prediction.py`, `self_forecast.py`, `funnel.py`) alongside legacy contract files (`10/10` in this public checkout).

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

- `workcell/` — World-agnostic `LDB` runtime, VM/container workstation backends, asynchronous lab service, clock, ledger, scoring, containment, CLI, `registry.py`, and `worlds/base.py`.
- `results/` — Official 112-run `Bioreactor` (`rev 2`) Epoch AI ECI exports (`ldb_v1_epoch_eci.{json,csv}`), seed-clustered bootstrap reports (`bootstrap_L{1,2,3}.{json,md}`), sanitized pre-run gate summary (`pre_run_gate_summary.json`), and commit/rerun provenance (`RERUN_DISCLOSURE.md`).
- `samples/` — Verbatim leak-audited `DEV_SEED` task packet (`samples/dev_task_packet/`).
- `traces/` — Six leak-audited official `rev 2` run trajectories (`.trace.json`) and static viewer (`index.html`).
- `adapters/inspect_ai/` — Drop-in UK AISI Inspect AI task and unpooled scorer (`ldb_bioreactor`, `ldb_scorer`).
- `human_baseline/` — Preregistered RE-Bench-style empirical L3 human expert pilot kit (`n = 3–5` industrial MSAT engineers on sealed L3 seeds logging score vs. real active hours at 2/4/8/12 h).
- `paper/` — Technical report notes and preprint artifact location.
- `organon/` — Legacy transport, receipt, containment, and spend-accounting compatibility modules imported by `workcell/` (retained for backward compatibility; LDB v1 lives in `workcell/`).
- `containers/` — Isolated QEMU ARM64 VM builder (`vm/`) and workstation Dockerfile (`workstation/`).
- `docs/` — World authoring guide (`WORLD_AUTHORING.md`).
- `research/` — Benchmark pillars, evaluation card, release split protocol, and human time-horizon protocol.
- `tests/` — Unit, architecture-boundary, containment, red-team, adapter, and runtime suites.
- `scripts/` — Benchmark launcher, Epoch AI ECI exporter, public trace sanitizer, bootstrap stats, and supervised batch runner.

## License & Citation

Licensed under Apache-2.0 ([`LICENSE`](LICENSE)). Citation metadata is in [`CITATION.cff`](CITATION.cff).
