# Latent Dynamics Bench v1

How well can an AI model make a decision when it cannot check the outcome right away? **Latent Dynamics Bench (LDB)** tests this question in a simulated laboratory. Each model has a budget and a deadline. It must choose a production plan and predict outcomes under conditions it has never seen.

[Hollis Research](https://hollisresearch.org), an independent 501(c)(3) nonprofit, evaluated seven models across three difficulty levels (`L1`, `L2` and `L3`). The first release covers one simulation, Bioreactor revision 2.

We report two scores separately.

- **Production** (`D_recipe`) measures the quality of the final decision. A score of 0 represents the baseline and 100 corresponds to the certified best-known reference optimum $V^*$ (floored at −100, and mathematically unbounded above 100 if a submission beats a supplied reference).
- **Forecast** (`P`) measures prediction accuracy across 160 unseen conditions. A score of 0 represents the marginal baseline, which ignores the specific condition. A score of 100 represents the benchmark’s reference forecast with full knowledge of the simulation.

Both scores are floored at −100; negative values fall below the corresponding baseline. Only external Epoch Capabilities Index (ECI) exports apply a lossy `[0, 1]` clipping transform while native scores remain primary.

[Results and charts](https://hollisresearch.org/research/#results) · [Paper](paper/ldb_v1_preprint.pdf) · [Data](results/) · [Reruns and exclusions](results/RERUN_DISCLOSURE.md) · [Run histories](traces/)

## Core documentation

| Guide | What you can find there |
| --- | --- |
| [Evaluation card](research/EPOCH-METR-EVAL-CARD.md) | Scope, validation checks and limitations |
| [Measurement rules](MEASUREMENT_INVARIANTS.md) | Conditions required for comparable scores |
| [Benchmark design](research/BENCHMARK-PILLARS.md) | Scientific criteria, versioning and review checklist |
| [Public and restricted materials](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) | What you can verify with this repository |

[Human study protocol](research/HUMAN-TIME-HORIZON-PROTOCOL.md) · [Simulation interface](docs/WORLD_AUTHORING.md) · [Inspect AI](docs/WORLD_AUTHORING.md#inspect-ai-adapter) · [Analysis worker](docs/WORLD_AUTHORING.md#analysis-worker-v02)

## Reviewing the evidence

These materials support independent review. The checks described here were performed by Hollis Research. They do not imply external certification.

| Review question | Where to look | Evidence |
|---|---|---|
| What did a model see? | [Example task](samples/dev_task_packet/) | Original instructions and reference files from a Level 2 development scenario (seed `1001`). |
| How did models respond? | [Run histories](traces/) and [viewer](traces/index.html) | Six reviewed histories from revision 2. All use the retired scenario `7001`. |
| Who scored the submissions? | [Scoring code](workcell/scoring/) and [audit code](workcell/audit.py) | Fixed calculations determine the scores. No language model judges the answers. The audit checks for unintended access to hidden information. |
| How were the tests checked? | [Level definitions](results/tier_specifications.json), [validation summary](results/pre_run_gate_summary.json) and [rerun record](results/RERUN_DISCLOSURE.md) | Budgets, tests for shortcuts, software versions and reasons for exclusions. |
| Which differences are statistically significant? | [Level 1](results/bootstrap_L1.md), [Level 2](results/bootstrap_L2.md), [Level 3](results/bootstrap_L3.md) | Pairwise tests, confidence intervals and sensitivity analyses. Download the [CSV](results/ldb_v1_epoch_eci.csv) or [JSON](results/ldb_v1_epoch_eci.json) for the underlying scores. |
| How was the study designed? | [Paper](paper/ldb_v1_preprint.pdf), [evaluation card](research/EPOCH-METR-EVAL-CARD.md) and [measurement rules](MEASUREMENT_INVARIANTS.md) | Methods, model configurations, limitations and requirements for comparisons. |
| **Restricted access** | [Contact Hollis Research](https://hollisresearch.org/contact/) | Independent reviewers can request read-only access under a nondisclosure agreement. The simulator and the hidden test cases are excluded from the public package. |

## Results for Bioreactor revision 2

Seven models completed **112 runs**. Level 1 had 21 runs across three scenarios, Level 2 had 28 across four, and Level 3 had 63 across eight. Each scenario has a numeric identifier called a *seed*. Every model ran seed `7001` twice at Level 3. The completed runs cost $278.60 in API fees.

GPT-6.2 Astra had the highest mean score on both measures at all three levels. At Level 3, it scored 62.26 for production and 62.74 for forecasting. **The Level 3 production difference between Astra and GPT-6.1 Terra was not statistically significant** in this group of models.

The tables show 95% confidence intervals (CI) from 10,000 bootstrap samples grouped by seed. API costs give each seed equal weight. See the [Level 3 analysis](results/bootstrap_L3.md) for the pairwise tests.

<details>
<summary>Reliability, statistical tests and software version</summary>

At Level 3, the intraclass correlation across eight seeds (`ICC(2, k=8)`) was 0.894 for production and 0.938 for forecast. Single-seed reliability (`ICC(2,1)`) was 0.512 and 0.655, respectively.

The primary test used pooled residuals and the Holm–Bonferroni correction. Of 21 model pairs, 8 differed significantly on production and 10 on forecast. A sensitivity analysis using a separate paired t-test for each pair found 6 and 13 significant differences, respectively.

All 112 Wave 1 runs executed agent workstations inside isolated QEMU ARM64 virtual machines under the same simulator version (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`), while in-run predictor validation ran in the host process and post-run sealed scoring ran in a separate host subprocess (subsequent post-Wave-1 commit `c5dd284` moved predictor validation inside the isolated VM boundary). No runs were voided, all 112 containment sweeps passed, and independent restricted review of historical Wave 1 submissions and scoring records remains pending.

</details>

### Level 1 · 21 runs on seeds `7001`, `7002` and `7004`

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 3 (3) | 88.96 [85.53, 93.87] | 74.06 [70.59, 76.18] | $8.48 |
| GPT-6.2 Sol | 3 (3) | 75.75 [52.10, 91.39] | 64.62 [59.87, 68.45] | $2.00 |
| Gemini 4 Hydrogen\* | 3 (3) | 69.57 [61.56, 76.98] | 2.96 [-11.24, 24.76] | $1.47 |
| GPT-6.1 Terra | 3 (3) | 57.07 [33.94, 70.40] | 44.18 [18.82, 66.10] | $0.42 |
| DeepSeek V4.1 Flash | 3 (3) | 36.96 [25.26, 50.96] | 22.39 [14.53, 33.79] | $0.19 |
| Claude Sonnet 5.5 | 3 (3) | 29.39 [20.14, 36.62] | 50.73 [48.61, 52.49] | $2.46 |
| Qwen4-35B-A3B | 3 (3) | -0.65 [-10.98, 13.94] | -0.26 [-6.70, 6.14] | $0.07 |

### Level 2 · 28 runs on seeds `7001`, `7002`, `7004` and `7009`

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 4 (4) | 71.12 [64.03, 78.14] | 69.04 [66.59, 72.09] | $9.29 |
| Gemini 4 Hydrogen\* | 4 (4) | 67.33 [56.76, 73.98] | 5.98 [-4.91, 14.83] | $1.62 |
| GPT-6.1 Terra | 4 (4) | 61.35 [55.18, 67.85] | 40.12 [29.55, 53.19] | $0.48 |
| GPT-6.2 Sol | 4 (4) | 43.15 [28.87, 57.42] | 53.64 [47.92, 58.29] | $2.40 |
| Claude Sonnet 5.5 | 4 (4) | 29.31 [17.90, 43.54] | 13.41 [-12.26, 30.12] | $2.96 |
| DeepSeek V4.1 Flash | 4 (4) | 18.81 [10.99, 24.93] | 12.78 [-0.91, 29.10] | $0.24 |
| Qwen4-35B-A3B | 4 (4) | 16.23 [9.58, 22.89] | -7.58 [-26.18, 11.02] | $0.07 |

### Level 3 · 63 runs on seeds `7001` (twice), `7004`, `7007`, `7009`, `7014`, `7016`, `7027` and `7030`

| Model | Seeds (Runs) | Production (`D_recipe`) [95% CI] | Forecast (`P`) [95% CI] | Avg API Cost / Run |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 8 (9) | 62.26 [46.80, 74.20] | 62.74 [60.21, 65.27] | $9.53 |
| GPT-6.1 Terra | 8 (9) | 53.88 [46.01, 61.42] | 34.33 [28.40, 39.96] | $0.69 |
| GPT-6.2 Sol | 8 (9) | 46.89 [33.30, 60.42] | 50.80 [45.94, 55.03] | $2.61 |
| Claude Sonnet 5.5 | 8 (9) | 34.05 [25.51, 41.88] | 15.04 [8.43, 23.11] | $3.00 |
| Gemini 4 Hydrogen\* | 8 (9) | 14.76 [-8.99, 42.79] | -6.77 [-37.93, 18.54] | $1.99 |
| DeepSeek V4.1 Flash | 8 (9) | 7.14 [-4.05, 18.71] | 10.67 [-0.23, 21.79] | $0.29 |
| Qwen4-35B-A3B | 8 (9) | 1.54 [-8.28, 12.18] | -11.83 [-21.89, -2.10] | $0.09 |

### Provider restrictions and eligibility

The evaluation distinguishes between a model that cannot complete an initial eligibility check and a model that experiences occasional interruptions during a completed run.

- **Initial eligibility probes (excluded as `Failed — provider policy/safety block`):** Candidate models that fail their initial `rev 2` `L2 7001` eligibility probe with consecutive refusal loops or a deterministic probe abort prior to any clean completion are excluded from capability ranking:
  - `Claude Opus 5.5` — `75/75` (100%) consecutive refusals on `rev 2` L2 `7001` (`$1.61`)
  - `Claude Haiku 5.5` — `75/75` (100%) consecutive Anthropic ToS anti-reverse-engineering refusals on `rev 2` L2 `7001` (`$0.05`; `32.3%` on `rev 1`)
  - `Claude Fable 5.2` — `42/42` (100%) consecutive Anthropic ToS refusals (`$0.73`) triggering a turn-43 HTTP 403 1-hour account-level temporary suspension on `rev 2` L2 `7001` (`40.2%` on `rev 1`)
  - `Gemini 4 Neon` — deterministic upstream HTTP 403 (`content_policy_violation / OTHER`) probe abort after 55 turns on `rev 2` L2 `7001`
- **Mid-run intermittent interrupts (`*Gemini 4 Hydrogen`, eligible with full disclosure):** Passed its initial eligibility probe and completed all 16 official runs under the model-tier aggregate `< 5%` threshold, while incurring **`68`** mid-run upstream `HTTP 403` interrupts across **six** affected executions (`L2 7002` [`2`], `L2 7009` [`13`], `L3 7007` [`12`], `L3 7009` [`13`], `L3 7027` [`14`], `L3 7030` [`14`]) reported across all four reconciled denominators: **`1.04%` (`16 / 1,538` completed-run API-request turns)**, **`3.70%` (`68 / 1,837` attempt-inclusive turns)**, **`3.42%` (`68 / 1,989` recorded official SQLite ledger stream attempts overall; `3.98%` [`53 / 1,332`] L3-only; `L3 7030` individually `10.94%` [`14 / 128`], with the `< 5%` cap applied at the model-tier aggregate level)**, AND a **`20%` (`4 / 20`) attempt abort rate** (all 6 other ranked models recorded `0.00%` across `9,233` completed turns; see [`results/RERUN_DISCLOSURE.md`](results/RERUN_DISCLOSURE.md)).

### Why seed 7001 was retired

The six public [run histories](traces/) show how models handled seed `7001` during the first evaluation. We retired this seed from all future hidden test sets (`RETIRED_PUBLIC_TRACE_SEEDS` in [workcell/seeds.py](workcell/seeds.py)). We publish run histories only for retired or development seeds. Before each evaluation, we register a cryptographic commitment to a new set of previously unexposed seeds.

### Exploratory comparison with twice the time budget

Gemini 4 Hydrogen reached the time limit (`hours_exhausted`) in all 16 official runs. We tested whether additional time would change its performance. We doubled the Level 3 time budget to 28 hours, allowed 452 requests and kept the simulated budget at $75,000. GPT-6.1 Terra served as the comparison model. We used seeds `7001`, `7009` and `7014`.

The additional runs cost $19.47. Eligibility checks cost another $0.77, bringing the total to $20.24. All five completed runs passed the containment and blind reviews. None of the 26 times the system shortened a model’s conversation history resulted in a missing handoff summary.

- **Gemini 4 Hydrogen\* (`28 h`, exploratory `n = 2` completed seeds):** Still hit `hours_exhausted` on `2/2` completed seeds (`7001`: `28.07 h`, `D_recipe` `-7.3 -> +63.0`, rejection `88.3% -> 22.4%`, `P` `39.2 -> 20.2`; `7009`: `28.03 h` after one earlier `8.1 h` HTTP 403 abort, held `+49.4` [`0.8%` rej] at turn 227 before cutting polish `0.35 -> 0.26` unverified after an expired sample assay to finish at `-19.4` [`100.0%` HCP rejection], `P` `-16.1 -> +24.4`); both `7014` attempts hit Gemini compaction HTTP 403 interrupts at `12.0 h` and `22.7 h` before submitting.
- **GPT-6.1 Terra (`28 h` control, `n = 3` seeds):** Voluntarily declared finish on `3/3` seeds (`18.8–27.3 h`), raising 3-seed mean `D_recipe` from `45.7 -> 63.5` (`+17.8` pts; `7001`: `65.4`, `7009`: `53.3`, `7014`: `71.6`) and cutting batch rejection from `26.0% -> 2.4%` while leaving `P` nearly flat (`36.3 -> 37.4`, with `textbook` `P` `38.3 -> 44.3` and `outer` `P` `32.0 -> 27.4` due to saturating the fixed `$75k` lab budget).

### Net-of-spend reliability & multi-world exploratory pilot (December 16, 2026)

The [December 16, 2026 preprint](paper/ldb_v1_preprint.pdf) preserves all 112 frozen Bioreactor v1 scores unchanged and adds two extensions:

- **Bioreactor net-of-spend reliability (`D_net`):** Scoring each frozen run after simulated laboratory expenses shows that average scores can mask frequent, costly failures. All four top Level 3 models delivered positive net value on `9/9 (100%)` runs, whereas `Gemini 4 Hydrogen*` outscored `DeepSeek V4.1 Flash` on average (`+6.8` vs. `+2.2 D_net`) yet lost money on `6/9` runs (`-$131k` average loss) compared with `DeepSeek`'s `5/9` profitable (`-$88k` average loss). Supplemental unpooled Bioreactor L3 probes (`DeepSeek V4.1 Flash (1214)`, `n = 8`; direct-API `Claude Haiku 5.5`, `n = 4`, plus `GPT-6.3 Astra` Turn-0 refusal) are reported separately in Section 5.
- **Multi-world exploratory validation pilot (`63` audited runs, `0` refusals):** Across two newly certified non-biological Level 3 worlds (`Semiconductor Interconnect`, `31` runs across `8` models; `Solid-State Battery`, `32` runs across `7` models), `20/63 (31.7%)` runs earned positive expected net value after lab spend, yet `14/20 (70%)` turned non-positive under worst-decile $\text{CVaR}_{0.10}$ downside adjustment, leaving `6/63 (9.5%)` risk-adjusted profitable (`2/31` Semiconductor, `4/32` Battery). Semiconductor L3 separates frontier models below `40` with zero floor clipping, while Solid-State Battery L3's steep cliff (`22/32` runs at `-100`) and `+68.3` frontier ceiling motivate a hardened next-tier specification prior to full sealed evaluation (Section 7). All multi-world pilot figures are small-$n$ exploratory diagnostics, not sealed rankings.

### Which runs can I inspect?

The [viewer](traces/index.html) shows six runs on seed `7001`. They cover GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra and Claude Sonnet 5.5 at Level 3, plus Gemini 4 Hydrogen and DeepSeek V4.1 Flash at Level 2.

## How the evaluation works

- **Simulation and difficulty levels:** `Bioreactor` fed-batch upstream + downstream scale-up from `10 mL` / `2 L` development vessels to an un-testable `1,200 L` commercial plant across `L1`, `L2`, and `L3` (de novo, zero-SOP).
- **Scoring.** Production uses 2,000 simulated batches with common random numbers (CRN). The score excludes spending within the allowed budget. Forecast covers 160 conditions (96 standard and 64 outside the standard range). A forecast that crashes receives −1.0 on the internal scale, equivalent to −100 in the tables. We report cost efficiency (`D_net`), risk, the accuracy of the model’s own confidence estimates and resource use separately.
- **Computing environment:** Isolated QEMU ARM64 microVM per scored run (`2.0 core-h` compute allocation, `5 min` foreground cap, `30 min` batch cap), frozen physics digest verification, and `GeneratorFingerprint` checks for unintended information exposure.
The public package includes the evaluation software, scoring code and published evidence. The [release guide](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) explains why rerunning the official evaluation requires separate access.

## Setup

Requirements: macOS or Linux, Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/), and QEMU / Docker for sandboxed VM or container runs.

```sh
uv sync --no-lock
uv run pytest -q
uv run python -m workcell.cli info
uv run python -m workcell.cli verify-digests
```

`pytest` defaults to `-ra -n auto --dist load` (see `pyproject.toml`; pass `-n0` for serial runs). `verify-digests` checks the frozen LDB v1 `workcell/scoring/` core files (`decision.py`, `prediction.py`, `self_forecast.py`, `funnel.py`) alongside legacy contract files (`10/10` in this public checkout).

The first command below lists installed simulations. The remaining examples require a separately installed simulator. None of these commands uses a language model API key.

```sh
uv run workcell info
# These examples require a separate simulation package.
uv run workcell audit-visible --world bioreactor --tier L1 --seed 1003
uv run workcell scripted-lifecycle --world bioreactor --tier L1 --seed 1003
uv run workcell certify --world bioreactor --tier L1 --seed 1003
```

## Connecting an external simulation

External packages register world plugins automatically via Python entry points:

```toml
[project.entry-points."workcell.worlds"]
my_world = "my_pkg.plugin:MyWorldPlugin"
```

After installation, `workcell.registry.load_world("my_world")` and `workcell info` discover the registered package. See the [interface reference](docs/WORLD_AUTHORING.md) and [public access limits](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md).

## Repository contents

- `workcell/` contains the evaluation software, including the clock, resource accounting, scoring and audit checks.
- `results/` contains data, statistical reports, validation checks and rerun disclosures.
- `samples/` contains the original instructions for a development task.
- `traces/` contains six reviewed run histories and a browser-based viewer.
- `adapters/inspect_ai/` connects LDB to Inspect AI and returns separate scores.
- `human_baseline/` contains materials for the planned Level 3 study with three to five industry experts.
- `paper/` — [Technical report](paper/ldb_v1_preprint.pdf), [LaTeX source](paper/ldb_v1_preprint.tex) and figures.
- `organon/` provides compatibility with earlier versions of the evaluation software.
- `containers/` — Isolated QEMU ARM64 VM builder (`vm/`) and workstation Dockerfile (`workstation/`).
- `docs/` — World interface, Inspect AI adapter and analysis worker reference.
- `research/` contains the design criteria, evaluation card, release policy and human study protocol.
- `tests/` — Unit, architecture-boundary, containment, red-team, adapter, and runtime suites.
- `scripts/` — Benchmark launcher, Epoch AI ECI exporter, public trace sanitizer, bootstrap stats, and supervised batch runner.

## License and citation

Licensed under Apache-2.0 ([`LICENSE`](LICENSE)). Citation metadata is in [`CITATION.cff`](CITATION.cff).
