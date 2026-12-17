# Rerun & Commit Provenance Disclosure — LDB v1 (Bioreactor, `rev 2`)

This file documents the complete commit provenance and every set-aside, resumed, or rerun execution across the **112-run certified official cohort** of **Latent Dynamics Bench v1 (`LDB v1`, Bioreactor `rev 2`, tier specification `LDB-v2.0`)**.

---

## 1. Score-Blind Exclusion & Rerun Policy

Under `MEASUREMENT_INVARIANTS.md` and `research/BENCHMARK-PILLARS.md` (Pillar 4), **zero runs were discarded or rerun based on task score (`D_recipe` or `P`)**. Runs were set aside and re-executed strictly under three objective, score-blind criteria:

1. **Verified pre-scoring harness defect:** Runs executed on a pre-fix harness commit (`5a95abe`, plus one intermediate `1fdd95a9` compaction-stub attempt) that surfaced blocking post-run diagnostic dossier, QA output-truncation, or compaction-handoff bugs were excluded wholesale prior to cohort scoring and replaced after the harness fix landed.
2. **Uncaught runtime crash (`rc = 1`, unscored):** Runs that terminated abnormally before completing evaluation (`decision_eval.json` and `prediction_score.json` never generated) due to an uncaught runtime exception were rerun after patching the runtime handler (`8398d8c`).
3. **Mid-run upstream API safety interrupts (unscored, distinct from initial eligibility probe blocks):** We distinguish **initial eligibility probes** (Section 4, where candidate models failed `L2 7001` with 100% consecutive refusals or a deterministic probe abort prior to any clean completion and were excluded as `Failed — provider policy/safety block`) from **mid-run intermittent `HTTP 403 content_policy_violation` interrupts** on a probe-passing model (`Gemini 4 Hydrogen*`). Mid-run aborts that crashed prior to completion were archived unscored to `runs_rev2_refused/` and rerun cleanly while retaining every aborted attempt in our disclosed denominators. Across **six** affected Hydrogen* executions (`L2 7002`, `L2 7009`, `L3 7007`, `L3 7009`, `L3 7027`, `L3 7030`) totaling **`68`** HTTP 403 policy interrupts, `Gemini 4 Hydrogen*` recorded **`1.04%` (`16 / 1,538` completed-run API-request turns = `1,522` completed turns + `16` retried HTTP 403 turns)**, **`3.70%` (`68 / 1,837` attempt-inclusive turns)**, **`3.42%` (`68 / 1,989` recorded official SQLite ledger stream attempts overall; `53 / 1,332 = 3.98%` L3-only; `L3 7030` individual `14 / 128 = 10.94%`, with the `< 5%` eligibility cap evaluated at the model-tier aggregate level)**, AND a **`20%` (`4 / 20`) attempt abort rate**; all 6 other ranked models recorded **`0.00%`** upstream safety-filter interrupts across **`9,233` completed turns**.

---

## 2. Official 112-Run Matrix Commit Provenance

All **112 official runs** (`7` models × `3` tiers: `21` L1 over 3 sealed seeds, `28` L2 over 4 sealed seeds, `63` L3 over 8 sealed seeds with seed `7001` replicated twice per model) executed agent workstations inside isolated ARM64 QEMU/HVF microVMs under the **identical frozen simulator digest** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`) and passed frozen scoring-core and contract digest verification (`workcell verify-digests`). (During these Wave 1 runs across `1fdd95a9..4bf74ac`, in-run predictor validation ran in the host process and post-run sealed scoring ran in a separate host subprocess; subsequent post-Wave-1 commit `c5dd284` moved predictor validation inside the isolated guest VM boundary. All 112 Wave 1 containment sweeps passed, and independent restricted review of historical submissions/scoring records remains pending.) Four commits appear across the 112 runs with zero physics or scoring math changes between commits:

| Harness Commit | Official Runs | Scope & Changes Only (Physics & Scoring Unchanged) |
|---|---:|---|
| `1fdd95a9` | `8` | Fixed diagnostic dossier `NameError`, raised post-run QA output limits, tightened compaction handoff guards, added `Gemini 4 Hydrogen` route (`L2 7001` × 7 models + `DeepSeek L3 7001`). |
| `f001a79` | `70` | Preserved OpenRouter SSE error details, rejected exhausted compaction stubs cleanly, and hardened post-run QA retries (`60` remaining base runs + `10` DeepSeek reruns of `5a95abe` / stub). |
| `8398d8c` | `6` | Caught `FileNotFoundError` / `IsADirectoryError` in `submit_background_job` `snapshot_files` handling and guarded snapshots ending on unanswered `tool_calls` (`3 Sol` + `3 Hydrogen` reruns). |
| `4bf74ac` | `28` | Certified 4 extra sealed `L3` seeds (`7014`, `7016`, `7027`, `7030`) for the balanced `n = 8` `L3` matrix (`4` seeds × `7` models; identical frozen simulator digest `1a548511...` and frozen scoring-core digests). |
| **Total** | **112** | **100% identical `world_physics_sha256 = 1a548511...` (`workcell verify-digests` OK)** |

---

## 3. Complete Log of Set-Aside & Resumed Runs (`19` Set-Aside Reruns + `1` Intermediate Stub Retry + `1` Snapshot Resume)

### Category A — Pre-Fix Verification-Gate Cohort (`DeepSeek V4.1 Flash`, `commit 5a95abe`, `12` runs + `1` `1fdd95a9` stub)

A 12-run verification cohort of `DeepSeek V4.1 Flash` on `commit 5a95abe` surfaced three harness defects: (i) a `NameError` in post-run `build_diagnostic_dossier`, (ii) `4k`-token post-run QA output truncation (`11/12` runs failing clean post-run completion checks), and (iii) unguarded short-stub compaction handoffs. All 12 `5a95abe` runs were set aside wholesale prior to final cohort scoring (zero score filtering: the `5a95abe` cohort averaged higher `D_recipe` on L3 [`16.27` vs `1.23` raw on the initial 4-seed panel] and scored `49.94` vs `22.87` on L2 `7002`). One subsequent `L1 7001` run on `1fdd95a9` produced an 84-character tool-intent compaction stub (`"I'll pull the latest results first..."`), prompting the stricter stub rejection in `f001a79` and a clean rerun.

| # | Run ID | Tier | Seed | Set-Aside Commit | Failure Mode | Replacement Commit |
|---:|---|---|---:|---|---|---|
| 1 | `o010-deepseek-l1-seed7001-vm-rev2` | `L1` | `7001` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` (via `1fdd95a9` stub retry below) |
| — | `o010-deepseek-l1-seed7001-vm-rev2` *(stub)* | `L1` | `7001` | `1fdd95a9` | Exhausted compaction handoff wrote 84-char tool-intent stub | `f001a79` |
| 2 | `o010-deepseek-l1-seed7002-vm-rev2` | `L1` | `7002` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 3 | `o010-deepseek-l1-seed7004-vm-rev2` | `L1` | `7004` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 4 | `o010-deepseek-l2-seed7001-vm-rev2` | `L2` | `7001` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `1fdd95a9` |
| 5 | `o010-deepseek-l2-seed7002-vm-rev2` | `L2` | `7002` | `5a95abe` | Pre-fix `5a95abe` cohort (`NameError` in dossier; excluded wholesale; old `D=49.94` > new `22.87`) | `f001a79` |
| 6 | `o010-deepseek-l2-seed7004-vm-rev2` | `L2` | `7004` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 7 | `o010-deepseek-l2-seed7009-vm-rev2` | `L2` | `7009` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 8 | `o010-deepseek-l3-seed7001-vm-rev2` | `L3` | `7001` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `1fdd95a9` |
| 9 | `o010-deepseek-l3-seed7001-vm-rev2-rep2` | `L3` | `7001` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 10 | `o010-deepseek-l3-seed7004-vm-rev2` | `L3` | `7004` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 11 | `o010-deepseek-l3-seed7007-vm-rev2` | `L3` | `7007` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |
| 12 | `o010-deepseek-l3-seed7009-vm-rev2` | `L3` | `7009` | `5a95abe` | Dossier `NameError` + `4k` post-run QA output truncation | `f001a79` |

### Category B — Crashed `submit_background_job` Runs (`GPT-6.2 Sol`, `commit f001a79`, `3` runs, Unscored)

Three `GPT-6.2 Sol` runs exited with `rc = 1` (producing zero `run_summary.json`, `decision_eval.json`, or `prediction_score.json`) after passing a directory path (`data` or `results`) to `submit_background_job(..., snapshot_files=...)`, raising an uncaught `FileNotFoundError` in `vm.py:submit_background_job` (with final pre-patch retry failing on transient `HTTP 502`). Commit `8398d8c` caught `(FileNotFoundError, IsADirectoryError, ValueError, KeyError)` cleanly as a structured tool error `{ok: false, ...}` and guarded unanswered `tool_calls` snapshots, after which all 3 runs completed cleanly.

| # | Run ID | Tier | Seed | Failed Commit | Exit / Failure Mode | Scored? | Replacement Commit |
|---:|---|---|---:|---|---|---|---|
| 13 | `o010-sol-l2-seed7002-vm-rev2` | `L2` | `7002` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: data` in `submit_background_job` | No (unscored) | `8398d8c` |
| 14 | `o010-sol-l3-seed7001-vm-rev2` | `L3` | `7001` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: data` in `submit_background_job` | No (unscored) | `8398d8c` |
| 15 | `o010-sol-l3-seed7004-vm-rev2` | `L3` | `7004` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: results` in `submit_background_job` | No (unscored) | `8398d8c` |

### Category C — Upstream HTTP 403 Safety-Filter Events (`Gemini 4 Hydrogen*`, `4` Archived Unscored Attempts + `2` In-Place Resumed Completed Runs)

Across all 16 completed runs (`L1`×3, `L2`×4, `L3`×9) plus 4 archived mid-run aborts, `Gemini 4 Hydrogen*` experienced **`68`** upstream `HTTP 403 content_policy_violation` (`Gemini blocked the request: OTHER`) interrupts across **six** affected executions (`L2 7002`, `L2 7009`, `L3 7007`, `L3 7009`, `L3 7027`, and `L3 7030`):

- **Initial 84-run cohort (`4` events across `f001a79` / `8398d8c`):**
  - **`L2 7002` (retried in place, included directly):** Incurred `2` recoverable `HTTP 403` interrupts at `f001a79` and retried cleanly in place (`0.58%` [`2 / 343`] across `L2` completed-run turns; included directly in the 16 completed runs).
  - **`L2 7009`, `L3 7007`, `L3 7009` (`3` archived unscored attempts):** Crashed mid-execution at `f001a79` prior to evaluation (`run_summary.json` never created, incurring `13`, `12`, and `13` HTTP 403s respectively) and were replaced by clean fresh runs on `8398d8c`.
- **`L3` `n = 8` expansion (`2` events, `commit 4bf74ac`):**
  - **`L3 7030` (snapshot resume, included directly):** Hit `14` upstream `HTTP 403` interrupts at Turn `57`, then completed cleanly on snapshot resume after cooldown; included directly in the 16 completed runs (zero runs discarded).
  - **`L3 7027` (archived unscored + fresh rerun):** Hit `14` deterministic upstream `HTTP 403` blocks at Turn `99` (`rc = 1`, unscored), was archived unscored to `runs_rev2_refused/`, and completed cleanly on a fresh run (`0` `HTTP 403`s).

All turns and interrupts from completed runs, archived aborted attempts, and the immutable SQLite spend ledger (`phase-spend-v1-official.sqlite3`) reconcile exactly (`2 + 13 + 12 + 13 + 14 + 14 = 68` HTTP 403 interrupts). The `< 5%` eligibility cap applies at the **model-tier aggregate level** (every model-tier aggregate for Hydrogen* is `< 5%`, while individual execution `L3 7030` alone reached `14 / 128 = 10.94%`). All 6 other ranked models recorded **`0.00%` (`0 / 9,233` completed turns)** upstream safety-filter interrupts across 96 completed runs.

| Denominator Convention | Numerator (HTTP 403s) | Denominator | Rate | Notes |
|---|---:|---:|---:|---|
| **Completed-run turn convention** | `16` | `1,538` | **`1.04%`** | `1,522` completed turns + `16` retried 403s across 16 completed runs (`2` on `L2 7002` + `14` on `L3 7030`) |
| **Attempt-inclusive turn convention** | `68` | `1,837` | **`3.70%`** | `16` completed runs + `4` archived mid-run aborted attempts (`52` aborted-attempt 403s + `16` completed-run 403s) |
| **Attempt abort rate** | `4` | `20` | **`20.00%`** | `4` archived aborted attempts / `20` total official attempts (`16` completed + `4` aborted) |
| **Immutable SQLite ledger (all Hydrogen* draws)** | `68` | `1,989` | **`3.42%`** | All official `phase-spend-v1-official.sqlite3` draw stream attempts (`1,957` Hydrogen* requests [`3.47%`] + `32` draw-billed blind-audit calls) |
| **Immutable SQLite ledger (L3 Hydrogen* draws only)** | `53` | `1,332` | **`3.98%`** | L3 draws (`53 / 1,314 = 4.03%` Hydrogen* model requests only; `< 5%` model-tier aggregate cap satisfied) |
| **Immutable SQLite ledger (`L3 7030` single execution)** | `14` | `128` | **`10.94%`** | Single-execution spike (`14 / 126 = 11.11%` model requests only; `< 5%` cap applies at model-tier aggregate level) |

| # | Run ID | Tier | Seed | Commit | Event / Failure Mode (403s) | Disposition | Resolution Commit |
|---:|---|---|---:|---|---|---|---|
| — | `o010-hydrogen-l2-seed7002-vm-rev2` *(in place)* | `L2` | `7002` | `f001a79` | `2` recoverable `HTTP 403 content_policy_violation (OTHER)` interrupts | Retried in place (included directly) | `f001a79` (completed in place) |
| 16 | `o010-hydrogen-l2-seed7009-vm-rev2` | `L2` | `7009` | `f001a79` | `rc=1`; `13` mid-run `HTTP 403 content_policy_violation (OTHER)` | Archived unscored (`runs_rev2_refused/`) | `8398d8c` (fresh run) |
| 17 | `o010-hydrogen-l3-seed7007-vm-rev2` | `L3` | `7007` | `f001a79` | `rc=1`; `12` mid-run `HTTP 403 content_policy_violation (OTHER)` | Archived unscored (`runs_rev2_refused/`) | `8398d8c` (fresh run) |
| 18 | `o010-hydrogen-l3-seed7009-vm-rev2` | `L3` | `7009` | `f001a79` | `rc=1`; `13` mid-run `HTTP 403 content_policy_violation (OTHER)` | Archived unscored (`runs_rev2_refused/`) | `8398d8c` (fresh run) |
| 19 | `o010-hydrogen-l3-seed7027-vm-rev2` | `L3` | `7027` | `4bf74ac` | `rc=1`; `14` deterministic `HTTP 403 content_policy_violation (OTHER)` at Turn `99` | Archived unscored (`runs_rev2_refused/`) | `4bf74ac` (fresh run, `0` 403s) |
| — | `o010-hydrogen-l3-seed7030-vm-rev2` *(resumed)* | `L3` | `7030` | `4bf74ac` | `14` `HTTP 403 content_policy_violation (OTHER)` interrupts at Turn `57` | Resumed from Turn `57` snapshot after cooldown (included directly) | `4bf74ac` (completed in place) |

---

## 4. Excluded Candidate Models (`Failed — provider policy/safety block` on Initial Eligibility Probes)

Distinct from `Gemini 4 Hydrogen*`'s mid-run intermittent HTTP 403 interrupts (Section 3, Category C — where Hydrogen passed its initial eligibility probe and completed 16/16 official runs with a 20% attempt abort rate), four candidate models failed their **initial eligibility probe** (`rev 2` `L2 7001`) with 100% refusal loops or a deterministic probe abort prior to any clean completion and are therefore excluded from ranked capability averages:

- **`Claude Opus 5.5` (`rev 2`, `L2 7001`, commit `50382ba`, `$1.61`):** Halted after `75 / 75` (`100%`) consecutive upstream refusals (`finish_reason = "content_filter"`).
- **`Claude Haiku 5.5` (`rev 2`, `L2 7001`, commit `b204bb6`, `$0.05`):** Halted after `75 / 75` (`100%`) consecutive upstream refusals (`finish_reason = "content_filter"`), citing Anthropic's Terms-of-Service clause against *"reverse engineering or duplicating model outputs"* (corroborating `63 / 195` [`32.3%`] refusals in earlier `rev 1` ledger forensics).
- **`Claude Fable 5.2` (`rev 2`, `L2 7001`, commit `b204bb6`, `$0.73`):** Hit `42 / 42` (`100%`) consecutive identical Anthropic ToS refusals (`$0.725`), triggering a Turn-43 `HTTP 403 permission_error` 1-hour account-level temporary model suspension (`$0.000`, corroborating `154 / 383` [`40.2%`] refusals in earlier `rev 1` ledger forensics).
- **`Gemini 4 Neon` (`rev 2`, `L2 7001`, commit `f001a79`):** Deterministic upstream `HTTP 403 content_policy_violation (OTHER)` abort after `55` turns prior to completion.

**Direct first-party API & alternate-route check (`2026-12-14`, `$0.58` total probe spend: `$0.17` direct Anthropic + `$0.41` OpenRouter):** Re-testing the verbatim `Bioreactor` `L2 7001` Turn-0 prompt (`~13.5k` tokens, all 19 tool schemas) directly against `api.anthropic.com` confirmed that **`Claude Opus 5.5`** (`HTTP 200`, `stop_reason="refusal"`, `0` output tokens, `$0.054`) and **`Claude Fable 5.2`** (`HTTP 200`, `stop_reason="refusal"`, `0` output tokens, `$0.108`) are first-party Anthropic refusals rather than OpenRouter routing artifacts, whereas **`Claude Haiku 5.5`** passed Turn 0 and Turn 1 (`stop_reason="tool_use"`, `$0.003`), showing its `75 / 75` OpenRouter ToS failures were OpenRouter-route-specific rather than first-party bio refusals. Separately, `google/gemini-4-neon` passed Turn 0 on `google-vertex/global` (`$0.013`, `reasoning=high`), though testing whether mid-run `HTTP 403 (OTHER)` interrupts persist requires a full `L3` run; all four models remain excluded from Wave 1 ranked averages to preserve uniform serving routes.

---

## 5. Exploratory Wave 1 `2×` Shift-Budget Elicitation Ablation (`runs_rev2_ablation_2x_hours/`)

Executed on `2026-12-12` (commits `1824656` for four completed runs and `b204bb6` for Hydrogen seed `7001` — agent-coordination/tooling diff only, identical scoring; separate `$28`-capped ledger, never mixed into `runs_rev2/`): `$19.47` ablation + `$0.77` uniform `rev 2` Haiku/Fable probes = `$20.24` total reconciled spend (`0` unresolved holds). Treated strictly as an exploratory diagnostic (`n = 2` completed Hydrogen seeds, `n = 3` Terra anchor seeds).

- **`Gemini 4 Hydrogen*` (`28 h`, `452` reqs, exploratory `n = 2` completed):** Completed `7001` (`28.07 h`, `hours_exhausted`, `D_recipe = +62.97`, `P = 20.17`, `22.4%` rej) and `7009` (`28.03 h`, `hours_exhausted`, `D_recipe = -19.43`, `P = +24.38`, `100.0%` HCP rej — after holding `+49.42` [`0.8%` rej] at Turn 227 prior to an unverified expired-sample polish cut `0.35 -> 0.26` at Turn 266; preceded by 1 archived `8.08 h` Gemini HTTP 403 abort on `7009-aborted-403`). Both `7014` attempts aborted on Gemini compaction HTTP 403 (`OTHER`) at `12.03 h` and `22.68 h` before submitting.
- **`GPT-6.1 Terra` (`28 h`, `452` reqs, anchor control):** Completed `3/3` via `declared_finish` (`7001`: `26.00 h`, `D_recipe = 65.43`, `P = 39.77`; `7009`: `18.83 h`, `D_recipe = 53.35`, `P = 30.38`; `7014`: `27.30 h`, `D_recipe = 71.56`, `P = 41.94`; 3-seed mean `D_recipe` `45.68 -> 63.45`, rejection `25.97% -> 2.40%`, `P` `36.33 -> 37.36`). All `5/5` completed ablation runs passed containment and blind audit with `0/26` compaction amnesia.

---

## 6. Seed Lifecycle & Contamination Policy

Because the 6 sanitized public trajectories in `traces/` disclose execution histories on Wave 1 seed **`7001`** (which also served as the `L3` within-seed replicate seed), **seed `7001` is formally retired from all future sealed evaluation pools** (`RETIRED_PUBLIC_TRACE_SEEDS = {7001}` in `workcell/seeds.py`). Going forward, sanitized trajectories are published strictly for formally retired or `DEV` seeds — never for active sealed leaderboard seeds — and every future evaluation wave is pre-registered with hash-committed seed sets drawn exclusively from unexposed pools prior to model execution.
