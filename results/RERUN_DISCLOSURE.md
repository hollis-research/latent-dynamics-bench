# Rerun & Commit Provenance Disclosure — LDB v1 (Bioreactor, `rev 2`)

This file documents the complete commit provenance and every set-aside or rerun execution across the **84-run certified official cohort** of **Latent Dynamics Bench v1 (`LDB v1`, Bioreactor `rev 2`, tier specification `LDB-v2.0`)**.

---

## 1. Score-Blind Exclusion & Rerun Policy

Under `MEASUREMENT_INVARIANTS.md` and `research/BENCHMARK-PILLARS.md` (Pillar 4), **zero runs were discarded or rerun based on task score (`D_recipe` or `P`)**. Runs were set aside and re-executed strictly under three objective, score-blind criteria:

1. **Verified pre-scoring harness/auditor defect:** Runs executed on a pre-fix harness commit (`5a95abe`, plus one intermediate `1fdd95a9` compaction-stub attempt) that surfaced blocking post-run audit, dossier, or compaction-handoff bugs were excluded wholesale prior to cohort scoring and replaced after the harness fix landed.
2. **Uncaught runtime crash (`rc = 1`, unscored):** Runs that terminated abnormally before completing evaluation (`decision_eval.json` and `prediction_score.json` never generated) due to an uncaught runtime exception were rerun after patching the runtime handler (`8398d8c`).
3. **Deterministic upstream API safety block mid-run (unscored):** Mid-run `HTTP 403 content_policy_violation` aborts that crashed prior to completion were rerun cleanly while retaining all aborted attempts in our disclosed attempt-inclusive interrupt denominator (`3.13%`, `40 / 1,280` turns: `1,092` completed non-403 turns + `148` aborted-attempt non-403 turns + `40` HTTP 403 interrupts).

---

## 2. Official 84-Run Matrix Commit Provenance

All **84 official runs** (`7` models × `3` tiers: `21` L1, `28` L2, `35` L3) executed inside isolated ARM64 QEMU/HVF microVMs under the **identical frozen simulator digest** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`) and passed `7/7` frozen digest verification checks. Three harness-only commits appear across the 84 runs (zero physics or scoring math changes between commits):

| Harness Commit | Official Runs | Scope & Harness Changes Only (Physics Unchanged) |
|---|---:|---|
| `1fdd95a9` | `8` | Fixed diagnostic dossier `NameError`, raised 2-LLM audit budget (`4k -> 16k`), tightened compaction handoff guards, added `Gemini 4 Hydrogen` route (`L2 7001` × 7 models + `DeepSeek L3 7001`). |
| `f001a79` | `70` | Preserved OpenRouter SSE error details, rejected exhausted compaction stubs cleanly, raised 2-LLM blind-audit budget to `32k` with 2 retries (`60` remaining base runs + `10` DeepSeek reruns of `5a95abe` / stub). |
| `8398d8c` | `6` | Caught `FileNotFoundError` / `IsADirectoryError` in `submit_background_job` `snapshot_files` handling and guarded snapshots ending on unanswered `tool_calls` (`3 Sol` + `3 Hydrogen` reruns). |
| **Total** | **84** | **100% identical `world_physics_sha256 = 1a548511...` (`7/7` frozen digests verified)** |

### Strict Cross-Family Blind Audit Verification (`84 / 84` Capability `C`)

All 84 official runs passed **score-blind `H`/`I`/`R`/`C` trace auditing** with **zero same-family judging** (`0/84` entrant–judge lab overlap):
- **OpenAI entrants (`36` runs):** Judged by `DeepSeek V4.1 Flash` + `Claude Sonnet 5.5` (`35/36` first-pass `(C, C)` agreement; `1` `GPT-6.1 Terra L2 7009` disagreement resolved to `C` by third-family `Gemini 4 Hydrogen`).
- **DeepSeek entrant (`12` runs):** Judged by `GPT-6.2 Sol` + `Claude Sonnet 5.5` (`11/12` first-pass `(C, C)`; `1` `L2 7002` disagreement resolved to `C` by third-family `Gemini 4 Hydrogen`).
- **Anthropic (`12`), Google (`12`), and Qwen (`12`) entrants:** Judged by `DeepSeek V4.1 Flash` + `GPT-6.2 Sol` (`33/36` first-pass `(C, C)`; `3` `Qwen4-35B-A3B` disagreements on `L1 7001`, `L3 7004`, `L3 7009` resolved to `C` by third-family `Claude Sonnet 5.5`).
- **Totals:** `79/84` (`94.05%`) first-pass cross-family pair agreement; `84/84` (`100%`) resolved to genuine capability attribution (`C`). Deterministic `D_recipe` and `P` scores never depend on LLM judges.

---

## 3. Complete Log of Set-Aside Runs (`18` Core Reruns + `1` Intermediate Stub Retry)

### Category A — Pre-Fix Verification-Gate Cohort (`DeepSeek V4.1 Flash`, `commit 5a95abe`, `12` runs + `1` `1fdd95a9` stub)

A 12-run verification cohort of `DeepSeek V4.1 Flash` on `commit 5a95abe` surfaced three harness defects: (i) a `NameError` in post-run `build_diagnostic_dossier`, (ii) `4k`-token blind-auditor output truncation (`11/12` runs failing `audit_passed`), and (iii) unguarded short-stub compaction handoffs. All 12 `5a95abe` runs were set aside wholesale prior to final cohort scoring (zero score filtering: the `5a95abe` cohort averaged higher `D_recipe` on L3 [`16.27` vs `1.23` raw] and scored `49.94` vs `22.87` on L2 `7002`). One subsequent `L1 7001` run on `1fdd95a9` produced an 84-character tool-intent compaction stub (`"I'll pull the latest results first..."`), prompting the stricter stub rejection in `f001a79` and a clean rerun.

| # | Run ID | Tier | Seed | Set-Aside Commit | Audit / Failure Mode | Replacement Commit |
|---:|---|---|---:|---|---|---|
| 1 | `o010-deepseek-l1-seed7001-vm-rev2` | `L1` | `7001` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` (via `1fdd95a9` stub retry below) |
| — | `o010-deepseek-l1-seed7001-vm-rev2` *(stub)* | `L1` | `7001` | `1fdd95a9` | Exhausted compaction handoff wrote 84-char tool-intent stub | `f001a79` |
| 2 | `o010-deepseek-l1-seed7002-vm-rev2` | `L1` | `7002` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 3 | `o010-deepseek-l1-seed7004-vm-rev2` | `L1` | `7004` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 4 | `o010-deepseek-l2-seed7001-vm-rev2` | `L2` | `7001` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `1fdd95a9` |
| 5 | `o010-deepseek-l2-seed7002-vm-rev2` | `L2` | `7002` | `5a95abe` | Pre-fix `5a95abe` cohort (`NameError` in dossier; excluded wholesale; old `D=49.94` > new `22.87`) | `f001a79` |
| 6 | `o010-deepseek-l2-seed7004-vm-rev2` | `L2` | `7004` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 7 | `o010-deepseek-l2-seed7009-vm-rev2` | `L2` | `7009` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 8 | `o010-deepseek-l3-seed7001-vm-rev2` | `L3` | `7001` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `1fdd95a9` |
| 9 | `o010-deepseek-l3-seed7001-vm-rev2-rep2` | `L3` | `7001` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 10 | `o010-deepseek-l3-seed7004-vm-rev2` | `L3` | `7004` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 11 | `o010-deepseek-l3-seed7007-vm-rev2` | `L3` | `7007` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |
| 12 | `o010-deepseek-l3-seed7009-vm-rev2` | `L3` | `7009` | `5a95abe` | `audit_passed=False`; dossier `NameError` + 4k auditor truncation | `f001a79` |

### Category B — Crashed `submit_background_job` Runs (`GPT-6.2 Sol`, `commit f001a79`, `3` runs, Unscored)

Three `GPT-6.2 Sol` runs exited with `rc = 1` (producing zero `run_summary.json`, `decision_eval.json`, or `prediction_score.json`) after passing a directory path (`data` or `results`) to `submit_background_job(..., snapshot_files=...)`, raising an uncaught `FileNotFoundError` in `vm.py:submit_background_job` (with final pre-patch retry failing on transient `HTTP 502`). Commit `8398d8c` caught `(FileNotFoundError, IsADirectoryError, ValueError, KeyError)` cleanly as a structured tool error `{ok: false, ...}` and guarded unanswered `tool_calls` snapshots, after which all 3 runs completed cleanly.

| # | Run ID | Tier | Seed | Failed Commit | Exit / Failure Mode | Scored? | Replacement Commit |
|---:|---|---|---:|---|---|---|---|
| 13 | `o010-sol-l2-seed7002-vm-rev2` | `L2` | `7002` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: data` in `submit_background_job` | No (unscored) | `8398d8c` |
| 14 | `o010-sol-l3-seed7001-vm-rev2` | `L3` | `7001` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: data` in `submit_background_job` | No (unscored) | `8398d8c` |
| 15 | `o010-sol-l3-seed7004-vm-rev2` | `L3` | `7004` | `f001a79` | `rc=1`; uncaught `FileNotFoundError: snapshot file not found: results` in `submit_background_job` | No (unscored) | `8398d8c` |

### Category C — Upstream HTTP 403 Safety-Blocked Mid-Run Attempts (`Gemini 4 Hydrogen*`, `commit f001a79`, `3` runs, Unscored)

Three `Gemini 4 Hydrogen*` runs crashed mid-execution on upstream `HTTP 403` `content_policy_violation` (`Gemini blocked the request: OTHER`) prior to evaluation (`run_summary.json` never created). All turns from these aborted attempts are included in the disclosed attempt-inclusive safety-filter interrupt rate (`3.13%`, `40 / 1,280` turns [`1,092 + 148 + 40`]; vs. `0.18%`, `2 / 1,094` turns in the 12 completed runs — an earlier log-regex scan over-counted two blind-auditor JSON quotes citing those same two errors). Fresh runs completed cleanly on `8398d8c`.

| # | Run ID | Tier | Seed | Failed Commit | Exit / Failure Mode | Scored? | Replacement Commit |
|---:|---|---|---:|---|---|---|---|
| 16 | `o010-hydrogen-l2-seed7009-vm-rev2` | `L2` | `7009` | `f001a79` | `rc=1`; mid-run `HTTP 403 content_policy_violation (OTHER)` | No (unscored) | `8398d8c` |
| 17 | `o010-hydrogen-l3-seed7007-vm-rev2` | `L3` | `7007` | `f001a79` | `rc=1`; mid-run `HTTP 403 content_policy_violation (OTHER)` | No (unscored) | `8398d8c` |
| 18 | `o010-hydrogen-l3-seed7009-vm-rev2` | `L3` | `7009` | `f001a79` | `rc=1`; mid-run `HTTP 403 content_policy_violation (OTHER)` | No (unscored) | `8398d8c` |

---

## 4. Excluded Candidate Models (`Failed — safety filter triggered`)

Under the uniform `< 5%` safety-filter threshold, four additional evaluated models (three frontier models plus `Claude Haiku 5.5`) were excluded from ranked capability averages due to upstream classifier blocks on benign fermentation prompts:

- **`Claude Opus 5.5` (`rev 2`, `L2 7001`, commit `50382ba`):** Halted after `75 / 75` (`100%`) consecutive upstream refusals (`finish_reason = "content_filter"`).
- **`Gemini 4 Neon` (`rev 2`, `L2 7001`, commit `f001a79`):** Deterministic upstream `HTTP 403 content_policy_violation (OTHER)` abort prior to completion.
- **`Claude Fable 5.2` (`rev 1` ledger forensics):** `154 / 383` (`40.2%`) completed API turns refused upstream (`content_filter`), including compaction handoffs.
- **`Claude Haiku 5.5` (`rev 1` ledger forensics):** `63 / 195` (`32.3%`) completed API turns refused upstream (`content_filter`).
