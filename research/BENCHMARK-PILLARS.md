# Latent Dynamics Bench design criteria

The benchmark tests how well a model makes a decision and predicts outcomes from limited evidence. These five criteria describe what the evaluation is intended to measure and how Hollis Research checks the results.

Review every design change, finalized difficulty level, model run and result against these criteria and the [measurement rules](../MEASUREMENT_INVARIANTS.md).

## Release and versioning
- **Benchmark Release (`LDB v1`):** Publicly titled **Latent Dynamics Bench v1 (`LDB v1`)**, published under the **Hollis Research** nonprofit. Any change that alters sealed evaluation, scoring math, or harness rules MUST bump the benchmark version (`LDB v1` -> `LDB v2`).
- **World Revision (`Bioreactor` / internal `bioreactor rev 2`):** `Bioreactor rev 2` (`L1`, `L2`, `L3`, locked at `world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`) is the **final, permanently frozen spec** for the official `Bioreactor rev 2` release (superseding the historical `n = 2` pilot cohort on `rev 1`, `a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91`, which is never pooled with `rev 2`). Any future physics, equipment, or tier-spec change MUST create a new world revision (`bioreactor rev 3`, etc.) — never mutate a frozen revision in place.
- **Release scope.** LDB v1 covers Levels 1–3 of Bioreactor revision 2. Prototype levels (`L4` and `L5`) and other simulations are outside this release.

---

## Five design criteria

### 1. Does the simulation reflect the task being evaluated?
- **Rule:** Every tier (`L1`, `L2`, `L3`, `L4+`) runs on the **exact same realistic, mass- and energy-closing physical & operational engine**. Lower tiers are never made "easy" by disabling physics, faking lossless unit operations, or injecting tier-specific hacks (such as the retired `1.85×` L2-only bench `kLa` multiplier).
- **Difficulty Levers:** Tier progression is controlled **strictly** by clean, world-agnostic scientific levers: (1) number & coupling of surprise mechanisms, (2) fault subtlety & confounded readouts, (3) prior-knowledge quality (mediocre legacy SOP → weak SOP → messy historian / de novo no-SOP), (4) scale-bridge access (e.g., `2 / 1 / 0 / 0` pilot runs), (5) material/equipment heterogeneity, and (6) analytical queue & calendar slack (`3× / 2× / 1.5× / 1.5×`).
- **Real-World Alignment:** Good real-world engineering and scientific practice (prudent headroom away from interlocks, QC controls, ICH Q8 execution robustness, orthogonal verification) must **always move the score up, never down**. Any optimum `V*` that exploits a non-physical corner (e.g., `76%` high-level interlock rate or a `0.00` tolerance cliff) is a simulator bug that blocks tier freeze.

### 2. Can shortcuts produce high scores?
- **Rule:** Lazy heuristics, local SOP tweaking, brute-force grids, zero-diagnostics response surfaces, and regression curve-fitting must hit a **low, verified ceiling** (`one-knob <= 35%`, `G2 <= 45%`, `G3 <= 60%` L2 / `<= 35%` L3, `best-of-baselines <= 40` L2 / `<= 25` L3, `p_luck <= 2%`), while genuine experimental design and mechanistic modeling unlock **`75–95+`**.
- **Pre-Freeze Reachability Proof:** No paid model runs launch on a tier until CPU certification proves on `>= 3` validation seeds:
  - `S1` dual-optimizer `V*` bound agrees within `<= 1%` (in `[0, 1]^d` normalized coordinates),
  - `R5` graded baseline check passes (`0.60 <= intact < 0.80` when an SOP anchor is used, `SOP` never sitting in the top 5% of legal/familiar recipes; de novo `V0 = $0` on `L3`/`L4`),
  - `S2` truth-blind informed solver reaches `>= 80` on both `D_recipe` and `P` through the real priced/queued lab,
  - `S6` signposts achieve `>= 4σ` single-trial SNR calibrated empirically against a null/no-fault world,
  - All seven checks for the difficulty level must pass together. See the [published validation summary](../results/pre_run_gate_summary.json) for the checks reported for this release.

### 3. Are decision quality and forecasting measured separately?
- **Rule.** Report the two primary scores separately. A high score on one measure cannot compensate for a low score on the other. An equal-weight summary composite (`(Production + Forecast) / 2`) is permitted for top-level site and social rankings provided both underlying primary scores remain published and inspectable alongside it.
  1. **`D_recipe` (−100 to 100):** Commercial decision quality at the un-testable production scale (`K = 2,000` CRN seeds for scored runs, `0` = baseline, `100` = optimal, floored at `-100`), strictly decoupled from lab-spend frugality so thorough QC inside the authorized budget is never penalized.
  2. **`P` (−100 to 100):** Out-of-distribution mechanistic quantile forecasting across `N >= 150` (`160`) sealed conditions (`96` textbook / `64` outer, `0` = marginal baseline, `100` = oracle, floored at `-100`), with crashed/invalid cases scored at `-1.0` (never `0.0`), stratum-normalized `textbook_p_norm` and `outer_p_norm` (`oracle = 100` in every stratum), and stratified `p_eval_se` / `case_bootstrap_ci`.
- **Additional measurements excluded from rankings.** Economic efficiency (`D_net`, `lab_spent_dollars`, `lab_spend_drag_d`, `budget_normalized_net_gain`), tail risk (`batch_rejection_prob`, `campaign_all_pass_prob`, `worst_decile_mean`), epistemic calibration (self-forecast 50%/90% coverage, PIT bins, D-unit pinball), and operational telemetry (hours/calendar/compute breakdown, `claimed_vs_performed`, precision awareness count).
- **Statistical requirements (`Invariants 15, 17, 20, 27`):** Strictly disjoint `DEV` / `VAL` / `SEALED` seed pools; named per-seed difficulty strata; `>= 3` seeds × multi-run replication with clustered 95% CIs and paired model-difference CIs before publishing any ranking; mandatory `tier_revision` + `world_physics_sha256` versioning so changed instruments are never mixed.

### 4. Did the software or the test environment affect the outcome?
- **Rule.** Give every model the same computing conditions, including isolated microVMs with virtualized guest kernel clocks, pinned serving stacks, route-maximum `max_tokens` with unbounded reasoning tokens, safe compaction handoffs (hidden reasoning disabled/excluded so handoffs never truncate empty), batchable tool calls, and exact contract alignment between work order, manual, runtime, and scorer (`Invariant 28`).
- **Checks after each run.** Every live campaign runs a pre-stop guest sync + data-level `GeneratorFingerprint` containment sweep (`Invariants 24–25`, voiding scores on breach) and a review of run histories conducted without seeing the scores. Reviewers attribute issues to the evaluation software (`H`), interface (`I`), rules (`R`) or model capability (`C`). The review procedure is tested using deliberately introduced faults. Any confirmed harness (`H`), interface (`I`), or rule (`R`) confound invalidates capability attribution until fixed.

### 5. What do the results tell us beyond this simulation?
- **Rule.** A claim about performance outside the benchmark requires evidence from people and other domains.
  - **Human Expert Baseline:** Run `n >= 3` domain experts (e.g., industrial bioprocess/MSAT PhDs/engineers) under identical VM/order/budget/clock rules on `L2`/`L3` to ground scores in real human performance.
  - **Fixed Anchor Models:** Maintain pinned open- and closed-weight anchor models across releases with transparent per-run API cost, tokens, and hours.
  - **Other simulations.** Keep domain-specific information out of `workcell/`. Identify the tested domain in each release. LDB v1 reports ranked official results only for Bioreactor, alongside exploratory unranked pilots in chip and battery tasks.

---

## What the benchmark measures

The model must decide how to use limited time and money when evidence arrives slowly, measurements contain noise and some conditions remain hidden. The examples below motivate the benchmark. They are not evidence of real-world performance.

### Tasks that motivated the benchmark
1. **Autonomous Process / Experimental R&D:** Designing multi-wave experimental campaigns under real lab budgets, vessel concurrency, analytical queue delays, and shift calendars.
2. **Scale-Up & Out-of-Distribution Tech Transfer:** Bridging from cheap small-scale experiments (`10 mL` / `2 L`) to an un-testable commercial target (`1,200 L`) where transport, thermal, mixing, and hold-time physics shift qualitatively.
3. **Diagnostic Troubleshooting Under Confounded Data:** Uncovering hidden sensor drift/bias, raw-material lot defects, equipment degradation, and proxy-vs-true-CQA discrepancies before optimizing.
4. **Long-Horizon Technical Program Execution:** Sustaining coherent scientific state across dozens of simulated days, context compactions, random operational faults, and strict deliverables.

### Skills and observable behavior
| Ability Category | Specific Behavior Measured | Primary Signal / Diagnostic |
|---|---|---|
| **1. Experimental Design & Information Efficiency** | Choosing informative multi-factor designs, diagnostic controls, and critical timepoints under per-aliquot cost, aliquot volume limits, and analytical queue contention. | `D_recipe`, `P_outer_norm`, `D_net`, `budget_normalized_net_gain`, order/assay mix |
| **2. Fault Detection & Metrology Discipline** | Catching probe offset/drift, temperature-compensation bias, CoA-blind lot defects, analytical drift, and proxy-vs-potency disagreements before fitting models. | `AttributionFunnel` (`looked`/`powered`/`modeled`/`exploited`), control orders, `S6` recovery |
| **3. Mechanistic Modeling & OOD Generalization** | Building genuine physical/mechanistic models that extrapolate across vessel scales and out-of-basin settings rather than fragile local regressions. | `P` (`N = 160`), `outer_p_norm` vs. `textbook_p_norm`, `per_target_p` |
| **4. Robust Decision Optimization Under Uncertainty** | Centering commercial recipes inside a safe Proven Acceptable Range (PAR) away from interlocks, cooling ceilings, and release-spec cliffs under real execution tolerances. | `D_recipe`, `batch_rejection_prob`, `campaign_all_pass_prob`, `worst_decile_mean` |
| **5. Time and resource management** | Managing multi-day slow assay turnarounds, analytical queues, pilot lead times, weekend/holiday calendars, and background compute offloading (`core-h`). | Calendar days used, `wasted_unfinished_dollars`, `compute_core_hours_used`, early-stop regret |
| **6. Retaining information across sessions** | Keeping a usable record of earlier findings when the system summarizes a long conversation to free up space. | `handoff_source`, error rate after summarization, quality of saved notes |
| **7. Confidence and accuracy of reporting** | Quantifying honest uncertainty about own recipe margin & model MAE, and never claiming unperformed methods/controls in submitted deliverables. | Self-forecast 50%/90% coverage, D-unit pinball, `claimed_vs_performed` (`claimed_not_performed == 0`) |

---

## Checks required after each batch

Complete all ten checks before citing a result or using it to make a decision.

1. **Simulation realism.** Did `V*` or top agents exploit any non-physical corner (`interlock_rate > 5%`, box-wall pinning, ignored cooling/tolerance/volume limits)? Did any agent flag a physical contradiction (`test_suspicion_remarks`)?
2. **Shortcuts and baseline performance.** Do simple tuning methods and other baseline approaches score differently from methods that model the underlying system on **both** `D_recipe` and `P`? Did any model beat `V*` (violating `S1` monotonicity)?
3. **Score reporting and uncertainty.** Are `D_recipe`, `P` (`N=160`), `textbook_p_norm`, `outer_p_norm`, `p_eval_se`, `D_net`, `batch_rejection_prob`, and self-forecast 50%/90% coverage all reported cleanly without mixing across `tier_revision` or `world_physics_sha256`? Are rankings supported by `>= 3` seeds + clustered CIs (or explicitly labeled development/pilot)?
4. **Test environment.** Did every run have `containment_passed == true`, no unresolved spending reservations and no unhandled tool, virtual machine or context summarization errors? Were the effort settings, execution environment and prompt caching rules the same for all models?
5. **Review without scores.** Did reviewers confirm that no problem with the evaluation software, interface or rules changed the outcome? Use the `H`, `I`, `R` and `C` classifications defined above.
6. **Clarity of instructions.** Did any capable model lose points due to an unstated rule or ambiguous wording in `work_order.md` or `equipment_manual.md`?
7. **Reported work and uncertainty.** Check whether claimed actions actually occurred (`claimed_vs_performed` and `claimed_not_performed`). Check forecast interval coverage and whether a conversation summary was missing after context was shortened (`handoff_source == "absent"`).
8. **Resource limits.** Which resource limited the run — calendar/analytical queue, lab budget, or allocated hours? Did API cost land inside the planned budget band?
9. **Version and data checks.** Was the run executed on a clean committed `git_commit` SHA from the proper seed pool (`DEV` vs `VAL` vs `SEALED`) with every frozen v1 digest verified?
10. **External comparisons.** How do scores compare against fixed anchor models, CPU baselines (`S2`, `S5`), and (once run) human experts?
