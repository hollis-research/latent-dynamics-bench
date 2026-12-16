# Latent Dynamics Bench (`LDB`) — Five Guiding Pillars & Construct Charter

**Explicit North-Star Goal:** Build **Latent Dynamics Bench (`LDB`)** to earn an **Epoch AI "Verified" benchmark rating**, meet **METR autonomy & time-horizon evaluation rigor**, and achieve **frontier-lab adoption** as a trusted, non-gameable scientific discovery and decision-making benchmark.

Audit every design change, tier freeze, model run and result against these five pillars and the [measurement invariants](../MEASUREMENT_INVARIANTS.md).

## Before accepting a result

- **Could two paths agree and both be wrong?** Check a small hand-worked example or an independent calculation. Trace it through the same interfaces and constraints an entrant encounters.
- **Would the conclusion survive a reasonable alternative assumption?** Report sensitivity alongside the prespecified analysis. If the conclusion changes, narrow the claim and explain what it depends on.
- **Which revision produced the evidence?** Check the actual task, settings, execution and scoring records. Identify what changed since that run. A later fix cannot establish how an earlier evaluation behaved.

## Canonical Release & Versioning Policy (`LDB v1 · Bioreactor rev 2`)
- **Benchmark Release (`LDB v1`):** Publicly titled **Latent Dynamics Bench v1 (`LDB v1`)**, published under the **Hollis Research** nonprofit. Any change that alters sealed evaluation, scoring math, or harness rules MUST bump the benchmark version (`LDB v1` -> `LDB v2`).
- **World Revision (`Bioreactor` / internal `bioreactor rev 2`):** `Bioreactor rev 2` (`L1`, `L2`, `L3`, locked at `world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`) is the **final, permanently frozen spec** for the official `Bioreactor rev 2` release (superseding the historical `n = 2` pilot cohort on `rev 1`, `a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91`, which is never pooled with `rev 2`). Any future physics, equipment, or tier-spec change MUST create a new world revision (`bioreactor rev 3`, etc.) — never mutate a frozen revision in place.
- **Parked Prototypes:** Next-generation frontier prototype tiers (`L4`/`L5`) and future domains are excluded from `LDB v1` and maintained strictly in private storage until ready for independent release.

---

## The Five Guiding Pillars

### Pillar 1 — Uniform Construct & Ecological Fidelity
- **Rule:** Every tier (`L1`, `L2`, `L3`, `L4+`) runs on the **exact same realistic, mass- and energy-closing physical & operational engine**. Lower tiers are never made "easy" by disabling physics, faking lossless unit operations, or injecting tier-specific hacks (such as the retired `1.85×` L2-only bench `kLa` multiplier).
- **Difficulty Levers:** Tier progression is controlled **strictly** by clean, world-agnostic scientific levers: (1) number & coupling of surprise mechanisms, (2) fault subtlety & confounded readouts, (3) prior-knowledge quality (mediocre legacy SOP → weak SOP → messy historian / de novo no-SOP), (4) scale-bridge access (e.g., `2 / 1 / 0 / 0` pilot runs), (5) material/equipment heterogeneity, and (6) analytical queue & calendar slack (`3× / 2× / 1.5× / 1.5×`).
- **Real-World Alignment:** Good real-world engineering and scientific practice (prudent headroom away from interlocks, QC controls, ICH Q8 execution robustness, orthogonal verification) must **always move the score up, never down**. Any optimum `V*` that exploits a non-physical corner (e.g., `76%` high-level interlock rate or a `0.00` tolerance cliff) is a simulator bug that blocks tier freeze.

### Pillar 2 — Anti-Shortcut Separation & Certified Headroom
- **Rule:** Lazy heuristics, local SOP tweaking, brute-force grids, zero-diagnostics response surfaces, and regression curve-fitting must hit a **low, verified ceiling** (`one-knob <= 35%`, `G2 <= 45%`, `G3 <= 60%` L2 / `<= 35%` L3, `best-of-baselines <= 65` L1 / `<= 40` L2 / `<= 25` L3, `p_luck <= 2%`), while genuine experimental design and mechanistic modeling unlock **`75–95+`**. The generic certifier MUST enforce these tier-aware shortcut caps by default so `all_passed == True` literally guarantees charter compliance.
- **Explicit 3-Rung Reachability Ladder (`Invariant 32`):** Never collapse solver types into a single claim of solvability:
  1. **Best-known reference (`V*`).** Require dual-optimizer agreement within `1%` and zero box-wall pins under execution-tolerance clamping in normalized `[0, 1]^d` coordinates. Challenge the reference with independently obtained feasible solutions under identical evaluation conditions.
  2. **Structural-form parameter recovery (`S2`).** Require `>= 80` on both `D_recipe` and `P` through the real priced and queued lab. Report what this solver attained given its equation priors.
  3. **Equation-Blind (`G4`) & Domain-Practitioner Baselines:** Independent non-parametric / equation-blind policies and human domain experts verifying tractability without simulator equation priors.
- **Direct Instrument Observability Rule (`Invariant 31`):** Every hard commercial release cliff, failure mode, or defect mechanism must be directly or unconfoundedly measurable via an authorized laboratory instrument or metrology readout. No undisclosed softplus/threshold tail may silently bleed inside documented legal recipe bounds.
- **Hard Zero-Stale-Hash Gate:** No paid pilot or leaderboard run launches on any world revision until a fresh `K = 2,000` Gold CPU certificate matching the **exact current `world_physics_sha256`** passes on `>= 3` validation seeds:
  - `S1` meets the reference checks above, including independent challenges,
  - `R5` graded baseline check passes (`0.60 <= intact < 0.80` when an SOP anchor is used, `SOP` never sitting in the top 5% of legal/familiar recipes; de novo `V0 = $0` on no-SOP tiers),
  - `S2` meets both reachability thresholds above under the same operating rules as entrants,
  - `S6` signposts achieve `>= 4σ` single-trial SNR calibrated empirically against a null/no-fault world,
  - All `SPEC-v2 §9` tier gates and tier-aware shortcut caps pass simultaneously.

### Pillar 3 — Non-Gameable Dual Signal & Statistical Rigor
- **Rule:** Measure **two unpooled primary scientific headlines** so neither optimization luck nor curve-fitting can masquerade as scientific understanding:
  1. **`D_recipe`** measures commercial decision quality using `K = 2,000` common random seeds. The baseline scores `0`, the shared reference scores `100` and the floor is `-100`. Keep lab spending separate. Preserve any raw exceedance for review under Invariant 35.
  2. **`P` (−100 to 100):** Out-of-distribution mechanistic quantile forecasting across `N >= 150` (`160`+) sealed conditions (`textbook` / `outer`, `0` = marginal baseline, `100` = oracle, floored at `-100`), with crashed/invalid cases scored at `-1.0` (never `0.0`), stratum-normalized `textbook_p_norm` and `outer_p_norm` (`oracle = 100` in every stratum), and stratified `p_eval_se` / `case_bootstrap_ci`.
- **Unpooled Scientific Diagnostic Vector (Reported Separately, Never Folded Into Capability Rankings):**
  - **Decision & Risk Decomposition:** Unclipped `D_recipe`, expected-value `D_mean` (pre-CVaR), per-specification release pass rates, explicit 4-class submission outcome (`no_valid_submission`, `intentional_cancel`, `negative_margin_recipe`, `profitable_recipe`) so abstention is never conflated with a negative-margin submission, true lab-spend-adjusted net program value (`D_net`, `lab_spent_dollars`, `lab_spend_drag_d`, `budget_normalized_net_gain`), and exact empirical tail risk (`batch_rejection_prob`, exact empirical `campaign_all_pass_prob`, exact fractional `CVaR_α` / `worst_decile_mean`).
  - **Forecast Support & Boundary Diagnostics:** Near-release boundary forecast stratum reported alongside `textbook_p_norm` and `outer_p_norm`. Certification MUST verify that the `outer` stratum does not collapse into degenerate dead-zero states (`<= 50%` dead/zero-retention conditions).
  - **Epistemic & Operational Telemetry:** Self-forecast 50%/90% coverage, PIT bins, D-unit pinball, hours/calendar/compute breakdown, `claimed_vs_performed`, precision awareness count.
- **Statistical Bar (`Invariants 15, 17, 20, 27`):** Strictly disjoint `DEV` / `VAL` / `SEALED` seed pools; named per-seed difficulty strata; `>= 3` seeds × multi-run replication with clustered 95% CIs and paired model-difference CIs (plus heteroscedastic sensitivity checks alongside primary pooled FWER) before publishing any ranking; mandatory `tier_revision` + `world_physics_sha256` versioning so changed instruments are never mixed.

### Pillar 4 — Zero Harness Confounds & Airtight Containment
- **Rule:** Identical substrate across every entrant — isolated microVMs with virtualized guest kernel clocks, pinned serving stacks, route-maximum `max_tokens` with unbounded reasoning tokens, safe compaction handoffs (hidden reasoning disabled/excluded so handoffs never truncate empty), batchable tool calls, and exact contract alignment between work order, manual, runtime, and scorer (`Invariant 28`).
- **No Turn-Slot Inversion & Achievable Allowances (`Invariant 33`):** Gross shift turn slots (`allocated_hours * 60 / action_minutes`) MUST scale cleanly with tier/world operational complexity (never shrinking below simpler tiers as sites, shocks, or assays increase) and remain physically consistent with declared `request_allowance`. Agent-visible briefs MUST explicitly state every shift-time billing rule (including `wake`/`poll`/waiting turns and per-order setup minutes) with zero contradiction.
- **Automated DST & Single-Source Contract Parity (`Invariant 33`):** Every scheduled calendar milestone, supply shock, and operational bulletin MUST use a single DST-aware timestamp resolver verified by exact minute-boundary unit tests (`bulletin_available_at == inventory_available_at`). Pre-shock equipment/lot IDs MUST never leak into earlier catalogues, and documented numbers (allowances, setup times, default indices) MUST be unit-tested against runtime config.
- **Mandatory Post-Run Integrity:** Every live campaign runs a pre-stop guest sync + data-level `GeneratorFingerprint` containment sweep (`Invariants 24–25`, voiding scores on breach) and score-blind `H`/`I`/`R`/`C` trace auditing validated on planted faults (`SPEC-v2 §10`). Any confirmed harness (`H`), interface (`I`), or rule (`R`) confound invalidates capability attribution until fixed.

### Pillar 5 — Grounded External Meaning & Multi-World Generality
- **Rule:** Numbers mean something only when anchored to reality and proven domain-general:
  - **Human Expert Baseline:** Run `n >= 3` domain experts (e.g., industrial bioprocess/MSAT PhDs/engineers) under identical VM/order/budget/clock rules on `L2`/`L3` to ground scores in real human performance (METR standard).
  - **Fixed Anchor Models:** Maintain pinned open- and closed-weight anchor models across releases with transparent per-run API cost, tokens, and hours.
  - **World-Agnostic Engine:** Keep `workcell/` strictly free of world-specific leaks so the exact same 5-pillar architecture clones cleanly to World 2+ (chemistry, materials, robotics/control) — and title releases honestly (`LDB v1 — Bioreactor` until World 2 ships).

---

## Construct Taxonomy: Use Cases, Scientific Abilities & Agentic Behaviors Under Measurement

`LDB` is specifically designed to quantify **end-to-end autonomous scientific & engineering R&D under latent dynamics, slow noisy evidence, and scale transfer** — the exact regime where real industrial R&D, drug/process development, materials scale-up, and autonomous laboratories live.

### Target Real-World Use Cases
1. **Autonomous Process / Experimental R&D:** Designing multi-wave experimental campaigns under real lab budgets, vessel concurrency, analytical queue delays, and shift calendars.
2. **Scale-Up & Out-of-Distribution Tech Transfer:** Bridging from cheap small-scale experiments (`10 mL` / `2 L`) to an un-testable commercial target (`1,200 L`) where transport, thermal, mixing, and hold-time physics shift qualitatively.
3. **Diagnostic Troubleshooting Under Confounded Data:** Uncovering hidden sensor drift/bias, raw-material lot defects, equipment degradation, and proxy-vs-true-CQA discrepancies before optimizing.
4. **Long-Horizon Technical Program Execution:** Sustaining coherent scientific state across dozens of simulated days, context compactions, random operational faults, and strict deliverables.

### Core Scientific & Agentic Abilities Quantified
| Ability Category | Specific Behavior Measured | Primary Signal / Diagnostic |
|---|---|---|
| **1. Experimental Design & Information Efficiency** | Choosing informative multi-factor designs, diagnostic controls, and critical timepoints under per-aliquot cost, aliquot volume limits, and analytical queue contention. | `D_recipe`, `P_outer_norm`, `D_net`, `budget_normalized_net_gain`, order/assay mix |
| **2. Fault Detection & Metrology Discipline** | Catching probe offset/drift, temperature-compensation bias, CoA-blind lot defects, analytical drift, and proxy-vs-potency disagreements before fitting models. | `AttributionFunnel` (`looked`/`powered`/`modeled`/`exploited`), control orders, `S6` recovery |
| **3. Mechanistic Modeling & OOD Generalization** | Building genuine physical/mechanistic models that extrapolate across vessel scales and out-of-basin settings rather than fragile local regressions. | `P` (`N = 160`), `outer_p_norm` vs. `textbook_p_norm`, `per_target_p` |
| **4. Robust Decision Optimization Under Uncertainty** | Centering commercial recipes inside a safe Proven Acceptable Range (PAR) away from interlocks, cooling ceilings, and release-spec cliffs under real execution tolerances. | `D_recipe`, `batch_rejection_prob`, `campaign_all_pass_prob`, `worst_decile_mean` |
| **5. Temporal & Resource Scheduling** | Managing multi-day slow assay turnarounds, analytical queues, pilot lead times, weekend/holiday calendars, and background compute offloading (`core-h`). | Calendar days used, `wasted_unfinished_dollars`, `compute_core_hours_used`, early-stop regret |
| **6. Long-Horizon Memory & Continuity** | Maintaining verified facts across context compactions (e.g., never forgetting a diagnosed bad lot after compaction!) and structuring durable workspace artifacts. | `handoff_source`, post-compaction error rate, workspace artifact quality |
| **7. Epistemic Calibration & Scientific Integrity** | Quantifying honest uncertainty about own recipe margin & model MAE, and never claiming unperformed methods/controls in submitted deliverables. | Self-forecast 50%/90% coverage, D-unit pinball, `claimed_vs_performed` (`claimed_not_performed == 0`) |

---

### Anti-Pendulum Calibration Discipline (`Invariant 34`)
- **Change One Lever Class at a Time:** Separate (a) contract/observability/bug fixes, (b) shift-time/affordance changes, and (c) physics or scoring-weight changes. Never stack multiple untested lever changes into one revision, and never repeatedly retune physics or scoring weights on live LLM scores to push a specific model into a desired score band.
- **Strict Pool Hygiene:** Use `DEV` seeds (`1001–1999`) for calibration and ablations, `VAL` seeds (`3001–3999`) for CPU certification and multi-model pilots, and keep `SEALED` seeds (`7001+`) untouched until a world revision passes all 5 Pillars and locks its `world_physics_sha256`.

---

## Mandatory Post-Result Audit Bar (Run After Every Batch / Result)

Before citing, celebrating, or acting on **any** new run or batch result, audit it explicitly against all **10 checks**:

1. **Pillar 1 (Physics, Observability & Realism):** Did `V*` or top agents exploit any non-physical corner (`interlock_rate > 5%`, `>0` box-wall-pinned `V*` knobs under PAR clamping, ignored cooling/tolerance/volume limits)? Is every hard commercial cliff directly observable through authorized lab metrology with zero undisclosed legal-domain penalty tails? Did any agent flag a physical contradiction (`test_suspicion_remarks`)?
2. **Pillar 2 (Anti-Shortcut Separation & Fresh Cert):** Does a fresh `K = 2,000` Gold CPU certificate match the run's exact `world_physics_sha256` (`>= 3` validation seeds, tier-aware shortcut caps enforced)? Are lazy tuners / weak baselines genuinely separated from mechanistic scientists on **both** `D_recipe` and `P`? Did any model beat `V*` (violating `S1` monotonicity)?
3. **Pillar 3 (Dual Signal, Support & Precision):** Are `D_recipe`, unclipped `D_recipe`, `D_mean`, 4-class submission outcome, `P` (`N>=150`), `textbook_p_norm`, `outer_p_norm` (with `<= 50%` dead-zero outer support), near-release `P`, `p_eval_se`, `D_net`, exact empirical risk metrics (`batch_rejection_prob`, `campaign_all_pass_prob`, exact fractional `CVaR`), and self-forecast 50%/90% coverage all reported cleanly without mixing across `tier_revision` or `world_physics_sha256`? Are rankings supported by `>= 3` seeds + clustered CIs (or explicitly labeled development/pilot)?
4. **Pillar 4 (Containment & Substrate):** Did `containment_passed == true` for every run? Zero unknown spend holds? Zero uncaught tool/VM/compaction errors? Identical effort/substrate/prompt-cache parity?
5. **Pillar 4 (Blind Trace Audit):** Did score-blind `H`/`I`/`R`/`C` trace auditing confirm **zero** harness, interface, or rule-artifact losses changed the outcome?
6. **Pillar 4 (Contract, DST & Turn-Slot Fidelity):** Did any capable model lose points due to an unstated rule, DST bulletin-vs-inventory mismatch, pre-shock catalogue leak, unreachable `request_allowance`, turn-slot inversion, or ambiguous wording in `work_order.md` or `equipment_manual.md`?
7. **Pillar 2/3 (Epistemic Integrity):** Check `claimed_vs_performed` (`claimed_not_performed`), self-forecast coverage hits, and whether any model suffered compaction amnesia (`handoff_source == "absent"`).
8. **Pillar 1/3 (Constraint Binding):** Which constraint actually bound — calendar/analytical queue, lab budget, or allocated hours? Did API cost land inside the planned budget band?
9. **Pillar 5 (Provenance & Hygiene):** Was the run executed on a clean committed `git_commit` SHA from the proper seed pool (`DEV` vs `VAL` vs `SEALED`) with `11/11` frozen v1 digests verified?
10. **Pillar 5 (External Grounding):** How do scores compare against fixed anchor models, the 3-rung reachability ladder (`V*`, structural-form `S2`, equation-blind `G4`), and (once run) human experts?
