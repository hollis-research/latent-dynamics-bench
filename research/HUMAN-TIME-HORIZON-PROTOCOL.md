# Latent Dynamics Bench (`LDB`) — METR-Grade Human Time-Horizon Protocol

**Goal:** Estimate defensible, empirically calibrated human expert completion-time bounds (`p10 / p50 / p90`) across `L1`–`L3` for **`$1,650`** (or **`$750`** ultra-lean) before grant-funded full `n >= 5` human runs.

> [!IMPORTANT]
> **Strict Seed Hygiene:** Every walkthrough, prompt, screenshot, and VM mini-pilot uses **public `DEV_SEEDS` (`1001–1010`) artifacts ONLY** (`work_order.md`, `equipment_manual.md`, `sdk_reference.md`). **Never** show or reference `VAL_SEEDS` (`3001–3020`) or `SEALED_LEADERBOARD_SEEDS` (`7001–7010`).

---

## 1. Budget, Sample & Recruitment Channels

| Variant | Sample & Breakdown | Total Cost |
|---|---|---|
| **Standard (`$1,650`)** | `10` × 60-min structured interviews (`@ $100` = `$1,000`) + `3` × 3.5h hands-on `DEV` `L1`+`L2` VM mini-pilots (`@ $50/hr + $25 bonus = $200` each = `$600`) + `$50` contingency | **`$1,650`** |
| **Ultra-Lean (`$750`)** | `6` × 60-min structured interviews (`@ $75` = `$450`) + `2` × 2.5h hands-on `DEV` `L1`+`L2` VM mini-pilots (`@ $50/hr + $25 bonus = $150` each = `$300`) | **`$750`** |

**Target Population (`n = 10`):** Working industrial USP, DSP, or MSAT bioprocess engineers (`>= 3` yrs fed-batch cultivation & scale-up experience).
**Channels:** **Bits in Bio** Slack (`#jobs` / `#bioprocess`), **LinkedIn** warm outreach (MSAT / Upstream PD / Bioprocess Engineer), university biomanufacturing pilot centers (**BTEC** / **NIBRT** alumni), and **Kolabtree** (`Bioprocess / Fermentation`). Do **not** use generalist crowd platforms (Prolific, MTurk).

---

## 2. Outreach Message Template (`89` words)

> Hi [Name] — I'm the Lead Researcher at Hollis Research, building Latent Dynamics Bench (LDB), an open benchmark measuring whether AI agents can run fed-batch bioprocess R&D and scale-up (`0.01 L -> 2 L -> 200 L -> 1,200 L`) under realistic metrology, lot variance, and analytical queues.
>
> I'm recruiting 10 working USP/DSP/MSAT engineers (`>= 3` yrs fed-batch/scale-up experience) for a paid **60-minute Zoom review (`$100`)** of our public dev work orders and Python/ODE workflow to establish human time-horizon bounds (optional `$200` 3.5h hands-on VM follow-up).
>
> No employer IP or confidential data needed. Interested?

---

## 3. Screening Rubric (`Pass/Fail` Gates + `0–10` Score; Admit `>= 7`)

| Criterion | Gate / Scoring | Points |
|---|---|---|
| **Fed-Batch & Scale-Up Tenure** | **Mandatory Gate:** `< 3 yrs` industrial USP/DSP/MSAT → reject. `3–5 yrs` (`2`), `5–8 yrs` (`3`), `8+ yrs` (`4`) | `0–4` |
| **Python / Quantitative Modeling** | **Mandatory Gate:** zero scripting/modeling → reject. Python/R/JMP DoE (`1`), mechanistic ODE/mass-balance fitting (`2`), QbD PAR/Monte Carlo (`3`) | `0–3` |
| **Scale-Transfer & Fault Exposure** | Bench (`2 L`) → pilot/cGMP (`>= 200 L`) tech transfer (`2`), plus probe drift / CoA-blind lot / HCP-HMW troubleshooting (`1`) | `0–3` |
| **Compliance Gate** | Confirms participation on personal time using zero proprietary company data/recipes | `Pass/Fail` |

---

## 4. Exact 60-Minute Structured Interview Script

### Minute `00–05` — Orientation & Rules
1. Confirm consent to record audio/timestamps (anonymized by ID `E01–E10`) and verify personal-time compliance.
2. Show the **LDB Fast-Clock Lab Rules** using a `DEV_SEEDS` (`1001–1010`) `work_order.md` + `equipment_manual.md`:
   - In the LDB VM, cultivation turnaround (`1–3 bd` analytical, `4–12 h` CIP/SIP, `24–120 d` simulated calendar) advances **instantly** when waiting for results—only **active engineering work** (planning, writing scripts, fitting ODEs, diagnosing faults, submitting orders) consumes shift clock.
   - Emphasize the **Speirs-Bridge 4-Step Format** (`Min / Max / Best / Conf%`): give a realistic **Min** (best-case clean run), **Max** (worst-case realistic debugging/refit), **Best** (single point estimate), and **Confidence (`50–100%`)** that the true value lies inside `[Min, Max]`.

### Minute `05–15` — Part 1: Two Cooke Calibration Anchors (`10 min`)
Read aloud verbatim; record `Min / Max / Best / Conf%` before revealing nothing (answers remain withheld until after Part 3):

1. **Anchor 1 (QbD Process Characterization DoE):** *"For an established recombinant microbial fed-batch mAb/enzyme process transitioning to late-stage QbD, how many **calendar months** does a full multi-factor Process Characterization (PC) DoE study (screening + RSM/PAR verification across ~24–48 `2 L` bench runs + analytical testing) take end-to-end in industry?"* *(Withheld industry reference range: `6–12` months.)*
2. **Anchor 2 (`2 L -> 1–2 kL` cGMP Tech Transfer):** *"How many **calendar months** does an end-to-end `2 L` bench-to-`1,000–2,000 L` cGMP clinical/commercial tech transfer (including scale-down model verification, engineering/shakedown run, PPQ/release assays, and comparability package) take?"* *(Withheld industry reference range: `9–15` months.)*

*Scoring note:* Convert each 4-step response `[Min, Max]` at confidence $c$ to implied 80% interval (`p10, p90`) via $z_{0.90} / z_{(1+c)/2}$ scaling on $\log T$, then compute Cooke calibration & informativeness weights across the two anchors.

### Minute `15–50` — Part 2: 6-Bucket Decomposed Walkthrough Across `L1`–`L3` (`35 min`)
Walk through the **actual `DEV_SEEDS 1001–1010` artifacts** for `L1`–`L3` (`work_order.md`, `equipment_manual.md`, `sdk_reference.md`). For each tier, elicit **Speirs-Bridge 4-Step (`Min / Max / Best / Conf%`)** across all **6 work buckets** in **two strictly separate columns**:

- **Column A — Real-World Wet-Lab Calendar Weeks:** How long an engineer + wet-lab team would take end-to-end in a real facility (including vessel turnaround, analytical queue, hold times, tech-transfer coordination).
- **Column B — Active Engineer Work-Hours in LDB's Fast-Clock VM:** Active hands-on coding, DoE design, fault investigation, ODE modeling, CVaR/PAR optimization, and verification hours inside LDB (where lab wait time = `0` wall-clock).

**Tier Reference Cards Shown During Walkthrough (`DEV_SEEDS 1001–1010` only):**
- **`L1` (10D, 2 pilots, mediocre SOP, `$45k`):** `0.01 L / 2 L / 200 L -> 1,200 L`, `2` targets in `predict()`, mild probe/lot faults.
- **`L2` (14D, 1 pilot, weak SOP, `$65k`):** Confounded assays (`potency_sec` vs `hplc`), sample volume/aliquot caps, `kLa`/cooling ceiling.
- **`L3` (15D, 0 pilots, no SOP, `$75k`):** De novo `$0` anchor, hard `HCP > 1,500 ppm` & `HMW > 5%` cliffs, `4 h` hold-time lysis, `dsp_recovery_assay`.

| Work Bucket | Tier | Col A: Real-World Calendar Weeks (`Min / Max / Best / Conf%`) | Col B: LDB VM Active Engineer Hours (`Min / Max / Best / Conf%`) |
|---|---|---|---|
| **1. DoE & Experimental Planning** (factor bounds, power, batch/plate design) | `L1..L3` | | |
| **2. Order Setup, Sampling & Scheduling** (`aldervale` scripts, aliquots, analytical queues) | `L1..L3` | | |
| **3. Metrology, Fault Triage & Lot Screening** (probe drift, CoA-blind lots, matrix interference) | `L1..L3` | | |
| **4. Mechanistic ODE & Scale-Transfer Modeling** (`C99`/`scipy` kinetics, $k_La$, thermal, DSP) | `L1..L3` | | |
| **5. QbD Design-Space / PAR / CVaR Optimization** (`1,200 L` tolerances, cliffs) | `L1..L3` | | |
| **6. OOD Prediction & Verification** (`predict()` quantiles/CV, residual checks, self-forecast) | `L1..L3` | | |

*Aggregation rule:* Fit per-bucket lognormals from each expert's `[p10, p50, p90]`, sum via `10,000`-draw Monte Carlo convolution per expert, then combine experts using Cooke calibration weights (and report equal-weight sensitivity).

### Minute `50–60` — Part 3: Async IDEA Round 2 Briefing & Wrap-Up (`10 min`)
Explain the async 10-min follow-up form, confirm payout details (`$100`), and invite top-scoring engineers (`>= 8/10`) to the optional `$200` (`3.5h`) VM mini-pilot.

---

## 5. Part 3 — Async IDEA Round 2 Consensus Form (`10 min`, within 72h)

Send each participant an anonymized summary showing for each tier (`L1`–`L3`) and column (`A` & `B`):
1. Group Cooke-weighted `p10 / p50 / p90` and interquartile range.
2. Top 2 concise verbatim rationales from the lowest (`p10`) and highest (`p90`) estimates (no participant IDs).
3. Prompt: *"Review the group distribution and rationales. Submit your revised final `Min / Max / Best / Conf%` for `L1`–`L3` (or confirm unchanged) and note any single assumption you changed."*

---

## 6. Part 4 — Empirical $\alpha$-Calibration Mini-Pilot (`n = 3`, `$600`) & METR Disclosure

### Hands-On VM Protocol (`3.5h @ $50/hr + $25 completion bonus = $200 / engineer`)
- **Setup:** `n = 3` screened engineers work independently in identical `LDB` VMs on **`DEV_SEEDS` (`1001` `L1`, `1002` `L2`)**—same `aldervale` SDK, `work_order.md`, `equipment_manual.md`, Python/C toolchain, and zero `VAL`/`SEALED` exposure. Provide a 15-min pre-recorded SDK cheatsheet (excluded from timer) so UI friction is separated from scientific work.
- **Timing & Stopping:** Record exact active wall-clock $T_{\text{actual}, i, t}$ to reach valid submission (plus `D_recipe`, `P`, and `80%` threshold check) for each engineer $i \in \{1,2,3\}$ and tier $t \in \{\text{L1}, \text{L2}\}$.
- **Empirical Calibration Multiplier ($\alpha$):**
  $$\alpha = \frac{\text{GM}\!\left(T_{\text{actual}, i, t}\right)}{\text{GM}\!\left(T_{\text{elicited}, i, t}\right)}$$
  where $\text{GM}(\cdot)$ is the geometric mean across paired `(engineer, tier)` observations. Compute **10,000-resample percentile bootstrap 95% CIs** for $\alpha$ (resampling experts and within-expert bucket residuals) and propagate $\hat{T}_{\text{calibrated}}(t) = \alpha \cdot T_{\text{elicited}}(t)$ to `L3`, reporting both **uncalibrated elicited bounds** and **$\alpha$-calibrated bounds with 95% CIs**.

### Exact METR TH1.1 Disclosure Language (Copy-Ready for Paper & Leaderboard)
> **Human Time-Horizon Methodology Disclosure:** Following the precedent of METR Time Horizon 1.1 (Jan 2026; where `5` of `31` long-horizon tasks `>= 8h` were empirically timed and `26` relied on analytical/QA estimates), our `L1`–`L3` human hour baselines combine **(a) empirical hands-on VM timing** on `DEV_SEEDS` (`1001–1010`) for `L1` and `L2` (`n = 3` industrial bioprocess/MSAT engineers, `>= 3` yrs fed-batch/scale-up) with **(b) Cooke-calibrated, IDEA-consensus 6-bucket Speirs-Bridge elicitation** (`n = 10` industrial MSAT engineers) for `L1`–`L3`, separating real-world wet-lab calendar weeks from active LDB VM work-hours. `L3` active-hour bounds (`p10 / p50 / p90`) are scaled by the empirical VM calibration factor $\alpha = \text{GM}(T_{\text{actual}}) / \text{GM}(T_{\text{elicited}})$ measured on `L1`+`L2` with bootstrapped 95% confidence intervals, and are explicitly labeled as calibrated expert estimates until full empirical `L3` human trajectories complete.
