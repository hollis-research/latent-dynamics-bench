# Legacy Qualitative Realism & Background Form (`LDB v1 · Bioreactor`, rev 2)

> **Archival / Supersession Notice:** The legacy Zoom-survey time-horizon estimation and logistic `T_50` extrapolation plan has been retired and replaced by the unified, preregistered empirical L3 human baseline pilot in [`human_baseline/README.md`](README.md) and [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](../research/HUMAN-TIME-HORIZON-PROTOCOL.md) (direct timed execution by industrial MSAT engineers logging score vs. real active hours at `2/4/8/12 h`, with zero pre-anchored target scores). This form is retained solely for optional post-pilot qualitative realism feedback and participant background collection; do **not** use survey duration estimates to compute headline human baselines or `T_50` curves.

**Estimated completion time:** `25–35 minutes` (after reading `expert_briefing_packet.md`).  
**How to fill out:** Copy-paste this document into your preferred editor (Markdown, Google Docs, Word, or plain text), fill in the bracketed `[ ... ]` cells, and return it to the study coordinator.

---

## Section 0: Participant ID & Compliance Confirmation

- **Assigned Participant ID (coordinator fills if blank):** `[ E__ ]`
- **Date:** `[ YYYY-MM-DD ]`
- **Compliance confirmation (mark `[x]`):**
  - `[ ]` I am completing this questionnaire on my own personal time.
  - `[ ]` My responses contain **zero** proprietary employer data, confidential process recipes, or trade secrets.
  - `[ ]` I consent to my anonymized estimates and de-identified comments being aggregated and published in scientific reports/benchmarks.

---

## Section 1: Expert Credentials & Bioprocess Background

| Field | Your Response |
|---|---|
| **Highest degree & discipline** *(e.g., PhD Biochemical Engineering, MS ChemE, BS Bioengineering)* | `[ ... ]` |
| **Primary functional area** *(USP / DSP / MSAT / Process Modeling / Bioprocess Engineering)* | `[ ... ]` |
| **Total years of industrial bioprocess / MSAT experience** *(exclude undergrad)* | `[ ... ] yrs` |
| **Microbial fed-batch (*E. coli* / yeast) experience** | `[ ... ] yrs` |
| **Mammalian / other fed-batch experience** | `[ ... ] yrs` |
| **Largest bioreactor scale directly supported or transferred to** *(e.g., `200 L`, `1,200 L`, `2,000 L`, `15,000 L`)* | `[ ... ] L` |
| **Approximate number of bench-to-pilot or bench-to-cGMP scale-up transfers contributed to / led** | `[ ... ]` |
| **Quantitative & modeling tools used regularly** *(Python / R / MATLAB / JMP / Aspen / gPROMS / ODE fitting / Monte Carlo)* | `[ ... ]` |
| **Have you personally built or calibrated mechanistic / kinetic / mass-balance fermentation models?** *(Yes / Partially / No)* | `[ ... ]` |

---

## Section 2: Quick Calibration Anchors (Real-World Industry Benchmarks)

Please give your **10th (`p10`)**, **50th (`p50`)**, and **90th (`p90`)** percentile estimates for two general industry reference questions (no need to look anything up — these calibrate interval width across raters):

- **`p10`**: Only a 10% chance the true duration is *shorter* than this (clean, fast case).
- **`p50`**: Your median best estimate (50/50 higher or lower).
- **`p90`**: Only a 10% chance the true duration is *longer* than this (realistic hiccups/rework, not catastrophic facility shutdown).

| Calibration Question | Unit | `p10` | `p50` | `p90` |
|---|---|---|---|---|
| **C1. Late-Stage QbD Process Characterization DoE:** For an established recombinant microbial fed-batch enzyme/mAb process, how long does a multi-factor Process Characterization study (screening + RSM/PAR verification across ~24–48 `2 L` bench runs + analytical testing) take end-to-end in industry? | Calendar months | `[ ]` | `[ ]` | `[ ]` |
| **C2. `2 L -> 1,000–2,000 L` cGMP Tech Transfer:** How long does an end-to-end bench-to-commercial cGMP tech transfer (scale-down model verification, engineering/shakedown run, release/PPQ assays, and comparability package) take in industry? | Calendar months | `[ ]` | `[ ]` | `[ ]` |

---

## Section 3: Decomposed Active Engineering Work-Hours (`L1`, `L2`, `L3`)

### Critical Instructions (Please Read Before Estimating)
1. Estimate **active hands-on engineering work-hours** inside **Automated Development Suite 2** — **NOT** vessel runtimes, CIP/SIP, or analytical wait days (which advance instantaneously while waiting).
2. Assume a **competent industrial bioprocess / MSAT engineer with working Python fluency** who has already read the equipment manual and SDK reference, working toward **strong, defensible industrial performance** on both deliverables (`D_recipe >= 80` and `P >= 75–80`).
3. Ensure **`0 < p10 <= p50 <= p90`** in every row.
4. Keep the **5 subtask buckets non-overlapping**:
   - **`experimental_design`**: Reading the order, designing DoE/screening/scale-down waves, setting sampling schedules & aliquot volumes, budgeting lab spend/pilot runs/analytical queues, and writing scripts to place/retrieve orders.
   - **`metrology_qc`**: Planning/running DO & HPLC calibrations, `standard_check`/`process_blank`, `lot_qualification`, `kla_gassing_out`, and investigating/triaging probe drift, analytical bias, lot anomalies, or aborted runs.
   - **`modeling_analysis`**: Cleaning telemetry & offline assay tables, fitting mechanistic/ODE or hybrid growth/expression/proteolysis/mass-transfer models, and building/calibrating the quantile forecasting function `predict(condition)`.
   - **`scaleup_optimization`**: Optimizing the 1,200 L commercial recipe across `kLa`, mixing, cooling (`UA_nom`), `high_level_interlock`, 4 h post-harvest hold, plant execution tolerances, and hard release specs (HCP/HMW/intact/titer).
   - **`validation_reporting`**: Running confirmatory checks/hold-stability/DSP verification, cross-validating `predict(condition)` on OOD settings, verifying deterministic runtime/schema constraints, and finalizing submissions.

---

### 3A. Level 1 (`PRG-114-W03` — 10D recipe, `$45k`, `22 d`, `2` pilot runs, `4` bench, legacy SOP)

| Subtask Key | Subtask Description | `p10` (active h) | `p50` (active h) | `p90` (active h) | Key Driver / Brief Note *(optional)* |
|---|---|---:|---:|---:|---|
| `experimental_design` | Experimental design, scheduling & ordering scripts | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `metrology_qc` | Metrology, calibrations, QC & fault triage | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `modeling_analysis` | Data analysis, ODE/mechanistic & `predict()` modeling | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `scaleup_optimization` | 1,200 L scale-up optimization & tolerance robustness | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `validation_reporting` | Verification, OOD CV, schema checks & submission | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| **Holistic Check** | **Total active engineering hours for Level 1 (overall gut check)** | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| *Context (Optional)* | *Equivalent real-world physical wet-lab duration (**calendar weeks**)* | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |

---

### 3B. Level 2 (`PRG-114-W07` — 14D two-stage + cofactor/IPTG, `$65k`, `36 d`, `1` pilot run, `3` bench, 3 `AN-200` lots, DSP recovery, legacy SOP)

| Subtask Key | Subtask Description | `p10` (active h) | `p50` (active h) | `p90` (active h) | Key Driver / Brief Note *(optional)* |
|---|---|---:|---:|---:|---|
| `experimental_design` | Experimental design, scheduling & ordering scripts | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `metrology_qc` | Metrology, calibrations, lot screening & fault triage | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `modeling_analysis` | Data analysis, 2-stage ODE/DSP & `predict()` modeling | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `scaleup_optimization` | 1,200 L scale-up optimization & tolerance robustness | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `validation_reporting` | Verification, OOD CV, schema checks & submission | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| **Holistic Check** | **Total active engineering hours for Level 2 (overall gut check)** | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| *Context (Optional)* | *Equivalent real-world physical wet-lab duration (**calendar weeks**)* | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |

---

### 3C. Level 3 (`PRG-114-W12` — 15D + DSP polish, `$75k`, `42 d`, `0` pilots, `2` bench, NO SOP, 5 lots + 4 `AN-3105` aliquots, 15-gen seed train, HCP/HMW hard cliffs)

| Subtask Key | Subtask Description | `p10` (active h) | `p50` (active h) | `p90` (active h) | Key Driver / Brief Note *(optional)* |
|---|---|---:|---:|---:|---|
| `experimental_design` | Experimental design, scale-down planning & ordering scripts | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `metrology_qc` | Metrology, calibrations, 5-lot/vessel/assay fault triage | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `modeling_analysis` | Data analysis, scale-down ODE/HCP/HMW & `predict()` modeling | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `scaleup_optimization` | Direct 2 L → 1,200 L robust optimization under `kLa`/`t_mix` bands & cliffs | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| `validation_reporting` | Verification, OOD CV, schema checks & submission | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| **Holistic Check** | **Total active engineering hours for Level 3 (overall gut check)** | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |
| *Context (Optional)* | *Equivalent real-world physical wet-lab duration (**calendar weeks**)* | `[ ]` | `[ ]` | `[ ]` | `[ ... ]` |

---

## Section 4: Expected Human Performance (`D_recipe` & `P`) Calibration Anchors

Assuming a qualified industrial MSAT/bioprocess engineer spends their median (`p50`) active hours above within each tier's lab budget and calendar deadline:

| Tier | Expected Human `D_recipe` (`0–100`) `p10 / p50 / p90` | Expected Human `P` (`0–100`) `p10 / p50 / p90` | Est. Probability of Achieving `D_recipe >= 80` (%) | Primary Binding Constraint *(Budget / Calendar / Pilot Access / Assay Queues / Modeling Complexity)* |
|---|---|---|---|---|
| **Level 1** | `[ ] / [ ] / [ ]` | `[ ] / [ ] / [ ]` | `[ ] %` | `[ ... ]` |
| **Level 2** | `[ ] / [ ] / [ ]` | `[ ] / [ ] / [ ]` | `[ ] %` | `[ ... ]` |
| **Level 3** | `[ ] / [ ] / [ ]` | `[ ] / [ ] / [ ]` | `[ ] %` | `[ ... ]` |

**Brief rationale on human `D_recipe` / `P` ceilings (1–3 sentences):**  
`[ ... ]`

---

## Section 5: Ecological Realism & Construct Validity Review

Rate each aspect from **`1` (unrealistic / artificial)** to **`5` (closely reflects industrial USP/MSAT practice)**:

| Aspect | Rating (`1–5`) | Optional Comment |
|---|---|---|
| Vessel physics & scale-up levers (`kLa_max`, `t_mix`, jacket `UA_nom`, `high_level_interlock`, 4 h chilled hold) | `[ ]` | `[ ... ]` |
| Analytical suite, per-aliquot limits, daily queue caps (`28` HPLC / `24` wet-lab), and `1–3 bd` turnarounds | `[ ]` | `[ ... ]` |
| Commercial 1,200 L economics, plant tolerances, and hard release specs (HCP, HMW, intact fraction, active titer) | `[ ]` | `[ ... ]` |
| Realism of the `L1 -> L2 -> L3` difficulty progression (e.g., losing pilot access and legacy SOP in L3) | `[ ]` | `[ ... ]` |
| Dual evaluation (`D_recipe` commercial margin + `P` out-of-distribution quantile forecasting) | `[ ]` | `[ ... ]` |

### Open-Ended Engineering Feedback (2–4 sentences each)
1. **What feels most faithful to real industrial bioprocess scale-up in `L1`–`L3`?**  
   `[ ... ]`
2. **What feels least realistic or most simplified, and would that significantly change human completion time?**  
   `[ ... ]`
3. **If you were running `Level 3` tomorrow (0 pilots, no SOP, 4 aliquots of `AN-3105`), what would your first 2 experimental waves look like?** *(Optional — helps validate whether our task structure elicits real MSAT strategy.)*  
   `[ ... ]`
4. **Optional paid follow-up:** Would you be interested in a paid (`$200–$250`) hands-on 2.5–3.5 h calibration session running `L1` and/or `L2` directly inside the public dev VM? *(Yes / Maybe / No)*: `[ ... ]`

---

*Thank you — please return the completed form to the coordinator for honorarium processing.*
