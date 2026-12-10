# Expert Briefing Packet: Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)

Thank you for participating in this human time-horizon calibration study for **Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)**, an open scientific benchmark developed by Hollis Research.

This packet summarizes the simulated laboratory workstation, vessel hardware, analytical suite, and the exact scope of the three benchmark tasks (**Level 1**, **Level 2**, and **Level 3**). Everything below matches what a scientist or AI agent sees in the public work orders and equipment manual. After reading this packet (~10–15 minutes), please complete the companion **`elicitation_questionnaire.md`** (~25–35 minutes).

> **Confidentiality & IP Notice:** Please rely strictly on your general engineering judgment. Do **not** include any proprietary employer data, internal recipes, or confidential process metrics. Your responses will be anonymized under an alphanumeric participant ID (`E01`, `E02`, ...) before analysis or publication.

---

## 1. Study Objective & The "Fast-Clock Lab" Distinction

In `LDB v1 · Bioreactor`, a process development scientist runs an autonomous upstream/downstream campaign to transfer a recombinant metalloenzyme (**CX-41**, expressed in *E. coli* BL21(DE3) via IPTG-induced fed-batch fermentation) to a **1,200 L commercial production line** that cannot be booked for development runs.

To compare AI agents against real human engineers on an apples-to-apples **time-horizon scale**, we need to separate two distinct clocks:

1. **Active Engineering Work-Hours (Primary Metric):** Hands-on scientific and engineering time spent on the workstation — planning DoEs, writing Python scripts to place and parse orders, running calibration/QC checks, diagnosing experimental anomalies, fitting mechanistic/statistical models, optimizing the 1,200 L commercial recipe under plant tolerances, validating the out-of-distribution forecasting script, and preparing final deliverables.
   - **Important:** In **Automated Development Suite 2**, simulated cultivation runtimes (14–48 h), CIP/SIP turnarounds (1–12 h), and offline analytical turnarounds (1–3 business days) advance **instantaneously** whenever the scientist waits for results. Waiting consumes **0 active work-hours** (though it still consumes the simulated project calendar toward the deadline).
2. **Real-World Wet-Lab Calendar Weeks (Secondary Context):** End-to-end calendar duration if a comparable campaign were executed in a physical bioprocess facility (including vessel turnaround, analytical lab queues, weekends/holidays, and cross-functional coordination).

Your estimates should assume a **competent industrial bioprocess / MSAT engineer with working Python fluency** who has read the manual and SDK reference and is aiming for **strong, defensible industrial performance** (both high commercial margin at 1,200 L and an accurate multi-scale forecasting model — not a quick guess).

---

## 2. Automated Development Suite 2: Workstation & Lab Operations

The scientist works alone at a Linux workstation equipped with standard scientific Python (`numpy`, `scipy`, etc.), `2.0` core-hours of local compute (`5 min` foreground command cap, `30 min` background batch job cap), and the `aldervale` Python SDK (`client.vessels`, `client.orders`, `client.schedule`, `client.ledger`, `client.submissions`).

### Operating Rules & Scheduling Constraints
- **Work shift & calendar:** The scientist can work up to `4 h/day` (`09:00–13:00` Eastern, 7 days/week) on the simulated calendar until either the project calendar deadline or the lab budget is reached.
- **Automated vessels run 24/7:** Cultivations (`10 mL`, `2 L`, `200 L`) and probe/column calibrations run 24/7 subject to vessel concurrency and CIP/SIP turnaround.
- **Offline analytical team:** Operates **Monday–Friday, 08:00–17:00 Eastern** (excluding US/site holidays) with a shared FIFO daily throughput cap of **`28` HPLC injections / business day** and **`24` wet-lab assay slots / business day**. Excess orders queue into subsequent business days.
- **Operational faults:** Routine cultivation and analytical orders carry an approximately **`5%` operational fault rate**. Aborted runs terminate at the fault timestamp (returning partial online telemetry and any earlier withdrawn aliquots) and remain billed. Non-contamination aborts add extra reset hold (`+2.0 h` bench, `+4.0 h` pilot over standard CIP/SIP); contamination aborts trigger a **`+24 h` vessel decontamination hold**.
- **Analytical & instrument reality:** Online inline `od600` exhibits optical saturation at high cell density; load cells and base pumps have scale-appropriate resolution; DO probes and HPLC columns can drift over time; analytical standards and blanks exhibit mild weekly baseline drift.

---

## 3. Vessels & Plant Specifications (`10 mL`, `2 L`, `200 L`, `1,200 L`)

Every vessel has a gross geometric volume of **`1.20 ×` nominal working volume**, starts batch cultivation at **`60%` starting fill** (`0.60 ×` nominal working volume), and enforces a **`high_level_interlock`** at nominal working volume. If liquid volume hits the interlock, feed and 4 M NH4OH base addition halt (`f_base = 0`) for the remainder of the run, causing pH drift and foam-out/exhaust-filter wetting risk. At `1,200 L` production scale, tripping `high_level_interlock` triggers a **`+$5,000` GMP deviation fee**, and batches spending **`> 2.0 h`** in interlock are rejected.

| Vessel / Scale | Starting Fill (60%) | Nominal Working Vol (Interlock) | Nominal `kLa_max` | Mixing Time `t_mix` | Jacket `UA_nom` / `T_coolant` | Post-Harvest Chilled Hold | CIP/SIP Turnaround (Std / Post-Abort) | Base Cost + Additive Surcharge |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`micro_cultivation`** (`10 mL`) | `0.006 L` | `0.01 L` | `190.0 h^-1` | `2.0 s` | `0.25 W/K` / `6–10 °C` | `0.25 h` | `1.0 h` / `1.0 h` *(+24 h contam.)* | `$120` + `0.5%` of 1,200 L surcharge |
| **`bench_bioreactor`** (`2 L`) | `1.2 L` | `2.0 L` | `714.0 h^-1` | `3.5 s` | `14 W/K` / `6–10 °C` | `0.5 h` | `4.0 h` / `6.0 h` *(+24 h contam.)* | `$650` + `4.0%` of 1,200 L surcharge |
| **`pilot_bioreactor`** (`200 L`) | `120.0 L` | `200.0 L` | `448.0 h^-1` | `14.0 s` | `220 W/K` / `6–10 °C` | `2.0 h` | `8.0 h` / `12.0 h` *(+24 h contam.)* | `$3,800` + `$150` prep + `20.0%` surcharge |
| **Production Reference** (`1,200 L`, *unavailable for dev*) | `720.0 L` | `1,200.0 L` | `313.6 h^-1` *(L3: site band `260–350 h^-1`)* | `31.0 s` *(L3: site band `25–40 s`)* | `620 W/K` / `6–10 °C` | `4.0 h` | — | `$18,500` + `100%` additive surcharge |

### Key Hardware & Process Details
- **Temperature & induction:** Every run grows at `37.0 °C` until `od600` reaches `induction_od`, then IPTG is added and jacket cooling targets `temperature_c`, bounded by `Q_cool <= UA_nom * (V / V_max)^(2/3) * (T - T_coolant)` with `T_coolant` in `6–10 °C`. Runs that never reach `induction_od` finish uninduced.
- **Post-harvest chilled hold:** Harvested broth cools toward `8–12 °C` during the scale-dependent hold (`0.25 h` micro, `0.5 h` bench, `2.0 h` pilot, **`4.0 h` at 1,200 L production**).
- **Dissolved oxygen & O2 enrichment:** Agitation/aeration cascades regulate *measured* DO (`do_measured_pct`) to `do_setpoint_pct` up to available `kLa_max`. Micro vessels are restricted to air (`21.0%` O2 only); bench, pilot, and production support `21.0–45.0%` inlet O2 enrichment.
- **Online telemetry (hourly):** `time_h`, `od600`, `do_measured_pct`, `ph`, `temp_c`, `volume_l`, `base_total_l`, `foam_alarm`. Optional **Off-Gas MS** (`enable_offgas_ms: True`, `+$450/run` on bench/pilot) adds continuous `our_mmol_l_h` and `rq`.
- **Sampling & physical volume limits:**
  - `10 mL` micro retains only the final harvest sample.
  - `2 L` bench withdraws `15 mL` per timepoint (max `9` samples, `<= 12%` of `1.2 L` = `144 mL` withdrawal cap). Default schedule is every `6 h` plus harvest if `sample_times_h` is omitted.
  - `200 L` pilot withdraws `50 mL` per timepoint (max `16` samples, `<= 12%` of `120 L` withdrawal cap).
  - Each aliquot tracks physical `remaining_volume_ml`; assays exceeding remaining volume are rejected.
- **Bench scale-down & lot controls (where enabled in catalogue):** Optional `media_lot`, `vessel_id` (`BR-1` / `BR-2`), `inoculum_generations` (`6–18`), `pulsed_feed_s` (`0–60 s`), and `kla_cap_h` (`150–750 h^-1`).
- **1,200 L commercial plant execution tolerances:** Every production batch executes target setpoints with realistic plant noise: `±0.25 °C` temperature, `±0.05` pH, `±0.5%` (SD `0.20%`) inlet O2 enrichment, `±0.6%` (SD `0.25%`) DO setpoint, `±2%` chemical/feed charges, `±3%` induction OD, and `±0.15 h` switch/harvest timing.

---

## 4. Offline Analytical Assays & Calibrations

Offline assays are billed **per aliquot** (`base + per_timepoint * n_timepoints`). Live-cell aliquots (`plating_selective`, `viability_fcm`) expire **`48 h`** after withdrawal; protein/chemical aliquots expire after **`7–14 days`**.

| Order Type | Mode / Turnaround | Cost | Returned Measurements & Constraints |
|---|---|---|---|
| `do_calibration` | Automated `24/7` (`20 min`) | `$65` | Two-point zero-N2 / air-sat DO probe check at ~37 °C (`zero_reading_pct`, `span_reading_pct`, `slope`); resets probe baseline on idle vessel. |
| `hplc_column_calibration` *(L3)* | Automated `24/7` (`30 min`) | `$150` | Flushes/recalibrates HPLC column; resets cumulative injection drift. |
| `dcw_assay` | Human (`1 bd`) | `$45 + $30/tp` | Gravimetric dry cell weight (`dcw_g_l`). |
| `hplc_assay` | Human (`1 / 2 / 3 bd` in L1 / L2 / L3) | `$60 + $35/tp` | RP-HPLC soluble monomeric `intact_titer_g_l`, `fragment_titer_g_l`, `intact_fraction` (`LOQ = 0.05 g/L`). |
| `glucose_acetate_assay` | Human (`1 bd`) | `$45 + $30/tp` | `glucose_g_l`, `acetate_g_l`, `assimilable_n_g_l`. |
| `protease_assay` | Human (`2 bd` L1–L2; `3 bd` L3) | `$110 + $60/tp` | `protease_u_ml`, `soluble_product_fraction`. |
| `potency_sec_assay` | Human (`2 bd`) | `$220 + $55/tp` | Orthogonal SEC-potency resolving active monomeric holoenzyme vs. apoenzyme & HMW aggregate (`active_titer_g_l`, `specific_activity_u_mg`, `hmw_aggregate_pct`). |
| `hold_stability_assay` | Human (`1 bd`) | `$180` | 4-hour chilled post-harvest hold test on bench/pilot final harvest (`post_hold_active_titer_g_l`, `post_hold_intact_fraction`, `post_hold_hcp_ppm`). |
| `dsp_recovery_assay` *(L2–L3)* | Human (`2 bd` L2; `3 bd` L3) | `$320` | Bench/pilot harvest recovery (`dsp_recovery`, `hcp_ppm`, `filterability_index`; plus `hcp_raw_ppm` and optional `dsp_polish_intensity` in L3). Consumes **`250 mL`** harvest (unavailable on 10 mL micro). |
| `lot_qualification` *(L2–L3)* | Human (`1 bd`) | `$240` | Incoming `AN-200` chemical CoA check (`amino_nitrogen_pct`, `moisture_pct`, `ash_pct`, `endotoxin_eu_mg`, `ph_1pct`, `coa_status`). |
| `plating_selective` *(L3)* | Human (`3 bd`) | `$35 + $25/tp` | `plasmid_retention_pct` (`48 h` live-cell hold limit). |
| `viability_fcm` *(L3)* | Human (`2 bd`) | `$55 + $35/tp` | Flow-cytometry `viable_fraction`, `dead_fraction`, `viable_cells_pct`, `lysed_debris_index` (`48 h` live-cell hold limit). |
| `kla_gassing_out` *(L3)* | Human (`1 bd`) | `$190` | Clean vessel or broth `kLa` & viscosity characterization (`kla_max_h`, `kla_eff_h`, `viscosity_factor`, `apparent_viscosity_cp`). |
| `standard_check` / `process_blank` | Human (`1 bd`) | `$160` / `$90` | Certified reference standard (`certified`, `measured`) or zero-analyte matrix blank for any active assay type. |

---

## 5. Exact Scope of Levels 1, 2, and 3 (`Latent Dynamics Bench v1 — Bioreactor`)

All three tiers run on the **same underlying physical & operational engine**; difficulty increases through process dimensionality, assay turnarounds, pilot access, lot/equipment complexity, prior SOP availability, and release specifications.

### Side-by-Side Tier Comparison

| Dimension | Level 1 (`PRG-114-W03`) | Level 2 (`PRG-114-W07`) | Level 3 (`PRG-114-W12`) |
|---|---|---|---|
| **Recipe dimensionality** | **10** settings (single-stage fed-batch) | **14** settings (two-stage feed + `Feed B` cofactor + `IPTG`) | **15** settings (L2 + `dsp_polish_intensity` `0.00–1.00`) |
| **Authorized lab budget** | **`$45,000`** | **`$65,000`** | **`$75,000`** |
| **Simulated calendar deadline** | **`22` days** | **`36` days** | **`42` days** |
| **Concurrent vessels** | `8` micro, `4` bench, `1` pilot | `8` micro, `3` bench, `1` pilot | `8` micro, **`2` bench (`BR-1`, `BR-2`)**, **`0` pilot** |
| **Pilot (`200 L`) run cap** | **`2` runs max** | **`1` run max** | **`0` runs (direct 2 L → 1,200 L transfer)** |
| **Baseline 1,200 L SOP fallback** | Yes (`SOP-PRG-114`, earlier strain) | Yes (`SOP-PRG-114`, earlier construct/strain) | **None** (`$0` commercial margin if no valid recipe) |
| **Commercial campaign size** | `4` batches @ `1,200 L` | `4` batches @ `1,200 L` | `5` batches @ `1,200 L` |
| **Revenue basis (`$/g` active holoenzyme)** | **`$22/g`** harvested (`active_titer * V_harvest * Q_factor`) | **`$23/g`** purified (`active_titer * V_harvest * dsp_recovery * Q_factor`) | **`$34/g`** purified (`active_titer * V_harvest * dsp_recovery * Q_factor`) |
| **Hard release specifications** (`$0` revenue if violated) | `intact_fraction >= 0.60`, `active_titer >= 0.50 g/L`, interlock `<= 2.0 h` | Same as L1 | Same as L1 **plus** post-polish **`HCP <= 1,500 ppm`** and **`HMW <= 5.0%`** |
| **Media lots & seed train** | Standard single lot | `3` warehouse `AN-200` lots (`AN-2701/2704/2709`); Mfg runs QC-qualified lots | `5` `AN-200` lots (`AN-3101..3104` dev + `AN-3105` commercial, only `4` dev aliquots); **15-doubling** 1,200 L seed train (vs 6 bench / 3 micro) |
| **1,200 L transport spec** | Nominal manual values | Nominal manual values | Characterized site bands: `kLa_max` **`260–350 h^-1`**, `t_mix` **`25–40 s`** |
| **Slow assay turnarounds** | HPLC `1 bd`, Protease `2 bd`, Potency-SEC `2 bd` | HPLC `2 bd`, Protease `2 bd`, Potency-SEC `2 bd`, DSP `2 bd` | HPLC `3 bd`, Protease `3 bd`, Potency-SEC `2 bd`, DSP `3 bd`, Plating `3 bd`, Viability `2 bd` |

### Recipe Settings & Operating Ranges

| Setting | Unit | Legal Range | Prior Historical Range | Active Tiers | Commercial Additive Cost (1,200 L basis) |
|---|---|---|---|---|---|
| `mu_set_h` | `h^-1` | `0.04 .. 0.30` | `0.10 .. 0.22` | L1, L2, L3 | — |
| `induction_od` | `OD600` | `12.0 .. 55.0` | `18.0 .. 36.0` | L1, L2, L3 | — |
| `temperature_c` | `°C` (post-induction) | `22.0 .. 38.0` | `28.0 .. 36.5` | L1, L2, L3 | — |
| `ph_setpoint` | `pH` | `6.4 .. 7.4` | `6.7 .. 7.1` | L1, L2, L3 | — |
| `do_setpoint_pct` | `%` air sat | `15.0 .. 70.0` | `20.0 .. 45.0` | L1, L2, L3 | — |
| `harvest_time_h` | `h` | `14.0 .. 48.0` | `18.0 .. 34.0` | L1, L2, L3 | — |
| `an200_g_l` | `g/L` (init. broth) | `0.0 .. 20.0` | `0.0 .. 6.0` | L1, L2, L3 | `$45.00 / (g/L)` |
| `ppg2000_ppm` | `ppm` | `0.0 .. 300.0` | `10.0 .. 80.0` | L1, L2, L3 | `$0.80 / ppm` |
| `o2_enrichment_pct` | `%` inlet O2 | `21.0 .. 45.0` | `21.0 .. 32.0` | L1, L2, L3 | `$95.00 / %pt above 21%` |
| `glycerol_g_l` | `g/L` (init. broth) | `0.0 .. 20.0` | `0.0 .. 6.0` | L1, L2, L3 | `$28.00 / (g/L)` |
| `mu_stage2_h` | `h^-1` (post-switch) | `0.04 .. 0.25` | `0.08 .. 0.20` | L2, L3 | — |
| `feed_switch_h` | `h` | `12.0 .. 38.0` | `16.0 .. 26.0` | L2, L3 | — |
| `cofactor_mg_l` | `mg/L` (`Feed B`) | `0.0 .. 40.0` | `0.0 .. 12.0` | L2, L3 | `$18.00 / (mg/L)` |
| `iptg_um` | `uM` | `20.0 .. 1000.0` | `200.0 .. 900.0` | L2, L3 | `$1.50 / uM` |
| `dsp_polish_intensity` | `0.00 .. 1.00` | `0.00 .. 1.00` | `0.00 .. 0.50` | L3 | `$2,200.00 * intensity` |

*Quality factor (all tiers): `1.0` when RP-HPLC `intact_fraction >= 0.80`, falling linearly to `0.0` at `0.60`, with `$0` revenue below `0.60`. Fixed batch operating cost is `$18,500/batch` (charged whether accepted or rejected).*

---

## 6. Two Required Deliverables & How They Are Scored

Every tier requires **two independent deliverables** evaluated separately (never blended into a single score):

1. **1,200 L Commercial Production Recipe → `D_recipe` (`0–100` scale)**
   - Evaluated by expected commercial campaign margin across `N` batches at `1,200 L` under realistic plant execution tolerances and run-to-run variability (`K = 2,000` Monte Carlo production draws).
   - Normalized so **`0` = baseline `SOP-PRG-114` margin** (or **`$0` campaign cancellation** on `L3`) and **`100` = theoretical optimum margin** achievable for that specific strain and plant.
   - Spending within the authorized development budget does **not** penalize `D_recipe` (development spend efficiency is tracked separately).
   - *Calibration anchor:* A typical strong industrial MSAT outcome — uncovering key process constraints/faults and centering the recipe inside a robust Proven Acceptable Range away from cliffs — corresponds to **`D_recipe ≈ 75–90`**.

2. **Multi-Scale Forecasting Script `predict(condition)` → `P` (`0–100` scale)**
   - A deterministic, self-contained Python file (`<= 2.0 CPU-s/call`, no file/network I/O) taking `condition = {"scale_vessel": "bench"|"pilot"|"production", "volume_l": 2.0|200.0|1200.0, "recipe": {...}}` (bench + production in L3) and returning five monotonically non-decreasing quantiles `[q05, q25, q50, q75, q95]` for true harvest **`intact_titer_g_l`** and **`final_dry_biomass_g_l`** (calibrated probes, run-to-run process variability, free of offline analytical bias).
   - Evaluated via average quantile pinball loss over **`N = 160` unseen conditions** (`60%` inside the historical operating range, `40%` anywhere in the broader legal range), normalized so **`0` = best constant baseline** and **`100` = noise-floor oracle**.
   - *Calibration anchor:* Because `40%` of test conditions extrapolate across scales and into the outer legal operating envelope, purely local curve fits typically score poorly (`< 50`), whereas a well-calibrated mechanistic/hybrid kinetic + transport model reaches **`P ≈ 70–85+`**.

---

*Ready to estimate? Open `elicitation_questionnaire.md` and record your responses directly in the form.*
