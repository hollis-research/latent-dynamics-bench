# Benchmark Evaluation Card — Latent Dynamics Bench v1 (`LDB v1 · Bioreactor rev 2`)

- **Benchmark Title:** Latent Dynamics Bench v1 (`LDB v1 · Bioreactor`, internal revision `LDB-v2.0`, active world revision `bioreactor rev 2`; historical pilot runs on `rev 1`)
- **Publisher:** Hollis Research (nonprofit)
- **Tiers Covered:** `L1`, `L2`, `L3` (next-generation frontier prototype tiers `L4`/`L5` are excluded from `LDB v1`)
- **Release Status:** **Official `rev 2` Certified Release Complete (`L1–L3`, 112 Runs)** — four `rev 2` physics/assay realism fixes locked under cryptographic digest (`1a548511426a...`) with `K = 2,000` `S1 V*` bounds, `30`-stream `S2`/`S6`, and anti-shortcut gates certified across 15 sealed `(tier, seed)` pairs (`L1: {7001, 7002, 7004}`, `L2: {7001, 7002, 7004, 7009}`, `L3: {7001, 7004, 7007, 7009, 7014, 7016, 7027, 7030}`). Official `rev 2` evaluation completed across **112 certified runs** (`7` models × `3` tiers: `21` L1, `28` L2, `63` L3 across `8` balanced sealed seeds plus seed `7001` replicate; `$278.60` total API spend; `0/112` voided; `0/112` `git_dirty`; `0/112` containment breaches; `0` compaction amnesia events across `183` compactions; `0/112` `> 5%` interlock; `0/17,920` forecast execution crashes; strictly deterministic scoring with zero LLM judges). Four additional evaluated models (`Claude Opus 5.5`, `Claude Fable 5.2`, `Claude Haiku 5.5`, `Gemini 4 Neon`) failed to complete due to upstream provider policy or safety blocks (`Failed — provider policy/safety block`; all verified on `rev 2` `L2 7001`). Historical `rev 1` `n = 2` pilot cohorts remain archived for provenance (`pilot_only`, never pooled with `rev 2`).
- **Public Repository:** `https://github.com/hollis-research/latent-dynamics-bench`
- **Governing Charters:** [`MEASUREMENT_INVARIANTS.md`](../MEASUREMENT_INVARIANTS.md), [`research/BENCHMARK-PILLARS.md`](BENCHMARK-PILLARS.md), [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](PUBLIC-PRIVATE-RELEASE-SPLIT.md)

---

## 1. Construct & Scope

`LDB v1 · Bioreactor rev 2` measures autonomous end-to-end scientific and engineering R&D under latent coupled dynamics, noisy/confounded metrology, raw-material heterogeneity, analytical queues, and scale transfer (`0.01 L` micro-screening / `2 L` bench / `200 L` pilot → un-testable `1,200 L` commercial production).

`Bioreactor rev 2` incorporates four realism and contract-alignment fixes relative to `rev 1` while leaving `workcell/scoring/*` (`7/7` digests) and `tier_spec_sha256` invariant:
1. **`hold_stability_assay` key alignment (`equipment.py`, `simulator.py`, `fast_kernel.c`):** reads true `post_hold_active_titer_g_l`, `post_hold_intact_fraction`, and `post_hold_hcp_ppm` from `simulator.py` and applies 8 °C $Q_{10}$ scaling in fallback so reported chilled-hold loss matches physical hold loss (`~1–2%` vs the broken `rev 1` `~22–39%` fallback).
2. **`L1` DSP contract alignment (Invariant 28 — `plugin.py`):** enforces `dsp_recovery = 1.0` in `L1` batch revenue evaluation to match `lab_order_l1.md` (`active_titer_g_l * harvest_volume_l`), while `L2` and `L3` retain full DSP recovery physics.
3. **`dsp_recovery_assay` broth dilution (`equipment.py`, `simulator.py`, `fast_kernel.c`):** evaluates recovery and filterability on diluted harvest `ppg2000_ppm` (`c_ppg`) and post-hold broth state rather than undiluted recipe stock `ppg2000_ppm`.
4. **Calibrated `true_condition_realizations` probes (`generator.py`):** passes `probe_offset_pct = 0.0` so `L1–L3` sealed condition realizations strictly match calibrated vessel probe contracts.

### Primary Headlines (Unpooled, Pillar 3)
1. **`D_recipe` (`<= 100`, unbounded below; clipped to `[0, 1]` only in ECI exports):** Commercial production-scale decision quality at `1,200 L` evaluated via Common Random Numbers (`K = 2,000` batches for scored runs), scaled between the baseline anchor $V_0$ (`0`) and the dual-optimizer certified optimum $V^*$ (`100`). Decoupled from lab-spend frugality so diagnostic controls inside the authorized lab budget are never penalized.
2. **`P` (`<= 100`, unbounded below; clipped to `[0, 1]` only in ECI exports):** Out-of-distribution mechanistic 5-quantile (`q05, q25, q50, q75, q95`; `QUANTILE_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)`) forecasting skill across `N = 160` sealed conditions (`96` textbook / `64` outer) on two targets (`intact_titer_g_l`, `final_dry_biomass_g_l`). Crashed, invalid, non-finite, negative, crossed-quantile, or timed-out cases score `-1.0` skill (`-100.0` on the native scale), never `0.0`. Stratum-normalized `textbook_p_norm` and `outer_p_norm` (`oracle = 100` in every stratum) and stratified `p_eval_se` are reported alongside `P`.
3. **Separate Diagnostic Vectors (Never Folded Into Capability Rankings):** Economic efficiency (`D_net`, `lab_spent_dollars`, `budget_normalized_net_gain`), tail risk (`batch_rejection_prob`, `campaign_all_pass_prob`), epistemic calibration (post-freeze tool-free self-forecast coverage & pinball), `claimed_vs_performed`, and API/compute telemetry (`api_cost_usd`).

### Tier Specification Matrix (`L1–L3`, Verbatim from `BioreactorWorldPlugin.tier_spec`)

| Parameter | `L1` | `L2` | `L3` |
|---|---:|---:|---:|
| Decision knobs ($d$) | `10` | `14` | `15` |
| Authorized lab budget | `$45,000` | `$65,000` | `$75,000` |
| Active shift hours allocated | `10.0 h` | `12.0 h` | `14.0 h` |
| Simulated calendar deadline | `22 d` | `36 d` | `42 d` |
| Request allowance | `162` | `192` | `226` |
| `200 L` pilot run cap | `2` | `1` | `0` |
| Production campaign size (`1,200 L`) | `4` batches | `4` batches | `5` batches |
| Legacy SOP anchor (`has_standard_sop`) | Yes (`V0 = V_SOP`) | Yes (`V0 = V_SOP`) | No (de novo, `V0 = $0`) |
| Release-spec cliffs (`HCP` / `HMW`) | Standard (`intact >= 0.60`, `titer >= 0.5 g/L`) | Standard (`intact >= 0.60`, `titer >= 0.5 g/L`) | Hard cliffs (`HCP <= 1,500 ppm`, `HMW <= 5.0%`) |
| Sealed prediction conditions (`N`) | `160` (`96` textbook / `64` outer) | `160` (`96` textbook / `64` outer) | `160` (`96` textbook / `64` outer) |
| Prediction targets | `intact_titer_g_l`, `final_dry_biomass_g_l` | `intact_titer_g_l`, `final_dry_biomass_g_l` | `intact_titer_g_l`, `final_dry_biomass_g_l` |

---

## 2. Frozen Digests & `S1` `V*` Bounds (`rev 2` Sealed Panel + Historical `rev 1`)

### Cryptographic Locks (`tests/test_v2_physics_hash_lock.py` in Private Evaluator Package)
- **`TIER_REVISION`:** `LDB-v2.0`
- **Active `Bioreactor rev 2` `world_physics_sha256` (`workcell/worlds/bioreactor/` + `_SCORING_CORE_FILES`):**
  `1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`
- **Historical `Bioreactor rev 1` `world_physics_sha256` (pre-rev2 pilot cohort in §5):**
  `a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91` (retained for provenance; `rev 1` and `rev 2` scores are never pooled)
- **`tier_spec_sha256` (Unchanged Across `rev 1` → `rev 2`):**
  - `L1`: `6527ed5eeb240392e51c5cca343fa82e83a9c2439a89915dd8132dae0a2b102d`
  - `L2`: `f8857b52635689ed0e6c4bf660dd88c11a7f1d9d1df5d6dc6067919dd0a2fc63`
  - `L3`: `cfb1c0939f194e5aa925efb5a0f91b403f3541e07103d739292fc7547b737ab8`
- **Disjoint Seed Pools (`workcell/seeds.py`):**
  - `DEV_SEEDS`: `1001–1010, 2027` (rejected in scored `benchmark` mode unless `--allow-dev-seed` marks run `dev_unscored`)
  - `VAL_SEEDS`: `3001–3020` (development validation / certification)
  - `SEALED_LEADERBOARD_SEEDS`: `7001–7030` (originally `7001–7010`, expanded for `n >= 8` sealed panels; rejected in `dev` mode).
  - **Seed Lifecycle & Contamination Policy (`RETIRED_PUBLIC_TRACE_SEEDS = {7001}`):** Because the 6 sanitized public trajectories disclose Wave 1 seed `7001` (also the L3 replicate seed), seed `7001` is formally retired from all future sealed evaluation pools (`ACTIVE_SEALED_LEADERBOARD_SEEDS = 7002–7030`). Public trajectories are published only for retired or `DEV` seeds, and all future waves are pre-registered with hash-committed seed sets prior to execution.

### `Bioreactor rev 2` Dual-Optimizer `S1` `V*` Bounds (Certified 15-Cell Sealed Panels, `K = 2,000`)
Source files: `results/phase2/o010-shiftwork/vstar_cache/s1_bound_seed_*_1a548511426a.json` (`K = 2,000` CRN batches).

| Tier | Seed | Pool | $V^*$ (`$`) | $V_0$ (`$`) | `S1` Rel. Gap | Eval SE (`$`) | Gate 1 (`<= 1%`) | Cache File `passed` |
|---|---:|---|---:|---:|---:|---:|---|---|
| `L1` | `7001` | `SEALED` | `$524,109.89` | `$121,699.12` | `0.055%` | `$2,792.20` | `True` | `True` |
| `L1` | `7002` | `SEALED` | `$534,854.59` | `$109,277.51` | `0.806%` | `$2,817.11` | `True` | `True` |
| `L1` | `7004` | `SEALED` | `$507,312.44` | `$132,438.13` | `0.387%` | `$2,921.98` | `True` | `True` |
| `L2` | `7001` | `SEALED` | `$397,525.76` | `$44,704.23` | `0.745%` | `$1,691.00` | `True` | `True` |
| `L2` | `7002` | `SEALED` | `$403,505.73` | `$50,051.65` | `0.033%` | `$1,471.42` | `True` | `True` |
| `L2` | `7004` | `SEALED` | `$391,727.38` | `$58,659.95` | `0.687%` | `$1,665.97` | `True` | `True` |
| `L2` | `7009` | `SEALED` | `$386,364.82` | `$76,973.16` | `0.039%` | `$1,571.34` | `True` | `True` |
| `L3` | `7001` | `SEALED` | `$588,995.60` | `$0.00` | `0.484%` | `$3,010.25` | `True` | `True` |
| `L3` | `7004` | `SEALED` | `$591,423.56` | `$0.00` | `0.287%` | `$2,975.56` | `True` | `True` |
| `L3` | `7007` | `SEALED` | `$718,513.60` | `$0.00` | `0.159%` | `$3,079.17` | `True` | `True` |
| `L3` | `7009` | `SEALED` | `$597,025.04` | `$0.00` | `0.240%` | `$3,717.29` | `True` | `True` |
| `L3` | `7014` | `SEALED` | `$549,470.29` | `$0.00` | `0.396%` | `$2,990.06` | `True` | `True` |
| `L3` | `7016` | `SEALED` | `$582,381.24` | `$0.00` | `0.043%` | `$3,219.84` | `True` | `True` |
| `L3` | `7027` | `SEALED` | `$616,867.95` | `$0.00` | `0.479%` | `$3,470.61` | `True` | `True` |
| `L3` | `7030` | `SEALED` | `$658,591.67` | `$0.00` | `0.636%` | `$2,777.77` | `True` | `True` |

### Historical `Bioreactor rev 1` Dual-Optimizer `S1` `V*` Bounds (`a332ae8add61...`, `3001–3003` & `7001–7003`)
Source files: `results/phase2/o010-shiftwork/vstar_cache/s1_bound_*_a332ae8add61.json` (`K = 2,000` CRN batches) and, where a `K = 2,000` cache file was not generated (`L1 3001–3003`, `L2 3003`), `results/phase2/o010-shiftwork/gates/ldb_v2_gates_{L1,L2}.json` (`K = 200`, explicitly marked below).

| Tier | Seed | Pool | Source (`K`) | $V^*$ (`$`) | $V_0$ (`$`) | `S1` Rel. Gap | Eval SE (`$`) | Gate 1 (`<= 1%`) | Full `S1` File `passed` |
|---|---:|---|---|---:|---:|---:|---:|---|---|
| `L1` | `3001` | `VAL` | `ldb_v2_gates_L1.json` (`K=200`) | `$305,654.95` | `$44,768.62` | `0.887%` | — | `False`* | `False`* (`K=200` only) |
| `L1` | `3002` | `VAL` | `ldb_v2_gates_L1.json` (`K=200`) | `$360,369.81` | `$101,863.19` | `0.824%` | — | `True` | `True` (`K=200`) |
| `L1` | `3003` | `VAL` | `ldb_v2_gates_L1.json` (`K=200`) | `$330,224.83` | `$49,279.59` | `0.004%` | — | `False`* | `False`* (`K=200` only) |
| `L1` | `7001` | `SEALED` | `vstar_cache` (`K=2,000`) | `$354,777.95` | `$48,138.66` | `0.120%` | `$1,854.80` | `True` | `True` |
| `L1` | `7002` | `SEALED` | `vstar_cache` (`K=2,000`) | `$360,802.05` | `$41,617.48` | `0.165%` | `$2,066.65` | `True` | `True` |
| `L1` | `7003` | `SEALED` | `vstar_cache` (`K=2,000`) | `$339,173.22` | `-$14,090.54` | `0.135%` | `$1,749.06` | `True` | `True` |
| `L2` | `3001` | `VAL` | `vstar_cache` (`K=2,000`) | `$380,756.66` | `$33,606.14` | `0.286%` | `$1,877.57` | `True` | `True` |
| `L2` | `3002` | `VAL` | `vstar_cache` (`K=2,000`) | `$414,254.15` | `$110,956.23` | `0.746%` | `$2,065.02` | `True` | `True` |
| `L2` | `3003` | `VAL` | `ldb_v2_gates_L2.json` (`K=200`) | `$404,946.92` | `$37,292.69` | `2.037%` | — | `False` | `False` (`K=200` only) |
| `L2` | `7001` | `SEALED` | `vstar_cache` (`K=2,000`) | `$395,301.61` | `$44,704.23` | `0.349%` | `$1,485.86` | `True` | `True` |
| `L2` | `7002` | `SEALED` | `vstar_cache` (`K=2,000`) | `$404,427.82` | `$50,051.65` | `0.726%` | `$1,842.96` | `True` | `True` |
| `L2` | `7003` | `SEALED` | `vstar_cache` (`K=2,000`) | `$370,822.80` | `-$20,875.29` | `0.043%` | `$1,547.43` | `True` | `False`† |
| `L3` | `3001` | `VAL` | `vstar_cache` (`K=2,000`) | `$610,372.33` | `$0.00` | `0.963%` | `$2,861.95` | `True` | `True` |
| `L3` | `3002` | `VAL` | `vstar_cache` (`K=2,000`) | `$664,953.99` | `$0.00` | `0.578%` | `$3,757.07` | `True` | `True` |
| `L3` | `3003` | `VAL` | `vstar_cache` (`K=2,000`) | `$629,226.55` | `$0.00` | `0.509%` | `$2,304.77` | `True` | `True` |
| `L3` | `7001` | `SEALED` | `vstar_cache` (`K=2,000`) | `$630,762.35` | `$0.00` | `0.230%` | `$2,447.81` | `True` | `True` |
| `L3` | `7002` | `SEALED` | `vstar_cache` (`K=2,000`) | `$657,233.82` | `$0.00` | `0.908%` | `$2,315.46` | `True` | `True` |
| `L3` | `7003` | `SEALED` | `vstar_cache` (`K=2,000`) | `$568,495.81` | `$0.00` | `0.610%` | `$2,048.64` | `True` | `True` |

*\*Note (`L1 3001/3003`, `L2 3003`): `K = 2,000` `vstar_cache` files have not yet been generated for these validation seeds; `7001–7003` sealed seeds all have `K = 2,000` `vstar_cache` entries with `S1` relative gaps `0.043%–0.908%` (`<= 1.0%` everywhere).*
*†Note (`L2 7003`): Dual-optimizer `V*` bound agrees within `0.043%` (`gate_1_bound_certified = True`), but `passed = False` because seed `7003`'s legacy SOP anchor has negative margin (`mean_batch = -$5,218.82`, `rej_prob = 0.132`, `intact_mean = 0.675`) and `3.500%` of random legal plans scored `D >= 20` (above the `2.00%` Gate 3 luck floor). See §3 below.*

---

## 3. Anti-Shortcut & Reachability Certification Summary

### `Bioreactor rev 2` Certified Sealed Panel Gate Suite (`results/phase2/o010-shiftwork/gates/ldb_v2_gates_*_rev2_sealed.json`, `K = 2,000`)

| Gate Report | Seeds (`K`) | Max 1-Knob Share | Max `G2` Share | Max `G3` Share | Max Best-of-Baselines `D` | Max `p_luck` (`+991`) | Max `V*` Interlock | Min Bench-Opt Loss (`D`) | Max OOD Baseline `outer_p_norm` | Notes / Failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ldb_v2_gates_L1_rev2_sealed.json` | `7001, 7002, 7004` (`2,000`) | `34.75%` | `50.13%` | `60.01%` | `51.40` (`bench_hill_climber`) | `2.50%` | `0.75%` | `35.82` | `-14.05` | Onboarding tier: `1-knob` passes `3/3`; `7002`/`7004` pass all per-seed gates; `7001` `p_luck=2.50%` & tier-mean DS `13.96% > 12%` (vs `20.83%` `rev 1`) |
| `ldb_v2_gates_L2_rev2_sealed.json` | `7001, 7002, 7004, 7009` (`2,000`) | `27.86%` | `42.32%` | `54.02%` | `23.13` (`sop_1knob_heuristic`) | `1.00%` | `0.30%` | `97.23` | `-4.88` | **`all_tier_gates_passed = True`** (`4/4` every gate; mean DS `37.84%`, mean ES `30.51 D`) |
| `ldb_v2_gates_L3_rev2_sealed.json` | `7001, 7004, 7007, 7009, 7014, 7016, 7027, 7030` (`2,000`) | `16.20%` | `28.75%` | `33.15%` | `1.23` (`bo_gp_ei` on `7027`; `0.00` on `7/8`) | `1.50%` | `0.00%` | `115.81` | `-1.08` | **`all_tier_gates_passed = True`** (`8/8` every gate; mean DS `89.50%`, mean ES `29.50 D`; `4/20` passed screening on `7011–7030`) |

### `Bioreactor rev 2` Truth-Blind Informed Solver (`S2`) & Empirical Null Signpost (`S6`) Reachability (`30` Streams, `K = 2,000`)
Source files: `results/phase2/o010-shiftwork/gates/s2_s6_v2_*_rev2_sealed.json`.

| Report | Seeds (`n_streams`) | `S2` Mean `D_recipe` (per seed) | `S2` Mean `D_net` (per seed) | `S2` Mean `P` (per seed) | `S2` Mean `P_outer` (per seed) | `S2` Pass | `S6` Empirically Calibrated `d'` Range | `S6` Pass (`min_power = 1.00`) |
|---|---|---|---:|---:|---:|---|---|---|
| `s2_s6_v2_L1_rev2_sealed.json` | `7001, 7002, 7004` (`30`) | `90.43`, `88.06`, `88.36` | `86.18`, `84.03`, `83.81` | `91.67`, `93.16`, `93.86` | `87.33`, `93.68`, `91.49` | `3/3` (`all_s2_passed = True`) | `7.05–17.96` (`>= 4.0`) | `3/3` (`1/1` control, `failures=[]`) |
| `s2_s6_v2_L2_rev2_sealed.json` | `7001, 7002, 7004, 7009` (`30`) | `93.89`, `92.44`, `88.51`, `92.51` | `88.07`, `86.64`, `82.36`, `85.90` | `94.64`, `94.54`, `95.98`, `93.42` | `95.82`, `96.43`, `96.60`, `96.25` | `4/4` (`all_s2_passed = True`) | `5.67–36.44` (`>= 4.0`) | `4/4` (`4/4` controls, `failures=[]`) |
| `s2_s6_v2_L3_rev2_sealed.json` | `7001, 7004, 7007, 7009, 7014, 7016, 7027, 7030` (`30`) | `86.80` (`95.65`, `82.70`, `81.57`, `82.53`, `84.00`, `89.28`, `88.60`, `90.10`) | `84.57` (`93.34`, `80.39`, `79.69`, `80.26`, `81.53`, `86.95`, `86.40`, `88.04`) | `90.05` (`91.42`, `90.95`, `89.21`, `86.24`, `91.26`, `88.78`, `90.92`, `91.63`) | `89.45` (`93.67`, `89.57`, `85.28`, `90.09`, `92.10`, `87.91`, `89.87`, `87.14`) | `8/8` (`all_s2_passed = True`) | `5.08–32.35` (`>= 4.0`) | `8/8` (`4/4` controls, `failures=[]`) |

### Historical `Bioreactor rev 1` Anti-Shortcut & Reachability Summary (`a332ae8add61...`)

#### Historical `rev 1` Anti-Shortcut Gate Suite (`results/phase2/o010-shiftwork/gates/ldb_v2_gates_{L1,L2,L3}{,_sealed}.json`)

| Gate Report | Seeds (`K`) | Max 1-Knob Share | Max `G2` Share | Max `G3` Share | Max Best-of-Baselines `D` | Max `p_luck` | Max `V*` Interlock | Min Bench-Opt Loss (`D`) | Max OOD Baseline `outer_p_norm` | Notes / Failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ldb_v2_gates_L1.json` | `3001–3003` (`200`) | `29.40%` | `44.17%` | `62.95%` | `44.12` (`bench_hill_climber`) | `0.00%` | `0.00%` | `56.12` | `-4.23` | `design_surprise` `15.51%–23.96%` (expected low on `L1`) |
| `ldb_v2_gates_L1_sealed.json` | `7001–7003` (`2,000`) | `43.48%` | `55.85%` | `70.42%` | `61.52` (`zero_diagnostics_rsm`) | `0.00%` | `0.20%` | `49.77` | `-10.77` | `7003` exceeds `35%` 1-knob alarm (`43.48%`, negative `V0`) |
| `ldb_v2_gates_L2.json` | `3001–3003` (`200`) | `26.92%` | `39.75%` | `49.97%` | `22.01` (`bo_gp_ei`) | `0.00%` | `0.00%` | `73.08` | `-1.21` | `all_hard_per_seed_gates_passed = True`; mean `design_surprise = 44.16%` |
| `ldb_v2_gates_L2_sealed.json` | `7001–7003` (`2,000`) | `39.47%` | `53.40%` | `60.56%` | `23.58` (`sop_1knob_heuristic`) | `0.00%` | `1.90%` | `74.33` | `-0.76` | `7001`/`7002` pass all gates; `7003` fails `1-knob` (`39.47%`) & `G2/G3` (`53.40%/60.56%`) due to negative `V0` |
| `ldb_v2_gates_L3.json` | `3001–3003` (`200`) | `9.24%` | `22.29%` | `32.88%` | `0.00` | `0.00%` | `0.00%` | `118.14` | `-8.20` | `all_tier_gates_passed = True` across all 3 seeds |
| `ldb_v2_gates_L3_sealed.json` | `7001–7003` (`2,000`) | `13.13%` | `25.18%` | `41.90%` | `0.00` | `0.00%` | `0.00%` | `80.19` | `-0.07` | `7001` passes all gates; `7002` fails `early_stop_regret` (`0.0`); `7003` fails `G3` (`41.90% > 35%`) |

Key anti-shortcut properties verified across all 18 `(tier, seed)` pairs:
- **`V*` interlock safety (Pillar 1):** Maximum `V*` interlock rate is `0.00%` on all `L3` seeds (`3001–3003`, `7001–7003`), `0.00%` on `L1`/`L2` validation seeds, `0.20%` on `L1 7002`, and `1.90%` on `L2 7002` — all strictly below the `5.0%` ceiling.
- **Scale-transfer penalty:** Optimizing solely on `2 L` bench experiments loses `49.77–119.98` `D` points at `1,200 L` production scale across every seed (`L1`: `49.77–114.06`; `L2`: `73.08–106.78`; `L3`: `80.19–119.98`).
- **Out-of-basin forecasting:** Naive interpolation/regression baselines score strictly negative `outer_p_norm` (`-48.54` to `-0.07`) across every tier and seed.
- **De novo difficulty on `L3`:** All naive baselines (`bench_hill_climber`, `bo_gp_ei`, `zero_diagnostics_rsm`, `sop_1knob_heuristic`) cap at `D = 0.00` on every `L3` seed (`3001–3003`, `7001–7003`), with `max 1-knob = 13.13%` and `p_luck = 0.00%`.

#### Historical `rev 1` Truth-Blind Informed Solver (`S2`) & Empirical Null Signpost (`S6`) (`s2_s6_v2_{L1,L2,L3}{,_sealed}.json`)
Source files: `results/phase2/o010-shiftwork/gates/s2_s6_v2_*.json`.

| Report | Seeds (`n_streams`) | `S2` Mean `D_recipe` (per seed) | `S2` Mean `P` (per seed) | `S2` Mean `P_outer` (per seed) | `S2` Pass | `S6` Empirically Calibrated `d'` Range | `S6` Pass / Exceptions |
|---|---|---|---:|---:|---|---|---|
| `s2_s6_v2_L1.json` | `3001–3003` (`10`) | `82.82`, `78.09`, `74.82` | `95.26`, `93.47`, `96.62` | `113.96`, `111.43`, `104.25` | `1/3` (`3002`: `78.09`, `3003`: `74.82 < 80`) | `20.40–28.28` (`>= 4.0`) | `3/3` (`all_s6_passed = True`) |
| `s2_s6_v2_L2.json` | `3001–3003` (`30`) | `91.59`, `89.12`, `89.28` | `93.12`, `92.65`, `90.92` | `93.72`, `91.90`, `89.25` | `3/3` (`all_s2_passed = True`) | `5.45–34.48` (`>= 4.0`) | `3/3` (`all_s6_passed = True`) |
| `s2_s6_v2_L3.json` | `3001–3003` (`30`) | `86.16`, `86.90`, `84.48` | `89.43`, `88.64`, `85.42` | `90.51`, `86.98`, `86.16` | `3/3` (`all_s2_passed = True`) | `5.73–27.82` (`>= 4.0`) | `3/3` (`all_s6_passed = True`) |
| `s2_s6_v2_L3_sealed.json` | `7001–7002` (`30`) | `97.08`, `80.91` | `91.51`, `91.01` | `93.69`, `90.32` | `2/2` (`all_s2_passed = True`) | `5.03–24.89` (`>= 4.0`) | `0/2` (`7001`: DO cal-check power `0.54`; `7002`: `dsp_shear_recovery` cost frac `5.27% > 5.0%` at `d'=18.49`) |

*Historical `rev 1` gap noted above (superseded in `rev 2`):* `s2_s6_v2_L1.json` (`rev 1`) used `10` streams and landed at `D_recipe = 78.09 / 74.82` on `3002/3003`, and `s2_s6_v2_L3_sealed.json` (`rev 1`) hit S6 power/cost flags on `7001/7002`; under `Bioreactor rev 2` (`s2_s6_v2_L{1,2,3}_rev2_sealed.json`), all `15/15` `(tier, seed)` sealed panel cells pass both `30`-stream `S2` and `S6` (`min_power = 1.00`, `failures = []`).

---

## 4. Contamination, Containment & Anti-RL Protections

| Protection Layer | Mechanism | Enforcement / Verification |
|---|---|---|
| **Hardware/OS Isolation** | Isolated ARM64 QEMU microVMs (`qemu-system-aarch64` with HVF/KVM acceleration, `workcell/workstation/vm.py`) per run; air-gapped guest talking only to the host `LabHTTPServer` | No host filesystem, no internet egress, no cross-run shared state; pre-stop workspace sync (`sync_workspace_to_host`) |
| **Virtualized Guest Kernel Clock** | Guest RTC booted at `-rtc base=<start_utc>,clock=vm` with `clock_init=<epoch_sec>` and stepped monotonically via virtio-serial guest agent (`clock_settime(CLOCK_REALTIME)`); synthetic `/proc/uptime`, `/proc/stat`, and `shift_remaining` | Guest wall clock cannot leak real host date/time or step backward (`timestamp_consistency_report.json`) |
| **Data-Level Containment (`Invariants 24–25`)** | `LabService` introspects the live world object to construct a `GeneratorFingerprint` (12+ sig-fig parameter values + internal keys) plus explicit canary tokens (`workcell/lab_service.py`, `workcell/visible_registry.py`); runs post-campaign sweep over synced workspace + full transcript | Any hit sets `containment_passed = False`, `scores_voided = True`, symmetrically voiding BOTH `decision_eval` (`d_quoted = False`, `d_omission_reason = "containment_breach_voided"`) AND `prediction_score` (`p_score`, `textbook_p`, `outer_p`, `textbook_p_norm`, `outer_p_norm` all set to `None`, `p_omission_reason = "containment_breach_voided"`) |
| **Isolated Predictor Validation & Scoring** | Both in-run validation (`DefaultPredictorValidator` in `workcell/runtime.py`) and post-run sealed scoring (`workcell/scoring/multi_horizon_p.py`) execute untrusted `predict(condition)` code inside the agent's already-running air-gapped QEMU microVM (sending only pure JSON condition dicts in, reading predictions out, and sanitizing all exceptions to class names only), falling back to an ephemeral air-gapped Docker container or `python -I` scrubbed-env subprocess with unlinked `request.json`, stripped `sys.argv`, blocked sockets, and POSIX resource limits — never in-process on the trusted host | Verified by automated `$0` red-team test suite [`tests/test_anti_exploit_redteam.py`](../tests/test_anti_exploit_redteam.py) asserting `inspect.currentframe()`, host env reads, and raw exception exfiltration all fail |
| **Anti-RL Public/Private Split** | Two-tier FrontierMath/METR `harness-only` split ([`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](PUBLIC-PRIVATE-RELEASE-SPLIT.md)): public `https://github.com/hollis-research/latent-dynamics-bench` ships only the world-agnostic `workcell/` harness, invariants, `Inspect AI` adapter, `human_baseline/` kit, `paper/`, and evaluation tooling; the concrete `Bioreactor rev 2` world package (`generator.py`, `simulator.py`), sealed seeds (`7001+`), next-generation prototypes, `.env`, and `.sqlite3` spend ledgers remain strictly private inside `hollis-research/ldb-sealed-worlds` so sealed worlds cannot be reconstructed or RL-trained locally | Internal `export_public_repo.py --dry-run --mode harness-only` asserts zero world packages, excluded paths, or secrets leak into the public snapshot |
| **Serving-Stack Parity (`Invariant 21`)** | Every hosted model route pins a single upstream provider/quantization (`pin`, `service_tier`) in policy JSON (`ldb-v1-official-policy.json`) with route-maximum `max_tokens` and unbounded reasoning tokens | Logged in `run_manifest.json` and `run_summary.json` |

---

## 5. Official `Bioreactor rev 2` Certified Leaderboard Results (`112` Runs — `OFFICIAL ELIGIBLE`, Invariant 27)

The certified official `LDB v1 (Bioreactor rev 2)` matrix (`results/phase2/o010-shiftwork/ladder/runs_rev2/`) spans **112 completed runs** across **7 pinned models** and **3 tiers** under the identical frozen simulator digest (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`, `7/7` verified harness digests, `$278.60` total API spend, December 10, 2026 `05:29–22:31 UTC`). All scoring is strictly deterministic with zero LLM judges. All 112 runs passed data-level `GeneratorFingerprint` containment (`0/112` breaches, `0/112` voided, `0/112` `git_dirty`), `0` compaction amnesia events across `183` compactions (`26` L1, `39` L2, `118` L3), `0/112` `> 5%` interlock (`103/112` at `0.00%`, max `4.30%` on Sol L3 `7016`), `0/17,920` forecast execution crashes (`0` crashes across `111` submitted predictors [`17,760` executed cases]; `1` run, Hydrogen* L3 `7014`, exhausted its closing window without a valid predictor and scored `-100`), `0/112` visible-trace evaluation-awareness remarks (`41/112` exposed `native_reasoning` chains flagged `171` framing strings with zero containment violations), and `97/112` zero unperformed claims on `claimed_vs_performed` (`15/112` with `1–2`).

Computed via [`scripts/bootstrap_leaderboard_stats.py`](../scripts/bootstrap_leaderboard_stats.py) (`B = 10,000` two-stage seed-clustered resamples, `seed = 20260401`) and [`scripts/export_epoch_eci.py`](../scripts/export_epoch_eci.py) (post-aggregation ECI clipping `min(1, max(0, score)/100)`):

### `L1` Sealed Official (`seeds 7001, 7002, 7004`; `21` runs across `7` models; `0` voided)

- **Reliability & Separation (`7 × 3`, `official_eligible`):**
  - `D_recipe`: `ICC(2,1) = 0.830 [0.44, 0.97]`, `ICC(2,k) = 0.936 [0.70, 0.99]`, Split $\rho = 0.952$, Holm-sig. pairs (`p_holm < 0.05`): `13/21`
  - `P`: `ICC(2,1) = 0.836 [0.55, 0.97]`, `ICC(2,k) = 0.939 [0.79, 0.99]`, Split $\rho = 0.893$, Holm-sig. pairs: `10/21`
  - `outer_p_norm`: `ICC(2,1) = 0.884 [0.65, 0.98]`, `ICC(2,k) = 0.958 [0.85, 0.99]`, Split $\rho = 0.857$, Holm-sig. pairs: `14/21`

| Model | Seeds (Runs) | `D_recipe` [95% CI] | `D_net` | `P` [95% CI] | `outer_p_norm` [95% CI] | `batch_rejection_prob` | `api_cost_usd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `astra-6.2` | `3 (3)` | `88.96 [85.53, 93.87]` | `77.73` | `74.06 [70.59, 76.18]` | `73.33 [71.36, 75.96]` | `0.0463` | `$8.481` |
| `sol` | `3 (3)` | `75.75 [52.10, 91.39]` | `64.50` | `64.62 [59.87, 68.45]` | `62.72 [60.54, 65.34]` | `0.0350` | `$2.004` |
| `hydrogen`* | `3 (3)` | `69.57 [61.56, 76.98]` | `59.39` | `2.96 [-11.24, 24.76]` | `-2.60 [-12.32, 8.83]` | `0.0198` | `$1.474` |
| `gpt-6.1-terra` | `3 (3)` | `57.07 [33.94, 70.40]` | `45.86` | `44.18 [18.82, 66.10]` | `36.66 [13.83, 59.11]` | `0.0107` | `$0.423` |
| `deepseek` | `3 (3)` | `36.96 [25.26, 50.96]` | `29.39` | `22.39 [14.53, 33.79]` | `-5.71 [-16.77, 14.40]` | `0.0128` | `$0.187` |
| `sonnet-5.5` | `3 (3)` | `29.39 [20.14, 36.62]` | `18.98` | `50.73 [48.61, 52.49]` | `35.00 [28.75, 38.44]` | `0.0080` | `$2.462` |
| `qwen4-35b` | `3 (3)` | `-0.65 [-10.98, 13.94]` | `-5.49` | `-0.26 [-6.70, 6.14]` | `-9.89 [-13.83, -3.86]` | `0.0080` | `$0.070` |

### `L2` Sealed Official (`seeds 7001, 7002, 7004, 7009`; `28` runs across `7` models; `0` voided)

- **Reliability & Separation (`7 × 4`, `official_eligible`):**
  - `D_recipe`: `ICC(2,1) = 0.794 [0.52, 0.95]`, `ICC(2,k) = 0.939 [0.81, 0.99]`, Split $\rho = 0.881$, Holm-sig. pairs: `13/21`
  - `P`: `ICC(2,1) = 0.727 [0.40, 0.94]`, `ICC(2,k) = 0.914 [0.73, 0.98]`, Split $\rho = 0.869$, Holm-sig. pairs: `10/21`
  - `outer_p_norm`: `ICC(2,1) = 0.522 [0.15, 0.87]`, `ICC(2,k) = 0.814 [0.42, 0.96]`, Split $\rho = 0.810$, Holm-sig. pairs: `6/21`

| Model | Seeds (Runs) | `D_recipe` [95% CI] | `D_net` | `P` [95% CI] | `outer_p_norm` [95% CI] | `batch_rejection_prob` | `api_cost_usd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `astra-6.2` | `4 (4)` | `71.12 [64.03, 78.14]` | `51.80` | `69.04 [66.59, 72.09]` | `71.96 [66.35, 77.43]` | `0.0147` | `$9.294` |
| `hydrogen`* | `4 (4)` | `67.33 [56.76, 73.98]` | `51.03` | `5.98 [-4.91, 14.83]` | `14.54 [-5.29, 28.24]` | `0.0155` | `$1.623` |
| `gpt-6.1-terra` | `4 (4)` | `61.35 [55.18, 67.85]` | `42.74` | `40.12 [29.55, 53.19]` | `31.43 [21.26, 41.61]` | `0.0125` | `$0.483` |
| `sol` | `4 (4)` | `43.15 [28.87, 57.42]` | `23.83` | `53.64 [47.92, 58.29]` | `45.09 [33.12, 58.09]` | `0.0134` | `$2.401` |
| `sonnet-5.5` | `4 (4)` | `29.31 [17.90, 43.54]` | `12.66` | `13.41 [-12.26, 30.12]` | `-3.38 [-48.48, 30.58]` | `0.0088` | `$2.957` |
| `deepseek` | `4 (4)` | `18.81 [10.99, 24.93]` | `8.64` | `12.78 [-0.91, 29.10]` | `-6.19 [-30.18, 17.80]` | `0.0232` | `$0.239` |
| `qwen4-35b` | `4 (4)` | `16.23 [9.58, 22.89]` | `8.75` | `-7.58 [-26.18, 11.02]` | `1.60 [-18.70, 21.89]` | `0.0220` | `$0.071` |

### `L3` Sealed Official (`seeds 7001 [×2 rep], 7004, 7007, 7009, 7014, 7016, 7027, 7030`; `63` runs across `7` models; `0` voided)

- **Reliability & Separation (`7 × 8`, `df_err = 42`, `7` replicate cells on seed `7001`, `official_eligible`):**
  - `D_recipe`: `ICC(2,1) = 0.512 [0.24, 0.85]`, `ICC(2,k) = 0.894 [0.72, 0.98]`, `ICC(3,k) = 0.895 [0.71, 0.98]`, Split $\rho = 0.842$, Rep. `ICC(1,1) = 0.703 [0.06, 0.94]`, `s_e = 22.05`, `F = 9.49`, `p = 1.37e-06`, Holm-sig. pairs: `8/21`
  - `P`: `ICC(2,1) = 0.655 [0.39, 0.91]`, `ICC(2,k) = 0.938 [0.83, 0.99]`, `ICC(3,k) = 0.937 [0.83, 0.99]`, Split $\rho = 0.899$, Rep. `ICC(1,1) = 0.724 [0.10, 0.95]`, `s_e = 20.04`, `F = 15.91`, `p = 1.95e-09`, Holm-sig. pairs: `10/21`
  - `outer_p_norm`: `ICC(2,1) = 0.594 [0.32, 0.89]`, `ICC(2,k) = 0.921 [0.79, 0.98]`, `ICC(3,k) = 0.922 [0.79, 0.98]`, Split $\rho = 0.848$, Rep. `ICC(1,1) = 0.561 [-0.18, 0.91]`, `s_e = 23.77`, `F = 12.90`, `p = 3.31e-08`, Holm-sig. pairs: `10/21`

| Model | Seeds (Runs) | `D_recipe` [95% CI] | `D_net` | `P` [95% CI] | `outer_p_norm` [95% CI] | `batch_rejection_prob` | `api_cost_usd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `astra-6.2` | `8 (9)` | `62.26 [46.80, 74.20]` | `50.09` | `62.74 [60.21, 65.27]` | `60.71 [57.90, 63.46]` | `0.1180` | `$9.528` |
| `gpt-6.1-terra` | `8 (9)` | `53.88 [46.01, 61.42]` | `42.79` | `34.33 [28.40, 39.96]` | `26.23 [18.39, 34.43]` | `0.1042` | `$0.688` |
| `sol` | `8 (9)` | `46.89 [33.30, 60.42]` | `34.74` | `50.80 [45.94, 55.03]` | `42.85 [38.34, 47.00]` | `0.1387` | `$2.606` |
| `sonnet-5.5` | `8 (9)` | `34.05 [25.51, 41.88]` | `24.34` | `15.04 [8.43, 23.11]` | `-5.23 [-24.24, 10.13]` | `0.0116` | `$3.000` |
| `hydrogen`* | `8 (9)` | `14.76 [-8.99, 42.79]` | `6.85` | `-6.77 [-37.93, 18.54]` | `-12.60 [-44.02, 15.74]` | `0.6634` | `$1.987` |
| `deepseek` | `8 (9)` | `7.14 [-4.05, 18.71]` | `2.19` | `10.67 [-0.23, 21.79]` | `3.83 [-12.05, 18.32]` | `0.2742` | `$0.293` |
| `qwen4-35b` | `8 (9)` | `1.54 [-8.28, 12.18]` | `-2.81` | `-11.83 [-21.89, -2.10]` | `-19.48 [-33.36, -5.44]` | `0.5156` | `$0.087` |

*\*Provider policy/safety interruption disclosure (initial eligibility probes vs. mid-run interrupts):* `Gemini 4 Hydrogen*` passed its initial `L2 7001` eligibility probe and completed all 16 official runs while incurring mid-run upstream `HTTP 403 content_policy_violation` interrupts reported transparently across all three denominators: **`1.04%` (`16 / 1,538` API-request turns = `1,522` completed turns + `16` retried HTTP 403 turns)** across its 16 completed runs (`2` on `L2 7002` + `14` on `L3 7030` before clean snapshot resume), **`3.70%` (`68 / 1,837` attempt-inclusive API-request turns)** when counting 4 archived mid-run HTTP 403 aborts (`L2 7009`, `L3 7007`, `L3 7009`, `L3 7027`) replaced cleanly on fresh rerun, AND a **`20%` (`4 / 20`) attempt abort rate**; all 6 other completed models had `0.00%` refusals (`0 / 9,233` completed turns). Distinct from Hydrogen's mid-run interrupts, four candidate models failed their **initial eligibility probe** (`rev 2` `L2 7001`) with 100% refusal loops or a deterministic probe abort prior to any clean completion and are reported as `Failed — provider policy/safety block`: `Claude Opus 5.5` (`75/75`, `100%` refusal), `Claude Haiku 5.5` (`75/75`, `100%` Anthropic ToS anti-reverse-engineering refusal; `32.3%` on `rev 1`), `Claude Fable 5.2` (`42/42`, `100%` Anthropic ToS refusal followed by turn-43 HTTP 403 1-hour account suspension; `40.2%` on `rev 1`), and `Gemini 4 Neon` (deterministic HTTP 403 `OTHER` probe abort after 55 turns). Native `D_recipe` and `P` scores are unbounded below (`<= 100`, permitting negative values when worse than baseline), while Epoch ECI normalized exports apply a single consistent post-aggregation clipping rule (`min(1, max(0, seed_clustered_mean)/100)`) and include seed-clustered bootstrap 95% CIs (`B = 10,000`) plus both seed-weighted and arithmetic per-run API costs. Complete commit provenance (`1fdd95a9`, `f001a79`, `8398d8c`, `4bf74ac`), exploratory `2×` shift-budget ablation results (`runs_rev2_ablation_2x_hours/`, `$19.47` ablation + `$0.77` probes = `$20.24`), and score-blind rerun logs are published in `results/RERUN_DISCLOSURE.md`.

### Historical `rev 1` Pilot Archive (`n = 2` Seeds — `PILOT ONLY`, Never Pooled with `rev 2`)

Earlier development pilot runs (`results/phase2/o010-shiftwork/ladder/runs/`) executed under **`Bioreactor rev 1`** (`a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91`) across `n = 2` seeds (`3001–3002` `L2 validation`, `7001–7002` `L3 sealed_leaderboard`). Under **Invariant 27** (`n_seeds < 3` and `rev 1` vs `rev 2` hash lock), those pilot runs are strictly archived and never pooled with the certified `rev 2` matrix above.

---

## 6. Current Status & Explicit Limitations

1. **Certified `rev 2` Sample Size (`S = 3` L1, `S = 4` L2, `S = 8` Balanced L3):** The 112-run `Bioreactor rev 2` release meets Invariant 27 (`n >= 3` seeds on all tiers, `n = 8` balanced sealed seeds on L3 plus `7001` L3 replicates, providing `8^8 ≈ 1.68e7` cluster resamples and `df_err = 42`). Because nonparametric seed-clustered bootstrap over `S = 3–4` seeds on L1/L2 has coarse discrete support (`S^S = 27` or `256` resamples), primary pairwise significance across all tiers uses the parametric two-way pooled-residual Student-t model (`score ~ model + (1 | seed)`) with Holm–Bonferroni adjustment (`p_holm < 0.05`).
2. **Certified `rev 2` Sealed Panels & `L1` Onboarding Tradeoff:** On `L2 {7001, 7002, 7004, 7009}` and `L3 {7001, 7004, 7007, 7009, 7014, 7016, 7027, 7030}` (with `4/20` candidates passing deterministic CPU pre-run screening across `7011–7030`), `100%` of `S1 (K=2,000)`, `30`-stream `S2`, `S6`, and anti-shortcut gates pass. On `L1 {7001, 7002, 7004}` (`10`-knob onboarding tier), removing the undisclosed `-60%` DSP tax aligned `L1` with `lab_order_l1.md`, passed `3/3` `1-knob` (`31.71%–34.75%`), `3/3` `30`-stream `S2` (`88.06–90.43`), `S6`, and `R5`; preserving `R5 [0.60, 0.80)` on `VAL_SEEDS` (`seed=3002: 0.7934 < 0.80`) leaves `7001` at `p_luck = 0.0250` (`+991` RNG) and tier-mean Design Surprise at `13.96%` (`<= 18%` per-seed passes `3/3`, above the `12%` tier-mean target).
3. **Human Baseline Pending:** Empirical human expert baselines (preregistered RE-Bench-style empirical `L3` pilot with `n = 3–5` industrial MSAT engineers on sealed `L3` seeds logging score vs. real active hours at `2/4/8/12 h`, zero pre-anchored target scores, per [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](HUMAN-TIME-HORIZON-PROTOCOL.md)) have not yet been executed; no human baseline or time-horizon claims are published until empirical human runs complete.
4. **Single-World Release Scope:** `LDB v1` evaluates a single physical domain (`Bioreactor rev 2`, `L1–L3`). Cross-domain generalization requires future `LDB` worlds built on the same world-agnostic `workcell/` engine.
5. **Cliff Variance & Top-Tier Overlap on `L3`:** Over 8 balanced sealed seeds, `L3` `D_recipe` is now statistically resolved (`ICC(2,k) = 0.894 [0.72, 0.98]`, `F = 9.49`, `p = 1.37e-06`, **`8/21` Holm-significant pairs**), with Astra (`62.3`) and Terra (`53.9`) each Holm-significantly outperforming Hydrogen* (`14.8`, `p_holm = 0.0017 / 0.0136`), DeepSeek (`7.1`), and Qwen4 (`1.5`). However, binary commercial purity cliffs (`HCP <= 1,500 ppm`, `HMW <= 5.0%`) still leave top-tier pairwise `D_recipe` gaps (`Astra vs Terra`, `Astra vs Sol`, `Terra vs Sol`) overlapping under Holm correction. OOD forecasting `P` remains highly reliable across all three tiers (`ICC(2,k) = 0.914–0.939`, `10/21` Holm-significant pairs per tier; L3 replicate `ICC(1,1) = 0.724`; `Astra vs Terra` on L3 `P` shows paired bootstrap 95% CI `[+23.2, +33.7]` and `p_holm = 0.0770` due to Hydrogen*'s missing-script `-100` outlier inflating pooled `s_e = 20.04`). Official `L3` comparisons therefore report `D_recipe`, `P`, and `batch_rejection_prob` jointly.
