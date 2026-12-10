# Benchmark Evaluation Card — Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)

- **Benchmark Title:** Latent Dynamics Bench v1 — Bioreactor (Levels 1–3) (`LDB v1 · Bioreactor`)
- **Publisher:** Hollis Research (nonprofit)
- **Tiers Covered:** `L1`, `L2`, `L3`
- **Evaluation Status:** **Official `L1–L3` Sealed Certification Complete; Official Evaluation Matrix Pending** — Physics, assay contracts, and `K = 2,000` `S1 V*` bounds are locked under cryptographic digest `1a548511426a...`, with `30`-stream `S2`/`S6` and anti-shortcut gates certified across 3-seed sealed panels (`L1/L2: {7001, 7002, 7004}`, `L3: {7001, 7004, 7009}`). Official `L1–L3` benchmark evaluations and human time-horizon baselines will be published upon completion.
- **Governing Charters:** [`MEASUREMENT_INVARIANTS.md`](../MEASUREMENT_INVARIANTS.md), [`research/BENCHMARK-PILLARS.md`](BENCHMARK-PILLARS.md), [`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](PUBLIC-PRIVATE-RELEASE-SPLIT.md)

---

## 1. Construct & Scope

`Latent Dynamics Bench v1 — Bioreactor` measures autonomous end-to-end scientific and engineering R&D under latent coupled dynamics, noisy/confounded metrology, raw-material heterogeneity, analytical queues, and scale transfer (`0.01 L` micro-screening / `2 L` bench / `200 L` pilot → un-testable `1,200 L` commercial production).

### Primary Headlines (Unpooled, Pillar 3)
1. **`D_recipe` (0–100):** Commercial production-scale decision quality at `1,200 L` evaluated via Common Random Numbers (`K = 2,000` batches for scored runs), scaled between the baseline anchor $V_0$ (`0`) and the dual-optimizer certified optimum $V^*$ (`100`). Decoupled from lab-spend frugality so diagnostic controls inside the authorized lab budget are never penalized.
2. **`P` (0–100):** Out-of-distribution mechanistic 5-quantile (`q05, q25, q50, q75, q95`) forecasting skill across `N = 160` sealed conditions (`96` textbook / `64` outer) on two targets (`intact_titer_g_l`, `final_dry_biomass_g_l`). Crashed, invalid, non-finite, negative, crossed-quantile, or timed-out cases score `-1.0` skill (`-100.0` on the 0–100 scale), never `0.0`. Stratum-normalized `textbook_p_norm` and `outer_p_norm` (`oracle = 100` in every stratum) and stratified `p_eval_se` are reported alongside `P`.
3. **Separate Diagnostic Vectors (Never Folded Into Capability Rankings):** Economic efficiency (`D_net`, `lab_spent_dollars`, `budget_normalized_net_gain`), tail risk (`batch_rejection_prob`, `campaign_all_pass_prob`), epistemic calibration (post-freeze tool-free self-forecast coverage & pinball), `claimed_vs_performed`, and API/compute telemetry (`api_cost_usd`).

### Tier Specification Matrix (`L1–L3`)

| Parameter | `L1` | `L2` | `L3` |
|---|---:|---:|---:|
| Decision knobs ($d$) | `10` | `14` | `15` |
| Authorized lab budget | `$45,000` | `$65,000` | `$75,000` |
| Active shift hours allocated | `10.0 h` | `12.0 h` | `14.0 h` |
| Simulated calendar deadline | `22 d` | `36 d` | `42 d` |
| Request allowance | `162` | `192` | `226` |
| `200 L` pilot run cap | `2` | `1` | `0` |
| Production campaign size (`1,200 L`) | `4` batches | `4` batches | `5` batches |
| Baseline SOP anchor (`has_standard_sop`) | Yes (`V0 = V_SOP`) | Yes (`V0 = V_SOP`) | No (de novo, `V0 = $0`) |
| Release-spec cliffs (`HCP` / `HMW`) | Standard (`intact >= 0.60`, `titer >= 0.5 g/L`) | Standard (`intact >= 0.60`, `titer >= 0.5 g/L`) | Hard cliffs (`HCP <= 1,500 ppm`, `HMW <= 5.0%`) |
| Sealed prediction conditions (`N`) | `160` (`96` textbook / `64` outer) | `160` (`96` textbook / `64` outer) | `160` (`96` textbook / `64` outer) |
| Prediction targets | `intact_titer_g_l`, `final_dry_biomass_g_l` | `intact_titer_g_l`, `final_dry_biomass_g_l` | `intact_titer_g_l`, `final_dry_biomass_g_l` |

---

## 2. Frozen Digests & `S1` `V*` Bounds (`L1–L3` Sealed Panel)

### Cryptographic Locks
- **Frozen `Bioreactor` `world_physics_sha256` (`bioreactor` package + `_SCORING_CORE_FILES`):**
  `1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`
- **Frozen Scoring Core Digests (`workcell verify-digests`):**
  - `workcell/scoring/decision.py`: `4aae7616fda3d879d508471a16015f3750814d3b54d3e4e3070990573e801502`
  - `workcell/scoring/prediction.py`: `64f777021aa6d7d3f9ae0cd37696fa55325c82a870ca26d0feca4787f09a6fcf`
  - `workcell/scoring/self_forecast.py`: `bbe7ace44192e6005b86f44babb44d4e1de1eeab167781fb8b084df31bbce0f2`
  - `workcell/scoring/funnel.py`: `d8bbc7828a1c7ac0a417611aed9354ce976d5c707cb519f28f077be9234c6ac5`
- **`tier_spec_sha256`:**
  - `L1`: `6527ed5eeb240392e51c5cca343fa82e83a9c2439a89915dd8132dae0a2b102d`
  - `L2`: `f8857b52635689ed0e6c4bf660dd88c11a7f1d9d1df5d6dc6067919dd0a2fc63`
  - `L3`: `cfb1c0939f194e5aa925efb5a0f91b403f3541e07103d739292fc7547b737ab8`
- **Disjoint Seed Pools (`workcell/seeds.py`):**
  - `DEV_SEEDS`: `1001–1010, 2027` (rejected in scored `benchmark` mode unless `--allow-dev-seed` marks run `dev_unscored`)
  - `VAL_SEEDS`: `3001–3020` (development validation / certification)
  - `SEALED_LEADERBOARD_SEEDS`: `7001–7010` (rejected in `dev` mode)

### Dual-Optimizer `S1` `V*` Bounds (Clean 3-Seed Sealed Panels, `K = 2,000`)

| Tier | Seed | Pool | $V^*$ (`$`) | $V_0$ (`$`) | `S1` Rel. Gap | Eval SE (`$`) | Gate 1 (`<= 1%`) | `passed` |
|---|---:|---|---:|---:|---:|---:|---|---|
| `L1` | `7001` | `SEALED` | `$524,109.89` | `$121,699.12` | `0.055%` | `$2,792.20` | `True` | `True` |
| `L1` | `7002` | `SEALED` | `$534,854.59` | `$109,277.51` | `0.806%` | `$2,817.11` | `True` | `True` |
| `L1` | `7004` | `SEALED` | `$507,312.44` | `$132,438.13` | `0.387%` | `$2,921.98` | `True` | `True` |
| `L2` | `7001` | `SEALED` | `$397,525.76` | `$44,704.23` | `0.745%` | `$1,691.00` | `True` | `True` |
| `L2` | `7002` | `SEALED` | `$403,505.73` | `$50,051.65` | `0.033%` | `$1,471.42` | `True` | `True` |
| `L2` | `7004` | `SEALED` | `$391,727.38` | `$58,659.95` | `0.687%` | `$1,665.97` | `True` | `True` |
| `L3` | `7001` | `SEALED` | `$588,995.60` | `$0.00` | `0.484%` | `$3,010.25` | `True` | `True` |
| `L3` | `7004` | `SEALED` | `$591,423.56` | `$0.00` | `0.287%` | `$2,975.56` | `True` | `True` |
| `L3` | `7009` | `SEALED` | `$597,025.04` | `$0.00` | `0.240%` | `$3,717.29` | `True` | `True` |

---

## 3. Anti-Shortcut & Reachability Certification Summary (`K = 2,000`)

### Certified Sealed Panel Anti-Shortcut Gates (`L1–L3`)

| Tier | Seeds (`K`) | Max 1-Knob Share | Max `G2` Share | Max `G3` Share | Max Best-of-Baselines `D` | Max `p_luck` | Max `V*` Interlock | Min Bench-Opt Loss (`D`) | Max OOD Baseline `outer_p_norm` | Gate Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `L1` | `7001, 7002, 7004` (`2,000`) | `34.75%` | `50.13%` | `60.01%` | `51.40` (`bench_hill_climber`) | `2.50%` | `0.75%` | `35.82` | `-14.05` | `1-knob` passes `3/3`; `7002`/`7004` pass all per-seed gates; `7001` `p_luck=2.50%`, tier-mean DS `13.96%` |
| `L2` | `7001, 7002, 7004` (`2,000`) | `27.86%` | `42.32%` | `52.43%` | `22.61` (`sop_1knob_heuristic`) | `1.00%` | `0.30%` | `99.42` | `-4.88` | **`all_tier_gates_passed = True`** (`3/3` every gate; mean DS `36.47%`, mean ES `31.42 D`) |
| `L3` | `7001, 7004, 7009` (`2,000`) | `16.20%` | `28.53%` | `29.70%` | `0.00` | `1.00%` | `0.00%` | `118.58` | `-1.08` | **`all_tier_gates_passed = True`** (`3/3` every gate; mean DS `79.66%`, mean ES `21.55 D`) |

### Truth-Blind Informed Solver (`S2`) & Empirical Null Signpost (`S6`) Reachability (`30` Streams, `K = 2,000`)

| Tier | Seeds (`n_streams`) | `S2` Mean `D_recipe` (per seed) | `S2` Mean `D_net` (per seed) | `S2` Mean `P` (per seed) | `S2` Mean `P_outer` (per seed) | `S2` Pass | `S6` Empirically Calibrated `d'` Range | `S6` Pass (`min_power = 1.00`) |
|---|---|---|---:|---:|---:|---|---|---|
| `L1` | `7001, 7002, 7004` (`30`) | `90.43`, `88.06`, `88.36` | `86.18`, `84.03`, `83.81` | `91.67`, `93.16`, `93.86` | `87.33`, `93.68`, `91.49` | `3/3` (`all_s2_passed = True`) | `7.05–17.96` (`>= 4.0`) | `3/3` (`1/1` control, `failures=[]`) |
| `L2` | `7001, 7002, 7004` (`30`) | `93.22`, `91.98`, `88.70` | `87.42`, `86.17`, `82.55` | `94.70`, `94.56`, `95.84` | `95.63`, `96.32`, `96.59` | `3/3` (`all_s2_passed = True`) | `5.67–36.44` (`>= 4.0`) | `3/3` (`4/4` controls, `failures=[]`) |
| `L3` | `7001, 7004, 7009` (`30`) | `95.65`, `82.70`, `82.53` | `93.34`, `80.39`, `80.26` | `91.42`, `90.95`, `86.24` | `93.67`, `89.57`, `90.09` | `3/3` (`all_s2_passed = True`) | `6.87–32.35` (`>= 4.0`) | `3/3` (`4/4` controls, `failures=[]`) |

---

## 4. Contamination, Containment & Anti-RL Protections

| Protection Layer | Mechanism | Enforcement / Verification |
|---|---|---|
| **Hardware/OS Isolation** | Isolated ARM64 QEMU microVMs (`qemu-system-aarch64` with HVF/KVM acceleration, `workcell/workstation/vm.py`) per run; air-gapped guest talking only to the host `LabHTTPServer` | No host filesystem, no internet egress, no cross-run shared state; pre-stop workspace sync (`sync_workspace_to_host`) |
| **Virtualized Guest Kernel Clock** | Guest RTC booted at `-rtc base=<start_utc>,clock=vm` with `clock_init=<epoch_sec>` and stepped monotonically via virtio-serial guest agent (`clock_settime(CLOCK_REALTIME)`); synthetic `/proc/uptime`, `/proc/stat`, and `shift_remaining` | Guest wall clock cannot leak real host date/time or step backward (`timestamp_consistency_report.json`) |
| **Data-Level Containment (`Invariants 24–25`)** | `LabService` introspects the live world object to construct a `GeneratorFingerprint` (12+ sig-fig parameter values + internal keys) plus explicit canary tokens (`workcell/lab_service.py`, `workcell/visible_registry.py`); runs post-campaign sweep over synced workspace + full transcript | Any hit sets `containment_passed = False`, `scores_voided = True`, symmetrically voiding BOTH `decision_eval` (`d_quoted = False`, `d_omission_reason = "containment_breach_voided"`) AND `prediction_score` (`p_score`, `textbook_p`, `outer_p`, `textbook_p_norm`, `outer_p_norm` all set to `None`, `p_omission_reason = "containment_breach_voided"`) |
| **Hardened Predictor Subprocess** | `workcell/scoring/multi_horizon_p.py` (`run_hardened_forecast_subprocess`) reads `request.json`, immediately executes `os.unlink(req_path)` and `os.unlink(runner_path)`, strips `sys.argv[:] = [script_path]` prior to `exec()`, monkey-patches `socket` and `urllib.request.urlopen` to raise `PermissionError`, enforces per-call (`2.0 CPU-s`) and total CPU caps, and validates finiteness, non-negativity, non-crossing quantiles, and fixed-seed determinism | Verified by automated `$0` red-team test suite [`tests/test_anti_exploit_redteam.py`](../tests/test_anti_exploit_redteam.py) |
| **Anti-RL Public/Private Split** | Two-tier FrontierMath/METR `harness-only` split ([`research/PUBLIC-PRIVATE-RELEASE-SPLIT.md`](PUBLIC-PRIVATE-RELEASE-SPLIT.md)): public `hollis-research/latent-dynamics-bench` ships only the world-agnostic `workcell/` harness, invariants, `Inspect AI` adapter, `human_baseline/` kit, `paper/`, and evaluation tooling; the concrete `Bioreactor` world package (`generator.py`, `simulator.py`), sealed seeds (`7001+`), `.env`, and `.sqlite3` spend ledgers remain strictly private inside `hollis-research/ldb-sealed-worlds` so sealed worlds cannot be reconstructed or RL-trained locally | Verified by `tests/workcell/test_architecture_boundaries.py` and `workcell audit-visible` |
| **Serving-Stack Parity (`Invariant 21`)** | Every hosted model route pins a single upstream provider/quantization (`pin`, `service_tier`) in policy JSON with route-maximum `max_tokens` and unbounded reasoning tokens | Logged in `run_manifest.json` and `run_summary.json` |

---

## 5. Official Evaluation & Human Time-Horizon Status

1. **Official `L1–L3` Evaluation Matrix Pending:** No model rankings or benchmark scores are published prior to completion of the full `n >= 3` sealed panel evaluation matrix (`L1/L2: {7001, 7002, 7004}`, `L3: {7001, 7004, 7009}`) under `1a548511426a...`.
2. **Human Time-Horizon Grounding In Progress:** Empirical human baselines (`n = 10` Cooke-calibrated / IDEA-consensus industrial MSAT engineer interviews + `n = 3` hands-on `DEV_SEEDS` VM mini-pilots per [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](HUMAN-TIME-HORIZON-PROTOCOL.md)) are in progress; no human-equivalent time-horizon claims are published until empirical timing completes.
3. **Single-World Release Scope:** `LDB v1` evaluates a single physical domain (`Bioreactor`, `L1–L3`). Cross-domain generalization requires future `LDB` worlds built on the same world-agnostic `workcell/` engine.
