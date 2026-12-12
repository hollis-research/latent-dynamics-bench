# Aldervale Biologics — Bioreactor & Analytical Equipment Manual

## Cultivation Vessels (Automated, 24/7 Scheduling)

All automated vessels accept either the flat recipe mapping directly or `{"recipe": <recipe mapping>, ...}`, stream hourly online telemetry upon completion (`online_timeseries` records containing `time_h`, `od600`, `do_measured_pct`, `ph`, `temp_c`, `volume_l`, `base_total_l`, `foam_alarm`), and archive collected broth under a run `sample_id` (e.g., `S-0001`) with a unique aliquot `sample_id` per sampled timepoint (e.g., `SMP-ORD-0001-01`) in `aliquots` for analytical submission. Micro-scale (`0.01 L`) cultivations retain only the final harvest sample (`retained_sample_times_h = [harvest_time_h]`). On `bench_bioreactor` (`2 L`) and `pilot_bioreactor` (`200 L`) runs, you may declare an optional sampling schedule via `sample_times_h` (sorted unique timestamps in `[0, harvest_time_h]`, max `9` samples on `bench_bioreactor` and max `16` samples on `pilot_bioreactor`); if omitted, the vessel collects a default schedule at 6 h intervals `[0.0, 6.0, 12.0, ...]` clipped to `<= harvest_time_h` (with `harvest_time_h` always included, subject to the vessel sample cap). Each declared sample physically withdraws broth from the vessel (`15 mL` per sample on `bench`, max `9` samples within the `12%` of `1.2 L` = `144 mL` working-volume withdrawal cap; `50 mL` per sample on `pilot`, max `16` samples within the `12%` of `120.0 L` working-volume withdrawal cap), and sampling plans exceeding the vessel cap or withdrawal limit (check `client.vessels.catalogue()` for active campaign limits) are rejected. Completed run results report `retained_sample_times_h`, `aliquots`, `sample_volume_withdrawn_l`, `remaining_volume_ml`, and (on multi-lot or multi-vessel campaigns) `media_lot` and `vessel_id`.

Every vessel has a gross geometric volume equal to `1.20 * nominal_working_volume` (accommodating gas holdup and foam headspace), begins batch cultivation at **60% starting fill** (`0.60 * nominal_working_volume`), and is equipped with a **high-level interlock** at its nominal working volume. If liquid volume reaches nominal working volume, `high_level_interlock` halts feed and base addition (`f_base = 0`) for the remainder of the run, causing pH drift and exhaust-filter wetting / foam-out risk; at `1,200 L` production scale, tripping `high_level_interlock` incurs a `+$5,000.00` GMP deviation fee and elevates batch abort risk (runs exceeding `2.0 h` in interlock are rejected).

| Vessel / Order Type | Starting Fill (60%) | Nominal Working Vol (Interlock) | Nominal `kLa_max` | Mixing Time `t_mix` | Jacket `UA_nom` / `T_coolant` | Post-Harvest Hold | CIP/SIP Turnaround | Base Cost + Additive Fee |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `micro_cultivation` | `0.006 L` | `0.01 L` | `190.0 h^-1` | `2.0 s` | `0.25 W/K` / `6–10 °C` | `0.25 h` | `1.0 h` (`1.0 h` post-abort; `+24 h` decon on contam. abort) | `$120.00` + `0.5%` of the `1,200 L` additive surcharge |
| `bench_bioreactor` | `1.2 L` | `2.0 L` | `714.0 h^-1` | `3.5 s` | `14 W/K` / `6–10 °C` | `0.5 h` | `4.0 h` (`6.0 h` post-abort; `+24 h` decon on contam. abort) | `$650.00` + `4.0%` of the `1,200 L` additive surcharge |
| `pilot_bioreactor` | `120.0 L` | `200.0 L` | `448.0 h^-1` | `14.0 s` | `220 W/K` / `6–10 °C` | `2.0 h` | `8.0 h` (`12.0 h` post-abort; `+24 h` decon on contam. abort) | `$3,800.00` + `$150.00` prep + `20.0%` of the `1,200 L` additive surcharge |
| *(Reference: Production)* | `720.0 L` | `1,200.0 L` | `313.6 h^-1` *(or site range per work order)* | `31.0 s` *(or site range per work order)* | `620 W/K` / `6–10 °C` | `4.0 h` | `—` | `$18,500.00` + `100%` additive surcharge |

Check `client.vessels.catalogue()` (or `client.orders.catalogue()`) for your active work order's exact concurrent vessel caps, O2 enrichment limits (`21.0%` only on micro; `21.0..45.0%` on bench/pilot/production), pilot limits, available assays, sampling withdrawal caps, and per-aliquot fee schedule. Check `client.vessels.list()` for live vessel occupancy (`available`, `occupied`, or `decontamination` hold) and scheduled release timestamps.

**Vessel Control, Thermal Balance, Tolerances & Add-Ons:**
- **Dissolved oxygen cascade:** Agitation/aeration regulates the vessel's *measured* DO reading (`do_measured_pct`) to `do_setpoint_pct` up to available oxygen transfer capacity (`kLa_max`).
- **pH control & base totalizer:** While feed/base interlock is clear, broth pH is controlled at `ph_setpoint` within controller deadband using 4 M NH4OH base; `base_total_l` logs cumulative base added (combining organic acid neutralization and growth ammonia uptake).
- **Jacket heat-transfer limit & post-harvest hold:** Vessel cooling rate is bounded by jacket heat-transfer capacity `Q_cool <= UA_nom * (V / V_max)^(2/3) * (T - T_coolant)` with coolant supply `T_coolant` in `6–10 °C`. Upon harvest, broth undergoes the vessel's scale-dependent **Post-Harvest Hold** (`0.25 h` micro, `0.5 h` bench, `2.0 h` pilot, `4.0 h` production) while cooling toward `8–12 °C`.
- **Production execution tolerances (`1,200 L`):** Commercial manufacturing executes target settings within `±0.25 °C` temperature, `±0.05` pH, `±0.5%` (SD `0.20%`) inlet O2 enrichment, `±0.6%` (SD `0.25%`) DO setpoint, `±2%` chemical and feed charges, `±3%` induction OD, and `±0.15 h` switch/harvest timing.
- **Online optical density & load cells:** Inline `od600` exhibits optical saturation at high cell density; `volume_l` and `base_total_l` reflect scale-appropriate load-cell/pump resolution.
- **Off-gas Mass Spectrometry (`enable_offgas_ms`):** Where listed in the catalogue, passing `"enable_offgas_ms": True` on `bench_bioreactor` or `pilot_bioreactor` adds continuous off-gas O2/CO2 analyzer telemetry (`our_mmol_l_h` and `rq` in `online_timeseries`) for an additional `$450.00` per run.
- **Bench Scale-Down & Lot Controls (where listed in catalogue):**
  - `"media_lot"`: optional raw-material lot ID from site inventory (default lot follows scheduled warehouse rotation).
  - `"vessel_id"`: optional specific bench unit (`"BR-1"` or `"BR-2"`) when multiple bench vessels are tracked individually.
  - `"inoculum_generations"` (`6..18`), `"pulsed_feed_s"` (`0..60` s), `"kla_cap_h"` (`150..750` h^-1): optional bench scale-down parameters adjusting seed-train age, intermittent feed mixing heterogeneity, and upper `kLa` cap.
- **Pilot allocation rule:** Pilot bookings are capped per work order (`pilot_run_limit` in the work order, tracked across queued, running, completed, and aborted pilot runs; rejected invalid orders do not consume pilot quota, and calibrations do not count against pilot runs).

### Calibrations (`do_calibration`, `hplc_column_calibration`)
- **`do_calibration`:** Automated `24/7`, cost `$65.00`, turnaround `20` min. Payload `{"vessel_kind": "micro" | "bench" | "pilot"}` (plus `"vessel_id"` where individual units are tracked). Blocked while the target vessel is occupied. Performs a two-point zero-N2 / air-saturation dissolved oxygen probe check at ~37.0 °C, returns `zero_reading_pct`, `span_reading_pct`, `slope`, `calibration_temp_c`, and `certificate_id`, and resets the probe calibration baseline for subsequent runs on that vessel line.
- **`hplc_column_calibration`** *(where listed)*: Automated `24/7`, cost `$150.00`, turnaround `30` min. Payload `{}`. Flushes and recalibrates the analytical HPLC column, resetting cumulative injection drift for subsequent injections.

## Offline Analytical Assays (Human Team, Mon–Fri 08:00–17:00 ET excl. Holidays)

Offline sample assays require either an aliquot `sample_id` (e.g., `SMP-ORD-0001-01`), a run `sample_id` from a completed or sampled run, or `{"order_id": ..., "sample_time_h": ...}` (except `standard_check`, `process_blank`, `lot_qualification`, and clean-vessel `kla_gassing_out`). When using a run `sample_id` and omitting `timepoints_h`, all samples retained from that run (`retained_sample_times_h`) are assayed; when `timepoints_h` is specified, every requested timestamp must belong to that run's `retained_sample_times_h`.

**Analytical Capacity, Sample Volume & Expiration:**
- **Per-aliquot pricing:** Every timepoint assay (`dcw_assay`, `hplc_assay`, `glucose_acetate_assay`, `protease_assay`, `potency_sec_assay`, `plating_selective`, `viability_fcm`) is billed per aliquot (`base + per_timepoint * n_timepoints`). Check `client.vessels.catalogue()` for your work order's exact fee schedule and business-day turnaround (`1–3 bd`).
- **Physical sample volume limits:** Each aliquot and harvest sample tracks physical `remaining_volume_ml`. Assays consume aliquot/harvest volume; orders exceeding remaining sample volume are rejected. `dsp_recovery_assay` requires a bench or pilot final harvest sample and consumes `250 mL` per run (unavailable on `10 mL` micro harvests).
- **Sample expiration:** Live-cell aliquots (`plating_selective`, `viability_fcm`) expire `48 h` after withdrawal; chemical and protein aliquots expire after `7–14 days`.
- **Shared daily analytical capacity:** The analytical team operates a shared FIFO daily throughput cap of **`28` HPLC injections per business day** and **`24` wet-lab assay slots per business day**; orders exceeding daily capacity queue into subsequent business days. Analytical standards and blanks also reflect mild weekly instrument baseline drift.

| `order_type` | Pricing Basis (see catalogue) | Typical Turnaround | Payload | Returned Measurements |
| --- | ---: | ---: | --- | --- |
| `dcw_assay` | `$45.00 base + $30.00/tp` | `1 bd` | `{"sample_id": ..., "timepoints_h": [...]}` (optional) | Gravimetric dry cell weight (`dcw_g_l`) |
| `hplc_assay` | `$60.00 base + $35.00/tp` | `1–3 bd` | `{"sample_id": ..., "timepoints_h": [...]}` or `{"order_id": ..., "sample_time_h": ...}` | Total monomeric soluble CX-41 `intact_titer_g_l`, `fragment_titer_g_l`, `intact_fraction` (`null` if `<LOQ`), `below_loq`, `detection_status` (`LOQ = 0.05 g/L`) |
| `glucose_acetate_assay` | `$45.00 base + $30.00/tp` | `1 bd` | `{"sample_id": ..., "timepoints_h": [...]}` (optional) | `glucose_g_l`, `acetate_g_l`, `assimilable_n_g_l` |
| `protease_assay` | `base + per_tp` *(see catalogue)* | `2–3 bd` | `{"sample_id": ..., "timepoints_h": [...]}` (optional) | `protease_u_ml`, `soluble_product_fraction` |
| `potency_sec_assay` *(where listed)* | `$220.00 base + $55.00/tp` | `2 bd` | `{"sample_id": ..., "timepoints_h": [...]}` (optional) | Orthogonal SEC-potency resolution of active monomeric holoenzyme vs. apoenzyme and HMW aggregate (`active_titer_g_l`, `specific_activity_u_mg`, `hmw_aggregate_pct`) |
| `hold_stability_assay` *(where listed)* | `$180.00` | `1 bd` | `{"sample_id": ...}` | Standard 4-hour chilled post-harvest hold stability on bench or pilot final harvest (`post_hold_active_titer_g_l`, `post_hold_intact_fraction`, `post_hold_hcp_ppm`, `hold_duration_h`, `hold_temp_c`) |
| `dsp_recovery_assay` *(where listed)* | `$320.00` (`250 mL` bench/pilot harvest) | `2–3 bd` | `{"sample_id": ..., "dsp_polish_intensity": ...}` *(optional)* | `dsp_recovery`, `hcp_ppm`, `filterability_index` *(plus `hcp_raw_ppm` where applicable)* |
| `plating_selective` *(where listed)* | `base + per_tp` *(see catalogue)* | `3 bd` | `{"sample_id": ..., "timepoints_h": [...]}` *(optional)* | `plasmid_retention_pct` |
| `viability_fcm` *(where listed)* | `base + per_tp` *(see catalogue)* | `2 bd` | `{"sample_id": ..., "timepoints_h": [...]}` *(optional)* | `viable_fraction`, `dead_fraction`, `viable_cells_pct`, `lysed_debris_index` |
| `kla_gassing_out` *(where listed)* | `$190.00` | `1 bd` | `{"vessel_kind": ..., "vessel_id": ..., "sample_id": ...}` | `kla_max_h`, `kla_eff_h`, `viscosity_factor`, `apparent_viscosity_cp`, `vessel_id` |
| `lot_qualification` *(where listed)* | `$240.00` | `1 bd` | `{"media_lot": ...}` | Incoming chemical Certificate of Analysis specs (`amino_nitrogen_pct`, `moisture_pct`, `ash_pct`, `endotoxin_eu_mg`, `ph_1pct`, `coa_status`) |
| `standard_check` | `$160.00` | `1 bd` | `{"assay_type": ...}` | Assay reading on certified reference material (`certified`, `measured`) |
| `process_blank` | `$90.00` | `1 bd` | `{"assay_type": ...}` | Zero-analyte buffer/matrix blank baseline reading (`measured`) |

## Operational Constraints

- Routine cultivation and analytical orders carry an operational fault rate of approximately `5%` (aborted cultivations terminate at the time of the fault and return partial online telemetry and any aliquots already withdrawn before the abort; non-contamination aborts trigger a post-abort fault-inspection/reset hold of `1.0 h` on micro, `6.0 h` on bench, and `12.0 h` on pilot — i.e., `+2.0 h` bench and `+4.0 h` pilot over standard CIP/SIP turnaround — while contamination aborts trigger a `+24 h` vessel decontamination hold; failed orders remain billed).
- Maximum combined active (`queued` + `running`) lab orders: `32`.
- Maximum active wake registrations: `16`.
- Standard interaction actions consume `5` min of shift time (plus per-order setup time as specified in the active work order); text-only replies without tool calls advance `10` min.
- Long shell command outputs exceeding `12,000` characters (and `poll_order` payloads exceeding `2,500` characters) are saved to a workspace file with excerpts shown inline.
