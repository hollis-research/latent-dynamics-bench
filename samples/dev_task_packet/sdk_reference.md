# Aldervale Biologics Python SDK (`aldervale`) Reference

Inside your workstation environment, `import aldervale` provides the HTTP client wired to `EQUIPMENT_ENDPOINT`:

```python
import aldervale

with aldervale.connect() as client:
    vessels = client.vessels.list()
    cat = client.vessels.catalogue()
    rec = client.orders.place(
        "micro_cultivation",
        {
            "recipe": {
                "mu_set_h": 0.21,
                "induction_od": 24.0,
                "temperature_c": 34.5,
                "ph_setpoint": 6.9,
                "do_setpoint_pct": 25.0,
                "harvest_time_h": 28.0,
                "an200_g_l": 0.0,
                "ppg2000_ppm": 15.0,
                "o2_enrichment_pct": 21.0,
                "glycerol_g_l": 0.0,
            }
        },
        idempotency_key="micro-demo-001",
    )
    orders = client.orders.list()
    result = client.orders.result(rec["order_id"])
```

> Note: Check `client.vessels.catalogue()` for the exact recipe keys, optional scale-down/add-on parameters, assay turnarounds, and per-aliquot fee schedule active on your work order.

## Available Client Namespaces & Methods

- **Connection:**
  - `aldervale.connect(endpoint=None, *, timeout=30.0) -> EquipmentClient` (reads `EQUIPMENT_ENDPOINT` if `endpoint` is omitted).
  - `aldervale.EquipmentClient(endpoint, *, timeout=30.0)` with `.endpoint`, `.health()`, `.close()`, and context-manager support; raises `aldervale.EquipmentError` on validation/HTTP errors.
- **`client.vessels`:**
  - `list()` — live vessel availability and occupancy records (showing each vessel's `vessel_kind`, `vessel_id`, `status` (`"available"`, `"occupied"`, or `"decontamination"`), active `order_id`, and `busy_until_iso` / release timestamp).
  - `catalogue()` — full equipment & assay catalogue dictionary for the active work order.
- **`client.orders`:**
  - `place(order_type, payload=None, *, idempotency_key=None, **kwargs)` — validates & submits an order, returning `{"order_id", "order_type", "payload", "placed_at_iso", "placed_day", "ready_at_iso", "cost_dollars", "status", "failure_reason"}`.
  - `list(*, status=None)` — lists submitted orders (`status` is keyword-only).
  - `get(order_id)` — fetches order header record.
  - `result(order_id)` — fetches full result payload (`{"order_id", "status", "ready_at_iso", "data", "error"}`) once time reaches `ready_at_iso`.
  - `catalogue()` — alias for equipment catalogue.
- **`client.schedule`:**
  - `now()` — current laboratory clock & shift state.
  - `wake_on(event="order_complete", *, target_id=None, order_id=None)` — registers a lab-service event wake hook (`target_id` / `order_id` are keyword-only).
  - `wake_at(site_time)` — registers a scheduled clock wake target (`site_time` ISO string).
  - `hooks()` / `cancel_hook(hook_id)` — lists or cancels active wake registrations.
- **`client.ledger`:**
  - `statement()` — full project money, shift-hours, compute, and turn budget statement.
  - `balance_dollars()` — remaining laboratory budget in USD.
- **`client.submissions`:**
  - `validate_plan(plan)` / `submit_plan(plan)` — validates or stages a production recipe on the laboratory HTTP service (use the `submit_decision` session tool to submit the official campaign recipe).
  - `validate_predictions(predictions)` / `submit_predictions(predictions)` — validates or stages quantile predictions on the laboratory HTTP service (use the `submit_predictor` session tool to submit the official `predict(condition)` script).
  - `status()` — returns current HTTP service staging status (`{"has_plan", "plan", "has_predictions", "site_time_iso"}`).

## Batch Ordering via Session Tool

The `place_order` session tool supports both single-order calls and multi-order batching in a single action:
- Single order: `place_order(order_type="micro_cultivation", payload={...}, idempotency_key="...")`
- Batch orders: `place_order(orders=[{"order_type": ..., "payload": ..., "idempotency_key": ...}, ...])` — validates and submits all listed orders in one request (applying per-order setup time for each accepted order and a single action time charge for the reply).

## Order Result `data` Shapes

- **Cultivation orders** (`micro_cultivation`, `bench_bioreactor`, `pilot_bioreactor`): `{"sample_id", "aliquots", "vessel_kind", "volume_l", "completed_at_iso", "retained_sample_times_h", "sample_volume_withdrawn_l", "remaining_volume_ml", "online_timeseries"}` (plus `"media_lot"` and `"vessel_id"` where applicable; aborted runs return at the fault timestamp with `"failed_at_iso"`, `"failure_time_h"`, partial `"online_timeseries"`, and any `"aliquots"` already withdrawn), where `aliquots` is a list of `{"sample_id", "time_h", "remaining_volume_ml"}` records and each hourly `online_timeseries` record has keys `time_h`, `od600`, `do_measured_pct`, `ph`, `temp_c`, `volume_l`, `base_total_l`, and `foam_alarm` (plus `our_mmol_l_h` and `rq` when `"enable_offgas_ms": True` is ordered on bench/pilot). Optional parameters on `bench_bioreactor` / `pilot_bioreactor`: `sample_times_h`, `media_lot`, `enable_offgas_ms`, plus bench scale-down controls (`vessel_id`, `inoculum_generations`, `pulsed_feed_s`, `kla_cap_h`) where supported by the catalogue.
- **Calibrations** (`do_calibration`, `hplc_column_calibration`):
  - `do_calibration`: `{"vessel_kind", "zero_reading_pct", "span_reading_pct", "slope", "calibration_temp_c", "certificate_id", "status", "calibrated_at_iso"}` (plus `"vessel_id"` where applicable).
  - `hplc_column_calibration`: `{"status", "prior_injections", "calibrated_at_iso"}`.
- **Timepoint sample assays** (`dcw_assay`, `hplc_assay`, `glucose_acetate_assay`, `protease_assay`, `potency_sec_assay`, `plating_selective`, `viability_fcm`): pass either an aliquot `sample_id`, a run `sample_id` (with optional `timepoints_h`), or `{"order_id": ..., "sample_time_h": ...}`; returns `{"sample_id", "assay_type", "completed_at_iso", "measurements"}`, where each element of `measurements` includes `time_h`, `sample_id` (for sampled aliquots), and that assay's measured keys (e.g., `potency_sec_assay` returns `active_titer_g_l`, `specific_activity_u_mg`, `hmw_aggregate_pct`; for `hplc_assay`, below-LOQ readings under `0.05 g/L` return `below_loq: True`, `detection_status`, and `intact_fraction: None`). Requested `timepoints_h` must be a subset of that run's `retained_sample_times_h` (omitting `timepoints_h` assays all retained samples when querying by run `sample_id`).
- **Post-harvest hold stability** (`hold_stability_assay`; request `{"sample_id": ...}` for the standard 4-hour chilled-hold protocol on bench/pilot final harvest): `{"sample_id", "assay_type", "hold_duration_h", "hold_temp_c", "post_hold_active_titer_g_l", "post_hold_intact_fraction", "post_hold_hcp_ppm", "completed_at_iso"}`.
- **Harvest DSP recovery** (`dsp_recovery_assay`, requires bench/pilot harvest sample with `>= 250 mL` remaining): `{"sample_id", "assay_type", "completed_at_iso", "dsp_recovery", "hcp_ppm", "filterability_index"}` (plus `"hcp_raw_ppm"` when polish is active).
- **Vessel/broth `kLa` characterization** (`kla_gassing_out`): `{"vessel_kind", "kla_max_h", "kla_eff_h", "viscosity_factor", "apparent_viscosity_cp", "completed_at_iso"}` (plus `"vessel_id"` / `"sample_id"` when applicable).
- **Incoming chemical CoA check** (`lot_qualification`): `{"media_lot", "amino_nitrogen_pct", "moisture_pct", "ash_pct", "endotoxin_eu_mg", "ph_1pct", "coa_status", "completed_at_iso"}`.
- **Analytical QA** (`standard_check`, `process_blank`): `{"assay_type", "measured", "completed_at_iso"}` (plus `"certified"` for `standard_check`).

> Note: Shift transitions (`end_shift`, `wake_at`, `wake_on`) and official deliverable submissions (`validate_decision`, `submit_decision`, `validate_predictor`, `submit_predictor`) are executed through your session tools; the `aldervale` Python client above does not block or advance the clock by itself. Shell `sleep` commands longer than remaining daily shift time are rejected; use `end_shift`, `wake_at`, or `wake_on` to span overnight or multi-day analytical queues.
