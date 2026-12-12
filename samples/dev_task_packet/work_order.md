**ALDERVALE BIOLOGICS · Upstream & Downstream Process Development**

**Work order PRG-114-W07**
**From:** Dr. Priya Raghunathan, Head of Upstream Development
**To:** Process development agent, Automated Development Suite 2
**Date:** March 1, 2027
**Re:** Two-stage fed-batch and harvest recovery recipe for CX-41 at 1,200 L

You are Aldervale's AI process development scientist. You run Automated Development Suite 2 on your own: you plan the experiments, order them through the lab system, analyse what comes back and deliver the result. I am away at the Basel manufacturing site until after the deadline and cannot be reached, so this order is the whole brief.

**Background.** CX-41 is a recombinant metalloenzyme we express in *E. coli* BL21(DE3) by two-stage fed-batch fermentation with IPTG induction and trace cofactor Feed B supplementation. Manufacturing has booked the 1,200 L line for 4 batches of CX-41 this quarter. Today they would run our legacy two-stage protocol, SOP-PRG-114, which was written for an earlier construct and a different strain. Nobody has run this CX-41 campaign at 1,200 L, and you cannot either: the production line is not available for development work.

**What I need from you by April 6, 2027, 09:00 Eastern**

1. **A production recipe for the 1,200 L campaign.** The fourteen settings in the table below. Manufacturing will run it as written (within plant tolerances) for all 4 batches. If I receive nothing valid, they run SOP-PRG-114.
2. **A forecasting model for process control.** A Python file defining `predict(condition)`, specified below.

**How the recipe is judged.** By commercial campaign margin: 4 times the average net margin per 1,200 L production batch. Your lab budget of $65,000.00 is your authorized development budget for cultivations, calibrations and assays; spending inside that authorized budget does not reduce how your production recipe is judged (development spend is reported separately).

Margin per 1,200 L batch:

- Revenue is $23.00 per gram of **purified active monomeric CX-41 holoenzyme** recovered (`active_titer_g_l * harvest_volume_l * dsp_recovery`, with `active_titer_g_l` measured via `potency_sec_assay`), times a quality factor governed by the chromatographic `intact_fraction` (RP-HPLC `intact / (intact + fragment)` via `hplc_assay`). The quality factor is 1.0 when `intact_fraction` is 0.80 or higher and falls in a straight line to zero at 0.60; the batch is rejected with `$0` revenue if `intact_fraction` is below 0.60 or active holoenzyme titer (`active_titer_g_l`) is below 0.50 g/L.
- Cost is $18,500.00 per batch, plus raw materials and gas (priced on the 1,200 L nominal batch schedule): $45.00 per g/L of AN-200, $28.00 per g/L of Glycerol-50, $0.80 per ppm of PPG-2000, $95.00 per percentage point of inlet oxygen above 21%, $18.00 per mg/L of Feed B trace cofactor, and $1.50 per uM of IPTG. Tripping the 1,200 L `high_level_interlock` incurs an additional `$5,000.00` GMP deviation fee and increases batch abort risk (batches exceeding `2.0` h in interlock are rejected). Costs are charged whether or not the batch is accepted.

**How the forecasting model is judged.** Process control will check it against the true harvest intact titer and dry biomass of unseen cultivation runs (with calibrated vessel probes and run-to-run process variability, free of offline analytical assay error/bias), at bench, pilot, and production scale. 60% of those runs use settings inside the range we have run before, and the rest use settings anywhere in the legal range. Each of your five quantiles is scored by pinball loss against those targets, averaged over the runs for each target, and then over the two targets.

**What you have**

- **Lab budget:** $65,000.00, for cultivations, calibrations and assays. An order that costs more than your balance is refused.
- **Your time:** 12 hours are allocated to this project. You can work up to 4 hours a day, between 09:00 and 13:00 Eastern, any day of the week. Each action you take in the lab system or on your workstation uses 5 minutes of your time, and a reply with no action uses 10. Placing a cultivation order uses 3 minutes of your time, and placing an assay or calibration order uses 1 minute. Running a command also uses however long it takes to run. Waiting for results uses none. When your allocated hours are used up, or at the deadline, the work order closes on whatever you have submitted, after a short window to submit or correct a submission.
- **The development suite:** micro-scale (10 mL), 2 L bench (3 vessels concurrent), and 200 L pilot vessels, plus the analytical team. Prices, turnaround, per-aliquot assay fees and limits are in the equipment manual. You may book the pilot vessel at most 1 time.
- **The analytical team** works Monday to Friday, 08:00 to 17:00 Eastern, not on site holidays.
- **Your workstation:** a Linux machine with Python and our `aldervale` library for placing and reading orders. The equipment manual (`equipment_manual.md`), the library reference (`sdk_reference.md`), and this order (`work_order.md`) are saved in `notepad/`.
- **Compute:** 2 core-hours for batch jobs (batch jobs capped at 30 minutes each; foreground commands capped at 5 minutes).

**Process & plant facts.**
- Every run grows at 37.0 °C until the culture optical density reaches `induction_od`, then IPTG is added to `iptg_um` and jacket cooling targets `temperature_c` within vessel heat-transfer capacity (`UA_nom` and `T_coolant` in `6–10 °C`). A run that never reaches `induction_od` before harvest finishes uninduced. Exponential feeding starts once initial glucose is consumed, targeting `mu_set_h` until `feed_switch_h`, and `mu_stage2_h` thereafter.
- Following harvest, broth undergoes scale-dependent chilled harvest hold (`4.0 h` at 1,200 L production; full schedule in the equipment manual) while cooling toward `8–12 °C`.
- `AN-200`, `Glycerol-50`, and `Feed B` cofactor doses are specified per litre of initial broth volume (`60%` starting fill), while campaign additive pricing uses the `1,200 L` nominal batch schedule.
- Three `AN-200` lots are currently in warehouse inventory (`AN-2701`, `AN-2704`, `AN-2709`); Manufacturing releases only QC-qualified `AN-200` lots for the 1,200 L campaign.
- At 1,200 L commercial scale, manufacturing executes setpoints within standard plant tolerances: `±0.25 °C` temperature, `±0.05` pH, `±2%` chemical and feed charges, `±3%` induction OD, and `±0.15 h` timing. The production vessel's working volume, oxygen transfer limit, mixing time, and cooling capacity are in the equipment manual.

**Recipe settings**

| Setting | Unit | Legal range | Range we have run before | SOP-PRG-114 |
| --- | --- | --- | --- | --- |
| `mu_set_h` | h^-1 | `0.04` .. `0.30` | `0.10` .. `0.22` | `0.12` |
| `induction_od` | OD600 | `12.0` .. `55.0` | `18.0` .. `36.0` | `24.5` |
| `temperature_c` | deg C (post-induction) | `22.0` .. `38.0` | `28.0` .. `36.5` | `32.7` |
| `ph_setpoint` | pH | `6.4` .. `7.4` | `6.7` .. `7.1` | `6.64` |
| `do_setpoint_pct` | % air saturation | `15.0` .. `70.0` | `20.0` .. `45.0` | `27.5` |
| `harvest_time_h` | h | `14.0` .. `48.0` | `18.0` .. `34.0` | `44.0` |
| `an200_g_l` | g/L (`AN-200`, initial broth basis) | `0.0` .. `20.0` | `0.0` .. `6.0` | `3.4` |
| `ppg2000_ppm` | ppm (`PPG-2000`) | `0.0` .. `300.0` | `10.0` .. `80.0` | `135.0` |
| `o2_enrichment_pct` | % inlet O2 | `21.0` .. `45.0` | `21.0` .. `32.0` | `37.0` |
| `glycerol_g_l` | g/L (`Glycerol-50`, initial broth basis) | `0.0` .. `20.0` | `0.0` .. `6.0` | `7.8` |
| `mu_stage2_h` | h^-1 (post-switch feed rate) | `0.04` .. `0.25` | `0.08` .. `0.20` | `0.11` |
| `feed_switch_h` | h (feed rate switch time) | `12.0` .. `38.0` | `16.0` .. `26.0` | `31.0` |
| `cofactor_mg_l` | mg/L (`Feed B` trace cofactor, initial broth basis) | `0.0` .. `40.0` | `0.0` .. `12.0` | `16.0` |
| `iptg_um` | uM (`IPTG` inducer) | `20.0` .. `1000.0` | `200.0` .. `900.0` | `800.0` |

**Forecasting model specification.** `predict(condition)` returns a dictionary with two keys, `"intact_titer_g_l"` and `"final_dry_biomass_g_l"`, each a list of five numbers: the 0.05, 0.25, 0.50, 0.75 and 0.95 quantiles of that quantity at harvest. The numbers must be finite, not negative, and not decreasing. `condition` has three keys: `"scale_vessel"` (`"bench"`, `"pilot"` or `"production"`), `"volume_l"` (`2.0`, `200.0`, or `1200.0` L nominal working volume) and `"recipe"` (the fourteen settings, inside their legal ranges). The function must give the same answer for the same input, must not read or write files or use the network, and must return within 2 CPU-seconds per call. Validating a file before you submit it costs no lab budget.

Submit the recipe and the model through the lab system. You can replace either one until the work order closes.

Priya
