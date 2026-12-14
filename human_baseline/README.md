# Empirical Human Expert Baseline Kit (`LDB v1 · Bioreactor L3`)

Coordinator guide for running the **preregistered RE-Bench-style empirical `L3` human expert pilot** defined in [`research/HUMAN-TIME-HORIZON-PROTOCOL.md`](../research/HUMAN-TIME-HORIZON-PROTOCOL.md).

> **Protocol Note:** This kit executes **hands-on, timed human expert runs on sealed `L3` seeds** logging real **`D_recipe(t)`** and **`P(t)`** trajectories at **`2 h`, `4 h`, `8 h`, and `12 h`** of active engineering time — with **zero pre-anchored target scores** and **zero Zoom-survey / logistic `T_50` extrapolation**. (Legacy survey files `elicitation_questionnaire.md` and `analyze_human_horizon.py` remain archived in this folder only for historical provenance and are not used by the active empirical pilot.)

---

## 1. Study Summary & `$8,000` Starter-Grant Scope

- **Cohort:** `n = 3–5` industrial bioprocess / MSAT engineers (`>= 3` years USP/DSP/MSAT fed-batch scale-up + Python/modeling fluency; personal time, zero employer IP).
- **Task:** Frozen **`Bioreactor rev 2` Level 3** (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`) on preregistered, hash-committed seeds from **`ACTIVE_SEALED_LEADERBOARD_SEEDS`** (strictly excluding retired public-trace seed **`7001`**).
- **Substrate Parity:** Identical air-gapped Linux workstation, `$75,000` lab budget, `42`-day simulated calendar, `2` parallel `2 L` bench reactors, `0` pilots, weekday FIFO analytical queues (`28` HPLC / `24` wet-lab slots/business day), `MAX_QUEUED_ORDERS = 64`, and verbatim `work_order.md` / `equipment_manual.md` / `sdk_reference.md`. No external LLMs or internet egress permitted.
- **Checkpoints:** Automated snapshots of standing `submit_decision` and `submit_predictor` at **`2 h`, `4 h`, `8 h`, and `12 h`** of real active working time, scored offline with the exact deterministic `K = 2,000` (`D_recipe`) and `N = 160` (`P`) evaluators.
- **Budget (`$8,000` Starter-Grant Line Item):**
  - `5` MSAT engineers × `12 h` @ `$110/h` = **`$6,600`**
  - `5` warmup + debrief stipends (`45 min` each) = **`$400`**
  - Screening & compliance admin = **`$500`**
  - Isolated VM hosting & contingency = **`$500`**
  - **Total = `$8,000`** (`$4,800` at minimum `n = 3`).

---

## 2. Recruitment & Vetting Checklist

1. **Primary Channels:** LinkedIn warm outreach (USP / DSP / MSAT Engineers), Bits in Bio Slack, BTEC / NIBRT alumni networks; secondary: vetted PhD/MS fermentation consultants (avoid unvetted generalist crowd pools).
2. **Mandatory Inclusion Gates (all 3 required):**
   - `>= 3` years industrial fed-batch fermentation & bench-to-pilot/commercial scale-up tenure.
   - Active Python (`numpy`/`scipy`) modeling or DoE scripting fluency.
   - Verified identity + signed personal-time / zero-employer-IP / NDA agreement.
3. **Two 60-Second Screening Sanity Checks:**
   - *"In a 1,200 L E. coli fed-batch run where oxygen transfer hits the kLa ceiling post-induction, what happens to acetate, pH/base addition, and product quality — and what two levers do you adjust first?"*
   - *"Why can an incoming yeast-extract/peptone lot pass a standard chemical CoA (amino-N, moisture, ash, endotoxin) yet still depress active holoenzyme titer at scale?"*

---

## 3. Blinding, Seed Hygiene & Execution SOP

1. **Preregister Seed Assignments:** Before onboarding participants, hash-commit the `(participant_id, seed_id)` mapping drawn from `ACTIVE_SEALED_LEADERBOARD_SEEDS` (`{7004, 7007, 7009, 7014, 7016, 7027, 7030}` — never retired seed `7001`).
2. **Strict Blinding (Zero Pre-Anchored Targets):** Never reveal AI model scores, reference solver (`S2`) scores, or any target score threshold before a participant finishes their `12 h` run.
3. **Warmup (`30 min`, unscored):** Provision an isolated workstation on `DEV_SEED 1001` so the engineer can confirm shell/Python access, place a test order via the lab SDK, and run `validate_decision` and `validate_predictor`.
4. **Scored `L3` Run (`12 h` active time across 2–3 sessions within 7 days):**
   - Start/pause/resume the active-hours timer cleanly around breaks so real active engineering hours are logged accurately.
   - Snapshot standing deliverables at **`2.0 h`, `4.0 h`, `8.0 h`, and `12.0 h`** (plus the neutral 3-step closing pass at `12.0 h`).
   - Run post-campaign `GeneratorFingerprint` containment checks and deterministic offline scoring (`D_recipe`, `D_net`, `P`, `P_textbook`, `P_outer`, `batch_rejection_prob`) at every checkpoint.
5. **Post-Scoring Debrief (`15 min`):** Collect ecological-validity and interface feedback strictly after final scoring; issue full honorarium within 48 hours regardless of score.

---

## 4. Directory Contents

| File | Status | Purpose |
|---|---|---|
| [`README.md`](README.md) | **Active** | Coordinator SOP for the preregistered `n = 3–5` empirical `L3` human pilot (`$8,000` budget) |
| [`expert_briefing_packet.md`](expert_briefing_packet.md) | **Active** | Participant-safe overview of Automated Development Suite 2 (`DEV_SEED` visible facts only; zero leaked parameters or sealed seeds) |
| [`elicitation_questionnaire.md`](elicitation_questionnaire.md) | *Archived (legacy)* | Retired survey draft retained only for provenance; not used in the active empirical pilot |
| [`analyze_human_horizon.py`](analyze_human_horizon.py) | *Archived (legacy)* | Legacy survey analysis script retained for backward test compatibility; not used for `T_50` extrapolation |
