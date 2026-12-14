# Preregistered Empirical Human Expert Baseline Protocol (`LDB v1 · Bioreactor L3`)

> **Status:** Preregistered protocol — **human baseline pending** (no human baseline or time-horizon claims are published until empirical human runs complete).
> **Supersedes:** Earlier Zoom-survey / Cooke-IDEA / logistic `T_50` extrapolation drafts (retired; we do not extrapolate `T_50` time horizons from self-reported survey estimates across 3 tiers).

---

## 1. Scientific Goal & Design Philosophy (RE-Bench Style)

Following the empirical standard established by **RE-Bench** (Wijk et al., 2024) and **METR** autonomy evaluations, `Latent Dynamics Bench v1` grounds AI capability scores in **direct, timed, hands-on human expert performance** on the exact same task, workstation, laboratory interface, and scoring rules — never via self-reported survey hours or parametric logistic extrapolation across three tiers.

Specifically, we measure the **empirical score-vs-active-hours curve** of working industrial bioprocess / Manufacturing Science & Technology (MSAT) engineers on **Level 3 (`Bioreactor rev 2`, `world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`)**, logging both unpooled primary metrics — **Production (`D_recipe`)** and **Forecast (`P`)** — at four fixed active-hour checkpoints: **`2 h`, `4 h`, `8 h`, and `12 h`**.

---

## 2. Cohort, Eligibility, and Blinding

- **Sample Size:** **`n = 3–5`** industrial bioprocess / MSAT engineers (target `n = 5` under the `$8,000` starter-grant pilot; minimum `n = 3` for publication).
- **Mandatory Eligibility Gates (all three required):**
  1. **Industrial Fed-Batch & Scale-Up Tenure:** `>= 3` years of hands-on Upstream Process Development (USP), Downstream/Recovery (DSP), or MSAT experience in microbial (*E. coli* / yeast) or mammalian fed-batch fermentation, including bench (`2 L`) to pilot/commercial (`>= 200 L`) tech transfer.
  2. **Quantitative & Python Fluency:** Active proficiency in Python (`numpy`/`scipy`) for data analysis, ODE/mechanistic modeling, or statistical experimental design.
  3. **Compliance & Zero-IP:** Participates strictly on personal time under a standard independent-contractor agreement using zero proprietary employer data, models, or confidential process recipes.
- **Strict Blinding & Zero Pre-Anchored Targets:**
  - Participants receive **zero AI model scores**, **zero reference-solver (`S2`) scores**, and **zero pre-anchored target scores** (no "aim for `D >= 70`" or "reach frontier `50+`" framing). They receive the verbatim `L3` `work_order.md`, `equipment_manual.md`, and `sdk_reference.md` — identical to every evaluated AI model.
  - Participants may not share notes, code, or findings with one another during the study window.
  - Participants use standard documentation and Python scientific libraries available inside the workstation; **no external LLM coding assistants** (e.g., ChatGPT, Claude, Copilot) are permitted during scored sessions, verified via air-gapped VM execution (no external network egress).

---

## 3. Experimental Protocol & Identical Substrate Parity

### 3.1 Seed Assignment & Contamination Hygiene
- **Warmup (`30 min`, unscored):** Every participant completes a short unscored orientation on a `DEV_SEED` (`1001`) to verify SSH/browser terminal access, `aldervale` SDK usage, `validate_decision`, and `validate_predictor`.
- **Scored Run (`12` real active hours on sealed `L3` seeds):**
  - Each participant is assigned a sealed `L3` seed drawn from **`ACTIVE_SEALED_LEADERBOARD_SEEDS`** (strictly excluding retired public-trace seed **`7001`**).
  - Exact `(participant_id, seed_id)` assignments are **hash-committed (`SHA-256`) and preregistered** in the study log prior to participant onboarding.
  - Overlapping seed assignment across at least 3 of the 7 evaluated L3 seeds (`{7004, 7007, 7009, 7014, 7016, 7027, 7030}`) enables direct paired human-vs-model comparisons on identical latent physics.

### 3.2 Identical Environment & Simulated Lab Clock
- Each human participant works inside the **exact same air-gapped Linux workstation** (`workcell/workstation/vm.py`), with identical Python packages, `$75,000` lab budget, `42`-day simulated calendar deadline, `2` parallel `2 L` bench reactors, `0` pilot runs, weekday FIFO analytical queues (`28` HPLC / `24` wet-lab slots per business day), and `MAX_QUEUED_ORDERS = 64`.
- **Active-Hour Accounting:** Unlike AI agents (whose simulated shift clock advances by 5 min per tool turn), human participants log **real active engineering wall-clock hours** (`0 -> 12 h`) via session start/pause/stop timestamps (pausing cleanly across breaks or multi-day sessions; typically 2–3 sessions of 4–6 hours each within a 7-day window). The fast-clock simulated laboratory still advances simulated days instantaneously when the participant calls `wake_on` / `wake_at` / `end_shift`, so simulated analytical queues do not force idle real-world waiting.

### 3.3 Checkpointed Trajectory Logging (`2 h / 4 h / 8 h / 12 h`)
- Participants are instructed to submit/update their standing recipe (`submit_decision`) and forecasting script (`submit_predictor`) whenever they reach a working milestone, and the harness prompts a **neutral, non-coaching checkpoint save** at exactly **`2.0 h`, `4.0 h`, `8.0 h`, and `12.0 h`** of cumulative active time (plus a final 3-step closing pass at `12.0 h` mirroring AI agents).
- At each checkpoint `t ∈ {2, 4, 8, 12}` hours, the harness archives an immutable snapshot of:
  1. Standing commercial recipe (`standing_decision.json`) → scored offline for `D_recipe(t)`, `D_net(t)`, and `batch_rejection_prob(t)` (`K = 2,000` CRN batches).
  2. Standing forecasting script (`standing_predictor.py`) → scored offline inside the isolated VM for `P(t)`, `P_textbook(t)`, and `P_outer(t)` (`N = 160` sealed conditions).
  3. Complete command history, lab order ledger, cumulative lab spend (`$`), and simulated calendar days elapsed.
- Post-run `GeneratorFingerprint` containment sweeps and deterministic scoring run identically to AI evaluations.

---

## 4. Preregistered Analysis & Reporting Rules

1. **Primary Outputs (Unpooled, Zero Extrapolation):**
   - Report per-participant and cohort summary curves **`D_recipe(t)`** and **`P(t)`** at **`t = 2, 4, 8, 12 h`** (individual points + median/mean and range; never extrapolate beyond `12 h` and never fit a 3-tier logistic `T_50` curve).
   - Plot each human trajectory directly against AI model scores (`GPT-6.2 Astra`, `GPT-6.1 Terra`, `GPT-6.2 Sol`, `Claude Sonnet 5.5`, `Gemini 4 Hydrogen*`, `DeepSeek V4.1 Flash`, `Qwen4-35B-A3B`) on the **exact same sealed `L3` seeds**.
2. **Score-Blind Exclusion Policy:**
   - **Zero score-based exclusions.** Incomplete or low-scoring human runs remain in the published dataset. Only verified unrecoverable infrastructure failures (VM crash losing workspace state) trigger a documented reset on a fresh sealed seed, disclosed in full.
3. **Qualitative Debrief (Post-Scoring Only):**
   - After final `12 h` submission, participants complete a short 15-minute debrief on simulator ecological validity, fault realism, and interface friction (never modifying scores).

---

## 5. Starter-Grant Budget Line Item (`$8,000` Total)

This preregistered empirical `L3` pilot is scoped as a self-contained **`$8,000`** starter-grant line item:

| Line Item | Basis | Cost (USD) |
|---|---|---:|
| **Industrial MSAT Participant Honoraria** | `5` vetted MSAT engineers × `12` active hours @ `$110/h` | `$6,600` |
| **Warmup & Post-Run Debrief Stipends** | `5` participants × `0.75 h` (`30 min` `DEV_SEED` warmup + `15 min` debrief) @ `~$107/h` | `$400` |
| **Recruitment, Vetting & Compliance Admin** | Targeted outreach (LinkedIn / Bits in Bio / BTEC alumni), technical screening, contractor agreements | `$500` |
| **Isolated Cloud VM Hosting & Contingency** | Dedicated air-gapped cloud VMs for remote human sessions, encrypted log archival, `1` backup slot buffer | `$500` |
| **Total Starter-Grant Line Item** | **`n = 5` empirical `L3` human baselines (`2/4/8/12 h` curves)** | **`$8,000`** |

*(Minimum viable `n = 3` pilot scales linearly to `$4,800`; full `n = 5` cohort is `$8,000`.)*
