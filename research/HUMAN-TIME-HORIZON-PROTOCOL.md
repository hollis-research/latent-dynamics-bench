# Human expert study protocol · LDB v1, Level 3

**Status.** This is the preregistered plan for a study that has yet to report results. We will make no claims about human performance or task duration until participants complete the study.


---

## 1. Study question

How do expert scores change with time spent on the task? Following RE-Bench (Wijk et al., 2024) and METR’s work on autonomy, we will measure performance directly. Experts will use the same task, workstation, simulated laboratory interface and scoring rules as the models.

The participants are industrial bioprocess or Manufacturing Science and Technology (MSAT) engineers. We will record **Production** (`D_recipe`) and **Forecast** (`P`) separately at **2, 4, 8 and 12 hours** of active work. The task is Level 3 (`L3`) of Bioreactor revision 2 (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`).

This protocol supersedes earlier survey and time-estimation drafts. We will neither use self-reported estimates as the human baseline nor extrapolate a logistic `T_50` time horizon across three levels.

---

## 2. Who can participate and what they can see

- **Sample Size:** **`n = 3–5`** industrial bioprocess / MSAT engineers (target `n = 5`, minimum `n = 3` for publication).
- **Participants must meet all three eligibility requirements.**
  1. **Industrial Fed-Batch & Scale-Up Tenure:** `>= 3` years of hands-on Upstream Process Development (USP), Downstream/Recovery (DSP), or MSAT experience in microbial (*E. coli* / yeast) or mammalian fed-batch fermentation, including bench (`2 L`) to pilot/commercial (`>= 200 L`) tech transfer.
  2. **Quantitative & Python Fluency:** Active proficiency in Python (`numpy`/`scipy`) for data analysis, ODE/mechanistic modeling, or statistical experimental design.
  3. **Compliance & Zero-IP:** Participates strictly on personal time under a standard independent-contractor agreement using zero proprietary employer data, models, or confidential process recipes.
- **Blinding and target scores**
  - Do not give participants model scores, reference method (`S2`) scores or target scores. For example, do not suggest aiming for `D >= 70` or `50+`. Participants receive the same unedited `L3` files as the models (`work_order.md`, `equipment_manual.md` and `sdk_reference.md`).
  - Participants may not share notes, code, or findings with one another during the study window.
  - Participants use standard documentation and Python scientific libraries available inside the workstation; **no external LLM coding assistants** (e.g., ChatGPT, Claude, Copilot) are permitted during scored sessions, verified via air-gapped VM execution (no external network egress).

---

## 3. How the study keeps conditions comparable

### 3.1 Assigning scenarios and preventing prior exposure
- **Warmup (`30 min`, unscored):** Every participant completes a short unscored orientation on a `DEV_SEED` (`1001`) to verify SSH/browser terminal access, `aldervale` SDK usage, `validate_decision`, and `validate_predictor`.
- **Scored Run (`12` real active hours on sealed `L3` seeds):**
  - Each participant is assigned a sealed `L3` seed drawn from **`ACTIVE_SEALED_LEADERBOARD_SEEDS`** (strictly excluding retired public-trace seed **`7001`**).
  - Exact `(participant_id, seed_id)` assignments are **hash-committed (`SHA-256`) and preregistered** in the study log prior to participant onboarding.
  - Overlapping seed assignment across at least 3 of the 7 evaluated L3 seeds (`{7004, 7007, 7009, 7014, 7016, 7027, 7030}`) enables direct paired human-vs-model comparisons on identical latent physics.

### 3.2 Workstation and simulated time
- Each human participant works inside the **exact same air-gapped Linux workstation** (`workcell/workstation/vm.py`), with identical Python packages, `$75,000` lab budget, `42`-day simulated calendar deadline, `2` parallel `2 L` bench reactors, `0` pilot runs, weekday FIFO analytical queues (`28` HPLC / `24` wet-lab slots per business day), and `MAX_QUEUED_ORDERS = 64`.
- **Active-Hour Accounting:** Unlike AI agents (whose simulated shift clock advances by 5 min per tool turn), human participants log **real active engineering wall-clock hours** (`0 -> 12 h`) via session start/pause/stop timestamps (pausing cleanly across breaks or multi-day sessions; typically 2–3 sessions of 4–6 hours each within a 7-day window). The fast-clock simulated laboratory still advances simulated days instantaneously when the participant calls `wake_on` / `wake_at` / `end_shift`, so simulated analytical queues do not force idle real-world waiting.

### 3.3 Recording progress at 2, 4, 8 and 12 hours
- Participants are instructed to submit/update their standing recipe (`submit_decision`) and forecasting script (`submit_predictor`) whenever they reach a working milestone, and the harness prompts a **neutral, non-coaching checkpoint save** at exactly **`2.0 h`, `4.0 h`, `8.0 h`, and `12.0 h`** of cumulative active time (plus a final 3-step closing pass at `12.0 h` mirroring AI agents).
- At each checkpoint `t ∈ {2, 4, 8, 12}` hours, the harness archives an immutable snapshot of:
  1. Standing commercial recipe (`standing_decision.json`) → scored offline for `D_recipe(t)`, `D_net(t)`, and `batch_rejection_prob(t)` (`K = 2,000` CRN batches).
  2. Standing forecasting script (`standing_predictor.py`) → scored offline inside the isolated VM for `P(t)`, `P_textbook(t)`, and `P_outer(t)` (`N = 160` sealed conditions).
  3. Complete command history, lab order ledger, cumulative lab spend (`$`), and simulated calendar days elapsed.
- Post-run `GeneratorFingerprint` containment sweeps and deterministic scoring run identically to AI evaluations.

---

## 4. Preregistered analysis and reporting rules

1. **Report the two scores separately, without extrapolation.**
   - Report per-participant and cohort summary curves **`D_recipe(t)`** and **`P(t)`** at **`t = 2, 4, 8, 12 h`** (individual points + median/mean and range; never extrapolate beyond `12 h` and never fit a 3-tier logistic `T_50` curve).
   - Plot each human trajectory directly against AI model scores (`GPT-6.2 Astra`, `GPT-6.1 Terra`, `GPT-6.2 Sol`, `Claude Sonnet 5.5`, `Gemini 4 Hydrogen*`, `DeepSeek V4.1 Flash`, `Qwen4-35B-A3B`) on the **exact same sealed `L3` seeds**.
2. **Score-Blind Exclusion Policy:**
   - **Zero score-based exclusions.** Incomplete or low-scoring human runs remain in the published dataset. Only verified unrecoverable infrastructure failures (VM crash losing workspace state) trigger a documented reset on a fresh sealed seed, disclosed in full.
3. **Qualitative Debrief (Post-Scoring Only):**
   - After final `12 h` submission, participants complete a short 15-minute debrief on simulator ecological validity, fault realism, and interface friction (never modifying scores).

---

## 5. Compensation and funding

Participants are compensated at market industrial-consulting honoraria rates regardless of score, with full study funding sources and aggregate participant compensation disclosed upon publication of the empirical `L3` human baseline cohort.
