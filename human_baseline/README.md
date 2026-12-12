# Human Time-Horizon Elicitation Kit (`LDB v1 · Bioreactor`, rev 2)

Coordinator guide for grounding **Latent Dynamics Bench v1 (`LDB v1 · Bioreactor`, rev 2, Levels 1–3)** in empirical human expert time horizons following the **METR Time Horizon** methodology (`research/HUMAN-TIME-HORIZON-PROTOCOL.md`).

> **Scope & Seed Hygiene (Strict):** This kit covers **Levels 1–3** of frozen `Bioreactor rev 2` (`world_physics_sha256 = 1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1`). All materials reflect **public `DEV_SEEDS` (`1001–1010`) visible artifacts only** (`work_order.md`, `equipment_manual.md`, `sdk_reference.md`). **Never** share hidden simulator equations, parameter draws, `VAL_SEEDS` (`3001–3020`), `SEALED_LEADERBOARD_SEEDS` (`7001–7010`), or AI model scores with participants prior to collecting Round 1 estimates.

---

## Kit Contents

| File | Purpose | Audience |
|---|---|---|
| [`README.md`](README.md) | Recruitment, screening, blinding, honorarium, and intake SOP | Study coordinator (Lead Researcher, Hollis Research) |
| [`expert_briefing_packet.md`](expert_briefing_packet.md) | Self-contained description of Automated Development Suite 2, vessels, assays, and L1–L3 tasks | Participating experts |
| [`elicitation_questionnaire.md`](elicitation_questionnaire.md) | Copy-paste survey capturing credentials, calibration anchors, decomposed `p10/p50/p90` hours, `D_recipe`/`P` anchors, and realism review | Participating experts |
| [`analyze_human_horizon.py`](analyze_human_horizon.py) | Generates `responses_template.json`; computes geometric means, log-normal 95% CIs, ICC/IQR, and METR logistic `T_50`/`T_80` horizons | Study coordinator |

---

## 1. Target Cohort & Recruitment Criteria

- **Initial launch target:** `n = 3–5` industrial bioprocess / MSAT PhDs or engineers (expandable to `n = 10` for full Cooke-weighted + IDEA Round 2 consensus).
- **Mandatory inclusion gates (reject if unmet):**
  1. **Industrial bioprocess tenure:** `>= 3` years working in Upstream Process Development (USP), Downstream/Recovery (DSP), or Manufacturing Science & Technology (MSAT) with hands-on fed-batch fermentation and scale-up experience (microbial *E. coli*/yeast preferred; mammalian CHO accepted if experienced with `kLa`/mixing/thermal scale-up).
  2. **Quantitative / modeling fluency:** Active use of Python, R, MATLAB, or JMP DoE, plus experience with mass-balance, kinetics/ODE modeling, or QbD design-space / PAR analysis.
  3. **Compliance:** Participates strictly on personal time using zero proprietary employer data, recipes, or confidential process parameters.

### Screening Rubric (`0–10` Points; Admit `>= 7` + Both Mandatory Gates)

| Criterion | Scoring | Points |
|---|---|---|
| **Fed-Batch & Scale-Up Tenure** | `< 3 yrs` → reject; `3–5 yrs` (`2`), `5–8 yrs` (`3`), `8+ yrs` (`4`) | `0–4` |
| **Quantitative & Scripting Fluency** | Zero scripting/modeling → reject; Python/R/JMP DoE (`1`), mechanistic ODE/mass-balance fitting (`2`), QbD PAR/Monte Carlo (`3`) | `0–3` |
| **Tech-Transfer & Fault Exposure** | Bench (`2 L`) → pilot/cGMP (`>= 200 L`) transfer (`2`); probe drift, CoA-blind lot defects, or HCP/HMW troubleshooting (`+1`) | `0–3` |
| **Compliance & Identity Check** | Verified LinkedIn/ORCID/resume + personal-time/zero-IP confirmation | `Pass/Fail` |

### Channel-Specific Screening Checklist

| Channel | Priority | Screening Actions |
|---|---|---|
| **LinkedIn Warm Outreach** (MSAT / Upstream PD / Bioprocess Eng.) | **Primary** | Verify >= 3 yrs industrial USP/MSAT title history (`2 L -> 200 L+`), send 90-word invite, ask 2 quick screening questions (below) before sending the packet. |
| **Bits in Bio Slack / BTEC / NIBRT Alumni** | **Primary** | High signal-to-noise; confirm current or recent industrial fermentation role and quantitative modeling background. |
| **Upwork / Kolabtree** (`Bioprocess` / `Fermentation` / `MSAT`) | **Secondary** | Filter for verified PhD/MS bioprocess consultants with documented fermentation scale-up portfolios. **Require** the 2 domain sanity checks before contract approval; reject generic data-science or pure academic wet-lab profiles with zero bioreactor scale-up history. |
| **Prolific** | **Avoid / Last Resort Only** | Generalist crowd pools have high credential inflation for specialized MSAT roles. Only use if custom-screened via verified institutional/LinkedIn credentials **and** both domain sanity questions below are answered accurately in free text. |

**Two 60-Second Domain Sanity Checks (use during screening):**
1. *"In a 1,200 L E. coli fed-batch run where oxygen transfer hits the kLa ceiling post-induction, what happens to acetate, pH/base addition, and product quality — and what two levers do you adjust first?"*
2. *"Why can an incoming yeast-extract/peptone lot pass a standard chemical CoA (total amino-N, moisture, ash, endotoxin) yet still depress active holoenzyme titer at scale?"*

---

## 2. Honorarium Structure (`$150–$250` per Expert)

| Tier | Deliverable | Estimated Time | Honorarium |
|---|---|---|---|
| **Option A — Async Elicitation + Short Debrief** | Read `expert_briefing_packet.md`, complete `elicitation_questionnaire.md` (all 5 subtasks × L1–L3 + calibration & realism sections), and join a 15-min clarification call if needed. | `45–60 min` | **`$150`** |
| **Option B — Guided 60-Min Walkthrough + Async IDEA Round 2** | Live 60-min Zoom walkthrough following `research/HUMAN-TIME-HORIZON-PROTOCOL.md` + 10-min async Round 2 reconciliation after seeing anonymized group medians. | `70 min` | **`$200`** |
| **Option C — Elicitation + Hands-On `DEV` VM Mini-Pilot** | Option A/B **plus** a timed 2.5–3.5 h hands-on calibration run on `DEV_SEEDS` (`1001` L1 / `1002` L2) to measure empirical $\alpha = \text{GM}(T_{\text{actual}}) / \text{GM}(T_{\text{elicited}})$. | `3.5–4.5 h` total | **`$250`** *(or `$150` + `$200` separate milestone)* |

- **Payout trigger:** Issue payment within 48 hours of receiving a complete, internally consistent questionnaire (`p10 <= p50 <= p90` across all fields, non-empty rationales).
- **Records:** Log expert ID (`E01`, `E02`, ...), screening score, payout tier, and W-9/invoice receipt in a private coordinator spreadsheet **outside** the public repository.

---

## 3. Blinding & Anti-Anchoring Rules

1. **No AI score leakage:** Never mention how frontier LLMs score on `L1`–`L3` or what the harness shift-hour limits (`10 h / 12 h / 14 h`) imply about difficulty before the expert submits Round 1.
2. **Independent Round 1 responses:** Do not let participants confer or view other experts' numbers prior to submitting Round 1.
3. **Strict separation of active vs. calendar time:** Remind every expert upfront that Automated Development Suite 2 uses a **fast-clock lab** — vessel runs, CIP/SIP, and analytical turnarounds advance instantaneously while waiting. Estimate **active engineering work-hours** separately from **real-world wet-lab calendar weeks**.
4. **Withheld calibration anchors:** Do not reveal industry reference ranges for the two Cooke calibration anchors (`6–12 mo` for QbD PC DoE; `9–15 mo` for `2 L -> 1–2 kL` cGMP tech transfer) until after the expert submits their completed form.
5. **Anonymization:** Assign sequential IDs (`E01`–`E05`) before importing responses into JSON/CSV; store identifying contact info only in your private payout tracker.

---

## 4. Data Intake & Analysis Workflow

1. **Send packet:** Email or DM each screened expert two files:
   - `human_baseline/expert_briefing_packet.md`
   - `human_baseline/elicitation_questionnaire.md`
2. **Quality-check returned form (2 min per expert):**
   - Confirm `0 < p10 <= p50 <= p90` for every subtask and calibration field.
   - Check that the sum of subtask `p50`s is roughly consistent with the expert's holistic `L1`–`L3` sanity check (flag discrepancies `> 40%` for a quick 5-min clarification).
   - Confirm zero proprietary employer data appears in free-text comments.
3. **Generate the JSON intake template:**
   ```sh
   uv run python human_baseline/analyze_human_horizon.py --generate-template human_baseline/responses_template.json
   ```
4. **Transcribe responses** into a study file (e.g. `human_baseline/responses_cohort1.json` or a tidy CSV with columns `expert_id,tier,subtask,p10,p50,p90`).
5. **Run the METR horizon analysis** (optionally passing model `L1`–`L3` pass/score profiles to fit `T_50` and `T_80` effective time horizons):
   ```sh
   uv run python human_baseline/analyze_human_horizon.py \
     human_baseline/responses_cohort1.json \
     --model-scores '{"Model-A": {"L1": 0.90, "L2": 0.55, "L3": 0.15}}' \
     --json-out human_baseline/horizon_summary.json
   ```
6. **Report transparently:** Publish both uncalibrated elicited bounds (`p10 / p50 / p90`, geometric mean + log-normal 95% CI, `ICC(2,1)`/`ICC(2,k)`, IQR) and, once the hands-on `DEV_SEEDS` mini-pilot completes, $\alpha$-calibrated horizons using the METR TH1.1 disclosure language in `research/HUMAN-TIME-HORIZON-PROTOCOL.md`.
