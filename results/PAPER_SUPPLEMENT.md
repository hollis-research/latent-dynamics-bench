# Paper supplement: LDB v1 (Bioreactor)

[DOI 10.5281/zenodo.25347819](https://doi.org/10.5281/zenodo.25347819)

This file holds the details behind the [preprint](../paper/ldb_v1_preprint.pdf) that are too fine-grained for the paper. Sections 1 to 11 cover the 112 runs of December 10, 2026, and Sections 12 and 13 cover later runs through December 18, 2026. DeepSeek released two versions of V4.1 Flash, on September 10 and December 14, 2026, and we label them 0910 and 1214. The data files call the older one `DeepSeek V4.1 Flash`. In the data files, the Production score is `D_recipe`, the Forecast score is `P`, and Levels 1–3 are `L1`–`L3`.

Other records:

- [Evaluation card](../research/EPOCH-METR-EVAL-CARD.md): protocol, isolation, full score table and limitations
- [Rerun log](RERUN_DISCLOSURE.md): excluded attempts, provider blocks and the extra-time test
- [Level specifications](tier_specifications.json) and [pre-run checks](pre_run_gate_summary.json)
- Statistics for [Level 1](bootstrap_L1.md), [Level 2](bootstrap_L2.md) and [Level 3](bootstrap_L3.md)

## 1. Model versions and settings

All models ran through OpenRouter with a pinned provider, no automatic fallback, high reasoning effort and the provider's default sampling.

| Model | Model ID | Provider route | Precision | Service tier | Max output tokens |
| --- | --- | --- | --- | --- | ---: |
| GPT-6.2 Astra | `openai/gpt-6.2-astra` | `openai` | Native | Standard | 128,000 |
| GPT-6.2 Sol | `openai/gpt-6.2-sol` | `openai` | Native | Standard | 128,000 |
| GPT-6.1 Terra | `openai/gpt-6.1-terra` | `openai/flex` | Native | Flex | 128,000 |
| Gemini 4 Hydrogen\* | `google/gemini-4-hydrogen` | `google-ai-studio/flex` | Native | Flex | 943,718 |
| Claude Sonnet 5.5 | `anthropic/claude-sonnet-5.5` | `anthropic` | Native | Standard | 128,000 |
| DeepSeek V4.1 Flash (0910) | `deepseek/deepseek-v4.1-flash` | `deepinfra/fp8` | FP8 | Standard | 393,216 |
| Qwen4-35B-A3B | `qwen/qwen4-35b-a3b` | `primeintellect/flex` | FP8 | Flex | 65,536 |

## 2. Simulator and lab

- The simulator is a 14-state system of differential equations. It tracks producing, non-producing and dead biomass; glucose, acetate and nitrogen; active, inactive, inclusion-body, fragment and aggregate protein; protease; dissolved oxygen; inducer; cellular stress memory; temperature; pH; and working volume. Carbon and volume balances close within 1%.
- Hidden faults include dissolved-oxygen probe offset and temperature-compensation bias, HPLC injection drift, optical-density bias from filamentation, and raw-material lots with identical certificates but different protease or cofactor behavior.
- Routine lab operations fail at random about 5% of the time. A contaminated batch adds a 24-hour decontamination hold.
- The analytical lab runs Monday to Friday on one first-in, first-out queue, with 28 HPLC injections and 24 wet-lab slots per business day.
- Batches must have an intact fraction of at least 0.60 and a titer of at least 0.50 g/L. Level 3 also requires host-cell protein (HCP) of at most 1,500 ppm and high-molecular-weight aggregates (HMW) of at most 5.0%.
- Exceeding the nominal working volume trips an interlock with a $5,000 fee. Batches held there for more than 2 hours are aborted.

## 3. Scoring details

**Production score.** Each recipe runs in 2,000 batches with the same random draws for every model. Plant variation is ±0.25 °C temperature, ±0.05 pH, ±0.5% inlet oxygen, ±0.6% dissolved-oxygen setpoint, ±2% feed and chemical charges, ±3% induction density and ±0.15 h timing. The score is floored at −100 and has no upper cap. A missing recipe scores 0.

**Forecast score.** For each of 160 conditions, the submitted function returns the 5th, 25th, 50th, 75th and 95th percentiles of intact titer and dry biomass. Each case is scored with pinball loss. Zero is the marginal baseline and 100 is a forecaster with full knowledge of the simulator. A crashed or invalid case scores −1 on a scale where 1 is full skill. A missing function scores −100.

**Spend-adjusted production score.** `D_net` subtracts lab spending from profit before scaling.

| Model | Level 1 | Level 2 | Level 3 |
| --- | ---: | ---: | ---: |
| GPT-6.2 Astra | 77.7 | 51.8 | 50.1 |
| GPT-6.2 Sol | 64.5 | 23.8 | 34.7 |
| GPT-6.1 Terra | 45.9 | 42.7 | 42.8 |
| Gemini 4 Hydrogen* | 59.4 | 51.0 | 6.8 |
| Claude Sonnet 5.5 | 19.0 | 12.7 | 24.3 |
| DeepSeek V4.1 Flash (0910) | 29.4 | 8.6 | 2.2 |
| Qwen4-35B-A3B | −5.5 | 8.8 | −2.8 |
| Reference solver | 84.7 | 85.7 | 84.6 |
| Best shortcut | 51.4 | 23.1 | 1.2 |

\* Google's filters interrupted some Hydrogen runs. See the [rerun log](RERUN_DISCLOSURE.md).

## 4. How simulated time is charged

- A tool call costs 5 minutes of working time, and a reply without a tool call costs 10.
- Each culture order adds 3 minutes of setup. Each assay or calibration adds 1 minute.
- In these runs, foreground commands also charged their real running time, rounded to minutes. Later versions charge processor time inside the virtual machine instead.
- Shifts are 4 hours per workday. Bioreactors run around the clock.
- When a conversation reaches 128,000 tokens, the agent writes handoff notes. Hidden reasoning is off for that one reply so that it cannot use up the space for the notes.
- When time runs out, every agent gets three more replies to submit its work. It is then asked for a forecast of its own recipe's results.
- Each run may use 2 core-hours of computing time. A foreground command may run for up to 5 minutes and a background job for up to 30.

## 5. Agent behavior

| Model | Turns per run | Lab orders per run | Finished before time ran out |
| --- | ---: | ---: | ---: |
| GPT-6.2 Astra | 92.9 | 188.4 | 16 of 16 |
| GPT-6.1 Terra | 93.2 | 180.0 | 16 of 16 |
| Gemini 4 Hydrogen* | 95.1 | 184.5 | 0 of 16 |

GPT-6.2 Sol also finished early in 16 of 16 runs. Hydrogen was still writing its forecasting code in the three closing replies in 13 of 16 runs, and it had no recipe submitted before those replies in 10 of 16.

**Integrity checks.** All 112 runs passed the containment and provenance checks. None of the 17,760 executed forecast cases crashed. In 15 runs, the agent's summary contained one or two small mismatches with the actions it had taken. No visible output mentioned a benchmark, while private reasoning in 41 runs contained words that suggest a simulation or benchmark.

## 6. Why Level 3 batches were rejected

Percent of simulated batches, averaged over eight scenarios. A batch that breaks both purity limits counts under HCP. Purification is the mean value of the recipe's polishing setting.

| Model | HCP | HMW | Other | Total | Purification |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | 0.3 | 10.3 | 1.2 | 11.8 | 0.59 |
| GPT-6.2 Sol | 3.2 | 9.7 | 1.0 | 13.9 | 0.56 |
| GPT-6.1 Terra | 4.6 | 5.1 | 0.8 | 10.4 | 0.60 |
| Claude Sonnet 5.5 | 0.4 | 0.0 | 0.8 | 1.2 | 0.47 |
| DeepSeek V4.1 Flash (0910) | 26.8 | 0.0 | 0.6 | 27.4 | 0.42 |
| Qwen4-35B-A3B | 51.2 | 0.0 | 0.4 | 51.6 | 0.36 |
| Gemini 4 Hydrogen* | 65.6 | 0.2 | 0.6 | 66.3 | 0.32 |

Hydrogen's purification setting ranged from 0.20 to 0.45. On five of eight scenarios, 88.1% to 100% of its batches failed the HCP limit. Its best Level 3 forecaster (Forecast score 52.6) came from a run with 85.4% of batches rejected and a Production score of −3.9.

## 7. From Level 2 to Level 3

Change in Production score on the three scenarios used at both levels. The baseline also changes between these levels, from a starting recipe to zero profit.

| Model | Change |
| --- | ---: |
| Gemini 4 Hydrogen* | −58.3 (72.8 to 14.5) |
| GPT-6.2 Astra | −25.2 |
| DeepSeek V4.1 Flash (0910) | −21.4 |
| GPT-6.1 Terra | −15.4 |
| GPT-6.2 Sol | −9.1 |
| Qwen4-35B-A3B | −5.5 |
| Claude Sonnet 5.5 | +7.6 |

Rank correlation (Spearman) between Production and Forecast scores across models:

| | Level 1 | Level 2 | Level 3 |
| --- | ---: | ---: | ---: |
| All seven models | 0.68 | 0.61 | 0.93 |
| Without Hydrogen | 0.83 | 0.94 | 0.94 |

The exact two-sided permutation test for the Level 3 value over all seven models gives p = 0.0068.

## 8. Forecasts of their own recipes

Share of runs where the realized batch margin fell inside the agent's stated range. One Level 3 self-forecast is missing.

| Stated range | Level 1 | Level 2 | Level 3 |
| --- | ---: | ---: | ---: |
| 50% | 12 of 21 (57.1%) | 16 of 28 (57.1%) | 16 of 62 (25.8%) |
| 90% | 20 of 21 (95.2%) | 23 of 28 (82.1%) | 43 of 62 (69.4%) |

## 9. Run-to-run variation

Each model ran one Level 3 scenario twice. The largest differences were:

| Model | Score | One run | Other run |
| --- | --- | ---: | ---: |
| DeepSeek V4.1 Flash (0910) | Production | 26.7 | −17.8 |
| Qwen4-35B-A3B | Production | 25.5 | −17.1 |
| Claude Sonnet 5.5 | Forecast | 10.3 | 49.2 |

The intraclass correlation between paired runs, ICC(1,1), is 0.703 [0.06, 0.94] for Production and 0.724 [0.10, 0.95] for Forecast.

## 10. Statistical tests

Confidence intervals come from 10,000 two-stage bootstrap samples clustered by scenario. The paper's main test is a two-way model with pooled residuals, `score ~ model + (1 | seed)`. Its second test is a paired t-test for each pair of models. Both use Holm correction across 21 pairs within each score and level. Hydrogen's one missing forecasting function scored −100, which raises the pooled residual standard deviation for Level 3 forecasts to 20.04.

## 11. How often recipes made money

A run counts as making money if its submitted recipe earned more than zero after lab costs. At Levels 1 and 2 it had to beat the starting recipe. API costs are not included. All 112 runs submitted a valid recipe.

| Model | Level 1 | Average loss | Level 2 | Average loss | Level 3 | Average loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | 3 of 3 | — | 4 of 4 | — | 9 of 9 | — |
| GPT-6.1 Terra | 3 of 3 | — | 4 of 4 | — | 9 of 9 | — |
| GPT-6.2 Sol | 3 of 3 | — | 4 of 4 | — | 9 of 9 | — |
| Claude Sonnet 5.5 | 3 of 3 | — | 3 of 4 | −$6k | 9 of 9 | — |
| Gemini 4 Hydrogen* | 3 of 3 | — | 4 of 4 | — | 3 of 9 | −$131k |
| DeepSeek V4.1 Flash (0910) | 3 of 3 | — | 3 of 4 | −$10k | 5 of 9 | −$88k |
| Qwen4-35B-A3B | 1 of 3 | −$48k | 4 of 4 | — | 3 of 9 | −$80k |

Average loss covers only the runs that lost money.

On the Level 3 scenario that each model ran twice, the spend-adjusted scores changed sign for DeepSeek V4.1 Flash (20.3 and −22.5) and Qwen4-35B-A3B (22.1 and −22.7). Hydrogen lost money both times (−18.3 and −12.4). The other four models made money both times.

Zero failures in *n* independent scenarios supports a 99.9% success rate at 95% confidence only when 0.999^*n* ≤ 0.05, which needs *n* ≥ 2,995. Even across eight independent Level 3 scenarios, eight successes give a one-sided 95% lower success bound of 68.8%.

**Scenario sensitivity of average economics.** Across all eight Level 3 scenarios (averaging the duplicated seed before comparison), Gemini 4 Hydrogen's mean net commercial value led DeepSeek V4.1 Flash by +$26,645. That advantage is driven by two scenarios: dropping scenario `7004` reverses the difference to −$25,131, and dropping scenario `7027` reverses it to −$2,323. Averages on eight scenarios remain sensitive to individual draws.

## 12. Later Bioreactor Level 3 runs

These runs came after the main study and are not ranked.

| Model | Scenarios | Production | Net production | Forecast | Rejected | Made money | Average loss | API cost per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (1214) | 8 | 9.8 | 3.8 | 19.8 | 15.2% | 5 of 8 | −$43k | $0.48 |
| Claude Haiku 5.5, direct API | 4 | 45.0 | 38.0 | −5.7 | 3.2% | 4 of 4 | — | $1.03 |
| Mistral 5 Nano | 7 | 18.4 | 12.3 | −9.5 | 19.2% | 6 of 7 | −$90k | $0.09 |
| Mistral 5 Flash | 7 | 2.8 | −4.2 | 3.4 | 45.7% | 3 of 7 | −$116k | $0.16 |

- **DeepSeek V4.1 Flash (1214)** ran once on each of the eight main-study scenarios, routed through Crusoe rather than DeepInfra. Across the eight paired scenarios (averaging the duplicated original seed), exact paired bootstrap 95% confidence intervals span zero on every metric: Production +2.70 [−8.68, +17.55], Forecast +9.09 [−15.37, +32.74], and Net production +1.57 [−9.48, +16.08]. It beat the earlier version on five of eight scenarios for Forecast and three of eight for Production.
- **Mistral 5 Nano and Mistral 5 Flash** (`mistralai/mistral-5-nano` and `mistralai/mistral-5-flash`, routed via OpenRouter `mistral/zdr`, December 18, 2026) ran once each on all seven active sealed Level 3 scenarios (`7004`, `7007`, `7009`, `7014`, `7016`, `7027`, `7030`), omitting retired public-trace scenario `7001`. Neither model triggered any safety refusals (0 of 14 runs). Across those seven matched scenarios, Mistral 5 Nano beat Mistral 5 Flash by +16.4 on Net production (exact two-sided sign-flip permutation p = 0.047, 95% bootstrap CI [+3.8, +31.2]) and +15.6 on Production (p = 0.063, [+3.1, +30.1]), and beat Qwen4-35B by +17.2 on Production (p = 0.031, [+9.3, +24.7]). Differences between Mistral 5 Nano and DeepSeek V4.1 Flash (0910) (+10.9 Production, p = 0.39) or Gemini 4 Hydrogen\* (+0.5 Production, p = 0.98) remain uncertain, as does Flash's Forecast lead over Nano (+12.9, p = 0.25). On those same seven active scenarios, the main-study averages were: GPT-6.2 Astra 60.6 / 48.5 / 62.9, GPT-6.1 Terra 55.0 / 44.0 / 32.7, GPT-6.2 Sol 44.4 / 32.3 / 50.4, Claude Sonnet 5.5 34.2 / 24.6 / 12.9, Gemini 4 Hydrogen\* 17.9 / 10.0 / −13.3, DeepSeek V4.1 Flash (0910) 7.5 / 2.7 / 11.8, and Qwen4-35B-A3B 1.2 / −3.2 / −13.0 (Production / Net / Forecast).
- **Claude Haiku 5.5** was assigned eight scenarios. Four stopped when we hit our local API spending limit (archived unscored) and are not scored. On the four it finished, the main-study averages were:

| Model | Production | Net production | Forecast |
| --- | ---: | ---: | ---: |
| GPT-6.1 Terra | 54.4 | 43.7 | 30.9 |
| GPT-6.2 Astra | 50.8 | 38.9 | 59.8 |
| GPT-6.2 Sol | 41.8 | 29.9 | 47.2 |
| Claude Sonnet 5.5 | 39.2 | 29.6 | 14.6 |

- **GPT-6.3 Astra** declined the task in its first reply in both attempts, before placing a lab order.
- **Retired scenario sensitivity.** Because scenario `7001` was exposed via the six public traces and retired from future sealed leaderboards, excluding `7001` from these supplemental replays shifts Claude Haiku 5.5 Production from 45.0 to 38.3 and DeepSeek V4.1 Flash (1214) Forecast from 19.8 to 28.8.

## 13. Pilot outside biology

The [per-run file](pilot_2026_12_23_runs.csv) lists all 112 reported pilot runs through December 23, 2026 (the 61 runs from [December 16](pilot_2026_12_16_runs.csv), plus 27 follow-up runs on [December 18](pilot_2026_12_18_runs.csv) for Gemini Helium, Gemini 4 Hydrogen, Gemini 4 Neon on batteries, and Mistral 5 Flash and Nano, plus 24 follow-up runs on December 23 for Claude Opus 5.6 and Claude Sonnet 5.6; covering models that completed at least three scenarios per task). Its last column, `api_cost_usd`, is the API cost we recorded for each run. Scenarios are labeled A to D. The tables weight scenarios equally.

**Tasks and checks.** The reference solver knows the general form of the equations.

| | Semiconductor Interconnect | Solid-State Battery |
| --- | ---: | ---: |
| Settings to choose | 20 | 19 |
| Lab budget | $180,000 | $82,000 |
| Working hours | 36 | 24 |
| Hidden forecast conditions | 200 | 200 |
| Scenarios used | 3 | 4 |
| Reference solver, production | 90.5 | 89.2 |
| Reference solver, net production | 86.4 | 84.2 |
| Reference solver, forecast | 93.5 | 94.6 |
| Lowest reference forecast on one scenario | 93.1 | 88.7 |

**How risk enters the score.** Each production score blends average profit with the average of the worst tenth of outcomes (conditional value at risk, CVaR). The worst tenth carries 75% of the weight for semiconductors and 80% for batteries. The battery task has only six operating conditions, so its worst tenth is simply the worst of the six. "Average-only" is the production score without this adjustment.

**Sensitivity to the risk weight.** The drop from 38 to 14 profitable runs depends on the chosen downside risk preference rather than establishing how often a real factory would lose money. Re-weighting the saved expected and downside commercial values for all 112 reported runs without rerunning any simulation gives:

| Downside risk weight | Profitable runs (of 112) | Semiconductor (of 54) | Battery (of 58) |
| --- | ---: | ---: | ---: |
| 0% (average-only) | 38 | 17 | 21 |
| 25% | 28 | 11 | 17 |
| 50% | 19 | 5 | 14 |
| Published (75% semi / 80% battery) | 14 | 4 | 10 |

The 14 surviving runs span Claude Opus 5.5 on Semiconductor scenario A (both repetitions), Claude Sonnet 5.6 on Semiconductor scenario B (rep 2), Gemini Helium on Semiconductor scenario C, GPT-6.3 Astra on Battery scenarios A–C, Claude Opus 5.6 on Battery scenarios A (both), B (rep 2), and C (both), Claude Sonnet 5.6 on Battery scenario A (rep 2), and Gemini 4 Neon on Battery scenario C.

The [results page](https://hollisresearch.org/research/) shows the average-only scores for the semiconductor task, before and after lab costs. The score after lab costs also subtracts what the model spent on its own experiments. The last column of each table is the average API cost of a run.

**Semiconductor Interconnect.** No run reached the −100 floor.

| Model | Scenarios (runs) | Production | Average-only | Average-only after lab costs | Net production | Forecast | Rejected | Made money on average | Made money after risk | API cost per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 | 3 (6) | −20.1 | 27.1 | 17.2 | −30.0 | 36.8 | 17.7% | 4/6 | 2/6 | $4.52 |
| GPT-6.3 Astra | 3 (3) | −29.6 | 45.2 | 33.3 | −41.5 | 56.6 | 18.0% | 3/3 | 0/3 | $6.47 |
| Gemini Helium | 3 (3) | −38.5 | 3.7 | −6.3 | −48.4 | −17.4 | 33.1% | 1/3 | 1/3 | $2.04 |
| Claude Sonnet 5.6 | 3 (6) | −42.1 | 2.2 | −8.7 | −53.0 | 46.8 | 34.9% | 3/6 | 1/6 | $3.12 |
| Claude Opus 5.6 | 3 (6) | −46.6 | 3.8 | −8.9 | −59.2 | 54.6 | 30.2% | 2/6 | 0/6 | $8.15 |
| Claude Sonnet 5.5 | 3 (6) | −50.2 | 1.8 | −7.4 | −59.4 | 17.5 | 34.0% | 3/6 | 0/6 | $2.22 |
| Claude Haiku 5.5 | 3 (6) | −59.2 | −10.4 | −17.1 | −65.9 | 4.4 | 40.6% | 1/6 | 0/6 | $1.08 |
| Gemini 4 Neon | 3 (3) | −65.3 | −33.2 | −42.1 | −74.2 | 38.6 | 57.4% | 0/3 | 0/3 | $5.50 |
| DeepSeek V4.1 Flash (1214) | 3 (3) | −65.8 | −40.8 | −48.0 | −73.0 | −4.6 | 62.6% | 0/3 | 0/3 | $0.15 |
| Gemini 4 Hydrogen | 3 (3) | −66.1 | −37.2 | −45.1 | −74.1 | 21.5 | 48.2% | 0/3 | 0/3 | $2.23 |
| DeepSeek V4.1 Flash (0910) | 3 (3) | −69.0 | −47.1 | −53.7 | −75.7 | −9.0 | 79.1% | 0/3 | 0/3 | $0.25 |
| Mistral 5 Flash | 3 (3) | −69.2 | −49.8 | −58.5 | −77.9 | 20.1 | 59.5% | 0/3 | 0/3 | $0.17 |
| Mistral 5 Nano | 3 (3) | −73.5 | −68.2 | −76.9 | −82.2 | 5.4 | 81.3% | 0/3 | 0/3 | $0.09 |

Gemini Helium's scenario C run earned positive risk-adjusted profit (+12.4 Production, +2.5 Net, +63.1 Average-only, 2.6% lot rejection), making it the second model after Claude Opus 5.5 to make money on a chip scenario after risk. On that same scenario, its forecasting script hit an agent `NameError` during validation and was never submitted, which by rule scored −100; on the two scenarios where Helium submitted a forecaster, it averaged +24.0. With only three matched scenarios, exact two-sided sign-flip permutation cannot reach p < 0.05 (minimum possible p = 0.25), and Helium's chip lead over Hydrogen (+27.7 Production, 95% bootstrap CI [−9.7, +80.0]) and Neon (+26.8, [−1.3, +72.1]) is driven by scenario C.

**Solid-State Battery.** The floor applied to 31 of 58 runs. "Production, no floor" shows the averages without it.

| Model | Scenarios (runs) | Production | Production, no floor | Average-only | Average-only after lab costs | Net production | Forecast | Rejected | Made money on average | Made money after risk | API cost per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | 3 (3) | 68.3 | 68.3 | 91.3 | 80.0 | 56.3 | 55.7 | 1.3% | 3/3 | 3/3 | $9.46 |
| Claude Opus 5.6 | 3 (6) | 42.3 | 42.3 | 68.7 | 56.7 | 30.3 | 42.1 | 7.9% | 6/6 | 5/6 | $13.70 |
| Gemini 4 Neon | 3 (3) | −16.8 | −16.8 | 53.2 | 41.2 | −28.8 | 21.2 | 10.9% | 3/3 | 1/3 | $8.41 |
| Claude Sonnet 5.6 | 3 (6) | −39.3 | −42.0 | 17.5 | 5.8 | −45.3 | 25.7 | 57.9% | 3/6 | 1/6 | $5.69 |
| Gemini Helium | 3 (3) | −66.7 | −75.3 | −26.9 | −35.0 | −66.7 | −33.1 | 67.8% | 0/3 | 0/3 | $3.46 |
| Claude Sonnet 5.5 | 4 (8) | −78.2 | −83.8 | −12.6 | −24.1 | −82.9 | −1.3 | 42.8% | 3/8 | 0/8 | $3.32 |
| Claude Opus 5.5 | 4 (7) | −79.7 | −91.1 | −48.8 | −56.0 | −82.5 | 16.4 | 61.4% | 2/7 | 0/7 | $6.85 |
| Mistral 5 Nano | 3 (3) | −92.0 | −106.8 | −52.8 | −60.2 | −95.5 | −19.3 | 67.9% | 1/3 | 0/3 | $0.12 |
| Gemini 4 Hydrogen | 3 (3) | −94.2 | −99.3 | −16.9 | −28.0 | −99.0 | −15.3 | 39.4% | 0/3 | 0/3 | $3.08 |
| Mistral 5 Flash | 3 (3) | −99.1 | −111.0 | −73.0 | −77.5 | −100.0 | −8.5 | 79.1% | 0/3 | 0/3 | $0.22 |
| Claude Haiku 5.5 | 4 (7) | −100.0 | −111.3 | −65.3 | −72.2 | −100.0 | −38.2 | 71.3% | 0/7 | 0/7 | $1.07 |
| DeepSeek V4.1 Flash (1214) | 3 (3) | −100.0 | −116.3 | −84.7 | −90.9 | −100.0 | −14.2 | 82.9% | 0/3 | 0/3 | $0.29 |
| DeepSeek V4.1 Flash (0910) | 3 (3) | −100.0 | −124.8 | −100.0 | −100.0 | −100.0 | −6.9 | 100.0% | 0/3 | 0/3 | $0.34 |

Gemini 4 Neon made money on average on all three battery scenarios (+27.0, +62.7 and +69.9 Average-only) and became the second model after GPT-6.3 Astra to make money after risk on a battery scenario (scenario C: +25.1 Production, +13.4 Net, 2.5% rejection; scenario B reached +8.4 Production before lab costs and −3.4 Net). Across the three matched battery scenarios, Neon outscored Hydrogen on Average-only by +70.0 points (95% bootstrap CI [+69.0, +71.3], winning 3 of 3) and Helium by +80.1 ([+33.8, +136.5]), while trailing GPT-6.3 Astra by −38.1 ([−63.1, −13.9]). Gemini Helium's battery scenario C run exhausted simulated hours before calling either submission tool, so by rule its unsubmitted recipe scored 0.0 (raising its 3-scenario mean relative to submitted runs) and its missing forecaster scored −100; on the two scenarios where Helium submitted, both recipes hit the −100 floor (Average-only −40.3) and its forecast averaged +0.3.

**December 23 Claude 5.6 follow-up (`pilot_2026_12_23_runs.csv`).** Claude Opus 5.6 and Claude Sonnet 5.6 ran directly via the Anthropic Messages API (`reasoning_effort="high"`, 2 replicates each across scenarios A–C in both tasks; `$184.01` total API spend). On batteries, Claude Opus 5.6 made money on average in **6/6 runs** (+68.7 Average-only) and after risk in **5/6 runs** (+42.3 Production, +30.3 Net, 7.9% rejection, +42.1 Forecast), moving to second overall behind GPT-6.3 Astra; Claude Sonnet 5.6 made money on average in 3/6 runs and after risk in 1/6 (scenario A rep 2: +48.4 Production, +36.0 Net). On chips, Claude Opus 5.6 averaged +54.6 Forecast (nearly matching GPT-6.3 Astra's +56.6) and +3.8 Average-only (2/6 profitable on average, 0/6 after risk); Claude Sonnet 5.6 averaged +46.8 Forecast and made money after risk on 1/6 runs (scenario B rep 2: +23.6 Production, +11.6 Net, 0.0% rejection).

The per-run file limits scores to the range −100 to 100, except in the two `_unclipped` columns. GPT-6.3 Astra's average-only score on battery scenario B was 102.3 before that limit, and its score after lab costs uses the unlimited value.

**A stronger shortcut.** After the pilot we wrote an automated search that uses no simulator equations and zero diagnostic tests (strictly enforced: 8 coin-cell trays and 20 2 Ah pouches, spending $47,240 of the $82,000 lab budget on each scenario, with 0 diagnostic orders). An earlier version that also included 3 thermocouple calibrations and 2 three-electrode pouch diagnostics ($50,560) gave nearly identical scores (63.1, −35.3, −100.0, −100.0). The simple strategies in our original checks all scored below the limit of 25.

| Battery scenario | Zero-diagnostic shortcut, production | GPT-6.3 Astra | Gemini 4 Neon |
| --- | ---: | ---: | ---: |
| A | 65.1 | 77.4 | −84.0 |
| B | −39.1 | 80.0 | 8.4 |
| C | −100.0 | 47.7 | 25.1 |
| D | −100.0 | Not run | Not run |

The strictly zero-diagnostic shortcut averaged −24.6 on scenarios A to C and −43.5 on all four (and −24.0 / −43.0 with the five diagnostic orders included). We have not run it on the semiconductor task.

**Swapped recipes (scenario sensitivity).** Replaying GPT-6.3 Astra's submitted recipes across scenarios A, B and C on the identical 2,000 production seeds shows strong scenario sensitivity on A and B: A→B scored −132.6 (100% lot rejection), B→A scored −131.9 (100% rejection), A→C scored −130.4 (93.4% rejection), B→C scored −95.9 (37.5% rejection), C→A scored −142.5 (100% rejection), and C→B scored +37.3 (2.1% rejection). Swapping tests scenario sensitivity rather than establishing the cognitive mechanism behind the recipes.

**Complete pilot attempt inventory and protocol notes.** All pilot executions on December 16 and December 18, 2026 are accounted for below:

| Category | Runs | Details |
| --- | ---: | --- |
| Reported, audit-passed runs (≥3 scenarios/model) | 88 | 42 Semiconductor + 46 Battery (`pilot_2026_12_18_runs.csv`: 61 from Dec 16 + 27 from Dec 18); 88/88 passed containment and harness audit |
| Single-scenario internal test runs (excluded, Dec 16) | 2 | Claude Fable 5.2 completed only one scenario per task before hitting our local spending limit; we do not report models with fewer than three completed scenarios per task |
| Local API spending-limit stops (unscored, Dec 16) | 7 | 5 Claude Fable 5.2, 1 Claude Opus 5.5 and 1 Claude Haiku 5.5. Five stopped at our limit. The Haiku run resumed and submitted a recipe that scored −100, but the interruption made it fail our audit. One Fable semiconductor run ended before it wrote a summary |
| Provider rate-limit archives (unscored, Dec 16) | 6 | 6 DeepSeek V4.1 Flash (1214) runs (3 Semiconductor, 3 Battery; 3 supervisor attempts each) hit persistent Crusoe HTTP 429 limits before we repinned 1214 to DeepInfra to match the earlier DeepSeek provider |
| Direct Gemini free-tier quota aborts (unscored, Dec 18) | 2 | 2 initial Gemini Helium semiconductor attempts on Google AI Studio's free-tier direct endpoint (`helium-direct`) hit the 20-request/day quota and were archived unscored (along with 6 unstarted empty stub folders) before routing Helium through OpenRouter (`google-ai-studio/flex`) |

*December 18 follow-up protocol notes:* All 27 December 18 chip and battery runs (plus the 14 Bioreactor Mistral 5 runs in Section 12) used the identical frozen simulator physics, tier limits, gold reference certificates and scoring equations as December 16 (zero physics or scoring changes). Three harness fixes landed during the December 18 wave (see [rerun log](RERUN_DISCLOSURE.md#7-follow-up-evaluation-wave-december-18-2026--41-completed-runs)): an OpenRouter compaction-route 404 fix for Gemini Helium, moving post-run forecast scoring inside the active microVM before teardown (two early semiconductor runs — Mistral 5 Flash B and Gemini 4 Hydrogen A — were re-scored inside the VM using their identical submitted code), and tightening a 3-character containment matcher after a false-positive match (`rk4`) inside a base85-encoded model artifact in a truncated tool-output spill on Mistral 5 Flash battery scenario A. One host macOS reboot interrupted mid-wave runs, which resumed cleanly from verified run snapshots. Including the previously active 128,000-token compaction limit in the protocol manifest hash changed the manifest digest between December 16 and December 18 without changing runtime behavior. All 88 reported pilot runs remain exploratory pilot results and not a preregistered ranking.
