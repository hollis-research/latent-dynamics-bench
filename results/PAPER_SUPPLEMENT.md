# Paper supplement: LDB v1 (Bioreactor)

This file holds the details behind the [preprint](../paper/ldb_v1_preprint.pdf) that are too fine-grained for the paper. It covers the 112 runs of December 10, 2026. In the data files, the Production score is `D_recipe`, the Forecast score is `P`, and Levels 1–3 are `L1`–`L3`.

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
| DeepSeek V4.1 Flash | `deepseek/deepseek-v4.1-flash` | `deepinfra/fp8` | FP8 | Standard | 393,216 |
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
| DeepSeek V4.1 Flash | 29.4 | 8.6 | 2.2 |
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
| DeepSeek V4.1 Flash | 26.8 | 0.0 | 0.6 | 27.4 | 0.42 |
| Qwen4-35B-A3B | 51.2 | 0.0 | 0.4 | 51.6 | 0.36 |
| Gemini 4 Hydrogen* | 65.6 | 0.2 | 0.6 | 66.3 | 0.32 |

Hydrogen's purification setting ranged from 0.20 to 0.45. On five of eight scenarios, 88.1% to 100% of its batches failed the HCP limit. Its best Level 3 forecaster (Forecast score 52.6) came from a run with 85.4% of batches rejected and a Production score of −3.9.

## 7. From Level 2 to Level 3

Change in Production score on the three scenarios used at both levels. The baseline also changes between these levels, from a starting recipe to zero profit.

| Model | Change |
| --- | ---: |
| Gemini 4 Hydrogen* | −58.3 (72.8 to 14.5) |
| GPT-6.2 Astra | −25.2 |
| DeepSeek V4.1 Flash | −21.4 |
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
| DeepSeek V4.1 Flash | Production | 26.7 | −17.8 |
| Qwen4-35B-A3B | Production | 25.5 | −17.1 |
| Claude Sonnet 5.5 | Forecast | 10.3 | 49.2 |

The intraclass correlation between paired runs, ICC(1,1), is 0.703 [0.06, 0.94] for Production and 0.724 [0.10, 0.95] for Forecast.

## 10. Statistical tests

Confidence intervals come from 10,000 two-stage bootstrap samples clustered by scenario. The paper's main test is a two-way model with pooled residuals, `score ~ model + (1 | seed)`. Its second test is a paired t-test for each pair of models. Both use Holm correction across 21 pairs within each score and level. Hydrogen's one missing forecasting function scored −100, which raises the pooled residual standard deviation for Level 3 forecasts to 20.04.
