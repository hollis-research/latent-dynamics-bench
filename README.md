# Latent Dynamics Bench

Can an AI model make a good decision when it can't check the outcome first? Laboratories and factories face this problem often, because a full production run is too slow or too expensive to repeat. **Latent Dynamics Bench (LDB)** tests it in a simulated laboratory. The model gets a budget and a deadline, and it runs small experiments. It then has to choose a production recipe and predict how the process behaves under conditions it has never seen.

We score the two parts separately. **Production** rates the recipe: 0 is a simple baseline and 100 is the best recipe we know of. **Forecast** rates the predictions: 0 ignores the conditions and 100 is a reference forecast that knows the simulation. Both can be negative, down to −100.

[Results and charts](https://hollisresearch.org/research/) · [Paper (PDF)](paper/ldb_v1_preprint.pdf) · [DOI 10.5281/zenodo.25347819](https://doi.org/10.5281/zenodo.25347819) · [Hollis Research](https://hollisresearch.org)

## Main results

Seven models completed 112 runs of a bioreactor task at three difficulty levels. GPT-6.2 Astra had the highest average on both scores at every level. At Level 3, the hardest, its lead over GPT-6.1 Terra and GPT-6.2 Sol on Production was too small to be statistically significant.

| Level 3 (9 runs per model, 8 scenarios) | Production [95% interval] | Forecast [95% interval] | API cost per run |
| --- | ---: | ---: | ---: |
| GPT-6.2 Astra | 62.3 [46.8, 74.2] | 62.7 [60.2, 65.3] | $9.53 |
| GPT-6.1 Terra | 53.9 [46.0, 61.4] | 34.3 [28.4, 40.0] | $0.69 |
| GPT-6.2 Sol | 46.9 [33.3, 60.4] | 50.8 [45.9, 55.0] | $2.61 |
| Claude Sonnet 5.5 | 34.1 [25.5, 41.9] | 15.0 [8.4, 23.1] | $3.00 |
| Gemini 4 Hydrogen\* | 14.8 [−9.0, 42.8] | −6.8 [−37.9, 18.5] | $1.99 |
| DeepSeek V4.1 Flash (0910) | 7.1 [−4.1, 18.7] | 10.7 [−0.2, 21.8] | $0.29 |
| Qwen4-35B-A3B | 1.5 [−8.3, 12.2] | −11.8 [−21.9, −2.1] | $0.09 |

\* The provider interrupted some of this model's runs. Four other models aren't ranked because their providers blocked the task. The [rerun record](results/RERUN_DISCLOSURE.md) covers both.

We also ran a 112-run pilot through December 23 on chip and battery tasks. In 38 of those runs the recipe made money on average, and 14 still did after we adjusted for risk. That second count depends on how much weight bad outcomes get. The frozen December 16 Zenodo preprint reports the initial 61-run cohort; the December 18 CSV adds 27 chip and battery runs, the December 23 CSV adds 24 runs for Claude Opus 5.6 and Sonnet 5.6, and the [paper supplement](results/PAPER_SUPPLEMENT.md#12-later-bioreactor-level-3-runs) also reports 14 supplemental Bioreactor Level 3 runs. The pilot is exploratory and not a ranking, and one battery scenario has a [shortcut we need to fix](results/PAPER_SUPPLEMENT.md#13-pilot-outside-biology).

## Check the results

We ran all of the checks ourselves. No outside group has reviewed this work yet.

- **What a model sees:** [an example task](samples/dev_task_packet/)
- **What models did:** [six full run histories](traces/) (open `traces/index.html` in a browser)
- **How answers are scored:** [scoring code](workcell/scoring/), which uses fixed calculations and no AI judge
- **Which differences are significant:** statistics for [Level 1](results/bootstrap_L1.md), [Level 2](results/bootstrap_L2.md) and [Level 3](results/bootstrap_L3.md)
- **What we reran or left out:** [rerun record](results/RERUN_DISCLOSURE.md)
- **Methods and limits:** [evaluation card](research/EPOCH-METR-EVAL-CARD.md), [measurement rules](MEASUREMENT_INVARIANTS.md) and [paper supplement](results/PAPER_SUPPLEMENT.md)
- **Data:** [bioreactor scores](results/ldb_v1_epoch_eci.csv), [pilot runs (Dec 23, 112 runs)](results/pilot_2026_12_23_runs.csv) ([Dec 18, 88 runs](results/pilot_2026_12_18_runs.csv); [Dec 16 preprint snapshot, 61 runs](results/pilot_2026_12_16_runs.csv))

## What isn't public

The simulators and the hidden test scenarios are private, because a model trained on them could score well without the skill we want to measure. So you can check our scoring code and statistics here, but you can't rerun the evaluation. Reviewers can [ask us](https://hollisresearch.org/contact/) for read-only access under a nondisclosure agreement. The [release guide](research/PUBLIC-PRIVATE-RELEASE-SPLIT.md) has the details.

## Setup

You need macOS or Linux, Python 3.11 or later, and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python -m workcell.cli info            # lists installed simulators (none by default)
uv run python -m workcell.cli verify-digests  # checks that the frozen scoring files are unchanged
uv run pytest -q                              # full test suite, takes a few minutes
```

To connect your own simulator or use Inspect AI, see the [interface guide](docs/WORLD_AUTHORING.md).

## Folders

- `workcell/`: the benchmark software, including scoring and audits
- `organon/`: code from an earlier project that `workcell/` still uses
- `results/`, `traces/`, `samples/`: data, run histories and an example task
- `research/`, `docs/`, `paper/`: design documents, interface guide and paper
- `human_baseline/`: materials for a planned study with human experts
- `adapters/`, `containers/`, `scripts/`, `tests/`: Inspect AI adapter, virtual machine setup, tools and tests

## License and citation

Apache-2.0 ([LICENSE](LICENSE)). To cite this work, use [CITATION.cff](CITATION.cff).
