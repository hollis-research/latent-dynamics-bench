# Public and restricted materials

[Latent Dynamics Bench v1](../README.md) includes the software that runs and scores an evaluation, together with the evidence behind the published results. The simulator and hidden test cases are distributed separately. **A public checkout alone cannot reproduce the official runs from scratch.**

## What you can check

| Question | Public materials |
| --- | --- |
| What information did a model receive? | The [development example](../samples/dev_task_packet/) includes the original instructions. It is separate from the hidden tests. |
| What did the models do? | The [six public run histories](../traces/) show selected runs. The [rerun disclosure](../results/RERUN_DISCLOSURE.md) explains exclusions, interruptions and retries. |
| How were scores calculated? | Review the [scoring code](../workcell/scoring/), [measurement rules](../MEASUREMENT_INVARIANTS.md) and [evaluation card](EPOCH-METR-EVAL-CARD.md). |
| How much do scores vary? | The [results](../results/) include scenario-level summaries, statistical reports and pairwise comparisons. |
| Which version was evaluated? | The [paper](../paper/ldb_v1_preprint.pdf) ([DOI 10.5281/zenodo.25347819](https://doi.org/10.5281/zenodo.25347819)), [test specifications](../results/tier_specifications.json) and [validation summary](../results/pre_run_gate_summary.json) identify the release and checks. |

## What remains restricted

A seed is a number that identifies a simulated scenario. The public results list seed numbers so readers can match observations across reports. Those numbers alone do not reveal the underlying test cases. The simulator implementation, hidden scenario data and unreleased prototypes remain restricted to limit training on the evaluation.

The published run histories use seed `7001`. Hollis Research retired it from future hidden evaluations once the histories became public. See the [seed policy](../results/RERUN_DISCLOSURE.md#6-seed-lifecycle--contamination-policy).

Independent reviewers can [contact Hollis Research](https://hollisresearch.org/contact/) to request read-only access under a nondisclosure agreement. The availability of review access does not imply that an external organization has audited or endorsed the results.

## Software and versioning

The public package includes the evaluation framework (`workcell/`), the Inspect AI adapter, the human study materials and the reporting tools. The framework discovers separately installed simulation packages through Python’s `workcell.worlds` entry points. See the [interface reference](../docs/WORLD_AUTHORING.md).

LDB v1 covers Bioreactor revision 2, Levels 1–3. A change to simulated physics, equipment or level specifications requires a new simulation revision. Changes to the scoring rules, evaluation framework rules or hidden evaluation require a new benchmark version. See the [versioning policy](BENCHMARK-PILLARS.md#release-and-versioning).

When citing a result, give the benchmark version, simulation revision, difficulty level and source commit. Use the paper and data from the same release. A matching file hash identifies a version of a file. It cannot establish that the evaluation design is valid.
