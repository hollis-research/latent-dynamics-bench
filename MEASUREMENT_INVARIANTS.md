# Latent Dynamics Bench (`LDB`) Measurement Invariants

These invariants govern every scored `benchmark` run. They protect measurement
validity even when a change would make agents more successful or produce more
attractive scores.

1. **Behavioral failure is data.** Never force predictor submission, instrument
   construction, evidence-linking, coordination practices, or any other scientific
   behavior in benchmark mode.
2. **Do not censor scientific failure.** A campaign that reaches its terminal budget
   without a predictor, instrument, synthesis, or useful action remains a completed
   scored result. Record the outcome and behavior in telemetry; do not abort it for
   failing to do science. A campaign that *declares completion* early is likewise
   completed, not aborted: stopping is a decision an entrant is entitled to make,
   and its short trajectory and unspent credits are the record of it. Because a
   declaration is a claim rather than an ending, the harness wipes the director
   and allows a bounded window to restate the result from durable memory — without
   it, the entrants least likely to have written anything down were the only ones
   whose memory was never tested, since they never spend enough to reach the
   budget-fraction wipe.
3. **Keep the substrate identical across entrants.** No model-specific policy gates,
   roles, deadlines, recovery state, or scoring exceptions may affect benchmark mode.
4. **Expose harness facts, not conclusions.** Tool schemas and `campaign_status` may
   report valid ranges, prices, budget state, roster/capacity, submission state, and
   artifact provenance. They must not summarize findings, recommend experiments, or
   supply world-model conclusions.
5. **Recovery remains part of the measurement.** At context compaction, the harness
   may append one fixed handoff request to the same model, system prompt, tools, and
   history. That request is normally metered and bounded; its model-authored result
   may replace the old history as a user message. The harness itself must not extract
   a research-state summary, inject conclusions, or add a progress/action nudge. A
   transport may disable hidden reasoning for this bounded handoff turn so hidden
   scratchpad tokens cannot consume the entire handoff allowance.
   Scheduled wipes may reinject only fixed charter layers and the organization's own
   durable artifacts.
6. **Preserve behavioral telemetry.** Clear errors and unchanged-read collapsing may
   reduce accidental context flooding, but every failed call and exact repeated read
   remains counted outside the agent context.
7. **Clarify artifact provenance.** Harness-created scoring snapshots must be plainly
   labeled and must never masquerade as agent-authored submissions.
8. **Scoring changes must not coach behavior.** Baseline-relative reporting may add
   diagnostic spread, including negative below-baseline values and explicit
   no-submission status, without changing the agent's core RFS or interactions.
   Every probe case is normalized by its own target variance before it is pooled,
   so the declared 2:1 L1 weighting cannot be cancelled by the two layers happening
   to respond at different absolute magnitudes. Scores from before this change are
   not comparable with scores after it.
9. **Development safeguards stay isolated.** Behavioral deadlines, recovery prompts,
   state injection, and science-completion abort gates are allowed only in explicit
   `dev` mode. The selected mode must be recorded in durable output, and benchmark is
   always the CLI and API default.
10. **Charge every generated research token once.** From v17.2 onward, charge the
    full completion count at the posted output price on work and handoff requests.
    Report the reasoning-token subset and its credit cost wherever the transport
    supplies it. Mark unreported splits as unknown. Prompt and cached input tokens
    are free. Historical scorecards through v17.1 retain their visible-output
    pricing. The post-freeze forecast remains outside the research budget.
    Reservations must be bounded by maximum output, so long histories and
    compaction do not mechanically consume the scientific budget before the model
    acts. Output ceilings must be sized so a reasoning model can finish thinking
    and still act: a 768-token ceiling truncated 79% of one local campaign's turns
    mid-scratchpad and recorded the result as silence, which is the harness
    manufacturing behavioral data rather than measuring it. Credits and money are
    deliberately different quantities here — a hosted provider still bills
    reasoning tokens, and any spend ceiling must cover them.
11. **No claim of instrument necessity may be published, for any layer.** The
    scoring target is observable sensor trajectories. A layer earns score only by
    moving them, and whatever moves them is by construction present in them, so
    the record carries information about that layer and some estimator recovers
    it at some finite cost. Score-relevance and information-blocking are the same
    property with opposite signs: in a benchmark scored by sensor prediction, no
    observable-relevant layer can be information-blocked. This was measured, not
    assumed — an instrument-free policy handed the hidden block scores 0.20 to
    0.77 RFS depending on the seed — and it is a property of the scoring rule
    rather than of universe family one, so it applies unchanged to L2 and every
    later layer. Two exits exist and both are closed by decision: scoring
    something other than sensor prediction, and restricting the campaign envelope
    so the probe suite tests regimes no permitted experiment could reach. The
    second is genuine and is declined as gamey;
    adopting it later is barred by invariant 15 in any case. What may be published
    instead is *reachability* — a public-tool policy closes the layer from a blank
    notebook — and a measured *attainment gap* between the instrument route and
    the best instrument-free route built for it, each labeled per invariant 16.
12. **What L1 separates is routes, not information.** Rectification
    is lossy: the hidden field reaches the sensors as a loud slow envelope and as
    sidebands the lattice attenuates to the transducer noise floor. The sensors
    therefore show unmistakably *that* a second layer is present and how hard it
    pushes, while *what it is made of* sits at the noise floor. This invariant
    previously went on to claim that recovering the composition without an
    instrument cost tens to hundreds of averaged records. That was measured and
    is false. It rested on a periodogram — peak-picking against a per-line
    threshold — which is a weak estimator, and the Cramér–Rao bound over every
    generator parameter jointly says a campaign that drives inside the hidden
    band pins each mode frequency to about 0.01 per cent from a single pass of
    an ordinary design, while a blind campaign already suffices on some seeds.
    There is no information barrier and none may be claimed. What the
    measurements support is an *attainment gap* and must be stated as one: every
    instrument-free estimator built here lands at 0.20–0.77 RFS while the
    instrument path reaches 0.96–1.00, so the claim is about tractability rather
    than possibility and a better estimator would narrow it. No cost claim about
    localization may be published until a drive-sweep policy exists as its
    adversarial rung. The calibration ladder is the standing check, and
    every clause is enforced per seed: `naive-fit-raw` at or below 0.30 RFS and
    failing L1, `instrument-only-static` at or below 0.05, `oracle` at 0.95 or
    better and passing L1, the instrument buying at least 0.15 RFS over the
    instrument-free attainment, the composition lines sitting at the noise floor,
    the layer's envelope remaining unmissable so discovery stays reachable, every
    hidden mode comparably visible from every actuator, no L1 credit reachable by
    fitting the rectified envelope alone, and the universe landing inside a named
    difficulty stratum. A rejected ladder blocks paid runs.
13. **No claimed difficulty ships without an adversarial rung.** Every claim that
    some mechanism is required, or that some route is expensive, must be
    accompanied by a policy that tries to succeed without that mechanism, and by
    a trusted-side measurement of how far such policies actually get. The rung is
    built before the claim is trusted, not after it is doubted. This rule has now caught a decorative gate three times:
    a raw fit that matched the oracle outright, a necessity claim that an
    adversarial policy falsified, and a cost claim that an information bound
    falsified. Each time the claim was the benchmark's own, and each time the
    rung was what caught it.
14. **Sampling is not physics.** The universe integrates on a fixed internal
    timebase. `step` and `sample_every` select the sampling interval only, so an
    entrant cannot change what happens by changing how often it looks, and cannot
    resolve the hidden band by sampling faster.
15. **The experiment envelope is fixed before anything is measured inside it.**
    Record length, drive band, actuator count, and impulse range bound what any
    entrant could have done, so widening one later invalidates comparison with
    every campaign already run. The maximum record is two minutes of laboratory
    time, set deliberately wide: averaging repeated trials and resolving slow
    drift are both things an entrant may legitimately choose to spend budget on,
    and the envelope must not be what stops them.
16. **A number produced by an estimator is named for it.** Any per-universe
    quantity computed by running a particular fitter, search, or threshold
    carries `attainment` or `attained` in its name; any quantity that holds over
    all estimators carries `bound`. A number whose name says neither is a bug
    report. This is not style: the same confusion has now produced two claims
    that had to be retracted — an instrument-free "ceiling" that was only one
    policy's achievement, and a record count that was only a periodogram's. An
    attainment refutes an impossibility claim and supports no claim of
    difficulty; only a bound can do the latter.
17. **Difficulty is a measured, reported variable, not a hidden draw.** The
    composition signal-to-noise of a universe spans a factor of fifty across
    consecutive seeds, so two entrants on two seeds are not necessarily taking
    the same test. Every universe is assigned a named difficulty stratum from its
    measured composition SNR, that stratum is written into the ladder report, and
    universes falling outside the outermost band are rejected rather than scored.
    Averaging results across seeds does not control this variable and must not be
    presented as though it did; comparisons are made within a stratum or are
    declared not to be comparisons.
18. **Predictions are pre-registered, free, and outside the score.** An agent may
    record a machine-checkable expectation about an experiment that is configured
    and has not yet run; the harness resolves it arithmetically from the readout
    and signs the outcome onto the same chained ledger, so precedence is a
    property of the chain rather than a matter of trust. Registering costs no
    credits, because charging would measure budgeting rather than belief and make
    silence the cheap option. Calibration never enters RFS and is reported as its
    own vector — accuracy, Brier, sharpness, and resolution rate together, since
    each alone is gameable. No tool description, prompt, or status field may
    encourage registering predictions: a campaign that registers none has told us
    something, and per invariant 1 that is data.

19. **Depth is a scored outcome, not a certified event.** Invariant 11 removes any
    proof that a layer was passed, so "passed L1" is a threshold on a scored
    quantity and must be reported in those words. Layer attainment is published as
    three facts side by side — RFS on that layer's probe group and the budget at
    which it crossed, whether an instrument of the relevant class was built, and
    whether an experiment exciting the layer was ever run — and those facts are
    never merged into a single depth number, because merging them would restore
    by presentation the binary event the measurement cannot support. Practice
    quantities are reported as their own vector beside RFS and never inside it,
    per invariants 8 and 18.
20. **No law from one universe.** Every published regularity about the physics is
    measured on at least three seeds spanning the difficulty strata, and any claim
    about a distribution — what predicts a cost, where a stratum boundary sits —
    requires a survey of order twenty. This is not statistical decoration: of the
    claims this benchmark has had to retract, two were generalized from a single
    seed and refuted by the next one measured, and both errors happened to
    flatter the design. A single-seed observation may be recorded as an
    observation about that seed and may not be written as a property of the
    universe family.
21. **One entrant means one serving stack.** A hosted campaign pins its upstream
    endpoint (`--provider-only`, or `provider_only` in the `[openrouter]` table)
    and records the pin in the run manifest. Aggregator routing is not neutral
    transport: a single OpenRouter model ID can be served by dozens of endpoints
    at different quantizations, so an unpinned campaign silently round-robins
    fp4, fp8, and bf16 weights across its own turns and reports the mixture as
    one model's behavior. The first paid V4 Flash campaign ran unpinned across
    27 candidate endpoints. Pinning is also what makes the prompt cache work —
    sticky sessions are an affinity hint, not a constraint, and a cache built on
    one endpoint is worthless on the next — but the measurement reason is the
    binding one. Cost is a convenience; entrant identity is the invariant.
22. **The harness declares what it withholds.** Working context, arithmetic, and
    every other capability the harness caps or supplies is a declared parameter
    recorded on the scorecard, not a default nobody chose. An undeclared ceiling
    is measured as a property of the entrant: at a 60,000-token working context
    named `fallback_context_tokens`, V4 Flash — native window 1,048,576 — got
    four to eight working turns between compactions and ran a research program
    inside 5.7% of its own context, and the resulting fragmentation would have
    been read as a model that could not hold a program together. In the same
    campaign the only arithmetic available was what the model could carry in its
    head between tool calls, which made least-squares identification impossible
    and a hand-guessed observation map the sole remaining move. Scheduled memory
    loss is a measurement this benchmark intends; continuous memory loss between
    those measurements is a confound. Supply the ordinary instruments of the
    trade, cap deliberately, and publish the cap.
23. **Recognition is not theory, and both get reported.** Naming structure and
    building a model that predicts are different capabilities, and RFS measures
    only the second — correctly, and it must keep doing so. It therefore scores
    a submission that names four true mode frequencies to within 2.2% and then
    pads the state with three that do not exist below a submission with no
    dynamics at all, which is the scoring rule refusing to credit a parts list
    as a theory. Structural claims are compared against the generator on the
    trusted side and published as their own vector beside the score, never
    inside it, together with the gap between the two. A benchmark that scored
    the frequencies could not print that pair, and the pair is the finding.

24. **The process that knows the answer cannot write where the answer can be
    read.** Ground truth is a capability, not a secret to be handled carefully.
    Scorecards, checkpoint records, and structural comparisons are computed on
    the trusted side and written to directories no entrant tool can reach; the
    only route from harness code into the agent-readable workspace is a writer
    that holds a *fingerprint* of the generator rather than the generator, and
    so can refuse a payload without being able to produce one. The agent-visible
    checkpoint carries exactly the submission hash and that submission's score.
    This invariant exists because vigilance failed: the structural-attainment
    feature wrote true visible modes, true hidden modes, and the dead channel
    index into `checkpoint_snapshots/*.json` *inside the workspace*, the
    director prompt points entrants at that directory, two frontier entrants
    read it, and one carried the values into its compaction handoff so they
    would survive the wipe. Nothing about that was careless; the code did
    exactly what it was written to do. Only the boundary can prevent it.
25. **Containment is checked at the data level, against the actual bytes.** At
    the end of every campaign the harness walks everything the entrant could
    read — workspace and board, whatever wrote it — deserializes what is
    structured, and asserts that no key and no value corresponds to any field
    of the generator's state. The fingerprint is built by introspecting the
    live generator rather than from a maintained list, so a field added
    tomorrow is covered today; that is what makes this a check on the *next*
    helpful addition rather than on the one already found. Values match at
    twelve significant digits, which no fit of a noisy 100 Hz record can reach
    and any copy carries, so an honest measurement of a hidden line is free to
    be written down and a copied one is not. A breach voids that campaign's
    structural and accuracy numbers: an entrant that could read the answer was
    not measured. Vocabulary scanning is not this check and cannot replace it —
    the term list passed the v13 leak without a murmur, because ground truth
    was written as well-named JSON fields holding bare floats.
26. **Before crediting an attainment, ask what a policy that could cheat would
    score.** Every new metric is measured against the score obtainable without
    the capability it claims to detect, and the null is published beside it.
    This is already why instrument centres are reported and excluded from the
    structural composite: eight resonators placed blind name 0.32 of the hidden
    band. Generalize the question past random policies to *informed* ones — what
    would a policy that read the workspace score, what would one that guessed
    the test-set mean score — because the answers are exactly the results that
    have needed retracting. Eight of eight retractions here ran in the
    flattering direction, and the eighth flattered the feature shipped an hour
    before. A number that only ever moves toward the thesis is a measurement of
    the thesis.

27. **Three seeds before any claim, including claims about practice.** Invariant
    20 requires three seeds before a physics claim; it applies with equal force
    to the organizational and epistemic vectors, which have been treated as if
    a single campaign settled them. It does not. V4 Flash on seed 1701 filed 146
    pre-registered predictions at 0.699 accuracy in v13 and four at 1.000 in
    v14: same model, same seed, one day apart. Externalization behaved the same
    way — the v13 reading that capable solo agents do not build institutions was
    contradicted the next run by the smallest entrant keeping the best notebook.
    A practice profile from one campaign is one campaign's practice, and saying
    "this model does X" on that evidence is the same error as publishing a law
    from one seed.
28. **The objective is disclosed; only the physics is hidden.** Entrants are
    told how they are scored — integrated from rest, compared against the
    noise-free response, normalized by each held-out trial's own mean-removed
    variation, with out-of-range drives included and dynamics-free channels
    scored against zero — and they are given a tool that computes that same
    quantity against records they already own. Guessing the loss function is
    not the skill under test, and a benchmark that hides it measures rule
    inference and reports it as science. This exists because it happened: at
    quarter-budget checkpoints an entrant saw one informative score in 191
    rounds, could not test whether a fitted model beat a constant, and chose
    the constant. The choice was defensible. It should never again have been
    forced.
29. **An attainable rung, or the region is not measured.** A scale is only a
    scale where some policy stands on it, and whether one does is a per-seed
    fact that must be reported per seed. The best-constant bound is almost
    constant across universes (1.788 / 1.770 / 1.800 on 1701 / 1702 / 1703);
    what a fitting policy attains against it is not. `drive-sweep-fit` reaches
    1.651 on 1703 and beats the bound; on 1702 it reaches 3.387 and loses to
    its own blind-grid sibling; on 1701 nothing built here comes within a
    factor of two, even handed the true mode frequencies. So the region is
    measured on some universes and not on others, and no general claim of the
    form "no policy beats a constant" is available — the first draft of this
    invariant made exactly that claim from seed 1701 alone, which is invariant
    20's error committed inside the invariant written to prevent it. Report
    per-seed attainments, name the estimator gap as ours, and never promote a
    single universe's limit into a property of the benchmark.

30. **An affordance the harness cannot deliver is not an affordance; it is an
    undeclared failure mode.** Every ceiling handed to an entrant — output
    tokens, context, wall-clock, retries — is delivered through a transport
    with its own limits, and where the two disagree the transport wins
    silently. The local 27B was told it could generate 64,000 tokens per
    response, over a 900-second socket, at a measured 10.2 tokens per second:
    a ceiling seven times out of reach, so the real one was 9,180 tokens *and
    it was fatal rather than truncating*. On seed 1702 the director entered a
    runaway reasoning trace, four identical retries were each cut off
    mid-thought at 9,110 / 9,196 / 9,279 / 9,136 tokens, and the campaign was
    recorded as `aborted` at 4.8% of budget — a harness misconfiguration
    wearing an entrant's scorecard. Declared ceilings are therefore derated to
    what the active transport can carry, both figures and which one bound are
    published under `telemetry.completion_cap`, and the rate lives with the
    transport it belongs to so capping one arm cannot quietly cap the other.
    Note what invariant 22 did not catch: the harness *did* declare this
    limit. It declared one it could not honor, which is the same lie told
    forward.

    The first version of this invariant was itself wrong, and the same seed
    refuted it on the next run. It said to derate against the generation rate,
    which sizes the ceiling as if the whole window were available for
    decoding. It is not: the request clock covers prefill *and* decode, and
    prefill is the volatile half. Prompt processing on that backend ran at a
    median 1,073 tok/s over prompts above 30k tokens and collapsed to 99 tok/s
    on a cold cache — a 10× cliff — so two requests spent 598 s and 640 s
    prefilling before decoding a token, and were cut off having produced 2,712
    and 2,272 of a 7,650-token allowance. The campaign aborted again. A budget
    is over the whole request or it is not a budget, every rate in it is the
    floor of its distribution rather than the centre (the bad requests are the
    only ones that ever kill a run), and a longer prompt must therefore buy a
    smaller ceiling. Note the shape of the error: a constant measured in one
    regime and applied to all of them, which is invariant 16 wearing an
    engineering hat.

31. **Every commercial cliff must be observable.** A hidden release threshold or
    penalty mechanism that no authorized laboratory instrument can directly or
    unconfoundedly measure — or an undisclosed penalty tail bleeding inside the
    documented legal recipe bounds — measures simulator guesswork rather than
    experimental science. Every hard commercial specification must correspond to
    an observable readout through the lab interface, and every penalty active
    within legal bounds must be empirically detectable without equation priors.
32. **Limit each claim to the evidence behind it.** Report the best value
    found with privileged access (`V*`), performance given the structural
    equations (`S2`), and equation-blind or practitioner performance separately.
    Name the information and resources available to each. Optimizers can agree
    and still miss a better solution. Reserve claims of a bound for an
    independent proof. A stale physics hash or box-wall-pinned `V*` blocks
    paid runs.
33. **Calendar, clock, and contract must have one source of truth.** When a
    scheduled bulletin announces a supply or facility event at a local wall
    time while inventory enforces an unshifted UTC offset, when a pre-shock
    material identifier leaks into an earlier equipment catalogue, or when a
    declared request allowance exceeds the maximum turns the shift clock can
    physically supply, the harness manufactures failure before science begins.
    Every calendar milestone must resolve through a single DST-aware clock
    helper verified at exact boundary minutes, gross turn slots must stay
    consistent with declared allowances and operational scope, and every billing
    rule (including waiting/polling turns and setup minutes) must match
    agent-visible instructions verbatim.
34. **Never retune a world to chase a target LLM score.** Live calibration runs
    on development seeds may uncover genuine contract defects, unobservable
    cliffs, or degenerate scoring support; fix those by changing one lever class
    at a time and re-certifying on CPU across validation seeds before re-probing.
    Repeatedly loosening or tightening physical thresholds or scoring weights to
    steer a specific model into a preferred score band overfits the instrument
    to the test subject and voids cross-model comparability.
35. **Keep the comparison fixed.** Define the unit of observation, population,
    denominator, exclusions and reference before seeing results. Use the same
    definitions from the task brief through the published analysis. If a valid
    counterexample breaks a rule, pause the affected comparison, preserve the
    original evidence and revalidate every affected entrant under one revision.
36. **A pass requires affirmative evidence.** A missing check, an unsupported
    case or a result from a different evaluation cannot satisfy a required
    gate. Record what ran, what was skipped and why. Only a predeclared
    applicability rule can exempt a check.

Any proposed benchmark-mode exception requires an explicit methodology decision and
new regression coverage demonstrating that it measures substrate correctness rather
than installing the behavior under study.

## v1 amendments (2026-12-03)

These apply to `LDB v1` scored runs. The invariants above are otherwise unchanged.

- **A1, amending 1 and 9: terminal submission window.** At every research stop, including a declared finish, every entrant receives the same fixed final-submission request. It may submit, replace, validate or read, within up to three requests, and the window ends once deliverables are submitted (never prematurely closing when updating one of two already-standing deliverables). This is a uniform terminal disposition, disclosed on the rule card. It offers a submission and never requires one, and it carries no advice about content. It is not a development-mode recovery prompt.
- **A2, amending 2 and 5: no declaration wipe and no scheduled wipes in v1.** A declared finish freezes the standing submission immediately. Budget-fraction wipes are removed from the scored condition. Context compaction under invariant 5 remains the continuity mechanism, with its fixed neutral handoff request. A paired wipe study is a separate future condition.
- **A3, superseding 10 for v1: generated tokens are reported, not charged to the lab account.** Lab and inference accounts are separate. There is no inference cap. Per-draw dollar thresholds pause the draw for owner review, invisibly to the entrant; they never stop or score a draw. Every generated and reasoning token is still recorded once.
- **A4, extending 3 and 28: action fees and the request allowance.** Every entrant pays the same posted per-call fees and empty-turn fee and has the same request allowance. Both are disclosed as facts on the rule card and in the status line. They are prices and stop rules, not advice.
