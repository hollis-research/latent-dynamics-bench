# Measurement rules

These rules govern every scored run of Latent Dynamics Bench. They protect the comparison between models, so they hold even when breaking one would make the scores look better.

Our code, reports and result files cite the rules by number (for example, "Invariant 27"), so a number never moves. Numbers 12, 14 and 29 belonged to an earlier project and are retired. The longer original text is in this file's git history.

**1. Behavioral failure is data.** In benchmark mode, never force a model to submit a forecast, run a control, link its evidence or follow any other scientific practice.

**2. Failed runs count.** A run that uses up its time or budget without a useful result is complete and gets a score. So does a run that the model ends early. Never abort a run for doing poor science.

**3. Treat every model the same.** No model gets its own rules, roles, deadlines, recovery steps or scoring exceptions.

**4. Report facts, not conclusions.** Tools and status messages may give prices, valid ranges, remaining budget and capacity, submission status and where a file came from. They must not summarize findings, recommend experiments or draw conclusions about the simulated world.

**5. Recovering from a full context is part of the test.** When a conversation grows too long, the harness may send one fixed request for handoff notes to the same model, with the same system prompt, tools and history. The model's own notes then replace the old history. The harness must not write the summary itself, add conclusions or nudge the model to act. The request is metered and bounded. Hidden reasoning may be turned off for that one reply so that it cannot use up the space for the notes.

**6. Keep the full record of behavior.** Clear error messages and collapsed repeat reads are allowed, but every failed call and every exact repeat is still counted outside the model's view.

**7. Label what the harness made.** A scoring snapshot created by the harness must never pass for the model's own submission.

**8. Scoring must not coach.** Extra diagnostics, such as scores below the baseline or an explicit "no submission" status, may sit beside the main scores. They may not change those scores or what the model sees. Scores from before and after a scoring change are not comparable.

**9. Keep development aids out of scored runs.** Deadlines, recovery prompts, injected state and rules that stop a run for poor progress are allowed only in explicit development mode. Benchmark mode is always the default, and the mode is saved with the result.

**10. Count every generated token once.** Report the reasoning share when the provider supplies it, and mark it unknown when the provider does not. Output limits must leave a reasoning model room to finish thinking and still act. (Amendment A3 covers cost.)

**11. Never claim that an instrument is necessary.** Forecasts are scored on quantities the lab can observe. Anything that affects the score therefore leaves a trace in the data, and some method could recover it. Publish what was reached with the instrument and what was reached without it, named as rule 16 requires. Do not place hidden conditions where no permitted experiment could reach just to support such a claim.

**13. Test every difficulty claim with a shortcut.** Before claiming that a method is required or a route is expensive, build a strategy that tries to succeed without it and measure how far it gets.

**15. Fix the limits before measuring.** Budgets, hours, equipment ranges and other limits decide what any model could have done. Widening one later makes earlier runs incomparable.

**16. Name a number for how it was produced.** A value reached by running a particular solver, search or threshold is an *attainment*. A value that holds for every possible method is a *bound*. An attainment can disprove a claim that something is impossible, but only a bound can show that it is hard.

**17. Measure difficulty and report it.** Scenarios differ in difficulty, so each one gets a named difficulty band from a measured property, and scenarios outside the outermost band are rejected. Averaging across scenarios does not control for difficulty. Compare within a band, or say plainly that the numbers are not a comparison.

**18. A model's own predictions are free and stay out of the score.** This covers predictions recorded before an experiment and the forecast of its own result requested after submissions close. Report their accuracy and calibration separately. No tool or prompt may encourage a model to register predictions during a run.

**19. Depth is a score, not a certificate.** Report the score on each part of the task beside what the model built and which experiments it ran. Do not merge them into a claim that a level was "passed". Measures of scientific practice stay outside the main scores.

**20. No general claim from one scenario.** A claim about the simulated world needs at least three scenarios that span the difficulty bands. A claim about a distribution needs about twenty. Anything seen in one scenario is reported as an observation about that scenario.

**21. One model means one serving setup.** Every hosted run pins its upstream provider and records the pin. The same model ID can be served at several numerical precisions, so unpinned routing would mix them and report the mixture as one model.

**22. Declare every limit we set.** Working context, computing time, output length and the tools we supply are recorded with the result. Otherwise a limit of ours looks like a weakness of the model. Supply the ordinary tools of the trade, cap them deliberately and publish the cap.

**23. Naming a mechanism is not the same as predicting it.** Report structural claims beside the forecast score, never inside it.

**24. The process that knows the answer cannot write where a model can read.** Scorecards and comparisons with the hidden truth are computed on the trusted side, in directories that no model tool can reach. Code that writes to the model's workspace holds a fingerprint of the hidden parameters, not the parameters, so it can refuse a leak but cannot cause one.

**25. Check for leaks in the data itself.** At the end of every run, scan everything the model could read and compare each name and value with the simulator's hidden state. Build the list from the live simulator, so that new fields are covered automatically. Values match at twelve significant digits, which a copy has and a fit to noisy data does not. A match voids the run's scores. Searching for suspicious words does not replace this check.

**26. Ask what a cheat would score.** Measure every new metric against the score available without the ability it claims to detect, including by an informed guesser, and publish that number beside it.

**27. Three seeds before any claim.** Rule 20 applies equally to claims about how a model works. One run shows what happened in that run. It does not show what the model usually does.

**28. Disclose the objective and hide only the physics.** Models are told how they are scored, in enough detail to test their work on data they already have. Guessing the scoring rule is not the skill under test.

**30. Promise only what the system can deliver.** Output tokens, context, time and retries must fit what the connection can carry in the worst case, counting the time to read the prompt as well as the time to write the reply. Where the two disagree, lower the limit and publish both figures.

**31. Every commercial penalty must be observable.** Each release limit needs a lab measurement that can reveal it, and any penalty inside the allowed recipe range must be detectable without knowing the equations.

**32. Limit each claim to its evidence.** Report separately the best value found with full access to the simulator (`V*`), the result of a solver that knows the form of the equations (`S2`), and results from methods or people without that knowledge. Say what each one was given. Two optimizers can agree and still miss a better answer, so call something a bound only with an independent proof. An outdated simulator hash, or a `V*` stuck at the edge of the allowed range, blocks paid runs.

**33. One source of truth for the clock, the calendar and the contract.** Every date goes through one clock helper that handles daylight saving time and is tested at the exact boundaries. The request allowance must fit the time available. Billing rules, including fees for waiting and setup, must match the model's instructions word for word.

**34. Never tune a world to reach a target score.** Trial runs on development seeds may expose real defects, such as a penalty no one could observe. Fix those one kind of change at a time, then repeat the validation checks before testing again. Adjusting thresholds until a particular model lands in a preferred range makes the benchmark about that model.

**35. Keep the comparison fixed.** Define the unit of observation, population, denominator, exclusions and reference before seeing results, and use the same definitions from the task brief through to the published analysis. If a valid counterexample breaks a rule, pause the affected comparison, keep the original evidence and recheck every affected model under one revision.

**36. A pass needs evidence.** A missing check, an unsupported case or a result from another evaluation cannot satisfy a required check. Record what ran, what was skipped and why. Only a rule declared in advance can exempt a check.

An exception in benchmark mode needs an explicit decision about method, plus a regression test showing that it corrects the measurement instead of building in the behavior under study.

## Amendments for version 1 (December 3, 2026)

- **A1, amending rules 1 and 9: closing submissions.** Whenever a run ends, including when the model declares it finished, every model gets the same fixed request to submit its work. It has up to three replies in which it may submit, replace, validate or read. The window ends once both deliverables are in, and updating one of two existing deliverables does not end it early. The instructions describe this window. It offers a submission, never requires one and gives no advice about content.
- **A2, amending rules 2 and 5: no scheduled memory wipes.** Declaring a run finished freezes the current submission at once. The only loss of context is the handoff described in rule 5.
- **A3, replacing the cost part of rule 10: tokens are reported, not charged to the lab budget.** Lab spending and API spending are separate accounts, and there is no cap on model usage. Our dollar thresholds may pause a run for our review without the model seeing it. They never stop or score a run.
- **A4, extending rules 3 and 28: fees and request limits.** Every model pays the same posted fee per call and per empty turn and has the same request allowance. The instructions and the status line state both as facts. They are prices and stopping rules, not advice.
