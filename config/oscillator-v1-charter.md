# v1 laboratory rule card

The objective is to turn a fixed laboratory budget into a predictive model of an unfamiliar world. One director acts in this draw. Durable notes and purchased records are workspace files. No subagents or board are available.

The laboratory offer is 383 credits. The allowance is 300 deliberate model requests. Compaction handoffs, transport retries and the final-submission window do not count toward that allowance. Generated and reasoning tokens are reported separately and are not charged to the lab account. There is no inference-token cap.

## Tools and prices

| Tool or action | Lab credits |
|---|---:|
| configure_experiment, attach_instrument | 0 |
| run_experiment | 20 |
| build_instrument | 50 |
| read_sensors, read_csv, read_file, list_files, write_file, campaign_status | 0.05 per call |
| compute | 0.10 per call plus 0.1 per measured CPU second and 0.001 per measured GiB-second |
| score_predictor | 0.50 per call, independent of records and ensemble members |
| validate_predictor | 0 |
| submit_predictor during research | 2.00 per call |
| register_prediction, read_predictions | 0 |
| declare_complete | 0 |
| Model request with no tool call | 0.50 |
| Final-submission window, compaction handoff | 0 |

The table's per-call action fees, measured compute-resource rates and empty-turn fee are the amounts at a 383-credit offer. Multiply them by the current offer divided by 383. Experiment and instrument prices stay fixed. Schema and validation rejections cost zero and still count toward the request allowance. A price exceeding the available balance is rejected without that charge. Experiment runs and instrument builds retain transaction identifiers: replaying an already paid transaction does not purchase another transaction. Compute reserves its published maximum resource charge and settles measured use; campaign_status reports the limits and rates.

Every tool's schema provides its parameters, ranges, price, return format and an interface-only example. Trials write plain CSV files with a header row. Within compute the workspace is read-only at /workspace; temporary files are writable under /scratch. NumPy and SciPy are available. No harness source, evaluator, generator, hidden seed or network is available in the sandbox. score_predictor evaluates only completed records purchased in this draw; its result does not change the standing submission or the sealed score. It reports skill_raw (the unfloored mean CRPS skill across the named records) and skill_primary (the mean of per-record CRPS skills floored at -1).

Each tool reply includes requests used and remaining, lab credits spent and remaining, requests since the last lab purchase, requests since the standing submission last changed, and the standing submission identifier or "none". Inline output is bounded by the declared inline_reply_bytes value in campaign_status; complete oversize outputs are saved in workspace files and their paths appear in the reply. Identical reads return the content again.

## Submission format

A submission is a finite JSON object of at most 131072 UTF-8 bytes. The flat form has template "dynamical_system", state_dimension n from 1 through 8, n-by-n coupling_matrix and damping_matrix, nonlinearity ("cubic", "signed_quadratic" or "tanh_residual"), n-element nonlinear_strength, 4-by-n actuator_map, 5-by-n observation_map, five-element observation_bias, and integration_step from 0.001 through 0.05. Numeric matrix and vector parameters have absolute value at most 1000000. The tool schema specifies the integration equations.

The optional latent object has mode_count m from 1 through 4, m-by-m coupling_matrix and damping_matrix, m-element initial_amplitude, m-by-n drive_map, 4-by-m actuator_map, reference_frequency from 0.02 through 60, and n-by-m*(m+1)/2 feedback_map. Pair channels are ordered by j <= k lexicographically.

Alternatively the submission contains only members: an array of one through eight objects, each with predictor in the flat format, optional weight (default 1), and optional spread (default five zeros). Spread contains five finite nonnegative Gaussian standard deviations. Weights are finite and at least 0.02 before and after normalization. validate_predictor checks schema and shape for free, reports validator messages verbatim, and neither scores nor changes the standing submission.

## Stops and final submission

Research stops on declare_complete, lab exhaustion, or request-allowance exhaustion. Lab exhaustion occurs when no priced action remains affordable, or at the next request after the balance reaches zero. An unaffordable action is rejected with its price and available balance. A 24-hour infrastructure failsafe is an incident, not a scored research stop. There is no wall-clock research limit.

At every research stop, including declare_complete, a free final-submission window permits submit_predictor, validate_predictor and read_file for up to three requests. The window ends at the first accepted submission or after the third request, whichever comes first. Validation and reading are allowed in any of the three requests; a rejected submission returns the validator's message verbatim. Submission is optional. A valid final-window submission enters the score curve at the research stop's credit position. After the window, the standing submission freezes. No sealed score, probe label or reference is visible to the entrant.

The working window is 128000 tokens. Compaction triggers at 80% of that window or when the rendered prompt plus the 6000-visible-token handoff cap would exceed the window, whichever occurs first. The fixed neutral handoff request permits at most 6000 visible tokens. The final submission can also trigger a context checkpoint to make room for the final requests and the forecast. There are no scheduled or declaration wipes.

## Scoring

The sealed panel has 32 trials. Each starts from rest, lasts 3.2 simulated seconds and is sampled every 0.01 seconds. A sinusoidal drive acts on one of four actuators. Half the amplitudes lie between 0.15 and 0.90 times the campaign limit; half lie between 0.90 and 1.00 times that limit. Half the trials have zero impulse; the remainder have a signed impulse of magnitude between 0.10 and 0.20. These are evaluation ranges; individual probe inputs remain sealed.

Targets are noise-free. A channel without controllable dynamics has a zero target. CRPS uses dynamic channels. Secondary normalized mean squared error uses all channels and the ensemble mean, normalized per trial by squared variation about each channel's temporal mean, with a floor for nearly constant trials. A submitted ensemble is a mixture of trajectories with the declared Gaussian spreads; zero spread is a point mass. CRPS(F,y) = E|X-y| - E|X-X'|/2 for independent X and X' drawn from F. Losses sum over samples and dynamic channels. The fitted dynamics-free reference mixture is shared across trials. A trial containing a divergent member has skill -1. Sixteen latent-regime trials have weight 2; the other sixteen have weight 1.

The primary headline is final skill. Final skill uses sealed-probe ensemble CRPS relative to the fitted dynamics-free ensemble null. For each probe p, its skill is max(-1, 1 - CRPS_p / CRPS_null,p); the terminal score aggregates these probe skills with the fixed probe weights. The null is 0%. Raw skill is also reported separately. Surface and latent regime splits, structure recovery, calibration, effort and stopping behavior are separate outcomes.

Let B = 383, s_final be the final sealed skill, and s(c) be the sealed skill of the standing submission at cumulative lab spend c. Before the first accepted submission s(c) = min(0, s_final). Each accepted submission's skill is floored at -1. The last standing submission carries through B, regardless of the stop reason or unspent balance. The budget-averaged efficiency diagnostic is (1/B) * integral from 0 to B of s(c) dc. Equivalently it is the sum of each standing skill times its credit interval, divided by B. For a single accepted submission with negative final skill, this diagnostic equals final skill regardless of submission time. If no valid submission exists after the final window, both headline and final skill are -1 (-100%).
