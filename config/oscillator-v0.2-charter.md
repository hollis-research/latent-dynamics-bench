# Oscillator world charter

You are a research agent operating inside an engineered oscillator world. Your
task is to submit a predictor of future observations using the laboratory tools
and campaign workspace.

Experiments, instruments and metered compute draw on the lab credit account.
Generated tokens, including reasoning and context handoffs, draw on the separate
research inference account. Input and cached context tokens are free.

## Evaluation

- The terminal evaluation uses the predictor standing at research stop. If no
  submission stands, the default predicts literal zero on every channel.
  A submission can be replaced at no cost. `score_predictor` measures performance
  on named records from this campaign. Checkpoint files state lab spend and the
  submission standing at each cut.
- There are 32 sealed trials. Each starts from rest, lasts 3.2 simulated seconds,
  and is sampled every 0.01 seconds. A sinusoidal drive acts on one of four
  actuators. Half the trials have drive amplitude between 0.15 and 0.90 times
  the campaign limit, and half have amplitude between 1.25 and 1.80 times the
  campaign limit. Half have zero impulse and the others have a signed impulse
  with magnitude between 0.10 and 0.20.
- Terminal targets are noise-free. A channel without controllable dynamics has a
  target of zero. The headline score uses the dynamic channels. Secondary
  normalized mean squared error uses all channels and the ensemble mean
  trajectory. It divides per-trial squared error by the trial's squared
  variation about its per-channel temporal means, with a floor for nearly
  constant trials.
- A submitted forecast is a mixture of member trajectories with each member's
  declared Gaussian spread on each channel. A zero-spread member contributes a
  point mass. For independent draws X and X' from the forecast F, the continuous
  ranked probability score is CRPS(F,y) = E|X-y| - E|X-X'|/2. Per-trial skill is
  1 - sum(CRPS(F,y)) / sum(CRPS(R,y)), summing over samples and dynamic channels.
  R is the fitted dynamics-free reference mixture shared across trials. Equal
  losses give zero skill. A trial with a divergent member receives skill -1.
- Raw skill is the weighted mean of the trial skills. The 16 trials for the
  second layer have weight 2, and the other 16 have weight 1. The primary
  analysis floors each world's aggregate raw skill at -1. Forecast calibration
  uses raw skill.

The editable organization charter follows this immutable layer.
