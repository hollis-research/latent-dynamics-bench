"""Trusted v17 Gaussian-mixture scoring and the seed's dynamics-free attainment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import json
import math

import numpy as np

from organon.labos.checkpoint import PredictorDSLError, RestrictedPredictor
from organon.sim.engine import ProbeSuite


MIN_WEIGHT = 0.02
MAX_MEMBERS = 8
_ERF = np.frompyfunc(math.erf, 1, 1)
_SQRT_TWO_OVER_PI = math.sqrt(2 / math.pi)


def _weights(values, *, max_members=MAX_MEMBERS):
    w = np.asarray(values, dtype=float)
    if (w.ndim != 1 or not 1 <= len(w) <= max_members or
            not np.all(np.isfinite(w)) or np.any(w < MIN_WEIGHT - 1e-15)):
        count = "eight" if max_members == MAX_MEMBERS else str(max_members)
        raise PredictorDSLError(f"expected one to {count} finite weights, each at least 0.02")
    w = w / w.max()
    w /= w.sum()
    if np.any(w < MIN_WEIGHT - 1e-15):
        raise PredictorDSLError("each normalized weight must be at least 0.02")
    return w


@dataclass(frozen=True)
class EnsemblePredictor:
    members: tuple[RestrictedPredictor, ...]
    weights: tuple[float, ...]
    spreads: tuple[tuple[float, ...], ...]

    def trajectories(self, times, **drive):
        """Return all member trajectories, or None when any member diverges."""
        try:
            return np.asarray([member.predict_trajectory(times, **drive) for member in self.members])
        except PredictorDSLError as exc:
            if str(exc) == "dynamical predictor integration diverged":
                return None
            raise

    @classmethod
    def from_payload(cls, payload: Mapping) -> EnsemblePredictor:
        if not isinstance(payload, Mapping):
            raise PredictorDSLError("predictor payload must be an object")
        try:
            wire = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise PredictorDSLError("predictor payload must be finite JSON data") from exc
        if len(wire.encode("utf-8")) > RestrictedPredictor.MAX_PAYLOAD_BYTES:
            raise PredictorDSLError("predictor payload is too large")
        if "members" in payload:
            entries = payload["members"]
            if set(payload) != {"members"} or not isinstance(entries, list):
                raise PredictorDSLError("ensemble must contain a members array")
        else:
            entries = [{"predictor": payload}]
        if not 1 <= len(entries) <= MAX_MEMBERS:
            raise PredictorDSLError("expected one to eight ensemble members")
        members, weights, spreads = [], [], []
        for entry in entries:
            if (not isinstance(entry, Mapping) or "predictor" not in entry or
                    set(entry) - {"predictor", "weight", "spread"}):
                raise PredictorDSLError("invalid ensemble member fields")
            predictor = RestrictedPredictor.from_payload(entry["predictor"])
            weight = entry.get("weight", 1.0)
            spread = entry.get("spread", [0.] * predictor.output_count)
            if type(weight) not in (int, float):
                raise PredictorDSLError("weight must be a number")
            if (not isinstance(spread, (list, tuple)) or len(spread) != predictor.output_count
                    or any(type(s) not in (float, int) or s < 0 for s in spread)):
                raise PredictorDSLError("spread must be one nonnegative number per output")
            try:
                members.append(predictor)
                weights.append(float(weight))
                spreads.append(tuple(float(s) for s in spread))
            except OverflowError as exc:
                raise PredictorDSLError("ensemble parameters must be finite numbers") from exc
        return cls(tuple(members), tuple(_weights(weights)), tuple(spreads))


def _folded_normal(delta, scale):
    """E|N(delta, scale**2)| and its location and spread derivatives."""
    if not np.any(scale):
        return np.abs(delta), np.sign(delta), np.zeros_like(delta)
    with np.errstate(over="ignore", under="ignore"):
        z = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)
        sign = np.where(scale > 0, _ERF(z / math.sqrt(2.)).astype(float), np.sign(delta))
        density = np.where(scale > 0, _SQRT_TWO_OVER_PI * np.exp(-0.5 * z**2), 0.)
    return delta * sign + scale * density, sign, density


def gaussian_mixture_crps(target, means, spreads, weights, *, max_members=MAX_MEMBERS):
    """Marginal CRPS (T,C), for locations (K,T,C) and channel SDs (K,C)."""
    y, mu, sd = (np.asarray(a, dtype=float) for a in (target, means, spreads))
    w = _weights(weights, max_members=max_members)
    if (y.ndim != 2 or not y.size or mu.shape != (len(w), *y.shape)
            or sd.shape != (len(w), y.shape[1]) or np.any(sd < 0)):
        raise ValueError("incompatible mixture shapes or negative spread")
    if not all(np.isfinite(a).all() for a in (y, mu, sd)):
        raise ValueError("target and mixture must be finite")
    # Scale unusually large inputs before taking differences or pairwise hypots.
    large = max(np.max(np.abs(y)), np.max(np.abs(mu)), np.max(sd))
    if large > 1e100:
        return gaussian_mixture_crps(y / large, mu / large, sd / large, w, max_members=max_members) * large
    loss = np.zeros_like(y)
    for i in range(len(w)):
        loss += w[i] * _folded_normal(mu[i] - y, sd[i])[0]
        loss -= w[i]**2 * sd[i] / math.sqrt(math.pi)
        for j in range(i):
            gap = _folded_normal(mu[i] - mu[j], np.hypot(sd[i], sd[j]))[0]
            loss -= w[i] * w[j] * gap
    return np.maximum(loss, 0.)  # CRPS is nonnegative analytically.


def json_number(value: Decimal) -> float | int:
    """Use integer JSON notation when a finite number exceeds binary64 range."""
    number = float(value)
    return number if math.isfinite(number) else int(value)


def crps_skill(loss: np.ndarray, reference_loss: float) -> float | int:
    largest = float(np.max(loss))
    if largest < 1e280:
        ratio = float(loss.sum()) / float(reference_loss)
        if math.isfinite(ratio):
            return 1 - ratio
    scaled_sum = float(np.sum(loss / largest))
    return json_number(1 - Decimal(scaled_sum) * Decimal(largest) / Decimal(float(reference_loss)))


def mean_skill(values, weights) -> float | int:
    if all(abs(value) < 1e280 for value in values):
        return float(np.average(values, weights=weights))
    numerator = sum(Decimal(value) * Decimal(float(w)) for value, w in zip(values, weights))
    return json_number(numerator / sum(Decimal(float(w)) for w in weights))


@dataclass(frozen=True)
class ConstantEnsembleReference:
    seed: int
    dynamic_mask: np.ndarray
    weights: np.ndarray
    means: np.ndarray
    spreads: np.ndarray
    case_crps: np.ndarray
    constant_ensemble_skill_raw: float
    certificate_gap: float
    challenger_skills: dict[str, float]


def _constant_loss(y, starts, counts, mu, sd, w, case_weights, gradient=False):
    """Weighted log case CRPS and gradient for one legal constant forecast."""
    first = []
    signs = []
    densities = []
    for m, s in zip(mu, sd):
        a, sign, density = _folded_normal(m - y, s)
        first.append(np.add.reduceat(a.sum(axis=1), starts) / counts)
        if gradient:
            signs.append(np.add.reduceat(sign, starts, axis=0) / counts[:, None])
            densities.append(np.add.reduceat(density, starts, axis=0) / counts[:, None])
    first = np.asarray(first)
    pair_sd = np.hypot(sd[:, None], sd[None, :])
    pair, pair_sign, pair_density = _folded_normal(mu[:, None] - mu[None, :], pair_sd)
    pair_weighted = np.einsum("ijc,j->ic", pair, w)
    loss = w @ first - 0.5 * (w @ pair_weighted).sum()
    if np.any(loss <= 0):
        raise ValueError("v17 requires positive dynamics-free CRPS on each probe")
    value = case_weights @ np.log(loss)
    if not gradient:
        return value, loss
    alpha = case_weights / loss
    grad_w = first @ alpha - pair_weighted.sum(axis=1) * alpha.sum()
    grad_mu = (np.einsum("ipc,p->ic", signs, alpha)
               - np.einsum("ijc,j->ic", pair_sign, w) * alpha.sum())
    sd_ratio = np.divide(sd[:, None], pair_sd, out=np.zeros_like(pair_sd), where=pair_sd > 0)
    grad_sd = (np.einsum("ipc,p->ic", densities, alpha)
               - np.einsum("ijc,j->ic", pair_density * sd_ratio, w) * alpha.sum())
    return value, loss, grad_mu * w[:, None], grad_sd * w[:, None], grad_w


def _project_weights(v):
    """Euclidean projection onto the simplex with the legal lower bound."""
    ordered = np.sort(v - MIN_WEIGHT)[::-1]
    offsets = (np.cumsum(ordered) - (1 - len(v) * MIN_WEIGHT)) / np.arange(1, len(v) + 1)
    threshold = offsets[np.flatnonzero(ordered > offsets)[-1]]
    return np.maximum(v - MIN_WEIGHT - threshold, 0.) + MIN_WEIGHT


def _refine_constant(data, candidate, scale, steps, lower=-1., upper=1.):
    """Projected descent on the fit objective, with accepted decreasing steps."""
    mu, sd, w = candidate
    step = 1.
    for _ in range(steps):
        value, _, gm, gs, gw = _constant_loss(*data[:3], mu, sd, w, data[3], gradient=True)
        # Physical channel scales precondition locations and SDs. Each component
        # gradient already contains its mass; avoid freezing the small components.
        metric = scale**2 / w[:, None]
        while step > 1e-7:
            m = np.clip(mu - step * gm * metric, lower, upper)
            s = np.maximum(sd - step * gs * metric, 0.)
            v = _project_weights(w - step * (gw - np.mean(gw)))
            trial, _ = _constant_loss(*data[:3], m, s, v, data[3])
            if trial < value - 1e-13:
                mu, sd, w = m, s, v
                step = min(2., step * 1.4)
                break
            step *= 0.5
        else:
            break
    return mu, sd, w


def _fit_data(targets, case_weights):
    counts = np.array([len(a) for a in targets])
    return np.concatenate(targets), np.r_[0, np.cumsum(counts)[:-1]], counts, case_weights


def fit_constant_ensemble_reference(suite: ProbeSuite) -> ConstantEnsembleReference:
    """Fit legal constant Gaussian mixtures once per seed, on the trusted side.

    Select the smallest weighted sum of log case losses. For every contender
    with a larger objective, log(x) <= x-1 proves its weighted skill against
    the selected denominator is nonpositive. The independent unrestricted-CDF
    certificate bounds the gain of *any* untested constant mixture.
    """
    return fit_constant_reference([case.targets for case in suite.cases],
                                  [case.weight for case in suite.cases], suite.seed)


def fit_constant_reference(observations, case_weights, seed: int, *,
                           location_bounds="mechanics") -> ConstantEnsembleReference:
    """Fit a shared reference using only the target arrays passed by the caller."""
    raw = [np.asarray(target, dtype=float) for target in observations]
    if not raw:
        raise ValueError("v17 requires at least one probe")
    target_count = raw[0].shape[1] if raw[0].ndim == 2 else 0
    if any(y.ndim != 2 or y.shape[1] != target_count or len(y) < 2
           or not np.isfinite(y).all() for y in raw):
        raise ValueError("invalid trusted targets")
    # The suite generator zeroes its exogenous channel exactly. Use a single
    # mask across the seed, retaining a live channel even when quiet on one case.
    mask = np.any(np.concatenate(raw) != 0., axis=0)
    if not mask.any():
        raise ValueError("v17 requires dynamic target channels")
    targets = [y[:, mask] for y in raw]
    if any(not np.any(np.ptp(y, axis=0)) for y in targets):
        raise ValueError("a probe without dynamic variation cannot define v17 skill")
    weights = np.array(case_weights, dtype=float)
    weights /= weights.sum()
    full = _fit_data(targets, weights)
    # Quantile quadrature accelerates initial search only. Every candidate is
    # compared on every original observation and the winner is refined there.
    coarse = _fit_data([np.quantile(y, (np.arange(32) + .5) / 32, axis=0)
                        for y in targets], weights)
    y = full[0]
    if location_bounds == "mechanics":
        lower, upper = -1., 1.
    elif location_bounds == "observed_range":
        lower, upper = y.min(axis=0), y.max(axis=0)
    else:
        raise ValueError("unknown constant-reference location bounds")
    scale = np.maximum(np.std(y, axis=0), 1e-10)
    candidates = {}
    candidates["point"] = (np.clip(np.median(y, axis=0)[None], lower, upper),
                           np.zeros((1, y.shape[1])), np.ones(1))
    candidates["gaussian"] = (np.clip(y.mean(axis=0)[None], lower, upper), scale[None], np.ones(1))
    rng = np.random.default_rng(seed)
    for name, mass in (("equal_octiles", np.full(8, 1/8)),
                       ("unequal_octiles", .02 + .84 * rng.dirichlet(np.full(8, 3.)))):
        q = np.cumsum(mass) - mass / 2
        m = np.clip(np.quantile(y, q, axis=0), lower, upper)
        low = np.quantile(y, np.maximum(0., q - mass / 2), axis=0)
        high = np.quantile(y, np.minimum(1., q + mass / 2), axis=0)
        candidates[name] = (m, (high - low) / math.sqrt(12), mass)
        candidates[name + "_points"] = (m, np.zeros_like(m), mass)
    for name, candidate in list(candidates.items()):
        candidates[name + "_fit"] = _refine_constant(coarse, candidate, scale, 45, lower, upper)

    def evaluate(candidate):
        return _constant_loss(*full[:3], *candidate, weights)

    losses = {name: evaluate(candidate) for name, candidate in candidates.items()}
    best = min(losses, key=lambda name: losses[name][0])
    m, s, w = _refine_constant(full, candidates[best], scale, 16, lower, upper)
    _, denom = evaluate((m, s, w))
    skills = {name: float(weights @ (1 - loss / denom)) for name, (_, loss) in losses.items()}
    # At these *fixed* per-case denominators, the best unrestricted constant
    # marginal CDF is the weighted empirical distribution. Its minimized CRPS
    # equals half E|Y-Y'|, computed from sorted samples without a square matrix.
    alpha = weights / denom
    row_mass = np.repeat(alpha / full[2], full[2]) / alpha.sum()
    optimal_loss = 0.
    for column in y.T:
        order = np.argsort(column)
        p = row_mass[order]
        optimal_loss += np.sum(column[order] * p * (2 * np.cumsum(p) - p - 1))
    gap = max(0., float(1 - alpha.sum() * optimal_loss))
    means = np.zeros((len(w), target_count))
    spreads = np.zeros_like(means)
    means[:, mask], spreads[:, mask] = m, s
    return ConstantEnsembleReference(seed, mask, w, means, spreads,
                                     denom * full[2], 0., gap, skills)


def score_ensemble_trajectories(suite: ProbeSuite, forecasts: Sequence, spreads,
                                weights, reference: ConstantEnsembleReference, *, max_members=MAX_MEMBERS) -> dict:
    """Score precomputed member trajectories. None marks a divergent probe."""
    w = _weights(weights, max_members=max_members)
    sd = np.asarray(spreads, dtype=float)
    if sd.shape != (len(w), suite.target_count) or not np.isfinite(sd).all() or np.any(sd < 0):
        raise ValueError("invalid per-member channel spreads")
    if (reference.seed != suite.seed or len(forecasts) != len(suite.cases)
            or len(reference.case_crps) != len(suite.cases)):
        raise ValueError("reference and forecasts must match the suite")
    mask = reference.dynamic_mask
    case_skills, divergent, errors = [], [], []
    groups = {name: [] for name in ("surface", "l1", "in_distribution", "ood")}
    variations = [np.sum((c.targets - c.targets.mean(axis=0))**2) for c in suite.cases]
    floor = max(1e-12, .02 * np.median(variations))
    for i, (case, f) in enumerate(zip(suite.cases, forecasts)):
        if f is not None:
            f = np.asarray(f, dtype=float)
            if f.shape != (len(w), *case.targets.shape):
                raise ValueError("member trajectories must match target shape")
        if f is None or not np.all(np.isfinite(f)):
            divergent.append(i)
            case_skills.append(-1.)
            nmse = None
        else:
            loss = gaussian_mixture_crps(case.targets[:, mask], f[:, :, mask], sd[:, mask], w,
                                         max_members=max_members)
            case_skills.append(crps_skill(loss, reference.case_crps[i]))
            mean = np.einsum("k,ktc->tc", w, f)
            nmse = float(np.sum((mean - case.targets)**2) / max(floor, variations[i]))
        errors.append(nmse)
        groups["l1" if case.l1_dependent else "surface"].append(nmse)
        groups["ood" if case.out_of_distribution else "in_distribution"].append(nmse)
    case_weights = [c.weight for c in suite.cases]
    raw = mean_skill(case_skills, case_weights)
    primary = mean_skill([max(-1.0, skill) for skill in case_skills], case_weights)
    pooled_nmse = None if divergent else float(np.average(errors, weights=case_weights))
    return {"skill_raw": raw, "skill_primary": primary, "skill_display": max(-1., raw),
            "case_skills": case_skills, "divergence_count": len(divergent),
            "divergent_probes": divergent,
            "constant_ensemble_skill_raw": reference.constant_ensemble_skill_raw,
            "constant_ensemble_certificate_gap": reference.certificate_gap,
            "normalized_mse": pooled_nmse,
            "score": 0.0 if pooled_nmse is None else max(0.0, 1.0 - pooled_nmse),
            **{name + "_nmse": (None if None in values or not values else float(np.mean(values)))
               for name, values in groups.items()}}


def evaluate_ensemble_predictor(ensemble: EnsemblePredictor, suite: ProbeSuite,
                                reference: ConstantEnsembleReference | None = None) -> dict:
    if reference is None:
        reference = fit_constant_ensemble_reference(suite)
    forecasts = []
    for case in suite.cases:
        forecasts.append(ensemble.trajectories(
            case.times, drive_amplitude=case.drive_amplitude, drive_rate=case.drive_rate,
            actuator=case.actuator, impulse=case.impulse))
    return score_ensemble_trajectories(suite, forecasts, ensemble.spreads, ensemble.weights, reference)
