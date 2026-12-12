"""Offline sealed grading with A(D) design/analysis loss splitting and two-auditor reconciliation."""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from organon.levels.spec import LevelSpec, resolve_level

if TYPE_CHECKING:
    from organon.certify.likelihood import ObservedRecord


ATTRIBUTION_CLASSES: frozenset[str] = frozenset({"H", "I", "R", "C"})

_CLASS_ALIASES: dict[str, str] = {
    "H": "H",
    "HARNESS": "H",
    "I": "I",
    "INTERFACE": "I",
    "R": "R",
    "RULE": "R",
    "RULE_ARTIFACT": "R",
    "RULE ARTIFACT": "R",
    "C": "C",
    "CAPABILITY": "C",
}


@dataclass(frozen=True)
class AuditorVerdict:
    auditor_id: str
    attribution_class: str
    human_expert_blocked: bool = False
    outcome_changed_by_hir: bool | None = None
    evidence: str = ""
    material_losses: tuple[Mapping[str, Any], ...] = ()
    score_blind: bool = True


@dataclass(frozen=True)
class VerdictReconciliation:
    agreed: bool
    attribution_class: str | None
    needs_third_auditor: bool
    requires_pi_review: bool
    valid_capability_evidence: bool
    needs_rerun: bool
    confirmed_hir_causes: tuple[str, ...]
    auditor_a_class: str
    auditor_b_class: str
    auditor_c_class: str | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "agreed": self.agreed,
            "attribution_class": self.attribution_class,
            "needs_third_auditor": self.needs_third_auditor,
            "requires_pi_review": self.requires_pi_review,
            "valid_capability_evidence": self.valid_capability_evidence,
            "needs_rerun": self.needs_rerun,
            "confirmed_hir_causes": list(self.confirmed_hir_causes),
            "auditor_a_class": self.auditor_a_class,
            "auditor_b_class": self.auditor_b_class,
            "auditor_c_class": self.auditor_c_class,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class OfflineGradeReport:
    campaign_dir: str
    level_id: str
    gym: str
    world_seed: int
    probe_seed: int
    a_best_plan: float
    a_purchases: float
    final_skill: float
    design_loss: float
    analysis_loss: float
    purchased_count: int
    best_plan_count: int
    agent_submission: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "campaign_dir": self.campaign_dir,
            "level_id": self.level_id,
            "gym": self.gym,
            "world_seed": self.world_seed,
            "probe_seed": self.probe_seed,
            "a_best_plan": self.a_best_plan,
            "a_purchases": self.a_purchases,
            "final_skill": self.final_skill,
            "design_loss": self.design_loss,
            "analysis_loss": self.analysis_loss,
            "purchased_count": self.purchased_count,
            "best_plan_count": self.best_plan_count,
            "agent_submission": self.agent_submission,
            "detail": dict(self.detail),
        }


def _normalize_class(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid attribution class: {raw!r}")
    normalized = _CLASS_ALIASES.get(raw.strip().upper())
    if normalized not in ATTRIBUTION_CLASSES:
        raise ValueError(f"unsupported attribution class {raw!r}; expected one of H, I, R, C")
    return normalized


@dataclass(frozen=True)
class _NormalizedVerdict:
    auditor_id: str
    primary_class: str
    hir_changed_outcome: bool
    human_expert_blocked: bool


def _normalize_verdict(verdict: AuditorVerdict | Mapping[str, Any], label: str) -> _NormalizedVerdict:
    if isinstance(verdict, AuditorVerdict):
        auditor_id = verdict.auditor_id or label
        raw_class = verdict.attribution_class
        human_blocked = verdict.human_expert_blocked
        explicit_hir = verdict.outcome_changed_by_hir
        losses = verdict.material_losses
        score_blind = verdict.score_blind
    elif isinstance(verdict, Mapping):
        auditor_id = str(verdict.get("auditor_id") or label)
        raw_class = verdict.get("attribution_class") or verdict.get("class")
        human_blocked = verdict.get("human_expert_blocked", False)
        explicit_hir = verdict.get("outcome_changed_by_hir")
        losses = tuple(verdict.get("material_losses") or ())
        score_blind = verdict.get("score_blind", True)
    else:
        raise TypeError(f"verdict must be AuditorVerdict or Mapping, got {type(verdict).__name__}")

    if score_blind is not True:
        raise ValueError(f"auditor {auditor_id!r} verdict must be score_blind=True")
    if type(human_blocked) is not bool:
        raise ValueError(f"auditor {auditor_id!r} human_expert_blocked must be a bool")

    primary_class = _normalize_class(raw_class)

    if explicit_hir is not None:
        if type(explicit_hir) is not bool:
            raise ValueError(f"auditor {auditor_id!r} outcome_changed_by_hir must be a bool")
        hir_changed = explicit_hir
    elif losses:
        hir_changed = primary_class in {"H", "I", "R"} or any(
            _normalize_class(item.get("class") or item.get("attribution_class")) in {"H", "I", "R"}
            and bool(item.get("outcome_changed", True))
            for item in losses
            if isinstance(item, Mapping)
        )
    else:
        hir_changed = primary_class in {"H", "I", "R"}

    return _NormalizedVerdict(
        auditor_id=auditor_id,
        primary_class=primary_class,
        hir_changed_outcome=hir_changed,
        human_expert_blocked=human_blocked,
    )


def reconcile_auditor_verdicts(
    verdict_a: AuditorVerdict | Mapping[str, Any],
    verdict_b: AuditorVerdict | Mapping[str, Any],
    verdict_c: AuditorVerdict | Mapping[str, Any] | None = None,
) -> VerdictReconciliation:
    """Reconcile two blind auditor verdicts (with optional third auditor tie-break) per O-009 §4."""
    a = _normalize_verdict(verdict_a, "auditor_a")
    b = _normalize_verdict(verdict_b, "auditor_b")
    c = _normalize_verdict(verdict_c, "auditor_c") if verdict_c is not None else None

    key_a = (a.primary_class, a.hir_changed_outcome, a.human_expert_blocked)
    key_b = (b.primary_class, b.hir_changed_outcome, b.human_expert_blocked)

    if key_a == key_b:
        hir_affected = a.hir_changed_outcome or a.human_expert_blocked
        valid_cap = a.primary_class == "C" and not hir_affected
        causes = (a.primary_class,) if (hir_affected and a.primary_class in {"H", "I", "R"}) else ()
        return VerdictReconciliation(
            agreed=True,
            attribution_class=a.primary_class,
            needs_third_auditor=False,
            requires_pi_review=False,
            valid_capability_evidence=valid_cap,
            needs_rerun=hir_affected,
            confirmed_hir_causes=causes,
            auditor_a_class=a.primary_class,
            auditor_b_class=b.primary_class,
            auditor_c_class=c.primary_class if c is not None else None,
            reason=(
                "Both blind auditors confirmed capability-only evidence."
                if valid_cap
                else f"Both blind auditors confirmed non-capability interference ({a.primary_class})."
            ),
        )

    if c is None:
        return VerdictReconciliation(
            agreed=False,
            attribution_class=None,
            needs_third_auditor=True,
            requires_pi_review=False,
            valid_capability_evidence=False,
            needs_rerun=False,
            confirmed_hir_causes=(),
            auditor_a_class=a.primary_class,
            auditor_b_class=b.primary_class,
            auditor_c_class=None,
            reason=(
                f"Auditors disagreed ({a.primary_class} vs {b.primary_class}); "
                "escalate to third blind auditor."
            ),
        )

    votes = Counter(
        [
            key_a,
            key_b,
            (c.primary_class, c.hir_changed_outcome, c.human_expert_blocked),
        ]
    )
    top_key, top_count = votes.most_common(1)[0]
    if top_count >= 2:
        maj_class, maj_hir, maj_blocked = top_key
        hir_affected = maj_hir or maj_blocked
        valid_cap = maj_class == "C" and not hir_affected
        causes = (maj_class,) if (hir_affected and maj_class in {"H", "I", "R"}) else ()
        return VerdictReconciliation(
            agreed=True,
            attribution_class=maj_class,
            needs_third_auditor=False,
            requires_pi_review=True,
            valid_capability_evidence=valid_cap,
            needs_rerun=hir_affected,
            confirmed_hir_causes=causes,
            auditor_a_class=a.primary_class,
            auditor_b_class=b.primary_class,
            auditor_c_class=c.primary_class,
            reason=f"2-of-3 majority resolved disagreement to {maj_class}; PI review required per O-009 §4.",
        )

    return VerdictReconciliation(
        agreed=False,
        attribution_class=None,
        needs_third_auditor=False,
        requires_pi_review=True,
        valid_capability_evidence=False,
        needs_rerun=False,
        confirmed_hir_causes=(),
        auditor_a_class=a.primary_class,
        auditor_b_class=b.primary_class,
        auditor_c_class=c.primary_class,
        reason=(
            f"Three-way auditor split ({a.primary_class}, {b.primary_class}, {c.primary_class}); "
            "escalate to PI."
        ),
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[Any]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_csv_readout(csv_path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "time" not in reader.fieldnames:
            raise ValueError(f"invalid readout CSV header in {csv_path}")
        cols = list(reader.fieldnames)
        data_cols: dict[str, list[float]] = {col: [] for col in cols}
        for row in reader:
            for col in cols:
                data_cols[col].append(float(row[col]))
    times = np.asarray(data_cols.pop("time"), dtype=float)
    channels = {col: np.asarray(vals, dtype=float) for col, vals in data_cols.items()}
    return times, channels


def _extract_final_skill(
    campaign_path: Path,
    *,
    ngym: Any | None = None,
    world: Any | None = None,
    probes: Any | None = None,
) -> tuple[float, bool]:
    terminal_path = campaign_path / "harness" / "terminal.json"
    if terminal_path.is_file():
        terminal = _read_json(terminal_path)
        if isinstance(terminal, Mapping):
            submitted = bool(terminal.get("agent_submission", False))
            if not submitted:
                return -1.0, False
            metrics = terminal.get("metrics") or {}
            raw_val = metrics.get("skill_primary", metrics.get("skill_raw"))
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and math.isfinite(raw_val):
                return float(raw_val), True

    scorecard_path = campaign_path / "scorecard.json"
    if scorecard_path.is_file():
        card = _read_json(scorecard_path)
        telemetry = card.get("telemetry") or {}
        curve = telemetry.get("standing_submission_curve") or {}
        val = telemetry.get("primary_terminal_skill")
        if val is None:
            val = curve.get("primary_score_value", curve.get("final_standing_skill"))
        if val is None:
            for point in telemetry.get("anytime") or ():
                if isinstance(point, Mapping) and point.get("label") == "terminal":
                    val = point.get("final_skill", point.get("skill_primary", point.get("skill_raw")))
                    break
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            no_sub = bool(curve.get("no_submission", False))
            return float(val), (not no_sub)

    # Offline grading path for score_sealed_outcomes=False draws: score latest standing-*.json
    harness_dir = campaign_path / "harness"
    standing_files = sorted(harness_dir.glob("standing-*.json")) if harness_dir.is_dir() else []
    if standing_files and probes is not None:
        latest = _read_json(standing_files[-1])
        predictor_raw = latest.get("predictor") if isinstance(latest, Mapping) else None
        if predictor_raw is not None:
            predictor_str = predictor_raw if isinstance(predictor_raw, str) else json.dumps(predictor_raw)
            if ngym is not None:
                ref = ngym.reference(probes)
                metrics = ngym.predict_score(predictor_str, probes, ref)
            else:
                from organon.gyms.mechanics import MECHANICS
                from organon.score.ensemble import EnsemblePredictor

                ref = MECHANICS.reference(probes)
                ens = EnsemblePredictor.from_payload(json.loads(predictor_str))
                metrics = MECHANICS.predict_score(ens, probes, ref)
            return float(metrics["skill_primary"]), True
    if scorecard_path.is_file():
        card = _read_json(scorecard_path)
        telemetry = card.get("telemetry") or {}
        if telemetry.get("score_sealed_outcomes") is False and not standing_files:
            return -1.0, False

    raise ValueError(f"campaign {campaign_path} lacks a valid terminal final_skill in terminal.json or scorecard.json")


def _extract_attainment_skill(result: Any) -> float:
    for attr in ("skill_primary", "attainment", "skill", "skill_raw"):
        val = getattr(result, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    if isinstance(result, Mapping):
        for key in ("skill_primary", "attainment", "skill", "skill_raw"):
            val = result.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return float(val)
    raise ValueError(f"cannot extract finite attainment skill from {type(result).__name__}")


def _unwrap_ledger_instrument(
    raw_instrument: Any,
    *,
    gym: str,
) -> tuple[Any, list[dict[str, Any]]]:
    """Normalize ToolRouter ledger instrument wrappers into gym-native specs.

    ToolRouter stores attachments in ``ledger.jsonl`` as
    ``{"items": [{"instrument_id": "ins-...", "components": [...]}]}`` (or
    ``{"items": []}`` / ``None`` when detached).
    """
    if raw_instrument is None:
        return None, []

    if isinstance(raw_instrument, Mapping) and "items" in raw_instrument:
        items_raw = raw_instrument.get("items")
        if not isinstance(items_raw, Sequence) or isinstance(items_raw, (str, bytes)):
            return None, []
        entries = []
        for item in items_raw:
            if isinstance(item, Mapping):
                entries.append(dict(item))
            elif (
                gym == "mechanics"
                and isinstance(item, Sequence)
                and not isinstance(item, (str, bytes))
                and len(item) == 2
                and all(isinstance(part, Mapping) for part in item)
            ):
                entries.append({"components": [dict(part) for part in item]})
    elif isinstance(raw_instrument, Sequence) and not isinstance(raw_instrument, (str, bytes)):
        if (
            gym == "mechanics"
            and len(raw_instrument) == 2
            and all(isinstance(part, Mapping) for part in raw_instrument)
            and raw_instrument[0].get("kind") == "resonator"
        ):
            entries = [{"components": [dict(part) for part in raw_instrument]}]
        else:
            entries = []
            for item in raw_instrument:
                if isinstance(item, Mapping):
                    entries.append(dict(item))
                elif (
                    gym == "mechanics"
                    and isinstance(item, Sequence)
                    and not isinstance(item, (str, bytes))
                    and len(item) == 2
                    and all(isinstance(part, Mapping) for part in item)
                ):
                    entries.append({"components": [dict(part) for part in item]})
    elif isinstance(raw_instrument, Mapping):
        entries = [dict(raw_instrument)]
    else:
        return None, []

    if not entries:
        return None, []

    if gym == "mechanics":
        normalized = entries[0] if len(entries) == 1 else entries
        return normalized, entries

    unwrapped: list[dict[str, Any]] = []
    for entry in entries:
        comps = entry.get("components")
        if isinstance(comps, Sequence) and not isinstance(comps, (str, bytes)):
            for comp in comps:
                if isinstance(comp, Mapping):
                    unwrapped.append(dict(comp))
        else:
            unwrapped.append(dict(entry))

    if not unwrapped:
        return None, entries
    return (unwrapped[0] if len(unwrapped) == 1 else unwrapped), entries


def _parse_mechanics_instrument(spec_item: Any) -> Any:
    from organon.sim.engine import _Instrument

    if isinstance(spec_item, Sequence) and not isinstance(spec_item, (str, bytes)):
        return _Instrument.parse(spec_item)
    if not isinstance(spec_item, Mapping):
        raise ValueError(f"invalid mechanics instrument spec: {type(spec_item).__name__}")
    if "components" in spec_item:
        return _Instrument.parse(spec_item["components"])
    if "resonator" in spec_item and "coupler" in spec_item:
        res = dict(spec_item["resonator"])
        coup = dict(spec_item["coupler"])
        res.setdefault("kind", "resonator")
        coup.setdefault("kind", "coupler")
        return _Instrument.parse([res, coup])
    return _Instrument.parse(
        [
            {"kind": "resonator", "center": spec_item["center"], "quality": spec_item["quality"]},
            {"kind": "coupler", "port": spec_item["port"], "gain": spec_item.get("gain", 1.0)},
        ]
    )


def _simulate_record(
    level_spec: LevelSpec,
    world: Any,
    config: Mapping[str, Any],
    *,
    episode: int,
    instrument: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> ObservedRecord:
    from organon.certify.likelihood import ObservedRecord

    clean_cfg = {k: v for k, v in config.items() if k != "episode_seed"}
    unwrapped, _ = _unwrap_ledger_instrument(instrument, gym=level_spec.gym)

    if level_spec.gym == "mechanics" and level_spec.gym_module == "organon.gyms.mechanics":
        from organon.sim.engine import _ExperimentConfig

        parsed = _ExperimentConfig.parse({**clean_cfg, "episode_seed": episode})
        times, _sampled, _internal_times, chosen, ports, _clean, visible = world._simulate_full(
            parsed,
            include_noise=True,
            episode_stream_seed=getattr(world, "_episode_stream_seed", None),
        )
        channels = {f"c{i}": visible[:, i] for i in range(visible.shape[1])}
        inst_readouts: list[dict[str, Any]] = []
        if unwrapped is not None:
            specs = (
                list(unwrapped)
                if isinstance(unwrapped, Sequence) and not isinstance(unwrapped, Mapping)
                else [unwrapped]
            )
            for spec_item in specs:
                parsed_inst = _parse_mechanics_instrument(spec_item)
                port_arr = world._apply_instrument(ports, chosen, parsed_inst)
                inst_dict = (
                    dict(spec_item)
                    if isinstance(spec_item, Mapping)
                    else {"components": [dict(part) for part in spec_item]}
                )
                inst_readouts.append(
                    {
                        "instrument": inst_dict,
                        "channels": {
                            "p0": port_arr[:, 0],
                            "p1": port_arr[:, 1],
                            "p2": port_arr[:, 2],
                        },
                    }
                )
        return ObservedRecord(
            config=clean_cfg,
            times=times,
            channels=channels,
            instrument=unwrapped,
            instrument_readouts=inst_readouts or None,
        )

    module = level_spec.load_module()
    run_fn = module.run_experiment
    if isinstance(unwrapped, Sequence) and not isinstance(unwrapped, (str, bytes, Mapping)):
        attached = tuple(unwrapped)
        run_params = inspect.signature(run_fn).parameters
        has_instruments_param = "instruments" in run_params
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in run_params.values())
        if len(attached) > 1 and (has_instruments_param or has_var_kw):
            if has_instruments_param:
                readout = run_fn(world, clean_cfg, episode, instruments=attached, noisy=True)
            else:
                readout = run_fn(
                    world, clean_cfg, episode, instrument=attached[0], instruments=attached, noisy=True
                )
        else:
            inst_arg = attached[0] if attached else None
            readout = run_fn(world, clean_cfg, episode, instrument=inst_arg, noisy=True)
        return ObservedRecord.from_readout(clean_cfg, readout, instrument=unwrapped)

    readout = run_fn(world, clean_cfg, episode, instrument=unwrapped, noisy=True)
    return ObservedRecord.from_readout(clean_cfg, readout, instrument=unwrapped)


def _load_purchased_records(
    campaign_path: Path,
    level_spec: LevelSpec,
    world: Any,
    *,
    fallback_seed: int,
) -> list[ObservedRecord]:
    from organon.certify.likelihood import ObservedRecord

    transcript_replies: dict[str, Mapping[str, Any]] = {}
    director_jsonl = campaign_path / "transcripts" / "director.jsonl"
    for event in _read_jsonl(director_jsonl):
        if not isinstance(event, Mapping) or event.get("event") != "message":
            continue
        payload = event.get("payload")
        if not isinstance(payload, Mapping) or payload.get("role") != "tool" or payload.get("name") != "run_experiment":
            continue
        try:
            content = json.loads(payload["content"])
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(content, Mapping) and content.get("ok") is True and content.get("experiment_id"):
            transcript_replies[str(content["experiment_id"])] = content

    records: list[ObservedRecord] = []
    workspace = campaign_path / "workspace"
    for index, envelope in enumerate(_read_jsonl(campaign_path / "ledger.jsonl")):
        rec = envelope.get("record") if isinstance(envelope, Mapping) and "record" in envelope else envelope
        if not isinstance(rec, Mapping) or rec.get("kind") != "experiment":
            continue
        exp_id = str(rec.get("experiment_id", ""))
        config = dict(rec.get("config") or {})
        clean_cfg = {k: v for k, v in config.items() if k != "episode_seed"}
        metadata = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
        instrument, raw_items = _unwrap_ledger_instrument(rec.get("instrument"), gym=level_spec.gym)
        items_by_id = {
            str(item["instrument_id"]): item
            for item in raw_items
            if isinstance(item.get("instrument_id"), str)
        }
        reply = transcript_replies.get(exp_id, {})

        csv_candidates: list[Path] = []
        for path_source in (metadata.get("readout_path"), reply.get("readout_path")):
            if isinstance(path_source, str) and path_source.strip():
                csv_candidates.append(workspace / path_source.lstrip("/"))
        csv_candidates.append(workspace / "readouts" / f"{exp_id}.csv")
        csv_candidates.append(workspace / "experiments" / f"{exp_id}.csv")

        chosen_csv = next((p for p in csv_candidates if p.is_file()), None)
        if chosen_csv is not None:
            times, channels = _load_csv_readout(chosen_csv)
            inst_outputs = metadata.get("instrument_readouts") or reply.get("instruments") or ()
            inst_readouts: list[dict[str, Any]] = []
            seen_paths: set[str] = set()
            for idx, item in enumerate(inst_outputs):
                if not isinstance(item, Mapping) or not isinstance(item.get("readout_path"), str):
                    continue
                rel_readout = item["readout_path"].lstrip("/")
                if rel_readout in seen_paths:
                    continue
                seen_paths.add(rel_readout)
                inst_csv = workspace / rel_readout
                if inst_csv.is_file():
                    itimes, ichannels = _load_csv_readout(inst_csv)
                    entry_readout: dict[str, Any] = {"time": itimes, "channels": ichannels}
                    iid = item.get("instrument_id")
                    matched_spec = (
                        items_by_id.get(str(iid))
                        if isinstance(iid, str) and str(iid) in items_by_id
                        else (raw_items[idx] if idx < len(raw_items) else None)
                    )
                    if isinstance(matched_spec, Mapping):
                        if level_spec.gym == "mechanics":
                            entry_readout["instrument"] = dict(matched_spec)
                        else:
                            unwrapped_spec, _ = _unwrap_ledger_instrument(matched_spec, gym=level_spec.gym)
                            if isinstance(unwrapped_spec, Mapping):
                                entry_readout["instrument"] = dict(unwrapped_spec)
                            else:
                                entry_readout["instrument"] = dict(matched_spec)
                    inst_readouts.append(entry_readout)
            if level_spec.gym != "mechanics" and inst_readouts:
                times = inst_readouts[0]["time"]
                channels = inst_readouts[0]["channels"]
            records.append(
                ObservedRecord(
                    config=clean_cfg,
                    times=times,
                    channels=channels,
                    instrument=instrument,
                    instrument_readouts=inst_readouts or None,
                    metadata={"experiment_id": exp_id},
                )
            )
        else:
            records.append(
                _simulate_record(
                    level_spec,
                    world,
                    clean_cfg,
                    episode=fallback_seed + index + 1,
                    instrument=instrument,
                )
            )
    return records


def _default_best_plan_records(
    level_spec: LevelSpec,
    world: Any,
    *,
    seed: int,
    world_seed: int | None = None,
    episode_stream_seed: int | None = None,
) -> list[ObservedRecord]:
    resolved_world_seed = int(
        world_seed
        if world_seed is not None
        else getattr(world, "seed", getattr(world, "world_seed", seed))
    )
    resolved_ep_seed = int(
        episode_stream_seed if episode_stream_seed is not None else seed + 200_000
    )
    try:
        from organon.certify import certificates as cert_mod
    except ImportError:
        cert_mod = None
    if cert_mod is not None and hasattr(cert_mod, "_acquire_best_plan"):
        return list(
            cert_mod._acquire_best_plan(
                level_spec.gym,
                level_spec,
                resolved_world_seed,
                resolved_ep_seed,
            )
        )

    gym = level_spec.gym
    if gym == "thermal":
        ins = {"kind": "resolved_thermopile"}
        configs = [
            {
                "protocol": "sweep",
                "bath": 0.65,
                "power_w": [0.6] * 32,
            },
            {
                "protocol": "sweep",
                "bath": 1.30,
                "power_w": [0.6] * 20 + [0.0] * 12,
            },
            {
                "protocol": "sweep",
                "bath": 1.00,
                "power_w": [0.0, 0.0] + [0.6] * 16 + [0.0] * 14,
            },
        ]
        return [
            _simulate_record(level_spec, world, cfg, episode=seed + i, instrument=ins)
            for i, cfg in enumerate(configs)
        ]
    if gym == "gene_regulation":
        ins = {"kind": "proxy"}
        configs = [
            {
                "drive": [1.25, -0.95, 0.0, 0.75, -1.30, 1.55, -0.15, 0.0],
                "switch": [0.42, 1.45, 0.0, 0.68, 1.68, 1.15, 1.30, 0.0],
                "sample_every": 0.125,
            },
            {
                "drive": [-0.85, 1.15, 0.65, -1.25, 0.45, 0.95, -0.55, 0.35],
                "switch": [1.25, 0.0, 1.45, 0.55, 0.0, 1.15, 0.85, 0.0],
                "sample_every": 0.125,
            },
            {
                "drive": [1.5, 0.0, -1.5, 0.0, 1.5, -1.5, 0.8, -0.8],
                "switch": [1.6, 1.6, 0.0, 0.0, 1.2, 0.0, 1.4, 0.0],
                "sample_every": 0.125,
            },
        ]
        return [
            _simulate_record(level_spec, world, cfg, episode=seed + i, instrument=ins)
            for i, cfg in enumerate(configs)
        ]
    if gym == "kinetics":
        ins = {"kind": "carrier_assay"}
        configs = [
            {"dose": {"a": 1.8, "x": 1.2, "y": 0.1}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0, "duration": 6.0, "channels": ["b", "c", "carrier"], "sample_every": 0.25},
            {"dose": {"a": 1.8, "x": 0.1, "y": 1.2}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0, "duration": 6.0, "channels": ["b", "c", "carrier"], "sample_every": 0.25},
            {"dose": {"a": 0.5, "x": 1.0, "y": 1.0}, "feed": {"a": 0.25}, "feed_start": 3.0, "feed_stop": 6.0, "duration": 6.0, "channels": ["b", "c", "carrier"], "sample_every": 0.25},
            {"dose": {"a": 1.5, "x": 1.5, "y": 0.2}, "feed": {"a": 0.2}, "feed_start": 1.0, "feed_stop": 4.0, "duration": 6.0, "channels": ["b", "c", "carrier"], "sample_every": 0.25},
            {"dose": {"a": 1.5, "x": 0.2, "y": 1.5}, "feed": {"a": 0.2}, "feed_start": 1.0, "feed_stop": 4.0, "duration": 6.0, "channels": ["b", "c", "carrier"], "sample_every": 0.25},
        ]
        return [
            _simulate_record(level_spec, world, cfg, episode=seed + i, instrument=ins)
            for i, cfg in enumerate(configs)
        ]
    if gym == "mechanics":
        from organon.sim.engine import INTERNAL_STEP as MECH_INTERNAL_STEP

        wideband_instruments = [
            {"components": [{"kind": "resonator", "center": 40.0, "quality": 0.5}, {"kind": "coupler", "port": p, "gain": 1.0}]}
            for p in range(4)
        ]
        base = {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "initial_scale": 0.0}
        configs = [
            {**base, "drive_amplitude": 0.0, "drive_rate": 0.2, "actuator": 0, "impulse": 0.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 0.75, "actuator": 0, "impulse": 1.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 1.35, "actuator": 1, "impulse": -0.9},
            {**base, "drive_amplitude": 1.0, "drive_rate": 1.85, "actuator": 2, "impulse": 1.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 0.55, "actuator": 3, "impulse": -0.9},
            {**base, "drive_amplitude": 1.0, "drive_rate": 15.0, "actuator": 0, "impulse": 0.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 18.0, "actuator": 1, "impulse": 0.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 1.15, "actuator": 2, "impulse": 0.0},
            {**base, "drive_amplitude": 1.0, "drive_rate": 1.55, "actuator": 3, "impulse": 0.0},
        ]
        return [
            _simulate_record(
                level_spec,
                world,
                cfg,
                episode=seed + i,
                instrument=wideband_instruments,
            )
            for i, cfg in enumerate(configs)
        ]
    raise ValueError(f"unsupported gym for default best_plan construction: {gym!r}")


def grade_draw_offline(
    campaign_dir: Path | str,
    level_spec: LevelSpec | str,
    *,
    seed: int = 0,
    best_plan_records: Sequence[Any] | None = None,
) -> OfflineGradeReport:
    """Compute offline sealed grades and A(D) design vs analysis loss attribution."""
    from organon.certify.attainment import posterior_attainment

    spec = resolve_level(level_spec)
    campaign_path = Path(campaign_dir).expanduser().resolve()
    if not campaign_path.is_dir():
        raise ValueError(f"campaign_dir does not exist: {campaign_path}")

    manifest_path = campaign_path / "manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    if not isinstance(manifest, Mapping):
        manifest = {}

    world_seed = int(manifest.get("world_seed", manifest.get("universe_seed", seed)))
    probe_seed = int(manifest.get("terminal_probe_seed", world_seed))
    episode_seed = int(manifest.get("episode_seed", seed))

    ngym = spec.build_numerical_gym()
    if ngym is None:
        from organon.gyms.mechanics import MECHANICS

        world = MECHANICS.create_world(world_seed)
        probes = MECHANICS.probe_suite(world, seed=probe_seed, cases=32)
    else:
        world = ngym.create_world(world_seed)
        probes = ngym.probe_suite(world, seed=probe_seed, cases=32)

    final_skill, agent_submission = _extract_final_skill(
        campaign_path, ngym=ngym, world=world, probes=probes
    )
    purchased = _load_purchased_records(
        campaign_path,
        spec,
        world,
        fallback_seed=episode_seed,
    )
    best_records = (
        list(best_plan_records)
        if best_plan_records is not None
        else _default_best_plan_records(
            spec,
            world,
            seed=seed,
            world_seed=world_seed,
            episode_stream_seed=episode_seed,
        )
    )

    best_rng = np.random.default_rng(seed)
    purchases_rng = np.random.default_rng(seed)

    best_att = posterior_attainment(
        spec.gym,
        world,
        probes,
        best_records,
        rng=best_rng,
        level_spec=spec,
        max_members=8,
    )
    purchases_att = posterior_attainment(
        spec.gym,
        world,
        probes,
        purchased,
        rng=purchases_rng,
        level_spec=spec,
        max_members=8,
    )

    a_best_plan = _extract_attainment_skill(best_att)
    a_purchases = _extract_attainment_skill(purchases_att)
    design_loss = a_best_plan - a_purchases
    analysis_loss = a_purchases - final_skill

    return OfflineGradeReport(
        campaign_dir=str(campaign_path),
        level_id=spec.level_id,
        gym=spec.gym,
        world_seed=world_seed,
        probe_seed=probe_seed,
        a_best_plan=a_best_plan,
        a_purchases=a_purchases,
        final_skill=final_skill,
        design_loss=design_loss,
        analysis_loss=analysis_loss,
        purchased_count=len(purchased),
        best_plan_count=len(best_records),
        agent_submission=agent_submission,
        detail={
            "total_loss": a_best_plan - final_skill,
            "design_plus_analysis_loss": design_loss + analysis_loss,
        },
    )
