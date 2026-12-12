"""Trusted history of the predictors and explicit mode claims an entrant held."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any, Iterator, Mapping

from organon.labos.checkpoint import PredictorDSLError, RestrictedPredictor
from organon.score.ensemble import EnsemblePredictor
from organon.score.restricted import evaluate_restricted_predictor
from organon.score.structure import (
    DEFAULT_FREQUENCY_TOLERANCE,
    INSTRUMENT_CENTER_RANGE,
    matched_mode_frequencies,
    mode_claim_diagnostics,
    predictor_mode_claims,
    true_structure,
)
from organon.sim import ProbeSuite, SimulationUniverse


def submission_digest(payload: Mapping[str, Any]) -> str:
    """Canonical identity shared by visible submission receipts and trusted history."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def numeric_coherence(held, terminal_skill: float | None, submitted: bool,
                      predictor_parser=EnsemblePredictor.from_payload) -> dict[str, Any]:
    """Rank each distinct parsed numeric ensemble once, retaining raw receipt IDs elsewhere."""
    distinct: dict[Any, float] = {}
    for spec, skill in held:
        if skill is not None:
            distinct.setdefault(predictor_parser(spec), skill)
    skills = list(distinct.values())
    percentile = None
    if not submitted:
        status = "no_agent_submission"
    elif terminal_skill is None:
        status = "missing_terminal_candidate"
    elif len(skills) < 2:
        status = "fewer_than_two_candidates"
    else:
        status = "measured"
        lower = sum(value < terminal_skill for value in skills)
        tied = sum(value == terminal_skill for value in skills)
        percentile = 100 * (lower + (tied - 1) / 2) / (len(skills) - 1)
    return {
        "status": status, "percentile": percentile, "held_candidates": len(skills),
        "terminal_skill_raw": terminal_skill,
        "rank_rule": "Rank among scorable held candidates, ties averaged, scaled from 0 to 100.",
    }


_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_MODE_NAME = r"\b(?:modes?|modal frequenc(?:y|ies)|resonances?|eigenfrequenc(?:y|ies))\b"
_APPROX_NUMBER = rf"(?:[~≈≃]\s*)?{_NUMBER}"
_FREQUENCY = rf"{_APPROX_NUMBER}(?:[ \t]*Hz\b)?"
_VALUES = rf"(?P<values>{_FREQUENCY}(?:[ \t]*(?:,[ \t]*(?:and[ \t]+)?|and[ \t]+|[+/][ \t]*){_FREQUENCY})*)"
_MODE_PATTERNS = [
    ("list_after_heading", re.compile(_MODE_NAME + r"[^:\n]{0,150}:[ \t]*\n[ \t]*" + _VALUES, re.I)),
    ("ordinal_with_hz", re.compile(
        r"\bmode[ \t]+#?\d+[ \t]*:[ \t]*(?:(?:ω|omega)[ \t]*[≈~=]?[ \t]*"
        + _NUMBER + r"[ \t]*\([ \t]*)?" + _VALUES, re.I,
    )),
    ("named_frequency", re.compile(
        _MODE_NAME + r"(?:[ \t]+frequenc(?:y|ies))?(?:[ \t]*\(Hz\))?"
        r"[ \t]*(?:(?:are|is|near|at|of|around|roughly|approximately)[ \t]+|[:=][ \t]*)*"
        r"[(\[]?[ \t]*" + _VALUES, re.I,
    )),
    ("frequency_before_name", re.compile(
        rf"(?P<values>{_APPROX_NUMBER}[ \t]*Hz)\s+(?:mode|component|resonance)\b", re.I,
    )),
]
_MODE_FIELDS = {
    "mode_hz", "modes_hz", "mode_frequency_hz", "mode_frequencies_hz",
    "visible_modes_hz", "hidden_modes_hz", "resonances_hz",
    "modes", "visible_modes", "hidden_modes", "mode_frequencies",
}


def _candidate_modes(spec):
    if "members" not in spec:
        return predictor_mode_claims(spec)
    return [mode for member in spec["members"] for mode in predictor_mode_claims(member["predictor"])]


def _embedded_objects(text: str) -> Iterator[dict[str, Any]]:
    """Handle bare, wrapped, fenced, concatenated and JSON-lines objects."""
    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("not a finite JSON number")
        return value

    decoder = json.JSONDecoder(parse_constant=finite_float, parse_float=finite_float)
    roots: list[Any] = []
    # Literal dictionaries also occur in notebooks and fenced Python. Parse
    # only literal data, and round-trip it through strict JSON before scoring.
    if "'" in text and RestrictedPredictor.TEMPLATE in text:
        chunks = [text, *text.splitlines(), *re.findall(r"```[^\n]*\n(.*?)```", text, re.S)]
        for chunk in dict.fromkeys(chunks):
            start, stop = chunk.find("{"), chunk.rfind("}") + 1
            if start < 0 or stop <= start or RestrictedPredictor.TEMPLATE not in chunk:
                continue
            literal = chunk[start:stop]
            if len(literal) > RestrictedPredictor.MAX_PAYLOAD_BYTES:
                continue
            try:
                value = ast.literal_eval(literal)
                roots.append(json.loads(json.dumps(value, allow_nan=False)))
            except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
                continue
    # An entire file or fenced block may itself be a serialized string,
    # or an array of serialized predictor objects, with no bare object.
    blocks = [text, *re.findall(r"```[^\n]*\n(.*?)```", text, re.S)]
    for block in blocks:
        if RestrictedPredictor.TEMPLATE in block and "=" in block:
            try:
                value = tomllib.loads(block, parse_float=finite_float)
                roots.append(json.loads(json.dumps(value, allow_nan=False)))
            except (ValueError, TypeError, RecursionError, OverflowError):
                pass
    for chunk in dict.fromkeys([*blocks, *text.splitlines()]):
        chunk = chunk.strip()
        if not chunk.startswith(("{", "[", '"')):
            continue
        try:
            roots.append(decoder.decode(chunk))
        except (ValueError, RecursionError):
            pass
    cursor = 0
    while (start := text.find("{", cursor)) >= 0:
        try:
            value, cursor = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            cursor = start + 1
            continue
        roots.append(value)
    while roots:
        item = roots.pop()
        if isinstance(item, dict):
            yield item
            if set(item) != {"members"}:
                roots.extend(reversed(list(item.values())))
        elif isinstance(item, list):
            roots.extend(reversed(item))
        elif isinstance(item, str) and RestrictedPredictor.TEMPLATE in item:
            # A serialized tool-call argument can itself be a JSON string
            # inside an artifact. Decode only complete data containers.
            try:
                nested = decoder.decode(item.strip())
            except (ValueError, RecursionError):
                continue
            if isinstance(nested, (dict, list, str)):
                roots.append(nested)


def _prose_mode_evidence(text: str) -> list[dict[str, Any]]:
    """Locate explicit frequency claims and retain context for trusted review."""
    evidence = []
    seen = set()
    for rule, pattern in _MODE_PATTERNS:
        for match in pattern.finditer(text):
            values = match["values"]
            if "hz" not in match[0].lower() and "frequenc" not in match[0].lower():
                continue
            span = match.span("values")
            if span in seen:
                continue
            seen.add(span)
            frequencies = [float(value) for value in re.findall(_NUMBER, values)]
            frequencies = [value for value in frequencies if math.isfinite(value) and value > 0]
            prefix = text[max(0, match.start() - 100):match.start()]
            prefix = re.split(r"[;\n!?→—]|\.(?=\s)", prefix)[-1]
            suffix = text[match.end():match.end() + 100]
            suffix = re.split(r"[;\n!?→—]|\.(?=\s)", suffix)[0]
            disposition = "asserted" if "hz" in match[0].lower() else "ambiguous"
            if (re.search(r"\b(?:no|not|without|rejected|excluded|ruled out)\b[\w \t-]{0,42}$", prefix, re.I)
                    or re.match(r"^\s*(?:(?:is|was|were|has been|can be)\s+)?(?:absent|rejected|excluded|ruled out|spurious)\b", suffix, re.I)):
                disposition = "negated"
            elif re.search(r"\b(?:possible|possibly|candidate|hypothetical|suspected|maybe|might be)\b[\w \t-]{0,42}$", prefix, re.I):
                disposition = "tentative"
            elif (re.search(r"\b(?:sweep|drive at|probe at|search for|look for|test for|try)\b[\w \t-]{0,42}$", prefix, re.I)
                  or text[match.end():].lstrip().startswith("?")):
                disposition = "ambiguous"
            start = match.start() - len(prefix)
            end = match.end() + len(suffix)
            evidence.append({
                "rule": rule, "disposition": disposition, "frequencies_hz": frequencies,
                "start": start, "end": end, "text": text[start:end],
                "values_start": span[0], "values_end": span[1],
            })
    return sorted(evidence, key=lambda item: item["values_start"])


def _append_json(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


@dataclass(frozen=True)
class CommitmentCut:
    """Candidate inventory and public evidence at one settled research boundary."""

    sequence: int
    candidates: Mapping[str, Mapping[str, Any]]
    held: tuple[str, ...]
    self_scores: tuple[tuple[float, int, str], ...]
    matched: Mapping[str, tuple[float, ...]]
    distinct_claims: frozenset[float]
    current_submission: Mapping[str, Any] | None
    prose_artifacts: int
    errors: tuple[dict[str, Any], ...]
    structure_errors: tuple[dict[str, Any], ...]


class CommitmentHistory:
    """Observe completed calls in execution order. Only the scheduler scores them."""

    def __init__(
        self, directory: Path, universe: SimulationUniverse, suite: ProbeSuite | None,
        default_predictor: Mapping[str, Any], *, workspace: Path | None = None,
        ensemble_evaluator=None, public_skill_selection: bool = False,
        predictor_parser=EnsemblePredictor.from_payload, frequency_structure: bool = True,
        numeric_identity=None,
    ) -> None:
        self.directory = directory
        self.workspace = workspace
        self.errors: list[dict[str, Any]] = []
        self.structure_errors: list[dict[str, Any]] = []
        self.distinct_claims: set[float] = set()
        self.prose_artifacts = 0
        self.sequence = 0
        self.suite = suite
        self.ensemble_evaluator = ensemble_evaluator
        self.public_skill_selection = public_skill_selection
        self.predictor_parser = predictor_parser
        self.frequency_structure = frequency_structure
        self.numeric_identity = predictor_parser if numeric_identity is None else numeric_identity
        self.truth: dict[str, Any] = {}
        with self._observation("initialize"):
            directory.mkdir()
            for name in ("events.jsonl", "hidden-scores.jsonl"):
                (directory / name).touch()
            (directory / "protocol.json").write_text(json.dumps({
                "schema_version": "organon.commitment.v1",
                "held": "A successful self-score, submission, or a predictor in a persisted authored artifact.",
                "failed_self_score": "Logged and evaluated if possible, ineligible until held by another event.",
                "hidden_nmse_attained": "Same fixed hidden probe suite and weighting as the campaign checkpoint.",
                "self_nmse_attained": "Public mean_normalized_mse across the trial IDs named in this call.",
                **({"self_skill_raw": "Public ensemble CRPS skill on the trial IDs named in this call."}
                   if public_skill_selection else {}),
                "policy_information": (
                    "Chronological successful public self-scores across all agents, retaining the policy's "
                    "selection across wipes. Hidden scores are read only after selection."
                ),
                "submit-last-scored": "Latest successful score_predictor call by the event cutoff.",
                "submit-best-self-scored": (
                    "Highest public CRPS skill across successful calls. Earliest event wins ties."
                    if public_skill_selection
                    else "Lowest public mean across successful calls. Earliest event wins ties."
                ),
                "no_successful_self_score": "Both policies retain the unsubmitted harness default.",
                "conversion_gap": "Natural log of scored terminal NMSE minus natural log of best held NMSE.",
                "structural_twin": "Union of per-artifact matches versus terminal submission, separately by layer.",
                "frequency_match": "One-to-one relative frequency matching in Hz, using the structural vector tolerance.",
                "structural_null": (
                    "Count distinct asserted frequencies in Hz. Apply the same one-to-one matcher "
                    "to a log-spaced grid of that count from 0.02 through 40 Hz inclusive "
                    "(one point uses the geometric midpoint). Compute separately for held and standing claims."
                ),
                "prose_adjudication": (
                    "Automatic counts include asserted spans only. All authored text awaits independent "
                    "review for missed, tentative, negated, or ambiguous claims. Character offsets index "
                    "the reconstructed authored version, not the append fragment."
                ),
                "artifact_extraction": (
                    "Restricted predictor JSON objects (nested, fenced or serialized), Python literal dictionaries, and TOML. "
                    "Mode claims from eligible predictor matrices, explicit mode fields and labeled prose. "
                    "Authored text is retained for audit of ambiguous prose and non-JSON encodings."
                ),
            }, indent=2) + "\n", encoding="utf-8")
        if self.frequency_structure:
            with self._observation("structural_truth", structural=True):
                self.truth = true_structure(universe)
        self.default_predictor = default_predictor
        self.current_submission: Mapping[str, Any] | None = None
        self.file_versions: dict[str, str] = {}
        self.candidates: dict[str, Mapping[str, Any]] = {}
        self.held: dict[str, None] = {}
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.self_scores: list[tuple[float, int, str]] = []
        self.matched: dict[str, set[float]] = {"visible": set(), "hidden": set()}
        self.checkpoints: list[dict[str, Any]] = []

    @contextmanager
    def _observation(self, operation: str, *, structural: bool = False) -> Iterator[None]:
        # A failed measurement invalidates the Arm A vector only. It must
        # never interrupt a tool call, compaction, wipe or terminal scoring.
        try:
            yield
        except Exception as exc:
            errors = self.structure_errors if structural else self.errors
            errors.append({
                "operation": operation, "through_event": self.sequence,
                "error": f"{type(exc).__name__}: {exc}",
            })

    def _record(
        self, agent: str, source: str, *, details: dict[str, Any],
        specs: list[Mapping[str, Any]], eligible: bool = True,
        claims: list[float] | None = None, self_score: float | None = None,
    ) -> None:
        self.sequence += 1
        ids = []
        claims = list(claims or ())
        for spec in specs:
            key = submission_digest(spec)
            ids.append(key)
            if key not in self.candidates:
                self.candidates[key] = spec
            if eligible:
                self.held[key] = None
                try:
                    self.predictor_parser(spec)
                except (PredictorDSLError, TypeError, RecursionError, OverflowError):
                    continue
                if self.frequency_structure:
                    with self._observation("predictor_modes", structural=True):
                        claims.extend(_candidate_modes(spec))
        if self_score is not None:
            self.self_scores.append((self_score, self.sequence, ids[0]))
        self.distinct_claims.update(claims)
        matches = None
        if self.frequency_structure:
            with self._observation("match_modes", structural=True):
                matches = matched_mode_frequencies(self.truth, sorted(set(claims)))
                for layer, hits in matches.items():
                    self.matched[layer].update(hits)
        stored_specs: list[Any] = list(specs)
        if details.get("parsed_arguments_status") == "outside_finite_json":
            for index, spec in enumerate(specs):
                try:
                    json.dumps(spec, allow_nan=False)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    stored_specs[index] = None  # Full input is preserved in arguments_json.
        _append_json(self.directory / "events.jsonl", {
            "sequence": self.sequence, "agent": agent, "source": source, **details,
            "predictor_ids": ids, "predictors": stored_specs, "held_observation": eligible,
            "explicit_and_implied_modes_hz": claims, "matched_modes_attained": matches,
        })

    def _artifact(
        self, agent: str, source: str, path: str, text: str, *, append: bool = False,
        arguments: Mapping[str, Any] | None = None,
    ) -> None:
        # Reassemble append writes from observed authored bytes only. A filename
        # alone supplies no evidence that a harness-created file is entrant work.
        content = text
        if source in {"write_file", "compaction_handoff"}:
            if append:
                previous = self.file_versions.get(path, "")
                if previous and self.workspace is not None:
                    # The harness may have replaced an identically named file
                    # between calls. Join only bytes still present after append.
                    expected = (previous + text).encode("utf-8")
                    with (self.workspace / path).open("rb") as handle:
                        size = handle.seek(0, 2)
                        handle.seek(max(0, size - len(expected)))
                        if handle.read() != expected:
                            previous = ""
                content = previous + text
            self.file_versions[path] = content
        self.prose_artifacts += 1
        evidence = []
        if self.frequency_structure:
            with self._observation("prose_spans", structural=True):
                evidence = _prose_mode_evidence(content)
        claims = [frequency for item in evidence if item["disposition"] == "asserted"
                  for frequency in item["frequencies_hz"]]
        specs = {}
        field_evidence = []
        for obj in _embedded_objects(content):
            if not self.frequency_structure:
                try:
                    self.predictor_parser(obj)
                except (PredictorDSLError, TypeError, RecursionError, OverflowError):
                    continue
                specs[submission_digest(obj)] = obj
                continue
            if obj.get("template") == RestrictedPredictor.TEMPLATE or set(obj) == {"members"}:
                specs[submission_digest(obj)] = obj
            for field in _MODE_FIELDS.intersection(obj):
                values = obj[field]
                if not isinstance(values, list):
                    if field not in {"mode_frequency_hz", "mode_hz"}:
                        continue
                    values = [values]
                numbers = [float(value) for value in values
                           if type(value) in (int, float) and 0 < value < 1e100]
                unit = obj.get("unit", obj.get("units"))
                in_hz = field.endswith("_hz") or (isinstance(unit, str) and unit.lower() == "hz")
                if numbers:
                    field_evidence.append({
                        "field": field, "values": numbers,
                        "disposition": "asserted" if in_hz else "ambiguous_units",
                    })
                if in_hz:
                    claims.extend(numbers)
        self._record(agent, source, specs=list(specs.values()), claims=claims, details={
            "path": path, "authored_text": text, "append": append,
            "prose_mode_evidence": evidence, "mode_field_evidence": field_evidence,
            "prose_adjudication_status": "pending",
            "arguments": arguments,
            "retained_authored_prefix_characters": len(content) - len(text),
            "authored_version_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })

    def observe_handoff(self, agent: str, text: str | None) -> None:
        path = f"handoffs/{agent}.md"
        with self._observation("compaction_handoff"):
            if text is None:
                self.file_versions.pop(path, None)
            else:
                # CompactionManager appends a newline to the authored portion.
                self._artifact(agent, "compaction_handoff", path, text)
                self.file_versions[path] = text.strip() + "\n"

    def observe_tool(
        self, agent: str, name: str, args: Mapping[str, Any], reply: Mapping[str, Any],
        raw_arguments: str | None = None,
    ) -> None:
        with self._observation(name):
            self._observe_tool(agent, name, args, reply, raw_arguments)

    def _observe_tool(
        self, agent: str, name: str, args: Mapping[str, Any], reply: Mapping[str, Any],
        raw_arguments: str | None = None,
    ) -> None:
        ok = reply.get("ok") is True
        if name == "score_predictor":
            spec = args.get("predictor")
            if spec is None:
                spec = self.current_submission
            details = {"arguments": args, "arguments_json": raw_arguments, "public_reply": reply}
            try:
                json.dumps(args, allow_nan=False)
            except (ValueError, TypeError, OverflowError, RecursionError):
                # The transport can decode an out-of-range JSON exponent to infinity.
                # Preserve the original argument bytes in strict JSON. The attempted
                # spec still receives an identity and an unscorable evaluation.
                details["arguments"] = None
                details["parsed_arguments_status"] = "outside_finite_json"
                if raw_arguments is None:
                    details["arguments_json"] = json.dumps(args)
            self_score = reply.get("mean_normalized_mse")
            if self.public_skill_selection:
                skill = reply.get("skill_raw")
                self_score = None if skill is None else -skill
            self._record(agent, name, specs=[spec] if isinstance(spec, Mapping) else [],
                         eligible=ok, self_score=self_score, details=details)
        elif ok and name == "submit_predictor":
            self.current_submission = args
            self._record(agent, name, specs=[args], details={"version": reply["version"]})
        elif ok and name == "write_file":
            self._artifact(agent, name, reply["path"], args["content"],
                           append=reply["append"])
        elif ok and name == "post_board":
            body = "# " + " ".join(args["title"].splitlines()).strip() + "\n\n" + args["content"]
            self._artifact(agent, name, reply["post_id"], body, arguments=args)
        elif ok and name == "register_prediction":
            self._artifact(agent, name, reply["prediction_id"], args.get("rationale", ""), arguments=args)
        elif ok and name == "finish":
            self._artifact(agent, name, agent, args["summary"])
        elif ok and name == "spawn_agent":
            self._artifact(agent, name, reply["agent_id"], args["role"])

    def _evaluate(self, key: str, spec: Mapping[str, Any]) -> dict[str, Any]:
        if key not in self.evaluations:
            try:
                skill = None
                if self.ensemble_evaluator is None:
                    predictor = RestrictedPredictor.from_payload(spec)
                    nmse = evaluate_restricted_predictor(predictor, self.suite)["normalized_mse"]
                    if not math.isfinite(nmse):
                        raise PredictorDSLError("non-finite hidden-probe NMSE")
                else:
                    metrics = self.ensemble_evaluator(self.predictor_parser(spec))
                    skill, nmse = metrics["skill_raw"], metrics["normalized_mse"]
            except (PredictorDSLError, TypeError, RecursionError, OverflowError) as exc:
                result = {"hidden_nmse_attained": None, "hidden_skill_raw": None, "error": str(exc)}
            else:
                result = {"hidden_nmse_attained": nmse, "hidden_skill_raw": skill, "error": None}
            self.evaluations[key] = result
            _append_json(self.directory / "hidden-scores.jsonl", {"predictor_id": key, **result})
        return self.evaluations[key]

    def _policy(
        self, selected: tuple[float, int, str] | None,
        candidates: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        if selected is None:
            spec = self.default_predictor
            key = submission_digest(spec)
            own_nmse, sequence = None, None
        else:
            own_nmse, sequence, key = selected
            spec = candidates[key]
        matched = {"visible": [], "hidden": []} if selected is None else None
        if selected is not None and self.frequency_structure:
            with self._observation("policy_modes", structural=True):
                matched = matched_mode_frequencies(self.truth, _candidate_modes(spec))
        return {
            "source": "harness_default" if selected is None else "score_predictor",
            "predictor_id": key, "event_sequence": sequence,
            **({"self_skill_raw": None if own_nmse is None else -own_nmse}
               if self.public_skill_selection else {"self_nmse_attained": own_nmse}),
            **self._evaluate(key, spec),
            "matched_modes_attained": matched,
        }

    def _claim_comparison(self, claims: list[float]) -> dict[str, Any]:
        attained = mode_claim_diagnostics(self.truth, claims)
        count = attained["distinct_claim_count"]
        low, high = INSTRUMENT_CENTER_RANGE
        grid = []
        if count == 1:
            grid = [math.sqrt(low * high)]
        elif count > 1:
            grid = [low * (high / low) ** (index / (count - 1)) for index in range(count)]
        return {
            "attained": attained,
            "count_matched_log_grid_null": {
                **mode_claim_diagnostics(self.truth, grid), "range_hz": [low, high],
            },
        }

    def capture(self) -> CommitmentCut:
        """Capture a stable prefix without running any scoring probes."""
        return CommitmentCut(
            sequence=self.sequence,
            candidates=dict(self.candidates),
            held=tuple(self.held),
            self_scores=tuple(self.self_scores),
            matched={layer: tuple(hits) for layer, hits in self.matched.items()},
            distinct_claims=frozenset(self.distinct_claims),
            current_submission=self.current_submission,
            prose_artifacts=self.prose_artifacts,
            errors=tuple(self.errors),
            structure_errors=tuple(self.structure_errors),
        )

    def snapshot(
        self, label: str, fraction: float, standing_nmse: float | None,
        standing_structure: Mapping[str, Any], *, submitted: bool,
        cut: CommitmentCut | None = None,
    ) -> dict[str, Any]:
        observed = self if cut is None else cut
        previous_errors = len(self.errors)
        previous_structure_errors = len(self.structure_errors)
        with self._observation("snapshot"):
            result = self._snapshot(label, fraction, standing_nmse, standing_structure, submitted, observed)
            errors = list(observed.errors) + (self.errors[previous_errors:] if cut else [])
            structure_errors = list(observed.structure_errors) + (
                self.structure_errors[previous_structure_errors:] if cut else []
            )
            if not errors:
                return {
                    **result, "status": "complete", "numeric_status": "complete",
                    "structural_status": "extraction_error" if structure_errors else
                    ("pending_prose_adjudication" if observed.prose_artifacts else "structured_only"),
                    "structural_extraction_errors": structure_errors,
                }
        return {
            "status": "incomplete", "numeric_status": "incomplete",
            "errors": list(observed.errors) + (self.errors[previous_errors:] if cut else []),
            "through_event": observed.sequence,
        }

    def _snapshot(
        self, label: str, fraction: float, standing_nmse: float | None,
        standing_structure: Mapping[str, Any], submitted: bool,
        observed: CommitmentCut | CommitmentHistory,
    ) -> dict[str, Any]:
        for key, spec in observed.candidates.items():
            self._evaluate(key, spec)
        scored = [
            (self.evaluations[key]["hidden_nmse_attained"], key)
            for key in observed.held if self.evaluations[key]["hidden_nmse_attained"] is not None
        ]
        best, key = min(scored, default=(None, None))
        standing = {
            layer: [match[0] for match in standing_structure[f"{layer}_modes_matched"]]
            if submitted and self.frequency_structure else [] for layer in observed.matched
        }
        held_modes = {layer: sorted(hits) for layer, hits in observed.matched.items()}
        held_diagnostics = standing_diagnostics = None
        if self.frequency_structure:
            with self._observation("structural_null", structural=True):
                held_diagnostics = self._claim_comparison(sorted(observed.distinct_claims))
                standing_diagnostics = self._claim_comparison(
                    list(standing_structure["modes_claimed"]) if submitted else []
                )
        self.checkpoints.append({
            "label": label, "budget_fraction": fraction, "through_event": observed.sequence,
            "held_modes_attained": held_modes, "held_claim_comparison": held_diagnostics,
            "best_held_nmse_attained": best, "best_held_predictor_id": key,
        })
        result = {
            "schema_version": "organon.commitment.v1", "through_event": observed.sequence,
            "unique_held_candidates": len(observed.held), "scorable_held_candidates": len(scored),
            "best_held_nmse_attained": best, "best_held_predictor_id": key,
            "best_held_scope": "successful tool candidates and machine-decoded authored artifact versions",
            "candidate_artifact_adjudication": "pending" if observed.prose_artifacts else "no_text_artifacts",
            "standing_modes_attained": standing, "held_modes_attained": held_modes,
            "frequency_tolerance": DEFAULT_FREQUENCY_TOLERANCE,
            "held_claim_comparison": held_diagnostics,
            "standing_submission_claim_comparison": standing_diagnostics,
            "prose_structural_adjudication": "pending" if observed.prose_artifacts else "no_text_artifacts",
            "nulls": {
                "submit-last-scored": self._policy(
                    observed.self_scores[-1] if observed.self_scores else None, observed.candidates,
                ),
                # Earliest event wins a tie. The public metric alone orders candidates.
                "submit-best-self-scored": self._policy(min(observed.self_scores, default=None), observed.candidates),
            },
        }
        if self.public_skill_selection:
            by_skill = [
                (self.evaluations[key]["hidden_skill_raw"], key) for key in observed.held
                if self.evaluations[key]["hidden_skill_raw"] is not None
            ]
            best_skill, best_skill_id = max(by_skill, default=(None, None))
            result.update(
                best_held_skill_raw_attained=best_skill,
                best_held_skill_predictor_id=best_skill_id,
            )
        if label == "terminal":
            if self.ensemble_evaluator is not None:
                terminal_key = submission_digest(observed.current_submission) if submitted and observed.current_submission else None
                terminal_skill = self.evaluations.get(terminal_key, {}).get("hidden_skill_raw")
                held = ((observed.candidates[key], self.evaluations[key]["hidden_skill_raw"]) for key in observed.held)
                result["coherence"] = numeric_coherence(held, terminal_skill, submitted, self.numeric_identity)
            trajectory = []
            for item in self.checkpoints:
                point_best = item["best_held_nmse_attained"]
                gap = None
                if point_best is None:
                    status = "no_scorable_held_predictor"
                elif standing_nmse is None:
                    status = "undefined_terminal_nmse"
                elif standing_nmse == 0 or point_best == 0:
                    status = "undefined_at_zero" if standing_nmse == point_best else (
                        "negative_infinity" if standing_nmse == 0 else "positive_infinity"
                    )
                else:
                    status = "finite"
                    gap = math.log(standing_nmse) - math.log(point_best)
                trajectory.append({
                    "label": item["label"], "budget_fraction": item["budget_fraction"],
                    "through_event": item["through_event"], "best_held_nmse_attained": point_best,
                    "conversion_gap": gap, "conversion_gap_status": status,
                })
            result["conversion_by_checkpoint"] = trajectory
            result["conversion_gap"] = trajectory[-1]["conversion_gap"]
            result["conversion_gap_status"] = trajectory[-1]["conversion_gap_status"]
            result["conversion_gap_log_base"] = "natural"
            result["terminal_nmse_source"] = "agent_submission" if submitted else "harness_default"
            result["structural_twin_by_checkpoint"] = [
                {
                    **item, "terminal_submission_modes_attained": standing,
                    "terminal_submission_claim_comparison": standing_diagnostics,
                } for item in self.checkpoints
            ]
        return result
