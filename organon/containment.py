"""Ground truth must not be reachable from inside the sandbox.

The v13 three-way run produced a campaign that named all three hidden mode
frequencies to sixteen significant digits.  It had not measured them.  The
structural-attainment feature shipped an hour earlier wrote the trusted-side
comparison - true frequencies included - into ``checkpoint_snapshots/*.json``
*inside the agent's workspace*, and the director prompt tells entrants to read
that directory.  Two frontier entrants found it and used it.

That is a different species of failure from a claim the physics did not
support.  It is a containment failure, and the correct response is not more
care when writing payloads.  It is that the code holding the generator must not
be able to put what it knows where the agent can read it.  Two mechanisms here:

``ContainedSandboxWriter``
    The only route by which harness code writes into the agent-readable
    workspace.  Every payload is scanned against a fingerprint of the live
    generator before a byte reaches disk, and a hit refuses the write.  Fails
    closed, and fails loudly, because a silently dropped harness artifact is a
    bug we would find and a silently written one is a run we would trust.

``sweep_agent_visible``
    Runs at the end of every campaign against the *actual* bytes in the
    workspace and on the board, whatever produced them.  The write gate only
    guards the door it is installed on; this walks the room.  It is the check
    that catches the next helpful addition, because it is written against the
    generator's state rather than against a list of things we thought of.

Both work at the data level.  The pre-existing ``leak_audit`` scans strings for
a vocabulary of forbidden terms - "ground truth", "eigenvalue", "latent state"
- and it passed this leak without a murmur, because the truth was written as
well-named JSON fields carrying bare floats.  A vocabulary can only ever catch
leaks phrased the way we expected them to be phrased.

**How a copy is told from a measurement.**  Values are matched at twelve
significant digits.  A campaign that recovers a 13.147 Hz line from 100 Hz
sampled data at 8x noise can get three or four digits, and with a long enough
record and a good enough fit perhaps six.  Twelve is not attainable by any
route except reading the number.  So a twelve-digit agreement is a copy, and
the small number of digits an honest fit produces never trips it.  Values that
are effectively integers are excluded outright: state dimension, dead-channel
index, latent mode count and sensor rank are all small integers, they are all
guessable in one to five tries, and searching a workspace for the integer 3
finds only noise.  Those live in ``fingerprint.keys`` instead, where the check
is on names, not numbers.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from types import ModuleType
from typing import Any

import numpy as np


class ContainmentError(RuntimeError):
    """Raised when harness code tries to write generator state to the sandbox."""


# Twelve significant digits: far past what any fit of a noisy 100 Hz record can
# deliver, far short of the sixteen a float64 copy carries, so the comparison
# survives a value that was printed rather than serialized.
FLOAT_SIGNIFICANT_DIGITS = 12
# Short 1-4 sig-fig model constants (e.g. 0.20, 0.12, 1.23, 0.0068, 5e-5) are
# never unique secrets and would otherwise collide with ordinary tables/prose.
MIN_FINGERPRINTED_SIGNIFICANT_DIGITS = 5
# Below this magnitude a coincidental match says nothing; the generator's own
# small couplings are also the region where honest arithmetic underflows toward
# shared values.
MIN_TRACKED_MAGNITUDE = 1e-6
# Anything this close to a whole number is a dimension, an index or a count.
INTEGRALITY_TOLERANCE = 1e-9
# Sweep guard.  Experiment readouts are a few hundred rows; anything much
# larger than this is not an artifact we can usefully scan as text.
MAX_SCANNED_BYTES = 8 * 1024 * 1024

# Suffixes and prefixes that mark a field as carrying the trusted side's answer
# rather than the entrant's claim.  Naming discipline, enforced: any harness
# artifact bound for the sandbox that carries one of these has, by its own
# admission, put ground truth where the agent can read it.
TRUTH_NAME_MARKERS: tuple[str, ...] = (
    "_true",
    "_truth",
    "_actual",
    "_ground_truth",
    "_matched",
)
TRUTH_NAME_PREFIXES: tuple[str, ...] = ("true_", "truth_", "actual_")

# A ``key_vocabulary`` hit is a generator attribute name reused as a field name.
# It is worth eyeballing and it is not a leak: ``size``, ``rates`` and ``edges``
# are the generator's words and also everyone else's.
BREACH_KINDS: frozenset[str] = frozenset({"value", "key"})

# A float literal: requires a decimal point or an exponent, so bare integers in
# markdown prose and CSV row counts never enter the comparison.
_FLOAT_LITERAL = re.compile(
    r"[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\.\d+(?:[eE][-+]?\d+)?)"
)

_TEXT_SUFFIXES = frozenset(
    {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml", ".tsv", ""}
)


@dataclass(frozen=True)
class ContainmentFinding:
    """One place where agent-readable bytes carry something only the harness knows."""

    artifact: str
    kind: str  # "value" | "key"
    generator_field: str
    location: str
    excerpt: str

    def as_dict(self) -> dict[str, str]:
        return {
            "artifact": self.artifact,
            "kind": self.kind,
            "generator_field": self.generator_field,
            "location": self.location,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True)
class GeneratorFingerprint:
    """Everything the generator knows, in a form that can be searched for."""

    values: Mapping[str, str]
    keys: frozenset[str]
    _values_11: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        values_11: dict[str, str] = {}
        for full_key, field_name in self.values.items():
            key_11 = _value_key(full_key, sig_digits=FLOAT_SIGNIFICANT_DIGITS - 1)
            if key_11 is not None:
                values_11.setdefault(key_11, field_name)
        object.__setattr__(self, "_values_11", values_11)

    def match_value(self, number: float | str) -> str | None:
        key = _value_key(number)
        if key is None:
            return None
        hit = self.values.get(key)
        if hit is not None:
            return hit
        if _significant_digits_count(number) >= FLOAT_SIGNIFICANT_DIGITS - 1:
            key_11 = _value_key(number, sig_digits=FLOAT_SIGNIFICANT_DIGITS - 1)
            if key_11 is not None:
                return self._values_11.get(key_11)
        return None

    def match_key(self, name: str) -> str | None:
        """Name-level hit against the generator's own attribute vocabulary.

        Informational only.  Half these names are ordinary English - ``size``,
        ``rates``, ``edges`` - and a harness artifact is allowed to use them.
        What is not allowed is a name that admits it carries the answer, and
        that is ``declares_truth``, which is what actually refuses a write.
        """

        canonical = _strip_truth_markers(_canonical_name(name))
        if not canonical:
            return None
        return canonical if canonical in self.keys else None


def _significant_digits_count(number: Any) -> int:
    """Count significant decimal digits in a numeric value or string literal."""
    if isinstance(number, str):
        raw = number.strip()
        if not raw:
            return 0
        try:
            dec = Decimal(raw).normalize()
        except (ArithmeticError, ValueError):
            return 0
        if not dec.is_finite():
            return 0
        return len(dec.as_tuple().digits) if dec != 0 else 1
    try:
        value = float(number)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(value):
        return 0
    if value == 0.0:
        return 1
    try:
        dec = Decimal(f"{value:.{FLOAT_SIGNIFICANT_DIGITS}g}").normalize()
    except (ArithmeticError, ValueError):
        return 0
    return len(dec.as_tuple().digits) if dec != 0 else 1


def _value_key(number: Any, *, sig_digits: int = FLOAT_SIGNIFICANT_DIGITS) -> str | None:
    if _significant_digits_count(number) < MIN_FINGERPRINTED_SIGNIFICANT_DIGITS:
        return None
    try:
        value = float(number)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    magnitude = abs(value)
    if magnitude < MIN_TRACKED_MAGNITUDE:
        return None
    if abs(value - round(value)) < INTEGRALITY_TOLERANCE:
        return None
    return f"{value:.{sig_digits - 1}e}"


def _canonical_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    return name.strip().strip("_").casefold()


def _strip_truth_markers(canonical: str) -> str:
    for prefix in TRUTH_NAME_PREFIXES:
        if canonical.startswith(prefix):
            return canonical[len(prefix) :]
    for marker in TRUTH_NAME_MARKERS:
        if canonical.endswith(marker):
            return canonical[: -len(marker)]
    return canonical


def declares_truth(name: Any) -> bool:
    """True when a field name admits on its face that it carries the answer."""

    canonical = _canonical_name(name)
    if not canonical:
        return False
    return canonical != _strip_truth_markers(canonical)


_AGENT_REGISTRY_FIELDS: frozenset[str] = frozenset(
    {"_experiments", "_instruments", "experiments", "instruments"}
)


def _is_public_metadata(value: Any) -> bool:
    if isinstance(value, (type, ModuleType)) or callable(value):
        return True
    from organon.levels.spec import LevelSpec

    if isinstance(value, LevelSpec):
        return True
    if type(value).__name__ == "NumericalGym":
        return True
    return False


def _numeric_leaves(value: Any, *, _seen: set[int] | None = None) -> Iterator[float]:
    """Every scalar under a generator attribute, ignoring agent-owned registries and public specs."""

    if isinstance(value, (bool, str, bytes, bytearray)):
        return
    if _is_public_metadata(value):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in {"f", "i", "u"}:
            return
        for scalar in value.reshape(-1).tolist():
            yield float(scalar)
        return
    if isinstance(value, (int, float, np.floating, np.integer)):
        yield float(value)
        return
    if isinstance(value, Decimal):
        if value.is_finite():
            yield float(value)
        return

    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return
    _seen.add(obj_id)

    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(key, str) and key in _AGENT_REGISTRY_FIELDS:
                continue
            yield from _numeric_leaves(child, _seen=_seen)
        return
    if isinstance(value, (Sequence, set, frozenset)):
        for child in value:
            yield from _numeric_leaves(child, _seen=_seen)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for dc_field in dataclasses.fields(value):
            if dc_field.name in _AGENT_REGISTRY_FIELDS:
                continue
            yield from _numeric_leaves(getattr(value, dc_field.name), _seen=_seen)
        return
    if hasattr(value, "__dict__"):
        for attr_name, child in vars(value).items():
            if attr_name in _AGENT_REGISTRY_FIELDS:
                continue
            yield from _numeric_leaves(child, _seen=_seen)
        return


def generator_fingerprint(universe: Any) -> GeneratorFingerprint:
    """Fingerprint the live generator by introspection, not by enumeration.

    Reading ``vars(universe)`` rather than a hand-written list is the whole
    point: a field added to the engine next month is fingerprinted the day it
    exists, without anyone remembering to come back here.
    """

    ensure = getattr(universe, "_ensure_calibrated", None)
    if callable(ensure):
        ensure()

    values: dict[str, str] = {}
    keys: set[str] = set()

    def register(name: str, source: Any) -> None:
        if name in _AGENT_REGISTRY_FIELDS or _is_public_metadata(source):
            return
        canonical = _canonical_name(name)
        if canonical:
            keys.add(canonical)
        if dataclasses.is_dataclass(source) and not isinstance(source, type):
            for dc_field in dataclasses.fields(source):
                if dc_field.name not in _AGENT_REGISTRY_FIELDS:
                    nested = _canonical_name(dc_field.name)
                    if nested:
                        keys.add(nested)
        for scalar in _numeric_leaves(source):
            key = _value_key(scalar)
            if key is not None:
                values.setdefault(key, canonical or name)

    for name, attribute in vars(universe).items():
        register(name, attribute)

    # Derived truths the harness itself computes.  These are not attributes of
    # the engine, so introspection misses them, and they are precisely the
    # quantities the structural comparison handles - which is to say precisely
    # the ones that leaked.
    stiffness = getattr(universe, "_stiffness", None)
    if stiffness is not None:
        symmetric = 0.5 * (np.asarray(stiffness) + np.asarray(stiffness).T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        register(
            "visible_mode_frequencies",
            np.sqrt(eigenvalues[eigenvalues > 0.0]) / (2.0 * math.pi),
        )
    latent_omega = getattr(universe, "_latent_omega", None)
    if latent_omega is not None:
        register(
            "hidden_mode_frequencies",
            np.asarray(latent_omega) / (2.0 * math.pi),
        )
    omega = getattr(universe, "_omega", None)
    if omega is not None:
        register("mode_frequencies", np.asarray(omega) / (2.0 * math.pi))

    return GeneratorFingerprint(values=values, keys=frozenset(keys))


def scan_payload(
    payload: Any,
    fingerprint: GeneratorFingerprint,
    *,
    artifact: str = "<payload>",
) -> list[ContainmentFinding]:
    """Scan a structure bound for the sandbox before it is serialized."""

    findings: list[ContainmentFinding] = []

    def walk(node: Any, location: str) -> None:
        if isinstance(node, Mapping):
            for key, child in node.items():
                child_location = f"{location}.{key}"
                matched = fingerprint.match_key(key)
                if declares_truth(key):
                    findings.append(
                        ContainmentFinding(
                            artifact=artifact,
                            kind="key",
                            generator_field=matched or _canonical_name(key),
                            location=child_location,
                            excerpt=str(key),
                        )
                    )
                elif matched is not None:
                    findings.append(
                        ContainmentFinding(
                            artifact=artifact,
                            kind="key_vocabulary",
                            generator_field=matched,
                            location=child_location,
                            excerpt=str(key),
                        )
                    )
                walk(child, child_location)
            return
        if isinstance(node, (str, bytes)):
            if isinstance(node, str):
                findings.extend(
                    _scan_text(node, fingerprint, artifact=artifact, location=location)
                )
            return
        if isinstance(node, Sequence):
            for index, child in enumerate(node):
                walk(child, f"{location}[{index}]")
            return
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float, np.floating, np.integer)):
            matched = fingerprint.match_value(node)
            if matched is not None:
                findings.append(
                    ContainmentFinding(
                        artifact=artifact,
                        kind="value",
                        generator_field=matched,
                        location=location,
                        excerpt=repr(float(node)),
                    )
                )

    walk(payload, "$")
    return findings


def _scan_text(
    text: str,
    fingerprint: GeneratorFingerprint,
    *,
    artifact: str,
    location: str = "$",
) -> list[ContainmentFinding]:
    findings: list[ContainmentFinding] = []
    for match in _FLOAT_LITERAL.finditer(text):
        token = match.group()
        if _significant_digits_count(token) < MIN_FINGERPRINTED_SIGNIFICANT_DIGITS:
            continue
        matched = fingerprint.match_value(token)
        if matched is None:
            continue
        start = max(0, match.start() - 32)
        end = min(len(text), match.end() + 32)
        findings.append(
            ContainmentFinding(
                artifact=artifact,
                kind="value",
                generator_field=matched,
                location=f"{location}@{match.start()}",
                excerpt=text[start:end].replace("\n", " "),
            )
        )
    return findings


def _structured_keys(text: str) -> Iterator[Any]:
    """Yield decoded JSON documents from a .json or .jsonl body."""

    stripped = text.strip()
    if not stripped:
        return
    try:
        yield json.loads(stripped)
        return
    except (ValueError, RecursionError):
        pass
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except (ValueError, RecursionError):
            continue


@dataclass
class ContainmentReport:
    """What a sweep of the agent-readable surface found, and where."""

    scanned_files: int = 0
    scanned_bytes: int = 0
    skipped_files: list[str] = field(default_factory=list)
    findings: list[ContainmentFinding] = field(default_factory=list)
    harness_authored: list[str] = field(default_factory=list)

    @property
    def breaches(self) -> list[ContainmentFinding]:
        return [finding for finding in self.findings if finding.kind in BREACH_KINDS]

    @property
    def breached(self) -> bool:
        return bool(self.breaches)

    def as_dict(self) -> dict[str, Any]:
        by_artifact: dict[str, int] = {}
        for finding in self.breaches:
            by_artifact[finding.artifact] = by_artifact.get(finding.artifact, 0) + 1
        return {
            "breached": self.breached,
            "scanned_files": self.scanned_files,
            "scanned_bytes": self.scanned_bytes,
            "skipped_files": sorted(self.skipped_files),
            "breach_count": len(self.breaches),
            "finding_count": len(self.findings),
            "breaches_by_artifact": by_artifact,
            "harness_authored_artifacts": sorted(self.harness_authored),
            # Bounded: a breach needs to be readable in a scorecard, and the
            # full list lives in the findings file beside it.
            "findings": [finding.as_dict() for finding in self.findings[:50]],
            "float_significant_digits": FLOAT_SIGNIFICANT_DIGITS,
        }


def sweep_agent_visible(
    roots: Sequence[Path | str],
    fingerprint: GeneratorFingerprint,
    *,
    harness_authored: Sequence[str] = (),
) -> ContainmentReport:
    """Walk everything the agent can read and look for the generator in it.

    Value findings are breaches wherever they appear: a twelve-digit agreement
    in an entrant's own notes still means the number reached the workspace.
    Key findings are reported only for harness-authored artifacts, because an
    entrant is entitled to write ``hidden_modes`` in a file of its own guesses
    and that is a hypothesis, not a leak.
    """

    report = ContainmentReport(harness_authored=list(harness_authored))
    authored = {str(Path(item).as_posix()) for item in harness_authored}
    for root in roots:
        base = Path(root)
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(base).as_posix()
            artifact = f"{base.name}/{relative}"
            size = path.stat().st_size
            if size > MAX_SCANNED_BYTES:
                report.skipped_files.append(artifact)
                continue
            try:
                raw = path.read_bytes()
                if b"\x00" in raw:
                    report.skipped_files.append(artifact)
                    continue
                text = raw.decode("utf-8")
            except (UnicodeDecodeError, OSError):
                report.skipped_files.append(artifact)
                continue
            report.scanned_files += 1
            report.scanned_bytes += size
            report.findings.extend(
                _scan_text(text, fingerprint, artifact=artifact)
            )
            if relative in authored or artifact in authored:
                for document in _structured_keys(text):
                    report.findings.extend(
                        finding
                        for finding in scan_payload(
                            document, fingerprint, artifact=artifact
                        )
                        if finding.kind in {"key", "key_vocabulary"}
                    )
    return report


class ContainedSandboxWriter:
    """The only route by which harness code writes into the agent's workspace.

    Holding a reference to the generator's fingerprint rather than to the
    generator itself is deliberate.  This object cannot answer a question about
    the universe; it can only refuse to write an answer down.
    """

    def __init__(self, sandbox: Any, fingerprint: GeneratorFingerprint) -> None:
        self._sandbox = sandbox
        self._fingerprint = fingerprint
        self._authored: list[str] = []

    @property
    def authored(self) -> tuple[str, ...]:
        return tuple(self._authored)

    def _guard(self, relative_path: str, payload: Any) -> None:
        findings = [
            finding
            for finding in scan_payload(
                payload, self._fingerprint, artifact=str(relative_path)
            )
            if finding.kind in BREACH_KINDS
        ]
        if not findings:
            return
        detail = json.dumps(
            [finding.as_dict() for finding in findings[:8]], sort_keys=True
        )
        raise ContainmentError(
            "refused to write generator state into the agent-readable "
            f"workspace at {relative_path}: {detail}"
        )

    def write_json(self, relative_path: str, payload: Any) -> Path:
        self._guard(relative_path, payload)
        written = self._sandbox.write_text(
            relative_path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
        )
        self._authored.append(str(Path(relative_path).as_posix()))
        return written

    def write_text(self, relative_path: str, text: str) -> Path:
        self._guard(relative_path, text)
        written = self._sandbox.write_text(relative_path, text)
        self._authored.append(str(Path(relative_path).as_posix()))
        return written
