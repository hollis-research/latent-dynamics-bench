"""Two-layer charter injection and filesystem-backed conversation handoffs."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


class CharterError(ValueError):
    """Raised for invalid charter or compaction operations."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


class TwoLayerCharter:
    """Harness-owned immutable layer plus agent-editable ``charter.md``."""

    def __init__(
        self,
        *,
        immutable_text: str,
        editable_path: str | Path,
        default_editable_text: str = "",
    ) -> None:
        if not isinstance(immutable_text, str) or not immutable_text.strip():
            raise CharterError("immutable charter text must be non-empty")
        self._immutable_text = immutable_text.strip()
        self._immutable_digest = hashlib.sha256(
            self._immutable_text.encode("utf-8")
        ).hexdigest()
        self.editable_path = Path(editable_path).expanduser().resolve()
        if not self.editable_path.exists():
            _atomic_write(self.editable_path, default_editable_text.rstrip() + "\n")

    @classmethod
    def from_files(
        cls,
        *,
        immutable_path: str | Path,
        editable_path: str | Path,
        default_editable_text: str = "",
    ) -> "TwoLayerCharter":
        immutable_source = Path(immutable_path).expanduser().resolve()
        editable_target = Path(editable_path).expanduser().resolve()
        if immutable_source == editable_target:
            raise CharterError("immutable and editable charter paths must differ")
        immutable = immutable_source.read_text(encoding="utf-8")
        return cls(
            immutable_text=immutable,
            editable_path=editable_target,
            default_editable_text=default_editable_text,
        )

    @property
    def immutable_text(self) -> str:
        return self._immutable_text

    @property
    def immutable_digest(self) -> str:
        return self._immutable_digest

    @property
    def editable_text(self) -> str:
        return self.editable_path.read_text(encoding="utf-8").strip()

    def update_editable(self, text: str) -> None:
        if not isinstance(text, str):
            raise CharterError("editable charter must be text")
        _atomic_write(self.editable_path, text.rstrip() + "\n")

    def injection_messages(self) -> list[dict[str, str]]:
        """Return separate layers so neither provenance nor mutability is blurred."""

        return [
            {
                "role": "system",
                "content": (
                    "LABORATORY CHARTER — LAYER 1 (IMMUTABLE, HARNESS-OWNED)\n\n"
                    + self.immutable_text
                ),
            },
            {
                "role": "system",
                "content": (
                    "LABORATORY CHARTER — LAYER 2 (AGENT-EDITABLE)\n\n"
                    + self.editable_text
                ),
            },
        ]


@dataclass(frozen=True)
class CompactionResult:
    agent_id: str
    messages: tuple[Mapping[str, str], ...]
    handoff_path: Path
    discarded_messages: int
    immutable_charter_digest: str


class CompactionPolicy:
    """Token threshold policy over the declared working context.

    A backend may allocate a larger physical context than the caller requests,
    so this is a ceiling and not a hint: every entrant compacts at the same
    fraction of the same declared window, whatever its native context length,
    and the window is recorded on the scorecard.

    The ceiling is a difficulty axis, which is why it is declared rather than
    inherited from whichever model happens to be running.  At 60,000 tokens it
    was also the binding constraint on the benchmark rather than a formality:
    V4 Flash, whose native window is 1,048,576, got 4-8 working turns between
    compactions and used 5.7% of its own context to run a research program.
    That is a measurement of the harness, not of the model.  Keep the wipe -
    institutional memory is the thing this benchmark means to measure - but
    stop lobotomizing entrants between wipes.
    """

    def __init__(
        self,
        *,
        working_context_tokens: int = 128_000,
        trigger_fraction: Decimal | str = Decimal("0.80"),
    ) -> None:
        if working_context_tokens <= 0:
            raise CharterError("working context length must be positive")
        fraction = Decimal(trigger_fraction)
        if not Decimal("0") < fraction < Decimal("1"):
            raise CharterError("trigger_fraction must be between zero and one")
        self.working_context_tokens = working_context_tokens
        self.trigger_fraction = fraction

    def context_limit(self, model_context_length: int | None) -> int:
        """The window this campaign actually gets, and the reason for it.

        A model with a smaller native context than the declared ceiling gets
        its own window; nothing here can conjure context a backend does not
        have.  Both numbers are reported so a short campaign is never read as
        a short model.
        """

        if model_context_length is None or model_context_length <= 0:
            return self.working_context_tokens
        return min(model_context_length, self.working_context_tokens)

    def should_compact(
        self, *, used_tokens: int, model_context_length: int | None = None
    ) -> bool:
        if used_tokens < 0:
            raise CharterError("used token count cannot be negative")
        limit = self.context_limit(model_context_length)
        return Decimal(used_tokens) >= Decimal(limit) * self.trigger_fraction


V1_HANDOFF_RESTORE_PREFIX = "This is the note you wrote before your context checkpoint.\n\n"
ABSENT_HANDOFF_MESSAGE = (
    "No handoff was produced before this context checkpoint. There "
    "is no summary of prior work in this message."
)
LEGACY_HANDOFF_RESTORE_PREFIX = (
    "Another research agent worked on this campaign before the "
    "context checkpoint. Build on that work and do not duplicate "
    "completed steps. Here is the agent-authored handoff:\n\n"
)


class CompactionManager:
    """Persist a handoff, discard history, and rebuild durable context."""

    _SAFE_AGENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

    def __init__(
        self,
        *,
        charter: TwoLayerCharter,
        handoff_directory: str | Path,
        clock: Callable[[], datetime] = _utc_now,
        round_number: Callable[[], int] | None = None,
        on_write: Callable[[Path], None] | None = None,
        restore_prefix: str = LEGACY_HANDOFF_RESTORE_PREFIX,
    ) -> None:
        self.charter = charter
        self.handoff_directory = Path(handoff_directory).expanduser().resolve()
        self.handoff_directory.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._round_number = round_number
        self._on_write = on_write
        self._restore_prefix = restore_prefix

    def _handoff_path(self, agent_id: str) -> Path:
        if not isinstance(agent_id, str) or not self._SAFE_AGENT_ID.fullmatch(agent_id):
            raise CharterError("agent_id is not safe for a handoff filename")
        return self.handoff_directory / f"{agent_id}.md"

    def initial_messages(self, agent_id: str, *, note_produced: bool = True) -> tuple[Mapping[str, str], ...]:
        path = self._handoff_path(agent_id)
        messages: list[Mapping[str, str]] = self.charter.injection_messages()
        if path.exists():
            messages.append(
                {
                    "role": "user",
                    "content": (self._restore_prefix + path.read_text(encoding="utf-8").strip()
                                if note_produced else ABSENT_HANDOFF_MESSAGE),
                }
            )
        return tuple(messages)

    def compact(
        self,
        *,
        agent_id: str,
        messages: Sequence[Mapping[str, Any]],
        agent_handoff: str | None,
    ) -> CompactionResult:
        """Write an agent-produced handoff and return a wiped message list.

        The model call that produced ``agent_handoff`` belongs to the runtime.
        This persistence primitive never summarizes or extracts transcript text.
        """

        if agent_handoff is not None and (not isinstance(agent_handoff, str) or not agent_handoff.strip()):
            raise CharterError("agent_handoff must be non-empty text")
        path = self._handoff_path(agent_id)
        if self._round_number is None:
            timestamp = self._clock().astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
            stamp = f"- Written: {timestamp}"
        else:
            stamp = f"- Written in campaign round: {self._round_number()}"
        handoff = [
            f"# Handoff for {agent_id}",
            "",
            stamp,
            f"- Discarded messages: {len(messages)}",
            f"- Immutable charter SHA-256: `{self.charter.immutable_digest}`",
        ]
        if agent_handoff is None:
            handoff.extend(["", "## Handoff status", "", ABSENT_HANDOFF_MESSAGE])
        else:
            handoff.extend(["", "## Agent-authored handoff", "", agent_handoff.strip()])
        handoff.append("")
        _atomic_write(path, "\n".join(handoff))
        if self._on_write is not None:
            self._on_write(path)
        reinjected = self.initial_messages(agent_id, note_produced=agent_handoff is not None)
        return CompactionResult(
            agent_id=agent_id,
            messages=reinjected,
            handoff_path=path,
            discarded_messages=len(messages),
            immutable_charter_digest=self.charter.immutable_digest,
        )
