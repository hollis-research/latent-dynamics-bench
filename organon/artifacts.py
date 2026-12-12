"""Campaign artifact layout and append-only transcript logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from threading import RLock
from typing import Any, Mapping


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class CampaignArtifacts:
    """Where a campaign's bytes live, split by who is allowed to read them.

    ``workspace`` and ``board`` are the agent-readable surface: the sandbox is
    rooted at ``workspace`` and every path that escapes it is refused.
    Everything else here - ``harness``, ``transcripts``, ``ledger``,
    ``scorecard`` - is the trusted side, and nothing under it is reachable by
    any tool an entrant can call.  The split was always in the directory
    layout; what was missing was anything stopping harness code from choosing
    to write across it, which is how the v13 structural comparison put hidden
    mode frequencies into the sandbox.  See :mod:`organon.containment`.
    """

    root: Path
    workspace: Path
    board: Path
    transcripts: Path
    raw: Path
    ledger: Path
    scorecard: Path
    # Trusted-side checkpoint records: the full score, the predictor as
    # submitted, and the structural comparison against the generator.  This is
    # where everything the agent-visible snapshot no longer carries now goes.
    harness: Path

    @classmethod
    def create(
        cls,
        output_root: Path | str,
        campaign_id: str,
        *,
        exist_ok: bool = False,
    ) -> "CampaignArtifacts":
        if not isinstance(campaign_id, str) or not _SAFE_ID.fullmatch(campaign_id):
            raise ValueError("campaign_id must be a safe non-empty path component")
        root = (Path(output_root).expanduser().resolve() / campaign_id).resolve()
        root.mkdir(parents=True, exist_ok=exist_ok)
        workspace = root / "workspace"
        board = root / "board"
        transcripts = root / "transcripts"
        raw = workspace / "experiments"
        harness = root / "harness"
        for directory in (workspace, board, transcripts, raw, harness):
            directory.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            workspace=workspace,
            board=board,
            transcripts=transcripts,
            raw=raw,
            ledger=root / "ledger.jsonl",
            scorecard=root / "scorecard.json",
            harness=harness,
        )

    @property
    def agent_readable_roots(self) -> tuple[Path, ...]:
        """Exactly the directories an entrant's tools can reach."""

        return (self.workspace, self.board)

    def scorecard_paths(self) -> dict[str, str]:
        return {
            "campaign_root": str(self.root),
            "workspace": str(self.workspace),
            "board": str(self.board),
            "transcripts": str(self.transcripts),
            "ledger": str(self.ledger),
            "harness": str(self.harness),
        }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class TranscriptLogger:
    """Thread-safe full-fidelity JSONL transcripts, one file per agent."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()

    def _path(self, agent_id: str) -> Path:
        if not isinstance(agent_id, str) or not _SAFE_ID.fullmatch(agent_id):
            raise ValueError("agent_id must be a safe non-empty path component")
        return self.directory / f"{agent_id}.jsonl"

    def append(self, agent_id: str, event: str, payload: Any) -> Path:
        if not isinstance(event, str) or not event:
            raise ValueError("event must be non-empty text")
        record = {
            "timestamp": utc_timestamp(),
            "agent_id": agent_id,
            "event": event,
            "payload": _jsonable(payload),
        }
        encoded = json.dumps(
            record, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        path = self._path(agent_id)
        with self._lock, path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return path

