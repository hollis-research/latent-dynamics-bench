"""Append-only Markdown board used as institutional memory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Callable, Iterable


class BoardError(ValueError):
    """Raised for invalid board operations."""


@dataclass(frozen=True)
class BoardPost:
    sequence: int
    path: Path
    author: str
    timestamp: str | None
    ledger_ids: tuple[str, ...]
    written_round: int | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Board:
    """A directory of immutable, monotonically numbered Markdown posts."""

    def __init__(
        self,
        directory: str | Path,
        *,
        clock: Callable[[], datetime] = _utc_now,
        round_number: Callable[[], int] | None = None,
    ) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._round_number = round_number
        self._lock = RLock()

    def _next_sequence_hint(self) -> int:
        sequences: list[int] = []
        for path in self.directory.glob("*.md"):
            prefix = path.stem.split("-", 1)[0]
            if prefix.isdigit():
                sequences.append(int(prefix))
        return max(sequences, default=0) + 1

    def append(
        self,
        *,
        author: str,
        body: str,
        ledger_ids: Iterable[str] = (),
    ) -> BoardPost:
        if not isinstance(author, str) or not author.strip():
            raise BoardError("author must be a non-empty string")
        if not isinstance(body, str) or not body.strip():
            raise BoardError("body must be a non-empty string")
        if "\x00" in body:
            raise BoardError("board body cannot contain NUL bytes")
        safe_author = " ".join(author.splitlines()).strip()
        references = tuple(str(item) for item in ledger_ids)
        written_round = self._round_number() if self._round_number else None
        timestamp = None
        if written_round is None:
            timestamp = self._clock().astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        stamp = f"round: {written_round}" if written_round is not None else f"timestamp: {json.dumps(timestamp)}"

        with self._lock:
            sequence = self._next_sequence_hint()
            while True:
                path = self.directory / f"{sequence:06d}-post.md"
                try:
                    descriptor = os.open(
                        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444
                    )
                    break
                except FileExistsError:
                    sequence += 1

            header = [
                "---",
                f"author: {json.dumps(safe_author, ensure_ascii=False)}",
                stamp,
                "ledger_ids: "
                + json.dumps(list(references), ensure_ascii=False, separators=(",", ":")),
                "---",
                "",
            ]
            encoded = ("\n".join(header) + body.rstrip() + "\n").encode("utf-8")
            try:
                os.write(descriptor, encoded)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return BoardPost(sequence, path, safe_author, timestamp, references, written_round)

    def list_posts(self) -> tuple[Path, ...]:
        return tuple(sorted(self.directory.glob("*.md")))

    def read(self, post: int | str | Path) -> str:
        if isinstance(post, int):
            matches = tuple(self.directory.glob(f"{post:06d}-*.md"))
            if len(matches) != 1:
                raise BoardError(f"board post {post} does not exist")
            path = matches[0]
        else:
            path = Path(post)
            if not path.is_absolute():
                path = self.directory / path
            path = path.resolve()
            try:
                path.relative_to(self.directory)
            except ValueError as exc:
                raise BoardError("board path escapes the board directory") from exc
        if path.suffix != ".md" or not path.is_file():
            raise BoardError("board post must be an existing Markdown file")
        return path.read_text(encoding="utf-8")
