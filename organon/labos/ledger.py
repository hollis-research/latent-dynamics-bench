"""Append-only, HMAC-authenticated experiment provenance."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping

try:  # pragma: no cover - available on the supported Unix host
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


class LedgerError(RuntimeError):
    """Base class for provenance-ledger errors."""


class LedgerIntegrityError(LedgerError):
    """Raised when an existing ledger is malformed or fails authentication."""


@dataclass(frozen=True)
class LedgerVerification:
    valid: bool
    records: int
    error: str | None = None
    line: int | None = None
    head_signature: str | None = None

    def __bool__(self) -> bool:
        return self.valid


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"ledger values must be JSON-compatible, got {type(value).__name__}")


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


class ProvenanceLedger:
    """A chained HMAC JSONL ledger.

    Each signature covers the record, its sequence number, and the previous
    signature. Consequently mutation, insertion, deletion from the middle, and
    reordering are detected. Tail truncation requires an externally retained
    head signature to detect; ``verify(expected_head_signature=...)`` supports
    that check.
    """

    VERSION = 1

    def __init__(self, path: str | Path, hmac_key: str | bytes) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else hmac_key
        if not isinstance(key, bytes) or not key:
            raise ValueError("hmac_key must be non-empty bytes or text")
        self._key = key
        self._lock = RLock()

        if self.path.exists():
            verification = self.verify()
            if not verification:
                raise LedgerIntegrityError(
                    f"cannot open invalid ledger: {verification.error}"
                )

    def _signature(self, unsigned: Mapping[str, Any]) -> str:
        return hmac.new(
            self._key, _canonical_bytes(unsigned), hashlib.sha256
        ).hexdigest()

    def _verify_lines(
        self,
        lines: Iterable[str],
        *,
        expected_head_signature: str | None = None,
    ) -> LedgerVerification:
        previous: str | None = None
        count = 0
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                return LedgerVerification(
                    False, count, "blank lines are not valid records", line_number, previous
                )
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError as exc:
                return LedgerVerification(
                    False, count, f"invalid JSON: {exc.msg}", line_number, previous
                )
            if not isinstance(envelope, dict):
                return LedgerVerification(
                    False, count, "record envelope is not an object", line_number, previous
                )
            signature = envelope.get("signature")
            unsigned = {key: value for key, value in envelope.items() if key != "signature"}
            if envelope.get("version") != self.VERSION:
                return LedgerVerification(
                    False, count, "unsupported ledger version", line_number, previous
                )
            if envelope.get("sequence") != count:
                return LedgerVerification(
                    False, count, "non-contiguous sequence", line_number, previous
                )
            if envelope.get("previous_signature") != previous:
                return LedgerVerification(
                    False, count, "broken signature chain", line_number, previous
                )
            if not isinstance(signature, str) or not hmac.compare_digest(
                signature, self._signature(unsigned)
            ):
                return LedgerVerification(
                    False, count, "HMAC verification failed", line_number, previous
                )
            if not isinstance(envelope.get("record"), dict):
                return LedgerVerification(
                    False, count, "record payload is not an object", line_number, previous
                )
            previous = signature
            count += 1

        if expected_head_signature is not None and not hmac.compare_digest(
            previous or "", expected_head_signature
        ):
            return LedgerVerification(
                False, count, "head signature does not match", None, previous
            )
        return LedgerVerification(True, count, head_signature=previous)

    def verify(
        self, *, expected_head_signature: str | None = None
    ) -> LedgerVerification:
        with self._lock:
            if not self.path.exists():
                return self._verify_lines(
                    (), expected_head_signature=expected_head_signature
                )
            with self.path.open("r", encoding="utf-8") as handle:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
                try:
                    return self._verify_lines(
                        handle,
                        expected_head_signature=expected_head_signature,
                    )
                finally:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def verify_or_raise(self) -> LedgerVerification:
        result = self.verify()
        if not result:
            raise LedgerIntegrityError(
                f"ledger verification failed at line {result.line}: {result.error}"
            )
        return result

    def append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Append and return a signed envelope.

        The file is opened with append semantics and locked while the chain head
        is read and extended, so concurrent agents cannot reuse a sequence.
        """

        normalized = _jsonable(record)
        if not isinstance(normalized, dict):
            raise TypeError("ledger record must be a mapping")

        with self._lock:
            flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
            descriptor = os.open(self.path, flags, 0o600)
            with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    handle.seek(0)
                    existing_lines = handle.readlines()
                    verification = self._verify_lines(existing_lines)
                    if not verification:
                        raise LedgerIntegrityError(
                            f"refusing to append to invalid ledger at line "
                            f"{verification.line}: {verification.error}"
                        )
                    unsigned = {
                        "version": self.VERSION,
                        "sequence": verification.records,
                        "previous_signature": verification.head_signature,
                        "record": normalized,
                    }
                    envelope = {**unsigned, "signature": self._signature(unsigned)}
                    encoded = json.dumps(
                        envelope,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    handle.seek(0, os.SEEK_END)
                    handle.write(encoded + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    return envelope
                finally:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def append_experiment(
        self,
        *,
        experiment_id: str,
        config: Mapping[str, Any],
        instrument: Mapping[str, Any] | None,
        readout_digest: str,
        credits: Decimal | int | str,
        requesting_agent: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not experiment_id or not requesting_agent or not readout_digest:
            raise ValueError(
                "experiment_id, requesting_agent, and readout_digest are required"
            )
        record = {
            "kind": "experiment",
            "experiment_id": experiment_id,
            "config": dict(config),
            "instrument": dict(instrument) if instrument is not None else None,
            "readout_digest": readout_digest,
            "credits": str(credits),
            "requesting_agent": requesting_agent,
            "metadata": dict(metadata or {}),
        }
        return self.append(record)

    def records(self) -> tuple[dict[str, Any], ...]:
        self.verify_or_raise()
        if not self.path.exists():
            return ()
        with self.path.open("r", encoding="utf-8") as handle:
            return tuple(json.loads(line)["record"] for line in handle)
