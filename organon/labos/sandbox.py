"""Filesystem tools scoped to a single campaign working directory."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


class SandboxError(ValueError):
    """Base class for invalid or unsafe sandbox requests."""


class UnknownCSVColumn(SandboxError):
    def __init__(self, index: int, column: str) -> None:
        super().__init__(f"unknown CSV column: {column}")
        self.index = index


class SandboxPathError(SandboxError):
    """Raised when a requested path escapes the campaign root."""


@dataclass(frozen=True)
class CSVSlice:
    path: str
    columns: tuple[str, ...]
    start: int
    limit: int
    total_rows: int
    rows: tuple[Mapping[str, str], ...]

    @property
    def has_more(self) -> bool:
        return self.start + len(self.rows) < self.total_rows

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "columns": list(self.columns),
            "start": self.start,
            "limit": self.limit,
            "total_rows": self.total_rows,
            "has_more": self.has_more,
            "rows": [dict(row) for row in self.rows],
        }


@dataclass(frozen=True)
class CSVSummary:
    path: str
    columns: tuple[str, ...]
    row_count: int
    sampled_rows: tuple[Mapping[str, str], ...]
    numeric: Mapping[str, Mapping[str, int | float]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "columns": list(self.columns),
            "row_count": self.row_count,
            "sampled_rows": [dict(row) for row in self.sampled_rows],
            "numeric": {
                column: dict(stats) for column, stats in self.numeric.items()
            },
        }


class CampaignSandbox:
    """Read, write, list, and compact-CSV tools confined under ``root``."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_text_bytes: int = 10 * 1024 * 1024,
        max_slice_rows: int = 1_000,
        round_journal: Path | None = None,
        round_number: Callable[[], int] | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if max_text_bytes <= 0 or max_slice_rows <= 0:
            raise ValueError("sandbox limits must be positive")
        self.max_text_bytes = max_text_bytes
        self.max_slice_rows = max_slice_rows
        self._round_journal = round_journal
        self._round_number = round_number
        self.file_rounds: dict[str, int] = {}
        if (round_journal is None) != (round_number is None):
            raise ValueError("round journal and round counter must be supplied together")
        if round_journal is not None and round_journal.is_file():
            with round_journal.open(encoding="utf-8") as journal:
                for line in journal:
                    entry = json.loads(line)
                    self.file_rounds[entry["path"]] = entry["round"]

    def record_write(self, path: Path) -> None:
        if self._round_journal is None:
            return
        name = self._display_path(path)
        number = self._round_number()
        with self._round_journal.open("a", encoding="utf-8") as journal:
            journal.write(json.dumps({"path": name, "round": number}) + "\n")
        self.file_rounds[name] = number

    def write_metadata(self, relative_path: str | Path) -> dict[str, int]:
        if self._round_journal is None:
            return {}
        name = self._display_path(self.resolve_path(relative_path))
        return {"written_round": self.file_rounds[name]} if name in self.file_rounds else {}

    def resolve_path(self, relative_path: str | Path, *, allow_root: bool = False) -> Path:
        path = Path(relative_path)
        if path.is_absolute():
            path = path.relative_to(path.anchor)
        candidate = (self.root / path).resolve(strict=False)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise SandboxPathError("path escapes the campaign sandbox") from exc
        if candidate == self.root and not allow_root:
            raise SandboxPathError("a file path is required")
        return candidate

    def _display_path(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def write_text(
        self,
        relative_path: str | Path,
        content: str,
        *,
        append: bool = False,
    ) -> Path:
        if not isinstance(content, str):
            raise SandboxError("content must be text")
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_text_bytes:
            raise SandboxError("content exceeds the configured write limit")
        path = self.resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Re-resolve after creating parents to catch any concurrently introduced
        # symlink before opening the file.
        path = self.resolve_path(Path(relative_path))
        if append:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(content)
            self.record_write(path)
            return path

        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        self.record_write(path)
        return path

    def read_text(
        self,
        relative_path: str | Path,
        *,
        start: int = 0,
        limit: int | None = None,
    ) -> str:
        if start < 0 or (limit is not None and limit < 0):
            raise SandboxError("text slice offsets cannot be negative")
        path = self.resolve_path(relative_path)
        if not path.is_file():
            raise SandboxError(f"file does not exist: {relative_path}")
        if path.stat().st_size > self.max_text_bytes:
            raise SandboxError("file exceeds the configured read limit")
        text = path.read_text(encoding="utf-8")
        return text[start:] if limit is None else text[start : start + limit]

    def list_files(self, relative_directory: str | Path = ".") -> tuple[str, ...]:
        directory = self.resolve_path(relative_directory, allow_root=True)
        if not directory.is_dir():
            raise SandboxError(f"not a directory: {relative_directory}")
        files: list[str] = []
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            try:
                resolved.relative_to(self.root)
            except ValueError:
                continue
            files.append(self._display_path(path))
        return tuple(sorted(files))

    def write_csv(
        self,
        relative_path: str | Path,
        rows: Iterable[Mapping[str, Any] | Sequence[Any]],
        *,
        fieldnames: Sequence[str] | None = None,
    ) -> Path:
        path = self.resolve_path(relative_path)
        if path.suffix.lower() != ".csv":
            raise SandboxError("CSV files must use a .csv suffix")
        path.parent.mkdir(parents=True, exist_ok=True)
        path = self.resolve_path(relative_path)
        iterator = iter(rows)
        try:
            first = next(iterator)
        except StopIteration:
            first = None

        if fieldnames is not None:
            columns = tuple(str(name) for name in fieldnames)
        elif isinstance(first, Mapping):
            columns = tuple(str(name) for name in first.keys())
        else:
            raise SandboxError("fieldnames are required for empty or sequence rows")
        if not columns or len(set(columns)) != len(columns):
            raise SandboxError("CSV fieldnames must be non-empty and unique")

        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                if isinstance(first, Mapping) or first is None:
                    writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
                    writer.writeheader()
                    if first is not None:
                        writer.writerow(first)
                    for row in iterator:
                        if not isinstance(row, Mapping):
                            raise SandboxError("cannot mix mapping and sequence CSV rows")
                        writer.writerow(row)
                else:
                    writer = csv.writer(handle)
                    writer.writerow(columns)
                    writer.writerow(first)
                    for row in iterator:
                        if isinstance(row, Mapping):
                            raise SandboxError("cannot mix mapping and sequence CSV rows")
                        writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        self.record_write(path)
        return path

    def _csv_reader(self, path: Path) -> tuple[Any, csv.DictReader]:
        handle = path.open("r", encoding="utf-8", newline="")
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            handle.close()
            raise SandboxError("CSV file has no header")
        return handle, reader

    def read_csv_slice(
        self,
        relative_path: str | Path,
        *,
        start: int = 0,
        limit: int = 50,
        columns: Sequence[str] | None = None,
    ) -> CSVSlice:
        if start < 0 or limit < 0 or limit > self.max_slice_rows:
            raise SandboxError(
                f"CSV slices require start >= 0 and 0 <= limit <= {self.max_slice_rows}"
            )
        path = self.resolve_path(relative_path)
        if not path.is_file() or path.suffix.lower() != ".csv":
            raise SandboxError("CSV path must name an existing .csv file")
        handle, reader = self._csv_reader(path)
        try:
            available = tuple(reader.fieldnames or ())
            selected = tuple(columns) if columns is not None else available
            for index, column in enumerate(selected):
                if column not in available:
                    raise UnknownCSVColumn(index, column)
            rows: list[Mapping[str, str]] = []
            total = 0
            for index, row in enumerate(reader):
                total = index + 1
                if start <= index < start + limit:
                    rows.append({column: row.get(column, "") for column in selected})
            return CSVSlice(
                path=self._display_path(path),
                columns=selected,
                start=start,
                limit=limit,
                total_rows=total,
                rows=tuple(rows),
            )
        finally:
            handle.close()

    def read_csv_column(
        self,
        relative_path: str | Path,
        column: str,
        *,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        max_samples: int = 200_000,
    ) -> tuple[float, ...]:
        """Read one whole numeric column for trusted-side computation.

        Deliberately not bounded by ``max_slice_rows``: this feeds the
        calculator, whose replies are bounded at the other end, so the row cap
        that keeps a *readable* slice small has no business truncating a fit.
        The values never reach an agent except through whatever the agent's own
        expression reduces them to.
        """

        if start < 0 or stride < 1 or (stop is not None and stop < start):
            raise SandboxError("column reads need 0 <= start <= stop and stride >= 1")
        path = self.resolve_path(relative_path)
        if not path.is_file() or path.suffix.lower() != ".csv":
            raise SandboxError("CSV path must name an existing .csv file")
        handle, reader = self._csv_reader(path)
        try:
            if column not in (reader.fieldnames or ()):
                raise SandboxError(f"unknown CSV column: {column}")
            values: list[float] = []
            for index, row in enumerate(reader):
                if index < start:
                    continue
                if stop is not None and index >= stop:
                    break
                if (index - start) % stride:
                    continue
                raw = row.get(column, "")
                try:
                    values.append(float(raw))
                except (TypeError, ValueError) as exc:
                    raise SandboxError(
                        f"column {column} is not numeric at row {index}"
                    ) from exc
                if len(values) > max_samples:
                    raise SandboxError("column read exceeds the sample ceiling")
            return tuple(values)
        finally:
            handle.close()

    def compact_csv(
        self,
        relative_path: str | Path,
        *,
        sample_rows: int = 8,
    ) -> CSVSummary:
        """Return downsampled rows and streaming numeric summaries."""

        if sample_rows < 0 or sample_rows > self.max_slice_rows:
            raise SandboxError(
                f"sample_rows must be between 0 and {self.max_slice_rows}"
            )
        path = self.resolve_path(relative_path)
        if not path.is_file() or path.suffix.lower() != ".csv":
            raise SandboxError("CSV path must name an existing .csv file")

        handle, reader = self._csv_reader(path)
        count = 0
        accumulators: dict[str, list[float]] = {}
        columns = tuple(reader.fieldnames or ())
        try:
            for row in reader:
                count += 1
                for column in columns:
                    raw = row.get(column, "")
                    try:
                        number = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(number):
                        continue
                    state = accumulators.setdefault(
                        column, [0.0, math.inf, -math.inf, 0.0]
                    )
                    state[0] += 1
                    state[1] = min(state[1], number)
                    state[2] = max(state[2], number)
                    state[3] += number
        finally:
            handle.close()

        numeric: dict[str, Mapping[str, int | float]] = {}
        for column, (numeric_count, minimum, maximum, total) in accumulators.items():
            numeric[column] = {
                "count": int(numeric_count),
                "min": minimum,
                "max": maximum,
                "mean": total / numeric_count,
            }

        if sample_rows == 0 or count == 0:
            sample_indices: set[int] = set()
        elif sample_rows == 1:
            sample_indices = {0}
        else:
            sample_count = min(sample_rows, count)
            sample_indices = {
                round(index * (count - 1) / (sample_count - 1))
                for index in range(sample_count)
            }
        sampled: list[Mapping[str, str]] = []
        if sample_indices:
            handle, reader = self._csv_reader(path)
            try:
                for index, row in enumerate(reader):
                    if index in sample_indices:
                        sampled.append(dict(row))
            finally:
                handle.close()

        return CSVSummary(
            path=self._display_path(path),
            columns=columns,
            row_count=count,
            sampled_rows=tuple(sampled),
            numeric=numeric,
        )
