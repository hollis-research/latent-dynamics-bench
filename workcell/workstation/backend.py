"""Abstract workstation isolation backend interface and inline-spill helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from ..types import (
    INLINE_OUTPUT_HEAD_CHARS,
    INLINE_OUTPUT_MAX_CHARS,
    INLINE_OUTPUT_TAIL_CHARS,
    WorkstationExecResult,
)


def format_inline_output(
    text: str,
    *,
    spill_dir: Path,
    spill_filename: str,
    display_path: str | None = None,
    max_chars: int = INLINE_OUTPUT_MAX_CHARS,
    head_chars: int = INLINE_OUTPUT_HEAD_CHARS,
    tail_chars: int = INLINE_OUTPUT_TAIL_CHARS,
) -> tuple[str, str | None]:
    """Cap large tool output inline and spill the complete text to a workstation file."""
    if len(text) <= max_chars:
        return text, None
    spill_dir.mkdir(parents=True, exist_ok=True)
    spill_path = spill_dir / spill_filename
    spill_path.write_text(text, encoding="utf-8")
    visible_path = display_path if display_path is not None else str(spill_path)
    omitted = len(text) - head_chars - tail_chars
    truncated = (
        f"{text[:head_chars]}\n"
        f"... [{omitted} chars omitted; full output spilled to {visible_path}] ...\n"
        f"{text[-tail_chars:]}"
    )
    return truncated, visible_path


@runtime_checkable
class WorkstationBackend(Protocol):
    """Single backend interface shared by hardened container and QEMU VM backends."""

    @property
    def backend_kind(self) -> str:
        """Return ``'container'`` or ``'vm'``."""

    @property
    def notepad_dir(self) -> Path:
        """Host path (or mapped path) to the agent's markdown notepad directory."""

    def start(self, *, sim_now_iso: str, boot_iso: str, lab_order_filename: str, lab_order_text: str) -> None:
        """Create and boot the isolated workstation with initial notepad order file."""

    def step_clock(
        self,
        sim_now_iso: str,
        uptime_seconds: float,
        *,
        shift_remaining_seconds: float | None = None,
    ) -> None:
        """Advance the workstation's guest-visible clock and uptime to ``sim_now_iso``."""

    @property
    def last_sleep_charged_seconds(self) -> float:
        """Return simulated sleep seconds charged by the most recent ``exec`` call."""

    def freeze(self) -> None:
        """Freeze all workstation processes between model turns."""

    def thaw(self) -> None:
        """Resume workstation processes at turn/command start."""

    def exec(self, command: str, *, idle_timeout_seconds: float = 60.0) -> WorkstationExecResult:
        """Execute a foreground command on pinned cores, charging real wall seconds."""

    def submit_background_job(
        self,
        *,
        job_id: str,
        command: str,
        snapshot_files: Sequence[str],
        sim_now_iso: str,
    ) -> Mapping[str, Any]:
        """Run a background snapshot job in an isolated worker on core-hour allocation."""

    def read_file(self, path: str) -> str:
        """Read a workstation file."""

    def write_file(self, path: str, content: str, *, sim_ns: int | None = None) -> None:
        """Write a workstation file and stamp its mtime to simulated time."""

    def edit_file(self, path: str, target: str, replacement: str, *, sim_ns: int | None = None) -> None:
        """Edit an existing file cleanly."""

    def delete_file(self, path: str) -> None:
        """Delete a workstation file."""

    def list_files(self, root: str = ".") -> tuple[str, ...]:
        """List files inside the workstation workspace/notepad."""

    def restamp_mtimes(self, sim_ns: int) -> None:
        """Normalize mtimes of agent-writable files to ``sim_ns``."""

    def snapshot(self, dest_dir: Path) -> Mapping[str, Any]:
        """Capture full workstation filesystem/state snapshot for resume."""

    def restore(self, snapshot_dir: Path, metadata: Mapping[str, Any]) -> None:
        """Restore workstation from a saved snapshot."""

    def stop(self) -> None:
        """Cleanly terminate and clean up workstation runtime resources."""
