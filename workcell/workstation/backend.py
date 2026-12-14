"""Abstract workstation isolation backend interface and inline-spill helper."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from ..types import (
    INLINE_OUTPUT_HEAD_CHARS,
    INLINE_OUTPUT_MAX_CHARS,
    INLINE_OUTPUT_TAIL_CHARS,
    WorkstationExecResult,
)

SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SAFE_SNAPSHOT_TAG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_safe_job_id(job_id: str) -> str:
    """Validate an agent- or caller-supplied background job identifier.

    Rejects path separators, ``..`` segments, leading dots, whitespace, and
    special characters so host staging paths and container names cannot be
    traversed or injected.
    """
    raw = str(job_id)
    if not SAFE_JOB_ID_RE.fullmatch(raw) or ".." in raw:
        raise ValueError(
            "invalid job_id: must be 1-64 ASCII characters matching [A-Za-z0-9][A-Za-z0-9._-]* without '..'"
        )
    return raw


def validate_safe_snapshot_tag(tag: str) -> str:
    """Validate a VM/container snapshot tag before passing to QEMU HMP or Docker."""
    raw = str(tag)
    if not SAFE_SNAPSHOT_TAG_RE.fullmatch(raw):
        raise ValueError(
            "invalid snapshot tag: must be 1-64 ASCII characters matching [A-Za-z0-9_-]+"
        )
    return raw


def _assert_no_symlink_components(path: Path, *, root: Path) -> None:
    """Ensure ``path`` stays inside ``root`` and traverses zero symlinks below ``root``."""
    root_resolved = root.resolve()
    rel = path.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink not allowed in workstation path: {rel.as_posix()}")
    if path.exists():
        resolved = path.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise ValueError(f"path escapes root: {rel.as_posix()}")


def read_regular_file_nofollow(path: Path, *, max_bytes: int | None = None) -> bytes:
    """Read a regular file without following symlinks (``O_NOFOLLOW`` + ``fstat``)."""
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"refusing to read non-regular or symlink file: {path.name}")
    if max_bytes is not None and st.st_size > max_bytes:
        raise ValueError(f"file exceeds size cap ({st.st_size} > {max_bytes} bytes)")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"refusing to read non-regular file: {path.name}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise ValueError(f"file exceeds size cap ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def safe_copy_regular_file(
    src: Path,
    dst: Path,
    *,
    src_root: Path | None = None,
    dst_root: Path | None = None,
    preserve_mtime: bool = True,
) -> bool:
    """Copy a single regular file without dereferencing symlinks on source or destination.

    Returns ``True`` if copied, or ``False`` if ``src`` is a symlink or non-regular file.
    """
    try:
        st = src.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    if src_root is not None:
        _assert_no_symlink_components(src, root=src_root)
    if dst_root is not None:
        _assert_no_symlink_components(dst, root=dst_root)
    data = read_regular_file_nofollow(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        raise ValueError(f"refusing to overwrite symlink destination: {dst.name}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(dst), flags, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    if preserve_mtime:
        try:
            os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError:
            pass
    return True


def safe_copytree_no_symlinks(src_root: Path, dst_root: Path) -> None:
    """Recursively copy regular files and directories from ``src_root`` to ``dst_root``, skipping all symlinks."""
    dst_root.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        # Prune symlinked subdirectories so os.walk never enters or copies them.
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur_dir / dname
            if not dpath.is_symlink():
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fpath = cur_dir / fname
            safe_copy_regular_file(
                fpath,
                target_dir / fname,
                src_root=src_root,
                dst_root=dst_root,
                preserve_mtime=True,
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
    if spill_dir.is_symlink():
        raise ValueError("refusing to write spilled tool output through symlink directory")
    spill_dir.mkdir(parents=True, exist_ok=True)
    if spill_dir.is_symlink():
        raise ValueError("refusing to write spilled tool output through symlink directory")
    spill_path = spill_dir / spill_filename
    if spill_path.is_symlink():
        raise ValueError("refusing to overwrite symlink spill file")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(spill_path), flags, 0o644)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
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
