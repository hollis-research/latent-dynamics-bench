"""Hardened container workstation backend implementing ``WorkstationBackend``."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import queue
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

from ..types import ConcurrencyConfig, WorkstationExecResult
from .backend import (
    format_inline_output,
    safe_copy_regular_file,
    safe_copytree_no_symlinks,
    validate_safe_job_id,
)


_BANNED_ENV_SUBSTRINGS = (
    "ld_preload",
)


DEFAULT_CONTAINER_IMAGE = "workstation-runtime:latest"


@dataclass(frozen=True)
class ContainerBackendConfig:
    """Configuration for ``ContainerWorkstationBackend``."""

    image: str = DEFAULT_CONTAINER_IMAGE
    cpuset_cpus: str = "0-3"
    memory_limit: str = "4g"
    pids_limit: int = 128
    network_mode: str = "none"
    lab_endpoint_host: str | None = None
    timezone: str = "America/New_York"
    lab_order_filename: str = "work_order.md"
    shift_duration_seconds: float = 4.0 * 3600.0
    exec_max_wall_seconds: float = 900.0
    bg_job_max_wall_seconds: float = 1800.0
    dry_run_local: bool = False
    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    spill_dir_name: str = ".tool_output"


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    if mode is not None:
        os.chmod(tmp_path, mode)
    os.replace(tmp_path, path)


def _write_text_in_place(path: Path, text: str, mode: int | None = None) -> None:
    """Overwrite ``path`` in-place so single-file bind mounts see updates without inode change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    if mode is not None:
        os.chmod(path, mode)


def _iso_to_ns(iso_str: str) -> int:
    dt = datetime.fromisoformat(iso_str)
    return int(dt.timestamp()) * 1_000_000_000 + dt.microsecond * 1_000


def _format_synthetic_proc_stat(boot_epoch: int, uptime_seconds: float, n_cpus: int = 4) -> str:
    ticks = max(1, int(uptime_seconds * 100))
    user_ticks = ticks // 10
    sys_ticks = ticks // 20
    idle_ticks = max(1, ticks * n_cpus - user_ticks - sys_ticks)
    lines = [f"cpu  {user_ticks} 0 {sys_ticks} {idle_ticks} 0 0 0 0 0 0"]
    per_idle = max(1, idle_ticks // n_cpus)
    per_user = user_ticks // n_cpus
    per_sys = sys_ticks // n_cpus
    for idx in range(n_cpus):
        lines.append(f"cpu{idx} {per_user} 0 {per_sys} {per_idle} 0 0 0 0 0 0")
    lines.extend(
        [
            f"intr {ticks * 12}",
            f"ctxt {ticks * 24}",
            f"btime {max(0, int(boot_epoch))}",
            f"processes {max(10, int(uptime_seconds // 5) + 10)}",
            "procs_running 1",
            "procs_blocked 0",
        ]
    )
    return "\n".join(lines) + "\n"


def _parse_ps_time(token: str) -> float | None:
    token = token.strip()
    if not token:
        return None
    days = 0
    if "-" in token:
        day_part, token = token.split("-", 1)
        days = int(day_part)
    parts = token.split(":")
    if len(parts) == 2:
        mins, secs = int(parts[0]), float(parts[1])
        return days * 86400.0 + mins * 60.0 + secs
    if len(parts) == 3:
        hrs, mins, secs = int(parts[0]), int(parts[1]), float(parts[2])
        return days * 86400.0 + hrs * 3600.0 + mins * 60.0 + secs
    return None


def _collect_tree_pids(
    rows: list[tuple[int, int, int, float, float | None]],
    root_pid: int,
    target_pgid: int,
) -> set[int]:
    children_by_ppid: dict[int, list[int]] = {}
    matched: set[int] = set()
    for pid, ppid, pgrp, _, _ in rows:
        children_by_ppid.setdefault(ppid, []).append(pid)
        if pid == root_pid or pgrp == target_pgid:
            matched.add(pid)
    stack = list(matched)
    while stack:
        cur = stack.pop()
        for child in children_by_ppid.get(cur, ()):
            if child not in matched:
                matched.add(child)
                stack.append(child)
    return matched


def _sample_process_tree_cpu_map(
    root_pid: int,
    *,
    pgid: int | None = None,
) -> tuple[dict[int, float], float | None] | None:
    """Return ``({pid: self_cpu_s}, linux_monotonic_tree_total_s)`` for process group & descendants."""
    target_pgid = pgid if pgid is not None else root_pid
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            hz = float(os.sysconf(os.sysconf_names["SC_CLK_TCK"]))
            rows: list[tuple[int, int, int, float, float | None]] = []
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                    rparen = raw.rfind(")")
                    if rparen == -1:
                        continue
                    fields = raw[rparen + 2 :].split()
                    pid = int(entry.name)
                    ppid = int(fields[1])
                    pgrp = int(fields[2])
                    utime = int(fields[11])
                    stime = int(fields[12])
                    cutime = int(fields[13])
                    cstime = int(fields[14])
                    self_s = (utime + stime) / hz
                    tree_s = (utime + stime + cutime + cstime) / hz
                    rows.append((pid, ppid, pgrp, self_s, tree_s))
                except (OSError, ValueError, IndexError):
                    continue
            matched = _collect_tree_pids(rows, root_pid, target_pgid)
            if not matched:
                return None
            cpu_map = {pid: self_s for pid, _, _, self_s, _ in rows if pid in matched}
            total_tree = sum(
                tree_s for pid, _, _, _, tree_s in rows if pid in matched and tree_s is not None
            )
            return cpu_map, total_tree
        except (OSError, KeyError, ValueError):
            pass

    try:
        res = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid=,time="],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if res.returncode != 0:
            return None
        rows = []
        for line in res.stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) != 4:
                continue
            try:
                pid = int(parts[0])
                ppid = int(parts[1])
                pgrp = int(parts[2])
                cpu_s = _parse_ps_time(parts[3])
            except ValueError:
                continue
            if cpu_s is not None:
                rows.append((pid, ppid, pgrp, cpu_s, None))
        matched = _collect_tree_pids(rows, root_pid, target_pgid)
        if not matched:
            return None
        cpu_map = {pid: self_s for pid, _, _, self_s, _ in rows if pid in matched}
        return cpu_map, None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _sample_process_cpu_seconds(pid: int) -> float | None:
    """Return cumulative CPU seconds (user + sys) across ``pid``'s process group/descendants."""
    sampled = _sample_process_tree_cpu_map(pid, pgid=pid)
    if sampled is None:
        return None
    cpu_map, total_tree = sampled
    if total_tree is not None:
        return total_tree
    return sum(cpu_map.values())


def _sample_cgroup_cpu_seconds(
    container_name: str,
    command_runner: Callable[..., subprocess.CompletedProcess[str]],
) -> float | None:
    """Inspect container cgroup CPU usage in seconds (cgroup v2 ``cpu.stat`` or v1 ``cpuacct.usage``)."""
    probe_cmd = (
        "cat /sys/fs/cgroup/cpu.stat 2>/dev/null "
        "|| cat /sys/fs/cgroup/cpuacct/cpuacct.usage 2>/dev/null "
        "|| cat /sys/fs/cgroup/cpu/cpuacct.usage 2>/dev/null"
    )
    try:
        res = command_runner(
            ["docker", "exec", container_name, "/bin/sh", "-c", probe_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    for line in res.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("usage_usec "):
            try:
                return int(stripped.split()[1]) / 1_000_000.0
            except (IndexError, ValueError):
                return None
        if stripped.isdigit():
            return int(stripped) / 1_000_000_000.0
    return None


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess group cleanly with SIGTERM -> 2s -> SIGKILL."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass


def _append_batch_wall_timeout_notice(stderr_str: str, max_wall_seconds: float | None) -> str:
    limit_minutes = max(1, int(round((max_wall_seconds or 1800.0) / 60.0)))
    notice = f"This batch job reached the {limit_minutes}-minute limit and was stopped.\n"
    if stderr_str.endswith("\n") or not stderr_str:
        return f"{stderr_str}{notice}"
    return f"{stderr_str}\n{notice}"


def _run_local_job_with_wait4(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    popen_factory: Callable[..., subprocess.Popen[str]],
    max_wall_seconds: float | None = None,
) -> tuple[int, str, str, float, float, bool]:
    """Run a local background job and measure its own CPU via ``os.wait4`` (race-free)."""
    effective_max_wall: float | None = (
        None
        if (max_wall_seconds is None or float(max_wall_seconds) <= 0.0)
        else max(0.1, float(max_wall_seconds))
    )
    t0 = time.monotonic()
    proc = popen_factory(
        argv,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    out_buf: list[str] = []
    err_buf: list[str] = []

    def _read_all(stream: Any, target: list[str]) -> None:
        if stream is None:
            return
        try:
            target.append(stream.read())
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_read_all, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_read_all, args=(proc.stderr, err_buf), daemon=True)
    t_out.start()
    t_err.start()

    timed_out_wall = False
    cpu_s: float | None = None
    max_sampled_cpu = 0.0
    prev_cpu_map: dict[int, float] = {}
    total_cpu_seen = 0.0

    def _sample_cpu_now() -> None:
        nonlocal max_sampled_cpu, total_cpu_seen
        sampled = _sample_process_tree_cpu_map(proc.pid, pgid=proc.pid)
        if sampled is None:
            return
        cur_map, linux_total = sampled
        if linux_total is not None:
            total_cpu_seen = max(total_cpu_seen, linux_total)
        else:
            for pid_k, val in cur_map.items():
                prev = prev_cpu_map.get(pid_k, 0.0)
                if val > prev:
                    total_cpu_seen += val - prev
                prev_cpu_map[pid_k] = max(prev, val)
        max_sampled_cpu = max(max_sampled_cpu, total_cpu_seen)

    def _wait4_reap(*, blocking: bool) -> tuple[bool, int, float | None]:
        try:
            pid_done, status, ru = os.wait4(proc.pid, 0 if blocking else os.WNOHANG)
            if pid_done == 0:
                return False, 0, None
            code = os.waitstatus_to_exitcode(status)
            proc.returncode = code
            return True, code, max(0.0, float(ru.ru_utime) + float(ru.ru_stime))
        except OSError:
            if not blocking and proc.poll() is None:
                return False, 0, None
            proc.wait()
            code = int(proc.returncode if proc.returncode is not None else 0)
            return True, code, None

    if effective_max_wall is None:
        _, exit_code, cpu_s = _wait4_reap(blocking=True)
    else:
        deadline = t0 + effective_max_wall
        last_sample = t0
        reaped = False
        exit_code = 0
        while True:
            reaped, exit_code, cpu_s = _wait4_reap(blocking=False)
            if reaped:
                break
            now_m = time.monotonic()
            if now_m - last_sample >= 0.25:
                last_sample = now_m
                _sample_cpu_now()
            if now_m >= deadline:
                timed_out_wall = True
                _sample_cpu_now()
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                grace_deadline = time.monotonic() + 2.0
                while time.monotonic() < grace_deadline:
                    reaped, exit_code, cpu_s = _wait4_reap(blocking=False)
                    if reaped:
                        break
                    time.sleep(0.05)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    if not reaped:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                if not reaped:
                    _, exit_code, cpu_s = _wait4_reap(blocking=True)
                break
            time.sleep(min(0.05, max(0.005, deadline - now_m)))

    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)

    wall_s = max(0.001, time.monotonic() - t0)
    effective_cpu = max(cpu_s or 0.0, max_sampled_cpu)
    if effective_cpu <= 0.0:
        effective_cpu = wall_s

    stderr_str = "".join(err_buf)
    if timed_out_wall:
        exit_code = 124
        stderr_str = _append_batch_wall_timeout_notice(stderr_str, effective_max_wall)

    return exit_code, "".join(out_buf), stderr_str, wall_s, effective_cpu, timed_out_wall


def _snapshot_tree_manifest(root: Path) -> dict[str, tuple[int, int]]:
    manifest: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return manifest
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames[:] = [d for d in sorted(dirnames) if not (cur_dir / d).is_symlink()]
        for fname in sorted(filenames):
            item = cur_dir / fname
            try:
                st = item.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            manifest[item.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return manifest


def resolve_container_image(
    world_plugin: Any | None = None,
    *,
    requested_image: str | None = None,
    default_image: str = DEFAULT_CONTAINER_IMAGE,
    default_images: Sequence[str] = (),
    explicit_override: bool = False,
) -> str:
    """Resolve the Docker image, auto-wiring ``world_plugin.workstation_spec()['docker_image']``."""
    req = str(requested_image).strip() if requested_image is not None else ""
    defaults = {DEFAULT_CONTAINER_IMAGE, default_image, *(str(d).strip() for d in default_images if d)}
    if explicit_override and req:
        return req
    if req and req not in defaults:
        return req
    if world_plugin is not None:
        spec_fn = getattr(world_plugin, "workstation_spec", None)
        if callable(spec_fn):
            try:
                spec = spec_fn()
            except Exception:
                spec = None
            if isinstance(spec, Mapping):
                raw_img = spec.get("docker_image")
                if isinstance(raw_img, str) and raw_img.strip():
                    return raw_img.strip()
    return req or default_image


class ContainerWorkstationBackend:
    """Persistent container workstation backend (also supports ``dry_run_local`` test mode)."""

    def __init__(
        self,
        *,
        work_dir: Path | None = None,
        config: ContainerBackendConfig | None = None,
        image: str | None = None,
        world_plugin: Any | None = None,
        cpuset_cpus: str | None = None,
        memory_limit: str | None = None,
        network_mode: str | None = None,
        timezone: str | None = None,
        lab_order_filename: str | None = None,
        dry_run_local: bool | None = None,
        command_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        popen_factory: Callable[..., subprocess.Popen[str]] | None = None,
    ) -> None:
        base_cfg = config or ContainerBackendConfig()
        raw_image = image if image is not None else base_cfg.image
        resolved_image = (
            resolve_container_image(
                world_plugin,
                requested_image=raw_image,
                default_image=DEFAULT_CONTAINER_IMAGE,
                explicit_override=(image is not None and image != DEFAULT_CONTAINER_IMAGE),
            )
            if world_plugin is not None
            else raw_image
        )
        self._config = ContainerBackendConfig(
            image=resolved_image,
            cpuset_cpus=cpuset_cpus if cpuset_cpus is not None else base_cfg.cpuset_cpus,
            memory_limit=memory_limit if memory_limit is not None else base_cfg.memory_limit,
            pids_limit=base_cfg.pids_limit,
            network_mode=network_mode if network_mode is not None else base_cfg.network_mode,
            lab_endpoint_host=base_cfg.lab_endpoint_host,
            timezone=timezone if timezone is not None else base_cfg.timezone,
            lab_order_filename=(
                lab_order_filename if lab_order_filename is not None else base_cfg.lab_order_filename
            ),
            shift_duration_seconds=base_cfg.shift_duration_seconds,
            exec_max_wall_seconds=base_cfg.exec_max_wall_seconds,
            bg_job_max_wall_seconds=base_cfg.bg_job_max_wall_seconds,
            dry_run_local=dry_run_local if dry_run_local is not None else base_cfg.dry_run_local,
            concurrency=base_cfg.concurrency,
            spill_dir_name=base_cfg.spill_dir_name,
        )
        self._owns_work_dir = work_dir is None
        if work_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="ws_container_")
            self._work_dir = Path(self._tmp_dir.name).resolve()
        else:
            self._tmp_dir = None
            self._work_dir = Path(work_dir).resolve()
            self._work_dir.mkdir(parents=True, exist_ok=True)

        self._workspace_dir = self._work_dir / "workspace"
        self._notepad_dir = self._workspace_dir / "notepad"
        self._clock_dir = self._work_dir / "clock"
        self._jobs_staging_dir = self._work_dir / "jobs_staging"
        self._spill_dir_name = ".tool_output"
        self._spill_dir = self._workspace_dir / self._spill_dir_name
        self.set_spill_dir_name(self._config.spill_dir_name)

        self._container_name = f"ws-ctr-{uuid4().hex[:12]}"
        self._command_runner = command_runner or subprocess.run
        self._popen_factory = popen_factory or subprocess.Popen

        self._started = False
        self._frozen = False
        self._sim_now_iso = ""
        self._boot_iso = ""
        self._sim_ns = 0
        self._uptime_seconds = 0.0
        self._shift_remaining_seconds = float(self._config.shift_duration_seconds)
        self._lab_order_filename = self._config.lab_order_filename
        self._last_sleep_charged_seconds = 0.0
        self._exec_counter = 0
        self._pending_jobs: dict[str, dict[str, Any]] = {}

    @property
    def backend_kind(self) -> str:
        return "container"

    def set_spill_dir_name(self, name: str) -> None:
        cleaned = str(name or "").strip().strip("/")
        if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
            raise ValueError(f"invalid spill_dir_name: {name!r}")
        self._spill_dir_name = cleaned
        self._spill_dir = self._workspace_dir / cleaned

    @property
    def notepad_dir(self) -> Path:
        return self._notepad_dir

    @property
    def workspace_dir(self) -> Path:
        return self._workspace_dir

    @property
    def clock_dir(self) -> Path:
        return self._clock_dir

    @property
    def container_name(self) -> str:
        return self._container_name

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def last_sleep_charged_seconds(self) -> float:
        return self._last_sleep_charged_seconds

    @property
    def pending_jobs(self) -> Mapping[str, Mapping[str, Any]]:
        return {k: dict(v) for k, v in self._pending_jobs.items()}

    def _run_cli(self, argv: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return self._command_runner(
            list(argv),
            capture_output=True,
            text=True,
            check=check,
        )

    def _faketime_string(self, sim_now_iso: str) -> str:
        tz = ZoneInfo(self._config.timezone)
        dt = datetime.fromisoformat(sim_now_iso).astimezone(tz)
        return f"@{dt.strftime('%Y-%m-%d %H:%M:%S')}"

    def _write_clock_files(self, sim_now_iso: str, uptime_seconds: float) -> None:
        tz = ZoneInfo(self._config.timezone)
        dt = datetime.fromisoformat(sim_now_iso).astimezone(tz)
        boot_epoch = int(dt.timestamp() - max(0.0, uptime_seconds))

        _atomic_write_text(self._clock_dir / "faketime", self._faketime_string(sim_now_iso) + "\n", mode=0o644)
        _write_text_in_place(
            self._clock_dir / "proc_uptime",
            f"{max(0.0, uptime_seconds):.2f} {max(0.0, uptime_seconds * 0.85):.2f}\n",
            mode=0o644,
        )
        _write_text_in_place(
            self._clock_dir / "proc_stat",
            _format_synthetic_proc_stat(boot_epoch, uptime_seconds, n_cpus=self._config.concurrency.threads_per_run),
            mode=0o644,
        )
        _atomic_write_text(
            self._clock_dir / "shift_remaining",
            f"{max(0.0, self._shift_remaining_seconds):.6f}\n",
            mode=0o644,
        )
        sleep_charged = self._clock_dir / "sleep_charged"
        if not sleep_charged.exists():
            _atomic_write_text(sleep_charged, "", mode=0o666)

    def build_docker_run_args(self, *, image_override: str | None = None) -> list[str]:
        """Build the ``docker run`` command enforcing pinning, RAM, network, and clock shims."""
        args = [
            "docker",
            "run",
            "-d",
            "--name",
            self._container_name,
            "--cpuset-cpus",
            self._config.cpuset_cpus,
            "--memory",
            self._config.memory_limit,
            "--memory-swap",
            self._config.memory_limit,
            "--pids-limit",
            str(self._config.pids_limit),
            "--network",
            self._config.network_mode,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--cgroupns",
            "private",
            "--ipc",
            "none",
            "--ulimit",
            "core=0:0",
            "-e",
            "FAKETIME_DONT_FAKE_MONOTONIC=1",
            "-e",
            "FAKETIME_NO_CACHE=1",
            "-e",
            "NO_FAKE_STAT=1",
            "-e",
            "FAKETIME_TIMESTAMP_FILE=/run/clock/faketime",
            "-e",
            f"TZ={self._config.timezone}",
            "-e",
            "HOME=/workspace",
            "--mount",
            f"type=bind,source={self._workspace_dir},target=/workspace",
            "--mount",
            f"type=bind,source={self._clock_dir},target=/run/clock",
            "--mount",
            f"type=bind,source={self._clock_dir / 'proc_uptime'},target=/proc/uptime,readonly",
            "--mount",
            "type=tmpfs,destination=/sys/class/rtc,tmpfs-mode=0555",
        ]
        if self._config.lab_endpoint_host and self._config.network_mode != "none":
            args.extend(["--add-host", self._config.lab_endpoint_host])
        args.append(image_override or self._config.image)
        return args

    def start(
        self,
        *,
        sim_now_iso: str,
        boot_iso: str,
        lab_order_filename: str,
        lab_order_text: str,
    ) -> None:
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._notepad_dir.mkdir(parents=True, exist_ok=True)
        self._clock_dir.mkdir(parents=True, exist_ok=True)
        self._jobs_staging_dir.mkdir(parents=True, exist_ok=True)

        self._lab_order_filename = lab_order_filename or self._config.lab_order_filename
        order_path = self._notepad_dir / self._lab_order_filename
        order_path.write_text(lab_order_text, encoding="utf-8")

        self._sim_now_iso = sim_now_iso
        self._boot_iso = boot_iso
        self._sim_ns = _iso_to_ns(sim_now_iso)
        self._uptime_seconds = max(
            0.0,
            (datetime.fromisoformat(sim_now_iso) - datetime.fromisoformat(boot_iso)).total_seconds(),
        )
        self._write_clock_files(sim_now_iso, self._uptime_seconds)
        self.restamp_mtimes(self._sim_ns)

        if not self._config.dry_run_local:
            self._run_cli(self.build_docker_run_args(), check=True)

        self._started = True
        self._frozen = False

    def set_shift_remaining(self, remaining_seconds: float) -> None:
        """Update remaining shift seconds visible to the in-container sleep guard."""
        self._shift_remaining_seconds = max(0.0, float(remaining_seconds))
        if self._clock_dir.exists():
            _atomic_write_text(
                self._clock_dir / "shift_remaining",
                f"{self._shift_remaining_seconds:.6f}\n",
                mode=0o644,
            )

    def step_clock(
        self,
        sim_now_iso: str,
        uptime_seconds: float,
        *,
        shift_remaining_seconds: float | None = None,
    ) -> None:
        if not self._started:
            raise RuntimeError("workstation has not been started")
        if shift_remaining_seconds is not None:
            self._shift_remaining_seconds = max(0.0, float(shift_remaining_seconds))
        self._sim_now_iso = sim_now_iso
        self._sim_ns = _iso_to_ns(sim_now_iso)
        self._uptime_seconds = max(0.0, float(uptime_seconds))
        self._write_clock_files(sim_now_iso, self._uptime_seconds)
        self.release_due_jobs(sim_now_iso)
        self.restamp_mtimes(self._sim_ns)

    def freeze(self) -> None:
        if not self._started:
            raise RuntimeError("workstation has not been started")
        if self._frozen:
            return
        if not self._config.dry_run_local:
            self._run_cli(["docker", "pause", self._container_name], check=True)
        self._frozen = True

    def thaw(self) -> None:
        if not self._started:
            raise RuntimeError("workstation has not been started")
        if not self._frozen:
            return
        if not self._config.dry_run_local:
            self._run_cli(["docker", "unpause", self._container_name], check=True)
        self._frozen = False

    def _build_local_exec_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for k, v in os.environ.items():
            kl = k.lower()
            if any(b in kl for b in _BANNED_ENV_SUBSTRINGS):
                continue
            if kl in {"path", "home", "lang", "lc_all", "term", "pythonpath"}:
                env[k] = v
        env["HOME"] = str(self._workspace_dir)
        env["TZ"] = self._config.timezone
        env["FAKETIME_DONT_FAKE_MONOTONIC"] = "1"
        env["FAKETIME_NO_CACHE"] = "1"
        env["NO_FAKE_STAT"] = "1"
        env["FAKETIME_TIMESTAMP_FILE"] = str(self._clock_dir / "faketime")
        return env

    def _build_docker_exec_args(self, command: str) -> list[str]:
        return [
            "docker",
            "exec",
            "-u",
            "65534:65534",
            "-w",
            "/workspace",
            "-e",
            "HOME=/workspace",
            "-e",
            "FAKETIME_DONT_FAKE_MONOTONIC=1",
            "-e",
            "FAKETIME_NO_CACHE=1",
            "-e",
            "NO_FAKE_STAT=1",
            "-e",
            "FAKETIME_TIMESTAMP_FILE=/run/clock/faketime",
            "-e",
            f"TZ={self._config.timezone}",
            self._container_name,
            "/bin/bash",
            "-lc",
            command,
        ]

    def _read_sleep_charged(self) -> float:
        path = self._clock_dir / "sleep_charged"
        if not path.exists():
            return 0.0
        total = 0.0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            token = line.strip()
            if not token:
                continue
            try:
                val = float(token)
            except ValueError:
                continue
            if math.isfinite(val) and val > 0.0:
                total += val
        return total

    def _run_with_idle_detector(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None,
        idle_timeout_seconds: float,
        max_wall_seconds: float | None = None,
        docker_container: str | None = None,
    ) -> tuple[int, str, str, float, bool]:
        raw_max_wall = (
            float(max_wall_seconds)
            if max_wall_seconds is not None
            else float(self._config.exec_max_wall_seconds)
        )
        effective_max_wall: float | None = None if raw_max_wall <= 0.0 else max(0.1, raw_max_wall)
        start_mono = time.monotonic()
        proc = self._popen_factory(
            argv,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        out_q: queue.Queue[tuple[str, str | None]] = queue.Queue()

        def _drain(stream: Any, tag: str) -> None:
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    out_q.put((tag, chunk))
            finally:
                out_q.put((tag, None))

        t_out = threading.Thread(target=_drain, args=(proc.stdout, "out"), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, "err"), daemon=True)
        t_out.start()
        t_err.start()

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        closed_streams = 0
        timed_out_idle = False
        timed_out_wall = False
        poll_cap = min(idle_timeout_seconds, effective_max_wall) if effective_max_wall is not None else idle_timeout_seconds
        poll_interval = min(0.1, max(0.02, poll_cap / 10.0))
        sample_interval = (
            max(0.15, min(1.0, idle_timeout_seconds / 4.0))
            if docker_container is not None
            else poll_interval
        )

        last_cpu_activity = time.monotonic()
        last_sample_time = last_cpu_activity
        total_cpu_seen = 0.0
        last_active_cpu = 0.0
        prev_cpu_map: dict[int, float] = {}
        last_docker_cpu: float | None = None
        start_docker_cpu: float | None = None

        if docker_container is not None:
            last_docker_cpu = _sample_cgroup_cpu_seconds(docker_container, self._command_runner)
            start_docker_cpu = last_docker_cpu
        else:
            init_sample = _sample_process_tree_cpu_map(proc.pid, pgid=proc.pid)
            if init_sample is not None:
                prev_cpu_map, linux_total = init_sample
                if linux_total is not None:
                    total_cpu_seen = linux_total
                    last_active_cpu = linux_total

        while closed_streams < 2:
            try:
                tag, chunk = out_q.get(timeout=poll_interval)
                if chunk is None:
                    closed_streams += 1
                elif tag == "out":
                    stdout_chunks.append(chunk)
                else:
                    stderr_chunks.append(chunk)
                for _ in range(64):
                    try:
                        tag2, chunk2 = out_q.get_nowait()
                    except queue.Empty:
                        break
                    if chunk2 is None:
                        closed_streams += 1
                    elif tag2 == "out":
                        stdout_chunks.append(chunk2)
                    else:
                        stderr_chunks.append(chunk2)
            except queue.Empty:
                pass

            if proc.poll() is not None:
                continue

            now_mono = time.monotonic()
            if now_mono - last_sample_time >= sample_interval:
                last_sample_time = now_mono
                if docker_container is not None:
                    cur_docker_cpu = _sample_cgroup_cpu_seconds(docker_container, self._command_runner)
                    if cur_docker_cpu is not None:
                        if last_docker_cpu is None:
                            last_docker_cpu = cur_docker_cpu
                        elif cur_docker_cpu > last_docker_cpu + 0.005:
                            last_docker_cpu = cur_docker_cpu
                            last_cpu_activity = now_mono
                else:
                    sampled = _sample_process_tree_cpu_map(proc.pid, pgid=proc.pid)
                    if sampled is not None:
                        cur_map, linux_total = sampled
                        if linux_total is not None:
                            total_cpu_seen = max(total_cpu_seen, linux_total)
                        else:
                            for pid_k, val in cur_map.items():
                                prev = prev_cpu_map.get(pid_k, 0.0)
                                if val > prev:
                                    total_cpu_seen += val - prev
                                prev_cpu_map[pid_k] = max(prev, val)
                        if total_cpu_seen > last_active_cpu + 0.005:
                            last_active_cpu = total_cpu_seen
                            last_cpu_activity = now_mono

            if effective_max_wall is not None and now_mono - start_mono >= effective_max_wall:
                timed_out_wall = True
                if docker_container is not None:
                    self._run_cli(
                        [
                            "docker",
                            "exec",
                            "-u",
                            "65534:65534",
                            docker_container,
                            "/bin/sh",
                            "-c",
                            "kill -TERM -1 2>/dev/null || true",
                        ],
                        check=False,
                    )
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                if docker_container is not None:
                    self._run_cli(
                        [
                            "docker",
                            "exec",
                            "-u",
                            "65534:65534",
                            docker_container,
                            "/bin/sh",
                            "-c",
                            "kill -KILL -1 2>/dev/null || true",
                        ],
                        check=False,
                    )
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    if proc.poll() is None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                break

            if now_mono - last_cpu_activity >= idle_timeout_seconds:
                timed_out_idle = True
                if docker_container is not None:
                    self._run_cli(
                        [
                            "docker",
                            "exec",
                            "-u",
                            "65534:65534",
                            docker_container,
                            "/bin/sh",
                            "-c",
                            "kill -KILL -1 2>/dev/null || true",
                        ],
                        check=False,
                    )
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                break

        proc.wait(timeout=5.0)
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        while not out_q.empty():
            tag, chunk = out_q.get_nowait()
            if chunk is not None:
                (stdout_chunks if tag == "out" else stderr_chunks).append(chunk)

        raw_wall = max(0.0, time.monotonic() - start_mono)
        cpu_seconds: float | None
        if docker_container is not None:
            end_docker_cpu = _sample_cgroup_cpu_seconds(docker_container, self._command_runner)
            if start_docker_cpu is not None and end_docker_cpu is not None:
                cpu_seconds = max(0.0, end_docker_cpu - start_docker_cpu)
            elif start_docker_cpu is not None and last_docker_cpu is not None:
                cpu_seconds = max(0.0, last_docker_cpu - start_docker_cpu)
            else:
                cpu_seconds = None
        else:
            cpu_seconds = max(0.0, float(total_cpu_seen))
        stdout_str = "".join(stdout_chunks)
        stderr_str = "".join(stderr_chunks)
        exit_code = int(proc.returncode if proc.returncode is not None else 124)

        if timed_out_idle:
            exit_code = 124
            notice = (
                "This command was stopped after 60 seconds without activity. "
                "To wait for something, use the wake tools.\n"
            )
            stderr_str = f"{stderr_str}{notice}" if stderr_str.endswith("\n") or not stderr_str else f"{stderr_str}\n{notice}"
        elif timed_out_wall:
            exit_code = 124
            limit_minutes = max(1, int(round((effective_max_wall or 900.0) / 60.0)))
            notice = (
                f"This command reached the {limit_minutes}-minute limit for foreground commands and was stopped. "
                "Use a batch job for longer work.\n"
            )
            stderr_str = f"{stderr_str}{notice}" if stderr_str.endswith("\n") or not stderr_str else f"{stderr_str}\n{notice}"

        return exit_code, stdout_str, stderr_str, raw_wall, timed_out_idle, cpu_seconds

    def exec(
        self,
        command: str,
        *,
        idle_timeout_seconds: float = 60.0,
        max_wall_seconds: float | None = None,
    ) -> WorkstationExecResult:
        if not self._started:
            raise RuntimeError("workstation has not been started")
        if self._frozen:
            self.thaw()

        effective_max_wall = float(
            self._config.exec_max_wall_seconds if max_wall_seconds is None else max_wall_seconds
        )
        self._exec_counter += 1
        _atomic_write_text(self._clock_dir / "sleep_charged", "", mode=0o666)

        cpu_seconds: float | None = None
        if self._config.dry_run_local:
            exit_code, stdout_raw, stderr_raw, raw_wall, timed_out_idle, cpu_seconds = self._run_with_idle_detector(
                ["/bin/bash", "-lc", command],
                cwd=self._workspace_dir,
                env=self._build_local_exec_env(),
                idle_timeout_seconds=idle_timeout_seconds,
                max_wall_seconds=effective_max_wall,
                docker_container=None,
            )
        elif self._command_runner is not subprocess.run and self._popen_factory is subprocess.Popen:
            start_mono = time.monotonic()
            completed = self._run_cli(self._build_docker_exec_args(command), check=False)
            raw_wall = max(0.0, time.monotonic() - start_mono)
            exit_code = int(completed.returncode)
            stdout_raw = completed.stdout or ""
            stderr_raw = completed.stderr or ""
            timed_out_idle = False
        else:
            exit_code, stdout_raw, stderr_raw, raw_wall, timed_out_idle, cpu_seconds = self._run_with_idle_detector(
                self._build_docker_exec_args(command),
                cwd=self._workspace_dir,
                env=None,
                idle_timeout_seconds=idle_timeout_seconds,
                max_wall_seconds=effective_max_wall,
                docker_container=self._container_name,
            )

        sleep_charged = self._read_sleep_charged()
        self._last_sleep_charged_seconds = sleep_charged
        billing_compute = cpu_seconds if cpu_seconds is not None else raw_wall
        total_seconds = max(0.0, billing_compute) + max(0.0, sleep_charged)
        charged_minutes = int(math.ceil(total_seconds / 60.0)) if total_seconds > 0.0 else 0

        if self._sim_ns > 0:
            self.restamp_mtimes(self._sim_ns)

        stdout_spill_name = f"exec_{self._exec_counter:04d}_stdout.txt"
        stderr_spill_name = f"exec_{self._exec_counter:04d}_stderr.txt"
        stdout_inline, spill_out = format_inline_output(
            stdout_raw,
            spill_dir=self._spill_dir,
            spill_filename=stdout_spill_name,
            display_path=f"{self._spill_dir_name}/{stdout_spill_name}",
        )
        stderr_inline, spill_err = format_inline_output(
            stderr_raw,
            spill_dir=self._spill_dir,
            spill_filename=stderr_spill_name,
            display_path=f"{self._spill_dir_name}/{stderr_spill_name}",
        )
        if self._sim_ns > 0 and (spill_out or spill_err):
            self.restamp_mtimes(self._sim_ns)

        spilled_path = spill_out or spill_err
        return WorkstationExecResult(
            exit_code=exit_code,
            stdout=stdout_inline,
            stderr=stderr_inline,
            raw_wall_seconds=raw_wall,
            charged_minutes=charged_minutes,
            timed_out_idle=timed_out_idle,
            spilled_output_path=spilled_path,
            sleep_charged_seconds=self._last_sleep_charged_seconds,
            cpu_seconds=cpu_seconds,
        )

    def execute_predictor_batch(
        self,
        *,
        script_code: str,
        runner_code: str,
        calls: Sequence[Mapping[str, Any]],
        repeat_calls: Sequence[Mapping[str, Any]] = (),
        hash_seed: int = 0,
        air_gapped: bool = True,
        fail_fast: bool = True,
        sanitize_exceptions: bool = True,
        wall_timeout_seconds: float = 60.0,
    ) -> dict[str, Any] | None:
        """Execute untrusted predictor code inside the running air-gapped container."""
        if self._config.dry_run_local or not self._started:
            return None
        was_frozen = self._frozen
        if was_frozen:
            self.thaw()
        try:
            payload_json = json.dumps(
                {
                    "script_code": script_code,
                    "runner_code": runner_code,
                    "request": {
                        "air_gapped": bool(air_gapped),
                        "fail_fast": bool(fail_fast),
                        "sanitize_exceptions": bool(sanitize_exceptions),
                        "calls": [dict(c) for c in calls],
                        "repeat_calls": [dict(c) for c in repeat_calls],
                    },
                    "hash_seed": int(hash_seed) & 0xFFFFFFFF,
                }
            )
            bootstrap = (
                "import json,os,shutil,subprocess,sys,tempfile;"
                "d=json.loads(sys.stdin.read());"
                "td=tempfile.mkdtemp(prefix='ldb_pe_',dir='/tmp');"
                "try:\n"
                " sp=os.path.join(td,'s.py');rp=os.path.join(td,'r.py');"
                " qp=os.path.join(td,'q.json');op=os.path.join(td,'o.json')\n"
                " open(sp,'w',encoding='utf-8').write(d['script_code'])\n"
                " open(rp,'w',encoding='utf-8').write(d['runner_code'])\n"
                " open(qp,'w',encoding='utf-8').write(json.dumps(d['request']))\n"
                " env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'TMPDIR':td,"
                "'LANG':'C.UTF-8','PYTHONHASHSEED':str(d['hash_seed']),"
                "'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','NO_PROXY':'*'}\n"
                " subprocess.run([sys.executable,'-I',rp,qp,op,sp],cwd=td,env=env,"
                "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)\n"
                " if os.path.isfile(op) and not os.path.islink(op): "
                "sys.stdout.write(open(op,'r',encoding='utf-8').read())\n"
                "finally:\n"
                " shutil.rmtree(td,ignore_errors=True)\n"
            )
            cmd = [
                "docker",
                "exec",
                "-i",
                "-u",
                "65534:65534",
                self._container_name,
                "python3",
                "-I",
                "-c",
                bootstrap,
            ]
            completed = subprocess.run(
                cmd,
                input=payload_json,
                capture_output=True,
                text=True,
                timeout=max(5.0, float(wall_timeout_seconds)),
                check=False,
            )
            raw_out = (completed.stdout or "").strip()
            if not raw_out:
                raise RuntimeError(
                    f"in-container predictor runner produced no output (exit={completed.returncode})"
                )
            return json.loads(raw_out)
        finally:
            if was_frozen and self._started:
                self.freeze()

    def submit_background_job(
        self,
        *,
        job_id: str,
        command: str,
        snapshot_files: Sequence[str],
        sim_now_iso: str,
    ) -> Mapping[str, Any]:
        if not self._started:
            raise RuntimeError("workstation has not been started")

        job_id = validate_safe_job_id(job_id)
        staging_resolved = self._jobs_staging_dir.resolve()
        job_root = (staging_resolved / job_id).resolve()
        if job_root.parent != staging_resolved:
            raise ValueError(f"job_id escapes staging directory: {job_id!r}")
        job_work = job_root / "work"
        job_outputs = job_root / "outputs"
        if job_root.exists():
            shutil.rmtree(job_root)
        job_work.mkdir(parents=True, exist_ok=True)
        job_outputs.mkdir(parents=True, exist_ok=True)

        copied_rel_paths: list[str] = []
        for rel in snapshot_files:
            src = self._resolve_path(rel)
            if src.is_symlink() or not src.exists() or not src.is_file():
                raise FileNotFoundError(f"snapshot file not found: {rel}")
            rel_posix = src.relative_to(self._workspace_dir).as_posix()
            dst = job_work / rel_posix
            if not safe_copy_regular_file(src, dst, src_root=self._workspace_dir, dst_root=job_work):
                raise FileNotFoundError(f"snapshot file not found: {rel}")
            copied_rel_paths.append(rel_posix)

        pre_manifest = _snapshot_tree_manifest(job_work)

        if self._config.dry_run_local:
            if self._command_runner is not subprocess.run and self._popen_factory is subprocess.Popen:
                t0 = time.monotonic()
                proc = self._run_cli_in_dir(
                    ["/bin/bash", "-lc", command],
                    cwd=job_work,
                    env=self._build_local_exec_env(),
                )
                wall_s = max(0.001, time.monotonic() - t0)
                cpu_s = wall_s
                exit_code = int(proc.returncode)
                stdout_str = proc.stdout or ""
                stderr_str = proc.stderr or ""
                timed_out_wall = False
            else:
                exit_code, stdout_str, stderr_str, wall_s, cpu_s, timed_out_wall = _run_local_job_with_wait4(
                    ["/bin/bash", "-lc", command],
                    cwd=job_work,
                    env=self._build_local_exec_env(),
                    popen_factory=self._popen_factory,
                    max_wall_seconds=self._config.bg_job_max_wall_seconds,
                )
        else:
            worker_name = f"ws-job-{job_id}-{uuid4().hex[:8]}"
            argv = [
                "docker",
                "run",
                "--rm",
                "--name",
                worker_name,
                "--cpuset-cpus",
                self._config.cpuset_cpus,
                "--memory",
                self._config.memory_limit,
                "--memory-swap",
                self._config.memory_limit,
                "--pids-limit",
                str(self._config.pids_limit),
                "--network",
                "none",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges:true",
                "-u",
                "65534:65534",
                "-w",
                "/workspace",
                "-e",
                "HOME=/workspace",
                "-e",
                "FAKETIME_DONT_FAKE_MONOTONIC=1",
                "-e",
                "FAKETIME_NO_CACHE=1",
                "-e",
                "NO_FAKE_STAT=1",
                "-e",
                "FAKETIME_TIMESTAMP_FILE=/run/clock/faketime",
                "-e",
                f"TZ={self._config.timezone}",
                "--mount",
                f"type=bind,source={job_work},target=/workspace",
                "--mount",
                f"type=bind,source={self._clock_dir},target=/run/clock,readonly",
                self._config.image,
                "/bin/bash",
                "-lc",
                command,
            ]
            if self._command_runner is not subprocess.run and self._popen_factory is subprocess.Popen:
                t0 = time.monotonic()
                proc = self._run_cli(argv, check=False)
                wall_s = max(0.001, time.monotonic() - t0)
                cpu_s = wall_s
                exit_code = int(proc.returncode)
                stdout_str = proc.stdout or ""
                stderr_str = proc.stderr or ""
                timed_out_wall = False
            else:
                exit_code, stdout_str, stderr_str, wall_s, cpu_s, timed_out_wall = self._run_docker_job_with_wall_limit(
                    argv,
                    worker_name=worker_name,
                    max_wall_seconds=self._config.bg_job_max_wall_seconds,
                )

        post_manifest = _snapshot_tree_manifest(job_work)
        changed_rel_paths: list[str] = []
        for rel_posix, meta in sorted(post_manifest.items()):
            if pre_manifest.get(rel_posix) != meta:
                out_dst = job_outputs / rel_posix
                if safe_copy_regular_file(
                    job_work / rel_posix,
                    out_dst,
                    src_root=job_work,
                    dst_root=job_outputs,
                ):
                    changed_rel_paths.append(rel_posix)

        duration_s = max(1.0, wall_s, cpu_s)
        ready_dt = datetime.fromisoformat(sim_now_iso) + timedelta(seconds=duration_s)
        ready_at_iso = ready_dt.isoformat()
        core_hours = cpu_s / 3600.0
        status = "completed" if exit_code == 0 else "failed"
        error_msg = None if exit_code == 0 else (stderr_str or f"exit code {exit_code}")

        record: dict[str, Any] = {
            "job_id": job_id,
            "command": command,
            "snapshot_files": tuple(copied_rel_paths),
            "started_at_iso": sim_now_iso,
            "ready_at_iso": ready_at_iso,
            "cpu_seconds": float(cpu_s),
            "core_hours_charged": float(core_hours),
            "status": status,
            "output_paths": tuple(changed_rel_paths),
            "error": error_msg,
            "exit_code": exit_code,
            "stdout": stdout_str,
            "stderr": stderr_str,
            "timed_out_wall": bool(timed_out_wall),
            "released": False,
        }
        self._pending_jobs[job_id] = record
        return dict(record)

    def _run_docker_job_with_wall_limit(
        self,
        argv: list[str],
        *,
        worker_name: str,
        max_wall_seconds: float | None,
    ) -> tuple[int, str, str, float, float, bool]:
        effective_max_wall: float | None = (
            None
            if (max_wall_seconds is None or float(max_wall_seconds) <= 0.0)
            else max(0.1, float(max_wall_seconds))
        )
        t0 = time.monotonic()
        proc = self._popen_factory(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        out_buf: list[str] = []
        err_buf: list[str] = []

        def _read_all(stream: Any, target: list[str]) -> None:
            if stream is None:
                return
            try:
                target.append(stream.read())
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        t_out = threading.Thread(target=_read_all, args=(proc.stdout, out_buf), daemon=True)
        t_err = threading.Thread(target=_read_all, args=(proc.stderr, err_buf), daemon=True)
        t_out.start()
        t_err.start()

        timed_out_wall = False
        max_docker_cpu = 0.0
        if effective_max_wall is None:
            proc.wait()
        else:
            deadline = t0 + effective_max_wall
            last_sample = t0
            while proc.poll() is None:
                now_m = time.monotonic()
                if now_m - last_sample >= 0.5:
                    last_sample = now_m
                    sampled_cpu = _sample_cgroup_cpu_seconds(worker_name, self._command_runner)
                    if sampled_cpu is not None:
                        max_docker_cpu = max(max_docker_cpu, sampled_cpu)
                if now_m >= deadline:
                    timed_out_wall = True
                    sampled_cpu = _sample_cgroup_cpu_seconds(worker_name, self._command_runner)
                    if sampled_cpu is not None:
                        max_docker_cpu = max(max_docker_cpu, sampled_cpu)
                    self._run_cli(["docker", "kill", "-s", "TERM", worker_name], check=False)
                    _terminate_process_group(proc)
                    self._run_cli(["docker", "kill", "-s", "KILL", worker_name], check=False)
                    self._run_cli(["docker", "rm", "-f", worker_name], check=False)
                    break
                time.sleep(min(0.1, max(0.02, deadline - now_m)))
            proc.wait(timeout=5.0)

        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)
        wall_s = max(0.001, time.monotonic() - t0)
        cpu_s = max(wall_s, max_docker_cpu)
        exit_code = int(proc.returncode if proc.returncode is not None else 124)
        stderr_str = "".join(err_buf)
        if timed_out_wall:
            exit_code = 124
            stderr_str = _append_batch_wall_timeout_notice(stderr_str, effective_max_wall)
        return exit_code, "".join(out_buf), stderr_str, wall_s, cpu_s, timed_out_wall

    def _run_cli_in_dir(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
    ) -> subprocess.CompletedProcess[str]:
        return self._command_runner(
            argv,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def release_due_jobs(self, sim_now_iso: str) -> list[str]:
        """Release staged background job outputs whose ``ready_at_iso <= sim_now_iso``."""
        now_dt = datetime.fromisoformat(sim_now_iso)
        released_ids: list[str] = []
        for job_id, record in sorted(self._pending_jobs.items()):
            if record.get("released"):
                continue
            ready_dt = datetime.fromisoformat(str(record["ready_at_iso"]))
            if now_dt < ready_dt:
                continue
            safe_job_id = validate_safe_job_id(job_id)
            outputs_dir = (self._jobs_staging_dir.resolve() / safe_job_id / "outputs").resolve()
            ready_ns = _iso_to_ns(str(record["ready_at_iso"]))
            for rel_posix in record.get("output_paths", ()):
                src = outputs_dir / rel_posix
                dst = self._resolve_path(rel_posix)
                if safe_copy_regular_file(
                    src,
                    dst,
                    src_root=outputs_dir,
                    dst_root=self._workspace_dir,
                ):
                    os.utime(dst, ns=(ready_ns, ready_ns))
            record["released"] = True
            released_ids.append(job_id)
        return released_ids

    def _resolve_path(self, path: str) -> Path:
        raw = str(path)
        if raw.startswith("/workspace/"):
            rel = raw[len("/workspace/") :]
        elif raw == "/workspace":
            rel = "."
        elif Path(raw).is_absolute():
            raise ValueError(f"path escapes workstation root: {path}")
        else:
            rel = raw
        candidate = (self._workspace_dir / rel).resolve()
        if candidate != self._workspace_dir and self._workspace_dir not in candidate.parents:
            raise ValueError(f"path escapes workstation root: {path}")
        return candidate

    def _is_protected_lab_order(self, resolved: Path) -> bool:
        protected = (self._notepad_dir / self._lab_order_filename).resolve()
        return resolved == protected

    def read_file(self, path: str) -> str:
        resolved = self._resolve_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        return resolved.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str, *, sim_ns: int | None = None) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot overwrite protected order file: {self._lab_order_filename}")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        stamp_ns = sim_ns if sim_ns is not None else self._sim_ns
        if stamp_ns > 0:
            os.utime(resolved, ns=(stamp_ns, stamp_ns))

    def write_binary_file(self, path: str, data: bytes, *, sim_ns: int | None = None) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot overwrite protected order file: {self._lab_order_filename}")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(bytes(data))
        stamp_ns = sim_ns if sim_ns is not None else self._sim_ns
        if stamp_ns > 0:
            os.utime(resolved, ns=(stamp_ns, stamp_ns))

    def edit_file(self, path: str, target: str, replacement: str, *, sim_ns: int | None = None) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot edit protected order file: {self._lab_order_filename}")
        if not resolved.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        existing = resolved.read_text(encoding="utf-8")
        if target not in existing:
            raise ValueError(f"target text not found in {path}")
        updated = existing.replace(target, replacement, 1)
        resolved.write_text(updated, encoding="utf-8")
        stamp_ns = sim_ns if sim_ns is not None else self._sim_ns
        if stamp_ns > 0:
            os.utime(resolved, ns=(stamp_ns, stamp_ns))

    def delete_file(self, path: str) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot delete protected order file: {self._lab_order_filename}")
        if not resolved.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        resolved.unlink()

    def list_files(self, root: str = ".") -> tuple[str, ...]:
        base = self._resolve_path(root)
        if not base.exists():
            return ()
        if base.is_file():
            return (base.relative_to(self._workspace_dir).as_posix(),)
        files = [
            p.relative_to(self._workspace_dir).as_posix()
            for p in base.rglob("*")
            if p.is_file()
        ]
        return tuple(sorted(files))

    def restamp_mtimes(self, sim_ns: int) -> None:
        if sim_ns <= 0 or not self._workspace_dir.exists():
            return
        for root_dir in (self._workspace_dir, self._notepad_dir):
            if not root_dir.exists():
                continue
            for item in root_dir.rglob("*"):
                try:
                    os.utime(item, ns=(sim_ns, sim_ns), follow_symlinks=False)
                except OSError:
                    pass
            try:
                os.utime(root_dir, ns=(sim_ns, sim_ns), follow_symlinks=False)
            except OSError:
                pass

    def snapshot(self, dest_dir: Path) -> Mapping[str, Any]:
        if not self._started:
            raise RuntimeError("workstation has not been started")
        dest_dir = Path(dest_dir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)

        ws_snap = dest_dir / "workspace"
        clk_snap = dest_dir / "clock"
        jobs_snap = dest_dir / "jobs_staging"
        for target in (ws_snap, clk_snap, jobs_snap):
            if target.exists():
                shutil.rmtree(target)

        safe_copytree_no_symlinks(self._workspace_dir, ws_snap)
        safe_copytree_no_symlinks(self._clock_dir, clk_snap)
        if self._jobs_staging_dir.exists():
            safe_copytree_no_symlinks(self._jobs_staging_dir, jobs_snap)

        overlay_tar: str | None = None
        snapshot_tag: str | None = None
        if not self._config.dry_run_local:
            snapshot_tag = f"ws-snap-{uuid4().hex[:12]}"
            tar_path = dest_dir / "container_overlay.tar"
            self._run_cli(["docker", "commit", self._container_name, snapshot_tag], check=True)
            self._run_cli(["docker", "save", "-o", str(tar_path), snapshot_tag], check=True)
            overlay_tar = str(tar_path)

        return {
            "backend_kind": self.backend_kind,
            "container_name": self._container_name,
            "sim_now_iso": self._sim_now_iso,
            "boot_iso": self._boot_iso,
            "sim_ns": self._sim_ns,
            "uptime_seconds": self._uptime_seconds,
            "shift_remaining_seconds": self._shift_remaining_seconds,
            "lab_order_filename": self._lab_order_filename,
            "frozen": self._frozen,
            "exec_counter": self._exec_counter,
            "last_sleep_charged_seconds": self._last_sleep_charged_seconds,
            "pending_jobs": {k: dict(v) for k, v in self._pending_jobs.items()},
            "overlay_tar": overlay_tar,
            "snapshot_tag": snapshot_tag,
            "config": asdict(self._config),
        }

    def restore(self, snapshot_dir: Path, metadata: Mapping[str, Any]) -> None:
        snapshot_dir = Path(snapshot_dir).resolve()
        ws_snap = snapshot_dir / "workspace"
        clk_snap = snapshot_dir / "clock"
        jobs_snap = snapshot_dir / "jobs_staging"

        if self._workspace_dir.exists():
            shutil.rmtree(self._workspace_dir)
        if self._clock_dir.exists():
            shutil.rmtree(self._clock_dir)
        if self._jobs_staging_dir.exists():
            shutil.rmtree(self._jobs_staging_dir)

        safe_copytree_no_symlinks(ws_snap, self._workspace_dir)
        safe_copytree_no_symlinks(clk_snap, self._clock_dir)
        if jobs_snap.exists():
            safe_copytree_no_symlinks(jobs_snap, self._jobs_staging_dir)
        else:
            self._jobs_staging_dir.mkdir(parents=True, exist_ok=True)

        self._sim_now_iso = str(metadata["sim_now_iso"])
        self._boot_iso = str(metadata["boot_iso"])
        self._sim_ns = int(metadata["sim_ns"])
        self._uptime_seconds = float(metadata["uptime_seconds"])
        self._shift_remaining_seconds = float(metadata["shift_remaining_seconds"])
        self._lab_order_filename = str(metadata.get("lab_order_filename", self._config.lab_order_filename))
        self._exec_counter = int(metadata.get("exec_counter", 0))
        self._last_sleep_charged_seconds = float(metadata.get("last_sleep_charged_seconds", 0.0))
        self._pending_jobs = {k: dict(v) for k, v in dict(metadata.get("pending_jobs", {})).items()}

        if not self._config.dry_run_local:
            self._run_cli(["docker", "rm", "-f", self._container_name], check=False)
            overlay_tar = metadata.get("overlay_tar")
            image_override: str | None = None
            if overlay_tar:
                overlay_path = Path(str(overlay_tar)).resolve()
                if not overlay_path.is_relative_to(snapshot_dir):
                    raise ValueError("snapshot overlay_tar escapes snapshot directory")
                if overlay_path.is_file():
                    self._run_cli(["docker", "load", "-i", str(overlay_path)], check=True)
                    image_override = str(metadata.get("snapshot_tag") or "") or None
            self._run_cli(self.build_docker_run_args(image_override=image_override), check=True)

        self._started = True
        self._frozen = False
        if metadata.get("frozen"):
            self.freeze()
        self.restamp_mtimes(self._sim_ns)

    def stop(self) -> None:
        if self._started and not self._config.dry_run_local:
            self._run_cli(["docker", "rm", "-f", self._container_name], check=False)
        self._started = False
        self._frozen = False
        if self._tmp_dir is not None and self._owns_work_dir:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
