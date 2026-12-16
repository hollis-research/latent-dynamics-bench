"""QEMU virtual machine workstation backend implementing ``WorkstationBackend``."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone as dt_timezone
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
from uuid import uuid4
import weakref
from zoneinfo import ZoneInfo

from ..types import ConcurrencyConfig, WorkstationExecResult
from .backend import (
    format_inline_output,
    safe_copy_regular_file,
    safe_copytree_no_symlinks,
    validate_safe_job_id,
    validate_safe_snapshot_tag,
)
from .container import (
    _atomic_write_text,
    _format_synthetic_proc_stat,
    _iso_to_ns,
    _run_local_job_with_wait4,
    _sample_process_tree_cpu_map,
    _snapshot_tree_manifest,
)


DEFAULT_BG_JOB_HEARTBEAT_INTERVAL_SECONDS = 30.0


@contextmanager
def _background_heartbeat(
    callback: Callable[[], None] | None,
    interval_seconds: float = DEFAULT_BG_JOB_HEARTBEAT_INTERVAL_SECONDS,
    *,
    name: str = "vm-bg-heartbeat",
) -> Iterator[None]:
    """Run ``callback`` periodically on a lightweight daemon thread while a blocking job executes."""
    if callback is None or interval_seconds <= 0.0:
        yield
        return
    stop_event = threading.Event()
    interval = max(0.01, float(interval_seconds))

    def _beat() -> None:
        while not stop_event.wait(timeout=interval):
            try:
                callback()
            except Exception:
                pass

    thread = threading.Thread(target=_beat, name=name, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=min(2.0, max(0.2, interval * 2.0)))


def _detect_host_accel() -> str | None:
    system = platform.system()
    if system == "Linux":
        if Path("/dev/kvm").exists() and os.access("/dev/kvm", os.R_OK | os.W_OK):
            return "kvm"
        return None
    if system == "Darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "kern.hv_support"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip() == "1":
                return "hvf"
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def _expected_qemu_binary(machine: str | None = None) -> str:
    arch = (machine or platform.machine()).lower()
    if arch in {"arm64", "aarch64"}:
        return "qemu-system-aarch64"
    return "qemu-system-x86_64"


def _resolve_qemu_img_binary(qemu_binary: str | None = None) -> str | None:
    """Resolve ``qemu-img``, preferring the sibling binary next to ``qemu_binary``."""
    resolved_qemu = qemu_binary or shutil.which(_expected_qemu_binary())
    if resolved_qemu:
        qemu_path = Path(resolved_qemu)
        if not qemu_path.is_file():
            found = shutil.which(resolved_qemu)
            qemu_path = Path(found) if found else qemu_path
        if qemu_path.is_file():
            for parent in (qemu_path.parent, qemu_path.resolve().parent):
                sibling = parent / "qemu-img"
                if sibling.is_file() and os.access(sibling, os.X_OK):
                    return str(sibling)
    return shutil.which("qemu-img")


def vm_prerequisites_check(base_image_path: Path | None = None) -> dict[str, Any]:
    """Inspect host OS, hardware acceleration, QEMU binaries, and optional base image."""
    system = platform.system()
    machine = platform.machine()
    expected_bin = _expected_qemu_binary(machine)
    qemu_bin = shutil.which(expected_bin)
    qemu_img_bin = _resolve_qemu_img_binary(qemu_bin)
    accel = _detect_host_accel()

    missing: list[str] = []
    notes: list[str] = []
    if qemu_bin is None:
        missing.append(expected_bin)
    if qemu_img_bin is None:
        missing.append("qemu-img")
    if accel is None:
        if system == "Linux":
            missing.append("/dev/kvm (rw)")
        elif system == "Darwin":
            missing.append("Hypervisor.framework (kern.hv_support=1)")
        else:
            missing.append(f"supported hypervisor for {system}")
    if base_image_path is not None and not Path(base_image_path).is_file():
        missing.append(f"base_image:{base_image_path}")
    if system == "Darwin":
        notes.append("macOS HVF mode validates correctness only; CPU-pinned timing runs on Linux KVM.")

    return {
        "ok": len(missing) == 0,
        "system": system,
        "machine": machine,
        "accel": accel,
        "qemu_binary": qemu_bin,
        "qemu_img_binary": qemu_img_bin,
        "missing": missing,
        "notes": notes,
    }


_VSOCK_ALLOC_LOCK = threading.Lock()
_ACTIVE_VSOCK_CIDS: set[int] = set()
_VSOCK_LOCK_FDS: dict[int, Any] = {}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def allocate_vsock_cid(*, min_cid: int = 3, lock_dir: Path | None = None) -> int:
    """Allocate a unique Linux ``vhost-vsock`` guest CID (``>= 3``) safe across concurrent VMs."""
    start_cid = max(3, int(min_cid))
    resolved_dir = Path(lock_dir) if lock_dir is not None else (Path(tempfile.gettempdir()) / "wsvm_vsock_cids")
    with _VSOCK_ALLOC_LOCK:
        try:
            resolved_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            resolved_dir = None  # Fall back to in-process uniqueness if tmp is unwritable.
        cid = start_cid
        while cid < 0xFFFFFFFF:
            if cid in _ACTIVE_VSOCK_CIDS:
                cid += 1
                continue
            if resolved_dir is None:
                _ACTIVE_VSOCK_CIDS.add(cid)
                return cid
            lock_path = resolved_dir / f"cid_{cid}.lock"
            try:
                fh = lock_path.open("a+")
            except OSError:
                cid += 1
                continue
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                cid += 1
                continue
            try:
                fh.seek(0)
                fh.truncate(0)
                fh.write(f"{os.getpid()}\n")
                fh.flush()
            except OSError:
                pass
            _ACTIVE_VSOCK_CIDS.add(cid)
            _VSOCK_LOCK_FDS[cid] = fh
            return cid
        raise RuntimeError("Exhausted available vsock CIDs")


def release_vsock_cid(cid: int | None) -> None:
    """Release an auto-allocated ``vsock_cid`` lock."""
    if cid is None:
        return
    with _VSOCK_ALLOC_LOCK:
        _ACTIVE_VSOCK_CIDS.discard(cid)
        fh = _VSOCK_LOCK_FDS.pop(cid, None)
        if fh is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass


def cleanup_stale_vm_socket_dirs(tmp_root: Path | None = None) -> list[Path]:
    """Remove orphaned ``wsvm_*`` socket dirs whose ``owner.pid`` is no longer alive."""
    base = Path(tmp_root) if tmp_root is not None else Path(tempfile.gettempdir())
    if not base.is_dir():
        return []
    removed: list[Path] = []
    try:
        candidates = list(base.glob("wsvm_*"))
    except OSError:
        return []
    for entry in candidates:
        if not entry.is_dir():
            continue
        pid_file = entry / "owner.pid"
        if not pid_file.is_file():
            continue
        try:
            owner_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if owner_pid == os.getpid() or _pid_alive(owner_pid):
            continue
        try:
            shutil.rmtree(entry, ignore_errors=True)
            if not entry.exists():
                removed.append(entry)
        except OSError:
            pass
    return removed


@dataclass(frozen=True)
class QEMUVMConfig:
    """Configuration for ``QEMUWorkstationBackend``."""

    base_image_path: Path | None = None
    vcpus: int = 4
    memory_mb: int = 4096
    cpuset_cpus: str | None = None
    accel: str | None = None
    qemu_binary: str | None = None
    network_transport: str = "vsock"  # "vsock" or "http_fwd"
    vsock_cid: int | None = None
    lab_http_host_port: int = 18080
    lab_http_guest_port: int = 8080
    timezone: str = "America/New_York"
    lab_order_filename: str = "work_order.md"
    shift_duration_seconds: float = 4.0 * 3600.0
    exec_max_wall_seconds: float = 900.0
    bg_job_max_wall_seconds: float = 1800.0
    kernel_path: Path | None = None
    initrd_path: Path | None = None
    dry_run_local: bool = False
    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    spill_dir_name: str = ".tool_output"


class QMPClient:
    """JSON-line QEMU Machine Protocol client over a UNIX domain socket."""

    def __init__(
        self,
        socket_path: Path,
        *,
        transport: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._socket_path = Path(socket_path)
        self._transport = transport
        self._sock: socket.socket | None = None
        self._reader: Any = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(
        self,
        timeout_seconds: float = 10.0,
        *,
        qemu_proc: subprocess.Popen[Any] | None = None,
    ) -> None:
        if self._transport is not None:
            self._connected = True
            return
        deadline = time.monotonic() + timeout_seconds
        sock: socket.socket | None = None
        while True:
            if qemu_proc is not None and qemu_proc.poll() is not None:
                stderr_text = ""
                if qemu_proc.stderr is not None:
                    try:
                        stderr_text = qemu_proc.stderr.read() or ""
                    except OSError:
                        pass
                raise RuntimeError(
                    f"QEMU exited before QMP socket became ready (rc={qemu_proc.returncode}): {stderr_text.strip()}"
                )
            if self._socket_path.exists():
                candidate = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                candidate.settimeout(timeout_seconds)
                try:
                    candidate.connect(str(self._socket_path))
                    sock = candidate
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    candidate.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"QMP socket did not appear or accept connections: {self._socket_path}")
            time.sleep(0.05)
        self._sock = sock
        self._reader = sock.makefile("r", encoding="utf-8")
        try:
            _ = self._read_json()  # QMP greeting banner
            self.execute("qmp_capabilities")
        except Exception:
            self.close()
            raise
        self._connected = True

    def _read_json(self) -> Mapping[str, Any]:
        assert self._reader is not None
        while True:
            line = self._reader.readline()
            if not line:
                raise ConnectionError("QMP connection closed unexpectedly")
            msg = json.loads(line)
            if "event" in msg and "return" not in msg and "error" not in msg:
                continue
            return msg

    def execute(
        self,
        command: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        payload: dict[str, Any] = {"execute": command}
        if arguments:
            payload["arguments"] = dict(arguments)
        if self._transport is not None:
            resp = self._transport(payload)
            if "error" in resp:
                raise RuntimeError(f"QMP error for {command}: {resp['error']}")
            return resp
        if self._sock is None:
            raise RuntimeError("QMP client is not connected")
        self._sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        resp = self._read_json()
        if "error" in resp:
            raise RuntimeError(f"QMP error for {command}: {resp['error']}")
        return resp

    def stop(self) -> Mapping[str, Any]:
        return self.execute("stop")

    def cont(self) -> Mapping[str, Any]:
        return self.execute("cont")

    def _hmp_vm_snapshot_op(
        self,
        verb: str,
        tag: str,
        *,
        timeout_seconds: float = 120.0,
        restore_timeout_seconds: float = 10.0,
    ) -> Mapping[str, Any]:
        safe_tag = validate_safe_snapshot_tag(tag)
        if self._sock is not None:
            self._sock.settimeout(timeout_seconds)
        try:
            resp = self.execute("human-monitor-command", {"command-line": f"{verb} {safe_tag}"})
        finally:
            if self._sock is not None:
                self._sock.settimeout(restore_timeout_seconds)
        hmp_out = resp.get("return")
        if isinstance(hmp_out, str) and hmp_out.strip():
            raise RuntimeError(f"QMP HMP {verb} {safe_tag!r} failed: {hmp_out.strip()}")
        return resp

    def savevm(self, tag: str) -> Mapping[str, Any]:
        return self._hmp_vm_snapshot_op("savevm", tag)

    def loadvm(self, tag: str) -> Mapping[str, Any]:
        return self._hmp_vm_snapshot_op("loadvm", tag)

    def delvm(self, tag: str) -> Mapping[str, Any]:
        return self._hmp_vm_snapshot_op("delvm", tag)

    def quit(self) -> Mapping[str, Any]:
        return self.execute("quit")

    def close(self) -> None:
        self._connected = False
        if self._reader is not None:
            try:
                self._reader.close()
            except OSError:
                pass
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class VirtioGuestAgentClient:
    """Virtio-serial guest clock & exec agent client over a host UNIX socket."""

    def __init__(
        self,
        socket_path: Path,
        *,
        transport: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._socket_path = Path(socket_path)
        self._transport = transport
        self._sock: socket.socket | None = None
        self._recv_buf = bytearray()
        self._connected = False

    def connect(self, timeout_seconds: float = 10.0) -> None:
        if self._transport is not None:
            self._connected = True
            return
        deadline = time.monotonic() + timeout_seconds
        sock: socket.socket | None = None
        while True:
            if self._socket_path.exists():
                candidate = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                candidate.settimeout(timeout_seconds)
                try:
                    candidate.connect(str(self._socket_path))
                    sock = candidate
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    candidate.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"virtio-serial agent socket did not appear or accept connections: {self._socket_path}"
                )
            time.sleep(0.05)
        self._sock = sock
        self._recv_buf.clear()
        self._connected = True

    def _readline(self) -> str:
        """Read a single UTF-8 newline-delimited JSON line directly via ``recv`` (immune to SocketIO timeout poisoning)."""
        if self._sock is None:
            raise RuntimeError("guest agent is not connected")
        while True:
            nl = self._recv_buf.find(b"\n")
            if nl >= 0:
                line_bytes = bytes(self._recv_buf[: nl + 1])
                del self._recv_buf[: nl + 1]
                return line_bytes.decode("utf-8")
            chunk = self._sock.recv(65536)
            if not chunk:
                if self._recv_buf:
                    line_bytes = bytes(self._recv_buf)
                    self._recv_buf.clear()
                    return line_bytes.decode("utf-8")
                return ""
            self._recv_buf.extend(chunk)

    def ping(self) -> Mapping[str, Any]:
        return self.request({"op": "ping"})

    def wait_ready(
        self,
        timeout_seconds: float = 30.0,
        *,
        qemu_proc: subprocess.Popen[Any] | None = None,
    ) -> None:
        """Poll ``ping`` until the in-guest virtio-serial agent is up and responding."""
        if self._transport is not None:
            return
        if self._sock is None:
            raise RuntimeError("guest agent is not connected")
        deadline = time.monotonic() + timeout_seconds
        last_err: Exception | None = None
        while True:
            if qemu_proc is not None and qemu_proc.poll() is not None:
                stderr_text = ""
                if qemu_proc.stderr is not None:
                    try:
                        stderr_text = qemu_proc.stderr.read() or ""
                    except OSError:
                        pass
                raise RuntimeError(
                    f"QEMU exited prematurely during boot (rc={qemu_proc.returncode}): {stderr_text.strip()}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"guest agent did not respond to ping within {timeout_seconds:.1f}s "
                    f"(last_error={last_err})"
                )
            try:
                self._sock.settimeout(min(0.4, remaining))
                self._sock.sendall(b'{"op":"ping"}\n')
                line = self._readline()
                if line:
                    resp = json.loads(line)
                    if resp.get("ok"):
                        # Drain any extra queued ping replies so subsequent RPCs stay synchronized.
                        self._sock.settimeout(0.05)
                        while True:
                            try:
                                extra = self._sock.recv(65536)
                                if not extra:
                                    break
                            except (TimeoutError, socket.timeout):
                                break
                        self._recv_buf.clear()
                        self._sock.settimeout(None)
                        return
            except (TimeoutError, socket.timeout, ConnectionError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
            time.sleep(0.1)

    def request(self, payload: Mapping[str, Any], *, timeout_seconds: float | None = None) -> Mapping[str, Any]:
        if self._transport is not None:
            resp = self._transport(dict(payload))
            if resp.get("error"):
                raise RuntimeError(f"guest agent error: {resp['error']}")
            return resp
        if self._sock is None:
            raise RuntimeError("guest agent is not connected")
        prev_timeout = self._sock.gettimeout()
        if timeout_seconds is not None:
            self._sock.settimeout(timeout_seconds)
        try:
            self._sock.sendall((json.dumps(dict(payload)) + "\n").encode("utf-8"))
            line = self._readline()
            if not line:
                raise ConnectionError("guest agent socket closed unexpectedly")
            resp = json.loads(line)
            if resp.get("error"):
                raise RuntimeError(f"guest agent error: {resp['error']}")
            return resp
        finally:
            if timeout_seconds is not None and self._sock is not None:
                self._sock.settimeout(prev_timeout)

    def set_clock(
        self,
        *,
        epoch_sec: int,
        epoch_nsec: int,
        uptime_seconds: float,
        btime: int,
        shift_remaining_seconds: float,
        timezone: str | None = None,
        equipment_endpoint: str | None = None,
        preserve_elapsed: bool = False,
    ) -> Mapping[str, Any]:
        payload: dict[str, Any] = {
            "op": "clock_settime",
            "clock": "CLOCK_REALTIME",
            "epoch_sec": int(epoch_sec),
            "epoch_nsec": int(epoch_nsec),
            "uptime_seconds": float(uptime_seconds),
            "btime": int(btime),
            "mask_proc_uptime": True,
            "mask_proc_stat": True,
            "shift_remaining_seconds": float(shift_remaining_seconds),
        }
        if timezone:
            payload["timezone"] = timezone
        if equipment_endpoint:
            payload["equipment_endpoint"] = equipment_endpoint
        if preserve_elapsed:
            payload["preserve_elapsed"] = True
        return self.request(payload, timeout_seconds=15.0)

    def exec(
        self,
        command: str,
        *,
        idle_timeout_seconds: float,
        max_wall_seconds: float = 900.0,
    ) -> Mapping[str, Any]:
        max_wall_val = float(max_wall_seconds)
        socket_timeout: float | None = (
            None
            if max_wall_val <= 0.0
            else max(
                1500.0,
                max_wall_val + 600.0,
                float(idle_timeout_seconds) + 600.0,
            )
        )
        return self.request(
            {
                "op": "exec",
                "command": command,
                "idle_timeout_seconds": float(idle_timeout_seconds),
                "max_wall_seconds": max_wall_val,
            },
            timeout_seconds=socket_timeout,
        )

    def exec_predictor(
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
    ) -> Mapping[str, Any]:
        return self.request(
            {
                "op": "exec_predictor",
                "script_code": script_code,
                "runner_code": runner_code,
                "calls": [dict(c) for c in calls],
                "repeat_calls": [dict(c) for c in repeat_calls],
                "hash_seed": int(hash_seed) & 0xFFFFFFFF,
                "air_gapped": bool(air_gapped),
                "fail_fast": bool(fail_fast),
                "sanitize_exceptions": bool(sanitize_exceptions),
                "wall_timeout_seconds": float(wall_timeout_seconds),
            },
            timeout_seconds=max(30.0, float(wall_timeout_seconds) + 30.0),
        )

    def sync_file(
        self,
        *,
        op: str,
        rel_path: str,
        content: str | None = None,
        content_b64: str | None = None,
        allow_binary: bool = False,
        sim_ns: int | None = None,
        readonly: bool = False,
    ) -> Mapping[str, Any]:
        msg: dict[str, Any] = {"op": op, "path": rel_path}
        if content is not None:
            msg["content"] = content
        if content_b64 is not None:
            msg["content_b64"] = content_b64
        if allow_binary:
            msg["allow_binary"] = True
        if sim_ns is not None:
            msg["sim_ns"] = int(sim_ns)
        if readonly:
            msg["readonly"] = True
        return self.request(msg)

    def restamp_mtimes(self, sim_ns: int) -> Mapping[str, Any]:
        return self.request({"op": "restamp_mtimes", "sim_ns": int(sim_ns)})

    def close(self) -> None:
        self._connected = False
        self._recv_buf.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class QEMUWorkstationBackend:
    """QEMU microVM workstation backend with guest-kernel-owned clock and QMP lifecycle."""

    def __init__(
        self,
        *,
        work_dir: Path | None = None,
        config: QEMUVMConfig | None = None,
        timezone: str | None = None,
        lab_order_filename: str | None = None,
        dry_run_local: bool | None = None,
        network_transport: str | None = None,
        qmp_transport: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        agent_transport: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        command_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        popen_factory: Callable[..., subprocess.Popen[str]] | None = None,
        heartbeat_callback: Callable[[], None] | None = None,
    ) -> None:
        base_cfg = config or QEMUVMConfig()
        self._allocated_vsock_cid: int | None = None
        if base_cfg.vsock_cid is not None:
            resolved_vsock_cid = int(base_cfg.vsock_cid)
            if resolved_vsock_cid < 3:
                raise ValueError(f"vsock_cid must be >= 3, got {resolved_vsock_cid}")
        else:
            resolved_vsock_cid = allocate_vsock_cid()
            self._allocated_vsock_cid = resolved_vsock_cid

        self._config = QEMUVMConfig(
            base_image_path=base_cfg.base_image_path,
            vcpus=base_cfg.vcpus,
            memory_mb=base_cfg.memory_mb,
            cpuset_cpus=base_cfg.cpuset_cpus,
            accel=base_cfg.accel,
            qemu_binary=base_cfg.qemu_binary,
            network_transport=(
                network_transport if network_transport is not None else base_cfg.network_transport
            ),
            vsock_cid=resolved_vsock_cid,
            lab_http_host_port=base_cfg.lab_http_host_port,
            lab_http_guest_port=base_cfg.lab_http_guest_port,
            timezone=timezone if timezone is not None else base_cfg.timezone,
            lab_order_filename=(
                lab_order_filename if lab_order_filename is not None else base_cfg.lab_order_filename
            ),
            shift_duration_seconds=base_cfg.shift_duration_seconds,
            exec_max_wall_seconds=base_cfg.exec_max_wall_seconds,
            bg_job_max_wall_seconds=base_cfg.bg_job_max_wall_seconds,
            kernel_path=base_cfg.kernel_path,
            initrd_path=base_cfg.initrd_path,
            dry_run_local=dry_run_local if dry_run_local is not None else base_cfg.dry_run_local,
            concurrency=base_cfg.concurrency,
            spill_dir_name=base_cfg.spill_dir_name,
        )
        self._vsock_finalizer = (
            weakref.finalize(self, release_vsock_cid, self._allocated_vsock_cid)
            if self._allocated_vsock_cid is not None
            else None
        )
        self._owns_work_dir = work_dir is None
        if work_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="ws_vm_")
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
        self._qmp_socket_path = self._work_dir / "qmp.sock"
        self._agent_socket_path = self._work_dir / "virtio-agent.sock"
        self._sock_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._sock_tmp_dir_finalizer: Any = None
        if len(str(self._agent_socket_path).encode("utf-8")) >= 96:
            sock_base = "/tmp" if Path("/tmp").is_dir() else None
            cleanup_stale_vm_socket_dirs(Path(sock_base) if sock_base else None)
            self._sock_tmp_dir = tempfile.TemporaryDirectory(prefix="wsvm_", dir=sock_base)
            sock_dir = Path(self._sock_tmp_dir.name)
            try:
                (sock_dir / "owner.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
            except OSError:
                pass
            self._sock_tmp_dir_finalizer = weakref.finalize(
                self, self._sock_tmp_dir.cleanup
            )
            self._qmp_socket_path = sock_dir / "qmp.sock"
            self._agent_socket_path = sock_dir / "agent.sock"
        self._overlay_path = self._work_dir / "overlay.qcow2"

        self._qmp = QMPClient(self._qmp_socket_path, transport=qmp_transport)
        self._agent = VirtioGuestAgentClient(self._agent_socket_path, transport=agent_transport)
        self._command_runner = command_runner or subprocess.run
        self._popen_factory = popen_factory or subprocess.Popen
        self._qemu_proc: subprocess.Popen[Any] | None = None

        self._started = False
        self._frozen = False
        self._pending_clock_sync = False
        self._pending_restamp = False
        self._pending_job_sync_files: list[tuple[str, int]] = []
        self._pending_file_sync_ops: list[tuple[str, str, int | None]] = []
        self._sim_now_iso = ""
        self._boot_iso = ""
        self._sim_ns = 0
        self._uptime_seconds = 0.0
        self._shift_remaining_seconds = float(self._config.shift_duration_seconds)
        self._lab_order_filename = self._config.lab_order_filename
        self._last_sleep_charged_seconds = 0.0
        self._exec_counter = 0
        self._synced_exec_counter = 0
        self._snapshot_counter = 0
        self._last_vm_snapshot_tag: str | None = None
        self._pending_jobs: dict[str, dict[str, Any]] = {}
        self._heartbeat_callback: Callable[[], None] | None = heartbeat_callback

    def set_heartbeat_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a default liveness heartbeat callback invoked during long background jobs."""
        self._heartbeat_callback = callback

    @property
    def backend_kind(self) -> str:
        return "vm"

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
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def qmp_client(self) -> QMPClient:
        return self._qmp

    @property
    def guest_agent(self) -> VirtioGuestAgentClient:
        return self._agent

    @property
    def last_sleep_charged_seconds(self) -> float:
        return self._last_sleep_charged_seconds

    def _effective_network_transport(self, system_override: str | None = None) -> str:
        """Resolve transport; macOS HVF lacks Linux ``vhost-vsock-pci`` so fall back to ``http_fwd``."""
        sys_name = system_override or platform.system()
        if sys_name == "Darwin" and self._config.network_transport == "vsock":
            return "http_fwd"
        return self._config.network_transport

    @property
    def guest_lab_http_endpoint(self) -> str | None:
        """Guest-visible equipment HTTP endpoint when ``http_fwd`` transport is active."""
        if self._effective_network_transport() == "http_fwd" and self._config.lab_http_host_port > 0:
            return f"http://10.0.2.2:{self._config.lab_http_guest_port}"
        return None

    @property
    def pending_jobs(self) -> Mapping[str, Mapping[str, Any]]:
        return {k: dict(v) for k, v in self._pending_jobs.items()}

    def prerequisites_check(self) -> dict[str, Any]:
        return vm_prerequisites_check(self._config.base_image_path)

    def _resolved_accel(self) -> str:
        if self._config.accel is not None:
            return self._config.accel
        detected = _detect_host_accel()
        if detected is not None:
            return detected
        return "hvf" if platform.system() == "Darwin" else "kvm"

    def _resolved_qemu_binary(self) -> str:
        if self._config.qemu_binary is not None:
            return self._config.qemu_binary
        return _expected_qemu_binary()

    def build_qemu_command(
        self,
        *,
        sim_now_iso: str,
        overlay_image: Path | None = None,
        system_override: str | None = None,
    ) -> list[str]:
        """Construct the QEMU VMM command line for Linux KVM or macOS HVF."""
        sys_name = system_override or platform.system()
        accel = self._config.accel or ("hvf" if sys_name == "Darwin" else "kvm")
        qemu_bin = self._resolved_qemu_binary()
        utc_dt = datetime.fromisoformat(sim_now_iso).astimezone(dt_timezone.utc)
        rtc_base = utc_dt.strftime("%Y-%m-%dT%H:%M:%S")
        epoch_sec = int(utc_dt.timestamp())

        cmd: list[str] = []
        if sys_name == "Linux" and self._config.cpuset_cpus:
            cmd.extend(["taskset", "-c", self._config.cpuset_cpus])

        if "aarch64" in qemu_bin and accel == "hvf":
            # Apple Silicon cores have 1 hardware thread per core (no SMT).
            cores = max(1, self._config.vcpus)
            threads = 1
        else:
            cores = max(1, self._config.vcpus // 2)
            threads = 2 if self._config.vcpus >= 2 and self._config.vcpus % 2 == 0 else 1
        machine_type = "virt" if "aarch64" in qemu_bin else "q35"
        overlay = overlay_image or self._overlay_path

        cmd.extend(
            [
                qemu_bin,
                "-accel",
                accel,
                "-machine",
                machine_type,
                "-cpu",
                "host",
                "-smp",
                f"{self._config.vcpus},cores={cores},threads={threads},sockets=1",
                "-m",
                str(self._config.memory_mb),
                "-rtc",
                f"base={rtc_base},clock=vm",
                "-nographic",
                "-nodefaults",
                "-drive",
                f"if=virtio,file={overlay},format=qcow2",
                "-qmp",
                f"unix:{self._qmp_socket_path},server=on,wait=off",
                "-device",
                "virtio-serial-pci",
                "-chardev",
                f"socket,id=guestagent,path={self._agent_socket_path},server=on,wait=off",
                "-device",
                "virtserialport,chardev=guestagent,name=org.workstation.agent",
            ]
        )

        transport = self._effective_network_transport(sys_name)
        if transport == "vsock":
            cmd.extend(
                [
                    "-device",
                    f"vhost-vsock-pci,id=vsock0,guest-cid={self._config.vsock_cid}",
                ]
            )
        elif transport == "http_fwd":
            # SLIRP restrict=on blocks internet while guestfwd routes guest 10.0.2.2:<guest_port>
            # to the host's trusted LabHTTPServer on 127.0.0.1:<host_port>.
            # Using cmd:nc spawns a fresh host TCP connection per guest HTTP request (unlike a
            # static -tcp: chardev, which binds a single connection at QEMU startup and hangs on
            # subsequent connections).
            netdev_arg = "user,id=net0,restrict=on"
            if self._config.lab_http_host_port > 0:
                netdev_arg += (
                    f",guestfwd=tcp:10.0.2.2:{self._config.lab_http_guest_port}"
                    f"-cmd:nc 127.0.0.1 {self._config.lab_http_host_port}"
                )
            cmd.extend(
                [
                    "-netdev",
                    netdev_arg,
                    "-device",
                    "virtio-net-pci,netdev=net0",
                ]
            )

        if self._config.kernel_path is not None:
            console = "ttyAMA0" if "aarch64" in qemu_bin else "ttyS0"
            cmd.extend(["-kernel", str(self._config.kernel_path)])
            if self._config.initrd_path is not None:
                cmd.extend(["-initrd", str(self._config.initrd_path)])
            append_parts = [f"console={console}"]
            if self._config.initrd_path is None:
                append_parts.extend(["root=/dev/vda", "rw", "rootfstype=ext4", "init=/usr/local/sbin/vm-init"])
            append_parts.append(f"clock_init={epoch_sec}")
            if self._config.timezone:
                append_parts.append(f"tz={self._config.timezone}")
            append_parts.append("quiet")
            cmd.extend(["-append", " ".join(append_parts)])

        return cmd

    def _write_masked_proc_mirrors(self, sim_now_iso: str, uptime_seconds: float) -> tuple[int, int, int]:
        dt = datetime.fromisoformat(sim_now_iso)
        epoch_sec = int(dt.timestamp())
        epoch_nsec = dt.microsecond * 1_000
        boot_epoch = max(0, int(epoch_sec - max(0.0, uptime_seconds)))
        _atomic_write_text(
            self._clock_dir / "proc_uptime",
            f"{max(0.0, uptime_seconds):.2f} {max(0.0, uptime_seconds * 0.85):.2f}\n",
            mode=0o644,
        )
        _atomic_write_text(
            self._clock_dir / "proc_stat",
            _format_synthetic_proc_stat(boot_epoch, uptime_seconds, n_cpus=self._config.vcpus),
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
        return epoch_sec, epoch_nsec, boot_epoch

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
        (self._notepad_dir / self._lab_order_filename).write_text(lab_order_text, encoding="utf-8")

        self._sim_now_iso = sim_now_iso
        self._boot_iso = boot_iso
        self._sim_ns = _iso_to_ns(sim_now_iso)
        self._uptime_seconds = max(
            0.0,
            (datetime.fromisoformat(sim_now_iso) - datetime.fromisoformat(boot_iso)).total_seconds(),
        )
        epoch_sec, epoch_nsec, boot_epoch = self._write_masked_proc_mirrors(sim_now_iso, self._uptime_seconds)
        self.restamp_mtimes(self._sim_ns)

        if not self._config.dry_run_local:
            if self._config.base_image_path is not None:
                qemu_img_bin = _resolve_qemu_img_binary(self._resolved_qemu_binary()) or "qemu-img"
                self._command_runner(
                    [
                        qemu_img_bin,
                        "create",
                        "-f",
                        "qcow2",
                        "-b",
                        str(self._config.base_image_path),
                        "-F",
                        "qcow2",
                        str(self._overlay_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            if self._qmp._transport is None:
                for sock_path in (self._qmp_socket_path, self._agent_socket_path):
                    if sock_path.exists():
                        sock_path.unlink(missing_ok=True)
                qemu_cmd = self.build_qemu_command(sim_now_iso=sim_now_iso)
                self._qemu_proc = self._popen_factory(
                    qemu_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            self._qmp.connect(qemu_proc=self._qemu_proc)
            self._agent.connect()
            self._agent.wait_ready(timeout_seconds=30.0, qemu_proc=self._qemu_proc)
            self._agent.set_clock(
                epoch_sec=epoch_sec,
                epoch_nsec=epoch_nsec,
                uptime_seconds=self._uptime_seconds,
                btime=boot_epoch,
                shift_remaining_seconds=self._shift_remaining_seconds,
                timezone=self._config.timezone,
                equipment_endpoint=self.guest_lab_http_endpoint,
            )
            self._agent.sync_file(
                op="write_file",
                rel_path=f"notepad/{self._lab_order_filename}",
                content=lab_order_text,
                sim_ns=self._sim_ns,
                readonly=True,
            )

        self._started = True
        self._frozen = False

    def set_shift_remaining(self, remaining_seconds: float) -> None:
        self._shift_remaining_seconds = max(0.0, float(remaining_seconds))
        if self._clock_dir.exists():
            _atomic_write_text(
                self._clock_dir / "shift_remaining",
                f"{self._shift_remaining_seconds:.6f}\n",
                mode=0o644,
            )
        if not self._config.dry_run_local and self._started:
            if self._frozen:
                self._pending_clock_sync = True
            else:
                epoch_sec, epoch_nsec, boot_epoch = self._write_masked_proc_mirrors(
                    self._sim_now_iso, self._uptime_seconds
                )
                self._agent.set_clock(
                    epoch_sec=epoch_sec,
                    epoch_nsec=epoch_nsec,
                    uptime_seconds=self._uptime_seconds,
                    btime=boot_epoch,
                    shift_remaining_seconds=self._shift_remaining_seconds,
                )

    def step_clock(
        self,
        sim_now_iso: str,
        uptime_seconds: float,
        *,
        shift_remaining_seconds: float | None = None,
    ) -> None:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")
        new_ns = _iso_to_ns(sim_now_iso)
        if new_ns < self._sim_ns:
            raise ValueError(f"VM guest clock cannot step backward ({sim_now_iso} < {self._sim_now_iso})")
        if shift_remaining_seconds is not None:
            self._shift_remaining_seconds = max(0.0, float(shift_remaining_seconds))

        self._sim_now_iso = sim_now_iso
        self._sim_ns = new_ns
        self._uptime_seconds = max(0.0, float(uptime_seconds))
        epoch_sec, epoch_nsec, boot_epoch = self._write_masked_proc_mirrors(sim_now_iso, self._uptime_seconds)
        self.release_due_jobs(sim_now_iso)

        if not self._config.dry_run_local:
            if self._frozen:
                self._pending_clock_sync = True
            else:
                self._agent.set_clock(
                    epoch_sec=epoch_sec,
                    epoch_nsec=epoch_nsec,
                    uptime_seconds=self._uptime_seconds,
                    btime=boot_epoch,
                    shift_remaining_seconds=self._shift_remaining_seconds,
                )
        self.restamp_mtimes(self._sim_ns)

    def freeze(self) -> None:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")
        if self._frozen:
            return
        if not self._config.dry_run_local:
            self._qmp.stop()
        self._frozen = True

    def _flush_pending_guest_syncs(
        self,
        pending_job_files: Sequence[tuple[str, int]],
        pending_file_ops: Sequence[tuple[str, str, int | None]],
    ) -> None:
        for rel_posix, ready_ns in pending_job_files:
            dst = self._workspace_dir / rel_posix
            if dst.is_file():
                self._agent.sync_file(
                    op="write_file",
                    rel_path=rel_posix,
                    sim_ns=ready_ns,
                    **self._host_file_sync_kwargs(dst),
                )
        for op, rel_posix, stamp_ns in pending_file_ops:
            if op == "delete_file":
                self._agent.sync_file(op="delete_file", rel_path=rel_posix)
            elif op == "write_binary_file":
                dst = self._workspace_dir / rel_posix
                if dst.is_file():
                    self._agent.sync_file(
                        op="write_file",
                        rel_path=rel_posix,
                        content_b64=base64.b64encode(dst.read_bytes()).decode("ascii"),
                        sim_ns=stamp_ns,
                    )
            else:
                dst = self._workspace_dir / rel_posix
                if dst.is_file():
                    self._agent.sync_file(
                        op="write_file",
                        rel_path=rel_posix,
                        sim_ns=stamp_ns,
                        **self._host_file_sync_kwargs(dst),
                    )

    @staticmethod
    def _host_file_sync_kwargs(path: Path) -> dict[str, str]:
        raw = path.read_bytes()
        if b"\x00" not in raw and b"\r" not in raw:
            try:
                return {"content": raw.decode("utf-8")}
            except UnicodeDecodeError:
                pass
        return {"content_b64": base64.b64encode(raw).decode("ascii")}

    @staticmethod
    def _write_guest_sync_response(dst: Path, fresp: Mapping[str, Any]) -> bool:
        raw_b64 = fresp.get("content_b64")
        if isinstance(raw_b64, str):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(raw_b64))
            return True
        content = fresp.get("content")
        if isinstance(content, str):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            return True
        return False

    def thaw(self) -> None:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")
        if not self._frozen:
            return
        if not self._config.dry_run_local:
            self._qmp.cont()
            epoch_sec, epoch_nsec, boot_epoch = self._write_masked_proc_mirrors(
                self._sim_now_iso, self._uptime_seconds
            )
            self._agent.set_clock(
                epoch_sec=epoch_sec,
                epoch_nsec=epoch_nsec,
                uptime_seconds=self._uptime_seconds,
                btime=boot_epoch,
                shift_remaining_seconds=self._shift_remaining_seconds,
                preserve_elapsed=False,
            )
            self._flush_pending_guest_syncs(
                self._pending_job_sync_files,
                self._pending_file_sync_ops,
            )
            self._pending_job_sync_files.clear()
            self._pending_file_sync_ops.clear()
            if self._pending_restamp and self._sim_ns > 0:
                self._agent.restamp_mtimes(self._sim_ns)
            self._pending_restamp = False
            self._pending_clock_sync = False
        self._frozen = False

    def _local_exec_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for k, v in os.environ.items():
            kl = k.lower()
            if "ld_preload" in kl:
                continue
            if kl in {"path", "home", "lang", "lc_all", "term", "pythonpath"}:
                env[k] = v
        env["HOME"] = str(self._workspace_dir)
        env["TZ"] = self._config.timezone
        return env

    def _run_local_with_idle_detector(
        self,
        command: str,
        *,
        idle_timeout_seconds: float,
        max_wall_seconds: float | None = None,
    ) -> tuple[int, str, str, float, bool]:
        import queue as _queue
        import signal as _signal
        import threading as _threading

        raw_max_wall = (
            float(max_wall_seconds)
            if max_wall_seconds is not None
            else float(self._config.exec_max_wall_seconds)
        )
        effective_max_wall: float | None = None if raw_max_wall <= 0.0 else max(0.1, raw_max_wall)
        start_mono = time.monotonic()
        proc = self._popen_factory(
            ["/bin/bash", "-lc", command],
            cwd=str(self._workspace_dir),
            env=self._local_exec_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        out_q: _queue.Queue[tuple[str, str | None]] = _queue.Queue()

        def _drain(stream: Any, tag: str) -> None:
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    out_q.put((tag, chunk))
            finally:
                out_q.put((tag, None))

        t_out = _threading.Thread(target=_drain, args=(proc.stdout, "out"), daemon=True)
        t_err = _threading.Thread(target=_drain, args=(proc.stderr, "err"), daemon=True)
        t_out.start()
        t_err.start()

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        closed = 0
        timed_out_idle = False
        timed_out_wall = False
        poll_cap = min(idle_timeout_seconds, effective_max_wall) if effective_max_wall is not None else idle_timeout_seconds
        poll = min(0.1, max(0.02, poll_cap / 10.0))

        last_active = time.monotonic()
        last_sample = last_active
        total_cpu_seen = 0.0
        last_active_cpu = 0.0
        prev_cpu_map: dict[int, float] = {}
        init_sample = _sample_process_tree_cpu_map(proc.pid, pgid=proc.pid)
        if init_sample is not None:
            prev_cpu_map, linux_total = init_sample
            if linux_total is not None:
                total_cpu_seen = linux_total
                last_active_cpu = linux_total

        while closed < 2:
            try:
                tag, chunk = out_q.get(timeout=poll)
                if chunk is None:
                    closed += 1
                elif tag == "out":
                    stdout_chunks.append(chunk)
                else:
                    stderr_chunks.append(chunk)
                for _ in range(64):
                    try:
                        tag2, chunk2 = out_q.get_nowait()
                    except _queue.Empty:
                        break
                    if chunk2 is None:
                        closed += 1
                    elif tag2 == "out":
                        stdout_chunks.append(chunk2)
                    else:
                        stderr_chunks.append(chunk2)
            except _queue.Empty:
                pass

            if proc.poll() is not None:
                continue

            now_m = time.monotonic()
            if now_m - last_sample >= poll:
                last_sample = now_m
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
                        last_active = now_m

            if effective_max_wall is not None and now_m - start_mono >= effective_max_wall:
                timed_out_wall = True
                try:
                    os.killpg(proc.pid, _signal.SIGTERM)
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
                    os.killpg(proc.pid, _signal.SIGKILL)
                except OSError:
                    if proc.poll() is None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                break

            if now_m - last_active >= idle_timeout_seconds:
                timed_out_idle = True
                try:
                    os.killpg(proc.pid, _signal.SIGKILL)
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
        # Deterministic process-tree CPU time for local dry-run billing.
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

    def _apply_guest_file_updates(
        self,
        changed: Any,
        deleted: Any = None,
    ) -> None:
        if isinstance(changed, Mapping):
            items = list(changed.items())
        elif isinstance(changed, Sequence) and not isinstance(changed, (str, bytes)):
            items = [
                (str(entry["path"]), str(entry["content"]))
                for entry in changed
                if isinstance(entry, Mapping) and "path" in entry and "content" in entry
            ]
        else:
            items = []

        for rel_path, content in items:
            try:
                resolved = self._resolve_path(str(rel_path))
            except ValueError:
                continue
            if self._is_protected_lab_order(resolved):
                continue
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(str(content), encoding="utf-8")
            if self._sim_ns > 0:
                os.utime(resolved, ns=(self._sim_ns, self._sim_ns))

        if isinstance(deleted, Sequence) and not isinstance(deleted, (str, bytes)):
            for rel_path in deleted:
                try:
                    resolved = self._resolve_path(str(rel_path))
                except ValueError:
                    continue
                if self._is_protected_lab_order(resolved):
                    continue
                if resolved.is_file():
                    resolved.unlink()

    def _sync_guest_workspace_files(self) -> None:
        if self._config.dry_run_local or not self._started or self._frozen:
            return
        try:
            resp = self._agent.request({"op": "list_files", "root": "."})
        except (OSError, RuntimeError):
            return
        files_payload = resp.get("files")
        if isinstance(files_payload, Mapping):
            self._apply_guest_file_updates(files_payload)
            self._synced_exec_counter = self._exec_counter
            return
        if isinstance(files_payload, Sequence) and not isinstance(files_payload, (str, bytes)):
            for rel in files_payload:
                rel_str = str(rel)
                try:
                    resolved = self._resolve_path(rel_str)
                except ValueError:
                    continue
                if self._is_protected_lab_order(resolved):
                    continue
                try:
                    fresp = self._agent.sync_file(op="read_file", rel_path=rel_str, allow_binary=True)
                except (OSError, RuntimeError):
                    continue
                if self._write_guest_sync_response(resolved, fresp):
                    if self._sim_ns > 0:
                        os.utime(resolved, ns=(self._sim_ns, self._sim_ns))
            self._synced_exec_counter = self._exec_counter

    def sync_workspace_to_host(self) -> None:
        """Sync all guest workspace files to host ``workspace_dir``, thawing briefly if frozen."""
        if self._config.dry_run_local or not self._started:
            return
        was_frozen = self._frozen
        if was_frozen:
            self.thaw()
        try:
            self._sync_guest_workspace_files()
        finally:
            if was_frozen and self._started:
                self.freeze()

    def exec(
        self,
        command: str,
        *,
        idle_timeout_seconds: float = 60.0,
        max_wall_seconds: float | None = None,
    ) -> WorkstationExecResult:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")
        if self._frozen:
            self.thaw()

        effective_max_wall = float(
            self._config.exec_max_wall_seconds if max_wall_seconds is None else max_wall_seconds
        )
        self._exec_counter += 1
        _atomic_write_text(self._clock_dir / "sleep_charged", "", mode=0o666)

        cpu_seconds: float | None = None
        if self._config.dry_run_local:
            exit_code, stdout_raw, stderr_raw, raw_wall, timed_out_idle, cpu_seconds = self._run_local_with_idle_detector(
                command,
                idle_timeout_seconds=idle_timeout_seconds,
                max_wall_seconds=effective_max_wall,
            )
            sleep_charged = 0.0
            sleep_path = self._clock_dir / "sleep_charged"
            if sleep_path.exists():
                for line in sleep_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        val = float(line.strip())
                    except ValueError:
                        continue
                    if math.isfinite(val) and val > 0:
                        sleep_charged += val
        else:
            t0 = time.monotonic()
            resp = self._agent.exec(
                command,
                idle_timeout_seconds=idle_timeout_seconds,
                max_wall_seconds=effective_max_wall,
            )
            raw_wall = float(resp.get("raw_wall_seconds", max(0.0, time.monotonic() - t0)))
            raw_cpu = resp.get("guest_cpu_seconds", resp.get("cpu_seconds"))
            if raw_cpu is not None:
                try:
                    parsed_cpu = float(raw_cpu)
                    if math.isfinite(parsed_cpu) and parsed_cpu >= 0.0:
                        cpu_seconds = parsed_cpu
                except (TypeError, ValueError):
                    cpu_seconds = None
            exit_code = int(resp.get("exit_code", 0))
            stdout_raw = str(resp.get("stdout", ""))
            stderr_raw = str(resp.get("stderr", ""))
            timed_out_idle = bool(resp.get("timed_out_idle", False))
            sleep_charged = float(resp.get("sleep_charged_seconds", 0.0))
            if "changed_files" in resp or "deleted_files" in resp:
                self._apply_guest_file_updates(resp.get("changed_files"), resp.get("deleted_files"))
                self._synced_exec_counter = self._exec_counter
            elif self._agent._transport is None:
                self._sync_guest_workspace_files()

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
        if not self._config.dry_run_local:
            for spill_rel, raw_text in ((spill_out, stdout_raw), (spill_err, stderr_raw)):
                if spill_rel:
                    self._agent.sync_file(
                        op="write_file",
                        rel_path=spill_rel,
                        content=raw_text,
                        sim_ns=self._sim_ns if self._sim_ns > 0 else None,
                    )
        if self._sim_ns > 0 and (spill_out or spill_err):
            self.restamp_mtimes(self._sim_ns)

        return WorkstationExecResult(
            exit_code=exit_code,
            stdout=stdout_inline,
            stderr=stderr_inline,
            raw_wall_seconds=raw_wall,
            charged_minutes=charged_minutes,
            timed_out_idle=timed_out_idle,
            spilled_output_path=spill_out or spill_err,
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
        """Execute untrusted predictor code inside the running air-gapped QEMU microVM.

        Returns ``None`` when ``dry_run_local=True`` so callers fall back to isolated
        container/subprocess execution; raises ``subprocess.TimeoutExpired`` on timeout.
        """
        if self._config.dry_run_local or not self._started:
            return None
        was_frozen = self._frozen
        if was_frozen:
            self.thaw()
        try:
            try:
                resp = self._agent.exec_predictor(
                    script_code=script_code,
                    runner_code=runner_code,
                    calls=calls,
                    repeat_calls=repeat_calls,
                    hash_seed=hash_seed,
                    air_gapped=air_gapped,
                    fail_fast=fail_fast,
                    sanitize_exceptions=sanitize_exceptions,
                    wall_timeout_seconds=wall_timeout_seconds,
                )
            except RuntimeError as exc:
                if "unknown op" not in str(exc).lower():
                    raise
                # Backwards-compatible fallback for pre-built VM images without `op=exec_predictor`:
                # still executes strictly inside the guest VM as `scientist`, never on the host.
                # Compress + chunk payloads so `/bin/bash -lc` never hits Linux 128 KiB MAX_ARG_STRLEN.
                import zlib as _zlib

                raw_bundle = json.dumps(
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
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                bundle_b64 = base64.b64encode(_zlib.compress(raw_bundle, level=6)).decode("ascii")
                chunk_size = 32_768
                if len(bundle_b64) <= chunk_size:
                    bootstrap = (
                        "python3 -I - <<'__LDB_PRED_EOF__'\n"
                        "import base64,json,os,shutil,subprocess,sys,tempfile,zlib\n"
                        f"d=json.loads(zlib.decompress(base64.b64decode({bundle_b64!r})).decode('utf-8'))\n"
                        "td=tempfile.mkdtemp(prefix='ldb_pe_',dir='/tmp')\n"
                        "try:\n"
                        " sp=os.path.join(td,'s.py')\n"
                        " rp=os.path.join(td,'r.py')\n"
                        " qp=os.path.join(td,'q.json')\n"
                        " op=os.path.join(td,'o.json')\n"
                        " open(sp,'w',encoding='utf-8').write(d['script_code'])\n"
                        " open(rp,'w',encoding='utf-8').write(d['runner_code'])\n"
                        " open(qp,'w',encoding='utf-8').write(json.dumps(d['request']))\n"
                        " env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'TMPDIR':td,"
                        "'LANG':'C.UTF-8','PYTHONHASHSEED':str(d['hash_seed']),"
                        "'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','NO_PROXY':'*'}\n"
                        " subprocess.run([sys.executable,'-I',rp,qp,op,sp],cwd=td,env=env,"
                        "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)\n"
                        " if os.path.isfile(op) and not os.path.islink(op):\n"
                        "  sys.stdout.write(open(op,'r',encoding='utf-8').read())\n"
                        "finally:\n"
                        " shutil.rmtree(td,ignore_errors=True)\n"
                        "__LDB_PRED_EOF__"
                    )
                    exec_resp = self._agent.exec(
                        bootstrap,
                        idle_timeout_seconds=max(10.0, float(wall_timeout_seconds)),
                        max_wall_seconds=max(10.0, float(wall_timeout_seconds)),
                    )
                else:
                    mk_resp = self._agent.exec(
                        "python3 -I -c \"import tempfile; print(tempfile.mkdtemp(prefix='ldb_pe_',dir='/tmp'))\"",
                        idle_timeout_seconds=15.0,
                        max_wall_seconds=15.0,
                    )
                    guest_td = str(mk_resp.get("stdout", "")).strip()
                    if not guest_td.startswith("/tmp/ldb_pe_"):
                        raise RuntimeError("in-VM predictor runner failed to create temp dir")
                    try:
                        b64_path = f"{guest_td}/bundle.b64"
                        for off in range(0, len(bundle_b64), chunk_size):
                            chunk = bundle_b64[off : off + chunk_size]
                            mode = "w" if off == 0 else "a"
                            self._agent.exec(
                                f"python3 -I -c \"open({b64_path!r},{mode!r}).write({chunk!r})\"",
                                idle_timeout_seconds=15.0,
                                max_wall_seconds=15.0,
                            )
                        run_cmd = (
                            "python3 -I - <<'__LDB_PRED_EOF__'\n"
                            "import base64,json,os,subprocess,sys,zlib\n"
                            f"td={guest_td!r}\n"
                            f"d=json.loads(zlib.decompress(base64.b64decode(open({b64_path!r}).read())).decode('utf-8'))\n"
                            "sp=os.path.join(td,'s.py')\n"
                            "rp=os.path.join(td,'r.py')\n"
                            "qp=os.path.join(td,'q.json')\n"
                            "op=os.path.join(td,'o.json')\n"
                            "open(sp,'w',encoding='utf-8').write(d['script_code'])\n"
                            "open(rp,'w',encoding='utf-8').write(d['runner_code'])\n"
                            "open(qp,'w',encoding='utf-8').write(json.dumps(d['request']))\n"
                            "env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'TMPDIR':td,"
                            "'LANG':'C.UTF-8','PYTHONHASHSEED':str(d['hash_seed']),"
                            "'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','NO_PROXY':'*'}\n"
                            "subprocess.run([sys.executable,'-I',rp,qp,op,sp],cwd=td,env=env,"
                            "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)\n"
                            "if os.path.isfile(op) and not os.path.islink(op):\n"
                            " sys.stdout.write(open(op,'r',encoding='utf-8').read())\n"
                            "__LDB_PRED_EOF__"
                        )
                        exec_resp = self._agent.exec(
                            run_cmd,
                            idle_timeout_seconds=max(10.0, float(wall_timeout_seconds)),
                            max_wall_seconds=max(10.0, float(wall_timeout_seconds)),
                        )
                    finally:
                        try:
                            self._agent.exec(
                                f"python3 -I -c \"import shutil; shutil.rmtree({guest_td!r},ignore_errors=True)\"",
                                idle_timeout_seconds=10.0,
                                max_wall_seconds=10.0,
                            )
                        except Exception:
                            pass
                if bool(exec_resp.get("timed_out")):
                    raise subprocess.TimeoutExpired(cmd="vm:exec_predictor", timeout=wall_timeout_seconds)
                raw_out = str(exec_resp.get("stdout", "")).strip()
                if not raw_out:
                    raise RuntimeError(
                        f"in-VM predictor runner produced no output (exit={exec_resp.get('exit_code')})"
                    )
                return json.loads(raw_out)

            if bool(resp.get("timed_out")):
                raise subprocess.TimeoutExpired(cmd="vm:exec_predictor", timeout=wall_timeout_seconds)
            payload = resp.get("payload")
            if not isinstance(payload, Mapping):
                raise RuntimeError(
                    f"in-VM predictor runner failed (exit={resp.get('exit_code')})"
                )
            return dict(payload)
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
        heartbeat_callback: Callable[[], None] | None = None,
        heartbeat_interval_seconds: float = DEFAULT_BG_JOB_HEARTBEAT_INTERVAL_SECONDS,
    ) -> Mapping[str, Any]:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")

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
            rel_posix = src.relative_to(self._workspace_dir).as_posix()
            if not src.is_file() and not self._config.dry_run_local and not self._frozen:
                try:
                    fresp = self._agent.sync_file(op="read_file", rel_path=rel_posix)
                except (OSError, RuntimeError):
                    fresp = {}
                content = fresp.get("content")
                if isinstance(content, str):
                    src.parent.mkdir(parents=True, exist_ok=True)
                    src.write_text(content, encoding="utf-8")
            if src.is_symlink() or not src.is_file():
                raise FileNotFoundError(f"snapshot file not found: {rel}")
            dst = job_work / rel_posix
            if not safe_copy_regular_file(src, dst, src_root=self._workspace_dir, dst_root=job_work):
                raise FileNotFoundError(f"snapshot file not found: {rel}")
            copied_rel_paths.append(rel_posix)

        pre_manifest = _snapshot_tree_manifest(job_work)
        effective_heartbeat = (
            heartbeat_callback if heartbeat_callback is not None else self._heartbeat_callback
        )

        with _background_heartbeat(
            effective_heartbeat,
            interval_seconds=heartbeat_interval_seconds,
            name=f"vm-bg-heartbeat-{job_id}",
        ):
            if self._config.dry_run_local or self._agent._transport is not None:
                if self._command_runner is not subprocess.run and self._popen_factory is subprocess.Popen:
                    t0 = time.monotonic()
                    proc = self._command_runner(
                        ["/bin/bash", "-lc", command],
                        cwd=str(job_work),
                        env=self._local_exec_env(),
                        capture_output=True,
                        text=True,
                        check=False,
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
                        env=self._local_exec_env(),
                        popen_factory=self._popen_factory,
                        max_wall_seconds=self._config.bg_job_max_wall_seconds,
                    )
            else:
                if self._frozen:
                    self.thaw()
                bg_max_wall = float(self._config.bg_job_max_wall_seconds)
                socket_timeout: float | None = (
                    None if bg_max_wall <= 0.0 else max(2400.0, bg_max_wall + 600.0)
                )
                resp = self._agent.request(
                    {
                        "op": "submit_background_job",
                        "job_id": job_id,
                        "command": command,
                        "snapshot_files": copied_rel_paths,
                        "sim_now_iso": sim_now_iso,
                        "max_wall_seconds": bg_max_wall,
                    },
                    timeout_seconds=socket_timeout,
                )
                wall_s = float(resp.get("wall_seconds", 1.0))
                cpu_s = float(resp.get("cpu_seconds", wall_s))
                exit_code = int(resp.get("exit_code", 0))
                stdout_str = str(resp.get("stdout", ""))
                stderr_str = str(resp.get("stderr", ""))
                timed_out_wall = bool(resp.get("timed_out_wall", False))
                output_files = resp.get("output_files")
                if isinstance(output_files, Mapping):
                    for rel_posix, content in output_files.items():
                        dst_w = (job_work / str(rel_posix)).resolve()
                        if job_work in dst_w.parents:
                            dst_w.parent.mkdir(parents=True, exist_ok=True)
                            dst_w.write_text(str(content), encoding="utf-8")
                elif isinstance(resp.get("output_paths"), Sequence) and not isinstance(resp.get("output_paths"), (str, bytes)):
                    for rel_posix in resp["output_paths"]:
                        rel_s = str(rel_posix)
                        try:
                            fresp = self._agent.sync_file(op="read_file", rel_path=rel_s, allow_binary=True)
                        except (OSError, RuntimeError):
                            continue
                        dst_w = (job_work / rel_s).resolve()
                        if job_work in dst_w.parents:
                            self._write_guest_sync_response(dst_w, fresp)

        post_manifest = _snapshot_tree_manifest(job_work)
        changed_rel_paths: list[str] = []
        for rel_posix, meta in sorted(post_manifest.items()):
            if pre_manifest.get(rel_posix) != meta:
                changed_rel_paths.append(rel_posix)
                out_dst = job_outputs / rel_posix
                out_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(job_work / rel_posix, out_dst)

        duration_s = max(1.0, wall_s, cpu_s)
        ready_at_iso = (datetime.fromisoformat(sim_now_iso) + timedelta(seconds=duration_s)).isoformat()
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

    def release_due_jobs(self, sim_now_iso: str) -> list[str]:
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
                    if not self._config.dry_run_local:
                        if self._frozen:
                            self._pending_job_sync_files.append((rel_posix, ready_ns))
                        else:
                            self._agent.sync_file(
                                op="write_file",
                                rel_path=rel_posix,
                                content=dst.read_text(encoding="utf-8", errors="replace"),
                                sim_ns=ready_ns,
                            )
            record["released"] = True
            released_ids.append(job_id)
        return released_ids

    def _resolve_path(self, path: str) -> Path:
        raw = str(path)
        for prefix in ("/home/scientist/work", "/workspace"):
            if raw.startswith(f"{prefix}/"):
                rel = raw[len(prefix) + 1 :]
                break
            if raw == prefix:
                rel = "."
                break
        else:
            if Path(raw).is_absolute():
                raise ValueError(f"path escapes workstation root: {path}")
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
        need_remote_read = (
            not self._config.dry_run_local
            and self._started
            and not self._frozen
            and (
                not resolved.is_file()
                or (
                    self._agent._transport is None
                    and self._synced_exec_counter != self._exec_counter
                )
            )
        )
        if need_remote_read:
            rel_posix = resolved.relative_to(self._workspace_dir).as_posix()
            try:
                resp = self._agent.sync_file(op="read_file", rel_path=rel_posix)
            except (OSError, RuntimeError):
                resp = {}
            content = resp.get("content")
            if isinstance(content, str):
                if not self._is_protected_lab_order(resolved):
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    resolved.write_text(content, encoding="utf-8")
                    if self._sim_ns > 0:
                        os.utime(resolved, ns=(self._sim_ns, self._sim_ns))
                return content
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
        if not self._config.dry_run_local and self._started:
            rel_posix = resolved.relative_to(self._workspace_dir).as_posix()
            if self._frozen:
                self._pending_file_sync_ops.append(("write_file", rel_posix, stamp_ns))
            else:
                self._agent.sync_file(op="write_file", rel_path=rel_posix, content=content, sim_ns=stamp_ns)

    def write_binary_file(self, path: str, data: bytes, *, sim_ns: int | None = None) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot overwrite protected order file: {self._lab_order_filename}")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        raw = bytes(data)
        resolved.write_bytes(raw)
        stamp_ns = sim_ns if sim_ns is not None else self._sim_ns
        if stamp_ns > 0:
            os.utime(resolved, ns=(stamp_ns, stamp_ns))
        if not self._config.dry_run_local and self._started:
            rel_posix = resolved.relative_to(self._workspace_dir).as_posix()
            if self._frozen:
                self._pending_file_sync_ops.append(("write_binary_file", rel_posix, stamp_ns))
            else:
                self._agent.sync_file(
                    op="write_file",
                    rel_path=rel_posix,
                    content_b64=base64.b64encode(raw).decode("ascii"),
                    sim_ns=stamp_ns,
                )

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
        if not self._config.dry_run_local and self._started:
            rel_posix = resolved.relative_to(self._workspace_dir).as_posix()
            if self._frozen:
                self._pending_file_sync_ops.append(("write_file", rel_posix, stamp_ns))
            else:
                self._agent.sync_file(op="write_file", rel_path=rel_posix, content=updated, sim_ns=stamp_ns)

    def delete_file(self, path: str) -> None:
        resolved = self._resolve_path(path)
        if self._is_protected_lab_order(resolved):
            raise PermissionError(f"cannot delete protected order file: {self._lab_order_filename}")
        if not resolved.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        resolved.unlink()
        if not self._config.dry_run_local and self._started:
            rel_posix = resolved.relative_to(self._workspace_dir).as_posix()
            if self._frozen:
                self._pending_file_sync_ops.append(("delete_file", rel_posix, None))
            else:
                self._agent.sync_file(op="delete_file", rel_path=rel_posix)

    def list_files(self, root: str = ".") -> tuple[str, ...]:
        if (
            not self._config.dry_run_local
            and self._started
            and not self._frozen
            and self._agent._transport is None
            and self._synced_exec_counter != self._exec_counter
        ):
            self._sync_guest_workspace_files()
        base = self._resolve_path(root)
        if not base.exists():
            return ()
        if base.is_file():
            return (base.relative_to(self._workspace_dir).as_posix(),)
        return tuple(
            sorted(
                p.relative_to(self._workspace_dir).as_posix()
                for p in base.rglob("*")
                if p.is_file()
            )
        )

    def restamp_mtimes(self, sim_ns: int) -> None:
        if sim_ns <= 0 or not self._workspace_dir.exists():
            return
        roots: list[Path] = [self._workspace_dir]
        if (
            self._notepad_dir.exists()
            and self._notepad_dir != self._workspace_dir
            and self._workspace_dir not in self._notepad_dir.parents
        ):
            roots.append(self._notepad_dir)
        for root_dir in roots:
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
        if not self._config.dry_run_local and self._started:
            if self._frozen:
                self._pending_restamp = True
            else:
                self._agent.restamp_mtimes(sim_ns)

    def snapshot(self, dest_dir: Path) -> Mapping[str, Any]:
        if not self._started:
            raise RuntimeError("VM workstation has not been started")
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

        self._snapshot_counter += 1
        vm_tag = f"ws_snap_{self._snapshot_counter:04d}"
        overlay_snap: str | None = None
        if not self._config.dry_run_local:
            was_frozen = self._frozen
            if not was_frozen:
                self.freeze()
            prev_tag = self._last_vm_snapshot_tag
            self._qmp.savevm(vm_tag)
            if prev_tag and prev_tag != vm_tag:
                try:
                    self._qmp.delvm(prev_tag)
                except (OSError, RuntimeError):
                    pass
            self._last_vm_snapshot_tag = vm_tag
            if self._overlay_path.is_file():
                dst_overlay = dest_dir / "overlay.qcow2"
                shutil.copy2(self._overlay_path, dst_overlay)
                overlay_snap = dst_overlay.name
            if not was_frozen:
                self.thaw()

        cfg_dict = asdict(self._config)
        if cfg_dict.get("base_image_path") is not None:
            cfg_dict["base_image_path"] = str(cfg_dict["base_image_path"])
        if cfg_dict.get("kernel_path") is not None:
            cfg_dict["kernel_path"] = str(cfg_dict["kernel_path"])
        if cfg_dict.get("initrd_path") is not None:
            cfg_dict["initrd_path"] = str(cfg_dict["initrd_path"])

        return {
            "backend_kind": self.backend_kind,
            "sim_now_iso": self._sim_now_iso,
            "boot_iso": self._boot_iso,
            "sim_ns": self._sim_ns,
            "uptime_seconds": self._uptime_seconds,
            "shift_remaining_seconds": self._shift_remaining_seconds,
            "lab_order_filename": self._lab_order_filename,
            "frozen": self._frozen,
            "exec_counter": self._exec_counter,
            "last_sleep_charged_seconds": self._last_sleep_charged_seconds,
            "snapshot_counter": self._snapshot_counter,
            "vm_snapshot_tag": vm_tag,
            "overlay_qcow2": overlay_snap,
            "pending_jobs": {k: dict(v) for k, v in self._pending_jobs.items()},
            "pending_job_sync_files": [list(item) for item in self._pending_job_sync_files],
            "pending_file_sync_ops": [list(item) for item in self._pending_file_sync_ops],
            "config": cfg_dict,
        }

    def _stop_vm_processes(self) -> None:
        try:
            if self._qmp.connected:
                self._qmp.quit()
        except (OSError, RuntimeError):
            pass
        self._qmp.close()
        self._agent.close()
        if self._qemu_proc is not None:
            try:
                if self._qemu_proc.poll() is None:
                    try:
                        self._qemu_proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._qemu_proc.terminate()
                        try:
                            self._qemu_proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            self._qemu_proc.kill()
                            self._qemu_proc.wait(timeout=2.0)
            finally:
                if self._qemu_proc.stderr is not None:
                    try:
                        self._qemu_proc.stderr.close()
                    except OSError:
                        pass
                self._qemu_proc = None

    def restore(self, snapshot_dir: Path, metadata: Mapping[str, Any]) -> None:
        snapshot_dir = Path(snapshot_dir).resolve()
        ws_snap = snapshot_dir / "workspace"
        clk_snap = snapshot_dir / "clock"
        jobs_snap = snapshot_dir / "jobs_staging"

        if not self._config.dry_run_local:
            # Stop any active QEMU instance before touching overlay.qcow2 or sockets.
            self._stop_vm_processes()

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
        self._synced_exec_counter = self._exec_counter
        self._last_sleep_charged_seconds = float(metadata.get("last_sleep_charged_seconds", 0.0))
        self._snapshot_counter = int(metadata.get("snapshot_counter", 0))
        restored_tag = str(metadata.get("vm_snapshot_tag", "")).strip()
        self._last_vm_snapshot_tag = restored_tag or None
        self._pending_jobs = {k: dict(v) for k, v in dict(metadata.get("pending_jobs", {})).items()}
        self._pending_clock_sync = False
        self._pending_restamp = False
        self._pending_job_sync_files.clear()
        self._pending_file_sync_ops.clear()

        if not self._config.dry_run_local:
            vm_tag_raw = str(metadata.get("vm_snapshot_tag", "")).strip()
            vm_tag = validate_safe_snapshot_tag(vm_tag_raw) if vm_tag_raw else ""
            overlay_snap = metadata.get("overlay_qcow2")
            if overlay_snap:
                raw_overlay = Path(str(overlay_snap))
                overlay_path = (
                    (snapshot_dir / raw_overlay).resolve()
                    if not raw_overlay.is_absolute()
                    else raw_overlay.resolve()
                )
                if not overlay_path.is_relative_to(snapshot_dir):
                    raise ValueError("snapshot overlay_qcow2 escapes snapshot directory")
                if overlay_path.is_file():
                    shutil.copy2(overlay_path, self._overlay_path)
            if self._qmp._transport is None:
                for sock_path in (self._qmp_socket_path, self._agent_socket_path):
                    if sock_path.exists():
                        sock_path.unlink(missing_ok=True)
                qemu_cmd = self.build_qemu_command(sim_now_iso=self._sim_now_iso)
                if vm_tag:
                    qemu_cmd.append("-S")
                self._qemu_proc = self._popen_factory(
                    qemu_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            self._qmp.connect(qemu_proc=self._qemu_proc)
            self._agent.connect()
            if vm_tag:
                self._qmp.loadvm(vm_tag)
                self._qmp.cont()
            self._agent.wait_ready(timeout_seconds=30.0, qemu_proc=self._qemu_proc)
            epoch_sec, epoch_nsec, boot_epoch = self._write_masked_proc_mirrors(
                self._sim_now_iso, self._uptime_seconds
            )
            self._agent.set_clock(
                epoch_sec=epoch_sec,
                epoch_nsec=epoch_nsec,
                uptime_seconds=self._uptime_seconds,
                btime=boot_epoch,
                shift_remaining_seconds=self._shift_remaining_seconds,
                timezone=self._config.timezone,
                equipment_endpoint=self.guest_lab_http_endpoint,
            )
            saved_job_syncs: list[tuple[str, int]] = [
                (str(item[0]), int(item[1]))
                for item in metadata.get("pending_job_sync_files", ())
                if isinstance(item, Sequence) and len(item) >= 2
            ]
            saved_file_ops: list[tuple[str, str, int | None]] = [
                (str(item[0]), str(item[1]), int(item[2]) if item[2] is not None else None)
                for item in metadata.get("pending_file_sync_ops", ())
                if isinstance(item, Sequence) and len(item) >= 3
            ]
            if saved_job_syncs or saved_file_ops:
                self._flush_pending_guest_syncs(saved_job_syncs, saved_file_ops)

        self._started = True
        self._frozen = False
        self.restamp_mtimes(self._sim_ns)
        if metadata.get("frozen"):
            self.freeze()

    def stop(self) -> None:
        if not self._config.dry_run_local and (
            self._started or self._qemu_proc is not None or self._qmp.connected
        ):
            self._stop_vm_processes()
        self._started = False
        self._frozen = False
        if self._vsock_finalizer is not None:
            self._vsock_finalizer.detach()
            self._vsock_finalizer = None
        if self._allocated_vsock_cid is not None:
            release_vsock_cid(self._allocated_vsock_cid)
            self._allocated_vsock_cid = None
        if self._sock_tmp_dir_finalizer is not None:
            self._sock_tmp_dir_finalizer.detach()
            self._sock_tmp_dir_finalizer = None
        if self._sock_tmp_dir is not None:
            self._sock_tmp_dir.cleanup()
            self._sock_tmp_dir = None
        if self._tmp_dir is not None and self._owns_work_dir:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
        cleanup_stale_vm_socket_dirs()


VMWorkstationBackend = QEMUWorkstationBackend
