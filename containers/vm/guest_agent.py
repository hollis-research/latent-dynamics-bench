#!/usr/bin/env python3
"""In-guest virtio-serial clock, filesystem, and execution agent for the VM workstation.

Designed to run as PID 1 (or a root daemon) inside an isolated Linux VM booted
with a virtio-serial port named ``org.workstation.agent``. Because the guest
kernel owns ``CLOCK_REALTIME`` directly, ``clock_settime`` sets both wall-clock
syscalls and ext4 filesystem timestamps natively without any userspace time shim.
"""

from __future__ import annotations

import base64
from collections import deque
import ctypes
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import queue
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from typing import Any
import zlib


AGENT_PORT_NAME = "org.workstation.agent"
WORKSPACE_ROOT = Path("/workspace")
CLOCK_DIR = Path("/run/clock")
SLEEP_CHARGED_PATH = CLOCK_DIR / "sleep_charged"
SHIFT_REMAINING_PATH = CLOCK_DIR / "shift_remaining"
PROC_UPTIME_MASK = CLOCK_DIR / "proc_uptime"
PROC_STAT_MASK = CLOCK_DIR / "proc_stat"
PROC_CMDLINE_MASK = CLOCK_DIR / "proc_cmdline"
PROC_DRIVER_RTC_MASK = CLOCK_DIR / "proc_driver_rtc"
BG_JOBS_ROOT = Path("/var/spool/aldervale/jobs")

SCIENTIST_UID = 65534
SCIENTIST_GID = 65534

CLOCK_REALTIME = 0
SOURCE_DATE_EPOCH = 1767225600
MAX_INLINE_SYNC_FILE_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_CRC_BYTES = 1024 * 1024
MAX_EXEC_OUTPUT_BYTES = 32 * 1024 * 1024

# Linux ioctl constants for RTC, immutable file flags, and minimal NIC bringup.
RTC_SET_TIME = 0x4024700A
FS_IOC_GETFLAGS = 0x80086601
FS_IOC_SETFLAGS = 0x40086602
FS_IMMUTABLE_FL = 0x00000010

# Linux ioctl constants for minimal loopback + SLIRP NIC bringup (no iproute2 needed).
SIOCSIFFLAGS = 0x8914
SIOCGIFFLAGS = 0x8913
SIOCSIFADDR = 0x8916
SIOCSIFNETMASK = 0x891C
SIOCADDRT = 0x890B
IFF_UP = 0x1
IFF_RUNNING = 0x40
RTF_UP = 0x0001
RTF_GATEWAY = 0x0002

# Linux mount constants
MS_BIND = 4096
MS_RDONLY = 1


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.clock_settime.argtypes = [ctypes.c_int, ctypes.POINTER(_Timespec)]
_LIBC.clock_settime.restype = ctypes.c_int
_LIBC.mount.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_ulong,
    ctypes.c_char_p,
]
_LIBC.mount.restype = ctypes.c_int


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"[vm-agent] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _mount(source: str, target: str, fstype: str, flags: int = 0, data: str | None = None) -> bool:
    if not (flags & MS_BIND) and not Path(target).exists():
        Path(target).mkdir(parents=True, exist_ok=True)
    rc = _LIBC.mount(
        source.encode("utf-8"),
        target.encode("utf-8"),
        fstype.encode("utf-8") if fstype else b"",
        flags,
        data.encode("utf-8") if data is not None else None,
    )
    if rc != 0:
        err = ctypes.get_errno()
        if err == errno.EBUSY:
            return True
        _log(f"mount({source!r}, {target!r}, {fstype!r}) failed: {os.strerror(err)}")
        return False
    return True


def _set_realtime_clock(epoch_sec: int, epoch_nsec: int) -> None:
    ts = _Timespec(int(epoch_sec), int(epoch_nsec))
    rc = _LIBC.clock_settime(CLOCK_REALTIME, ctypes.byref(ts))
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"clock_settime failed: {os.strerror(err)}")


def _set_hardware_rtc(epoch_sec: int) -> bool:
    """Update /dev/rtc0 via RTC_SET_TIME ioctl so /proc/driver/rtc matches CLOCK_REALTIME."""
    rtc_dev = Path("/dev/rtc0")
    if not rtc_dev.exists():
        return False
    tm = time.gmtime(int(epoch_sec))
    payload = struct.pack(
        "9i",
        tm.tm_sec,
        tm.tm_min,
        tm.tm_hour,
        tm.tm_mday,
        tm.tm_mon - 1,
        tm.tm_year - 1900,
        (tm.tm_wday + 1) % 7,
        tm.tm_yday - 1,
        0,
    )
    try:
        fd = os.open(str(rtc_dev), os.O_RDWR)
        try:
            fcntl.ioctl(fd, RTC_SET_TIME, payload)
            return True
        finally:
            os.close(fd)
    except OSError:
        return False


def _format_synthetic_proc_driver_rtc(epoch_sec: int) -> str:
    tm = time.gmtime(int(epoch_sec))
    return (
        f"rtc_time\t: {tm.tm_hour:02d}:{tm.tm_min:02d}:{tm.tm_sec:02d}\n"
        f"rtc_date\t: {tm.tm_year:04d}-{tm.tm_mon:02d}-{tm.tm_mday:02d}\n"
        "alrm_time\t: 00:00:00\n"
        "alrm_date\t: 1970-01-01\n"
        "alarm_IRQ\t: no\n"
        "alrm_pending\t: no\n"
        "update IRQ enabled\t: no\n"
        "periodic IRQ enabled\t: no\n"
        "periodic IRQ frequency\t: 1\n"
        "max user IRQ frequency\t: 64\n"
        "24hr\t\t: yes\n"
    )


def _apply_timezone(tz: str) -> None:
    """Sync /etc/localtime and /etc/timezone so tools work consistently even with TZ unset."""
    tz_clean = tz.strip()
    if not tz_clean or tz_clean.startswith("/") or ".." in tz_clean.split("/"):
        return
    zone_root = Path("/usr/share/zoneinfo").resolve()
    zone_file = (zone_root / tz_clean).resolve()
    if zone_root not in zone_file.parents or not zone_file.is_file():
        return
    try:
        tmp_link = Path("/etc/.localtime.tmp")
        tmp_link.unlink(missing_ok=True)
        os.symlink(str(zone_file), str(tmp_link))
        try:
            os.utime(tmp_link, (SOURCE_DATE_EPOCH, SOURCE_DATE_EPOCH), follow_symlinks=False)
        except OSError:
            pass
        os.replace(str(tmp_link), "/etc/localtime")
    except OSError:
        pass
    try:
        _write_inplace(Path("/etc/timezone"), f"{tz_clean}\n", mode=0o644)
        os.utime("/etc/timezone", (SOURCE_DATE_EPOCH, SOURCE_DATE_EPOCH))
    except OSError:
        pass
    try:
        os.utime("/etc", (SOURCE_DATE_EPOCH, SOURCE_DATE_EPOCH))
    except OSError:
        pass


def _set_immutable_flag(path: Path, enable: bool) -> bool:
    """Toggle ext4 FS_IMMUTABLE_FL on ``path`` (returns True if changed/succeeded)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        buf = bytearray(8)
        fcntl.ioctl(fd, FS_IOC_GETFLAGS, buf, True)
        flags = struct.unpack_from("I", buf, 0)[0]
        new_flags = (flags | FS_IMMUTABLE_FL) if enable else (flags & ~FS_IMMUTABLE_FL)
        if new_flags != flags:
            struct.pack_into("I", buf, 0, new_flags)
            fcntl.ioctl(fd, FS_IOC_SETFLAGS, buf, True)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _utime_with_immutable_preserve(path: Path, ns: tuple[int, int]) -> None:
    try:
        os.utime(path, ns=ns, follow_symlinks=False)
        return
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES):
            return
    if _set_immutable_flag(path, False):
        try:
            os.utime(path, ns=ns, follow_symlinks=False)
        except OSError:
            pass
        finally:
            _set_immutable_flag(path, True)


def _write_inplace(path: Path, text: str, mode: int = 0o644) -> None:
    """Update a file in-place without replacing its inode (required for bind mounts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _format_synthetic_proc_stat(boot_epoch: int, uptime_seconds: float, n_cpus: int) -> str:
    ticks = max(0, int(round(uptime_seconds * 100.0)))
    user_ticks = ticks // 10
    sys_ticks = ticks // 20
    idle_ticks = max(0, ticks - user_ticks - sys_ticks)
    lines = [f"cpu  {user_ticks} 0 {sys_ticks} {idle_ticks} 0 0 0 0 0 0"]
    for idx in range(max(1, n_cpus)):
        lines.append(f"cpu{idx} {user_ticks} 0 {sys_ticks} {idle_ticks} 0 0 0 0 0 0")
    lines.extend(
        [
            "intr 0",
            "ctxt 0",
            f"btime {max(0, int(boot_epoch))}",
            "processes 1",
            "procs_running 1",
            "procs_blocked 0",
        ]
    )
    return "\n".join(lines) + "\n"


def _configure_iface(ifname: str, ip_addr: str, netmask: str, gateway: str | None = None) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        name_bytes = ifname.encode("ascii")[:15]
        # Set IPv4 address
        addr_pack = struct.pack("16sH2s4s8s", name_bytes, socket.AF_INET, b"\x00\x00", socket.inet_aton(ip_addr), b"\x00" * 8)
        fcntl.ioctl(sock.fileno(), SIOCSIFADDR, addr_pack)
        # Set netmask
        mask_pack = struct.pack("16sH2s4s8s", name_bytes, socket.AF_INET, b"\x00\x00", socket.inet_aton(netmask), b"\x00" * 8)
        fcntl.ioctl(sock.fileno(), SIOCSIFNETMASK, mask_pack)
        # Bring interface UP
        ifreq = struct.pack("16sH14s", name_bytes, 0, b"\x00" * 14)
        res = fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifreq)
        flags = struct.unpack("16sH14s", res)[1]
        flags |= IFF_UP | IFF_RUNNING
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sH14s", name_bytes, flags, b"\x00" * 14))
        # Optional default route (aarch64/x86_64 64-bit struct rtentry)
        if gateway:
            sockaddr_zero = struct.pack("H2s4s8s", socket.AF_INET, b"\x00\x00", socket.inet_aton("0.0.0.0"), b"\x00" * 8)
            sockaddr_gw = struct.pack("H2s4s8s", socket.AF_INET, b"\x00\x00", socket.inet_aton(gateway), b"\x00" * 8)
            # struct rtentry on 64-bit Linux:
            # unsigned long rt_pad1 (8)
            # struct sockaddr rt_dst (16)
            # struct sockaddr rt_gateway (16)
            # struct sockaddr rt_genmask (16)
            # unsigned short rt_flags (2)
            # short rt_pad2 (2)
            # unsigned long rt_pad3 (8, aligned to 8 -> 4 bytes padding before)
            # unsigned char rt_tos (1), rt_class (1), short rt_pad4[3] (6)
            # short rt_metric (2)
            # char *rt_dev (8, aligned to 8 -> 6 bytes padding before)
            # unsigned long rt_mtu (8), rt_window (8)
            # unsigned short rt_irtt (2) + 6 bytes tail pad
            rtentry = struct.pack(
                "Q16s16s16sHH4xQBB6sh6xQQQ8s",
                0,
                sockaddr_zero,
                sockaddr_gw,
                sockaddr_zero,
                RTF_UP | RTF_GATEWAY,
                0,
                0,
                0,
                0,
                b"\x00" * 6,
                0,
                0,
                0,
                0,
                b"\x00" * 8,
            )
            try:
                fcntl.ioctl(sock.fileno(), SIOCADDRT, rtentry)
            except OSError as exc:
                if exc.errno != errno.EEXIST:
                    _log(f"default route setup on {ifname} skipped: {exc}")
        return True
    except OSError as exc:
        _log(f"network setup failed for {ifname}: {exc}")
        return False
    finally:
        sock.close()


def _setup_network() -> None:
    _configure_iface("lo", "127.0.0.1", "255.0.0.0")
    net_dir = Path("/sys/class/net")
    if not net_dir.is_dir():
        return
    # Prefer real PCI/virtio NICs (entries with a `device` symlink, skipping virtual bond0/dummy0/sit0).
    candidates = [
        entry.name
        for entry in sorted(net_dir.iterdir())
        if entry.name != "lo" and (entry / "device").exists()
    ]
    if not candidates and (net_dir / "eth0").exists():
        candidates = ["eth0"]
    for name in candidates:
        if _configure_iface(name, "10.0.2.15", "255.255.255.0", gateway="10.0.2.2"):
            break


def _parse_cmdline() -> dict[str, str]:
    result: dict[str, str] = {}
    cmdline_path = Path("/proc/cmdline")
    if not cmdline_path.is_file():
        return result
    try:
        tokens = cmdline_path.read_text(encoding="utf-8", errors="replace").strip().split()
    except OSError:
        return result
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            result[k] = v
    return result


def _reap_orphans() -> None:
    if os.getpid() != 1:
        return
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid <= 0:
                break
        except ChildProcessError:
            break
        except OSError:
            break


def _mask_proc_cmdline() -> None:
    cmdline_path = Path("/proc/cmdline")
    if not cmdline_path.is_file():
        return
    try:
        raw_tokens = cmdline_path.read_text(encoding="utf-8", errors="replace").strip().split()
    except OSError:
        return
    filtered = [
        tok
        for tok in raw_tokens
        if not tok.startswith(("init=", "clock_init=", "tz=", "equipment_endpoint="))
    ]
    sanitized = (" ".join(filtered) if filtered else "quiet") + "\n"
    _write_inplace(PROC_CMDLINE_MASK, sanitized, mode=0o444)
    _mount(str(PROC_CMDLINE_MASK), "/proc/cmdline", "", MS_BIND)


def _harden_guest_kernel() -> None:
    for sysctl_path, val in (
        ("/proc/sys/kernel/dmesg_restrict", "1\n"),
        ("/proc/sys/kernel/kptr_restrict", "2\n"),
        ("/proc/sys/kernel/hostname", "workstation\n"),
    ):
        try:
            Path(sysctl_path).write_text(val, encoding="utf-8")
        except OSError:
            pass
    for priv_bin in ("/usr/local/sbin/guest_agent.py", "/usr/local/sbin/vm-init"):
        try:
            if Path(priv_bin).exists():
                os.chown(priv_bin, 0, 0)
                os.chmod(priv_bin, 0o700)
        except OSError:
            pass
    for pattern in ("vport*", "rtc*"):
        for dev_p in Path("/dev").glob(pattern):
            try:
                os.chown(dev_p, 0, 0)
                os.chmod(dev_p, 0o600)
            except OSError:
                pass


class _BoundedOutputBuffer:
    """Capture up to ``max_bytes`` of UTF-8 text keeping head and tail on overflow."""

    def __init__(self, max_bytes: int = MAX_EXEC_OUTPUT_BYTES) -> None:
        self.max_bytes = max(2, int(max_bytes))
        self.head_limit = self.max_bytes // 2
        self.tail_limit = self.max_bytes - self.head_limit
        self._head_chunks: list[str] = []
        self._head_bytes = 0
        self._tail_chunks: deque[tuple[str, int]] = deque()
        self._tail_bytes = 0
        self.total_bytes = 0
        self.truncated = False

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        chunk_bytes = len(chunk.encode("utf-8", errors="replace"))
        self.total_bytes += chunk_bytes

        if not self.truncated and self._head_bytes < self.head_limit:
            avail = self.head_limit - self._head_bytes
            if chunk_bytes <= avail:
                self._head_chunks.append(chunk)
                self._head_bytes += chunk_bytes
                return
            # Split across head boundary by character proportion so head stays bounded.
            split_idx = min(len(chunk), max(0, avail))
            while split_idx > 0 and len(chunk[:split_idx].encode("utf-8", errors="replace")) > avail:
                split_idx = max(0, split_idx - max(1, (len(chunk[:split_idx].encode("utf-8", errors="replace")) - avail) // 4 + 1))
            head_part = chunk[:split_idx]
            tail_part = chunk[split_idx:]
            if head_part:
                hb = len(head_part.encode("utf-8", errors="replace"))
                self._head_chunks.append(head_part)
                self._head_bytes += hb
            chunk = tail_part
            chunk_bytes = len(chunk.encode("utf-8", errors="replace"))
            if not chunk:
                return

        self._tail_chunks.append((chunk, chunk_bytes))
        self._tail_bytes += chunk_bytes
        if self._head_bytes + self._tail_bytes > self.max_bytes:
            self.truncated = True
            while self._tail_chunks and self._tail_bytes > self.tail_limit:
                old_text, old_bytes = self._tail_chunks[0]
                if self._tail_bytes - old_bytes >= self.tail_limit or len(self._tail_chunks) > 1:
                    self._tail_chunks.popleft()
                    self._tail_bytes -= old_bytes
                else:
                    # Single oversized chunk in tail: trim prefix to fit tail_limit.
                    keep_chars = min(len(old_text), self.tail_limit)
                    trimmed = old_text[-keep_chars:] if keep_chars > 0 else ""
                    while trimmed and len(trimmed.encode("utf-8", errors="replace")) > self.tail_limit:
                        trimmed = trimmed[max(1, len(trimmed) // 4) :]
                    tb = len(trimmed.encode("utf-8", errors="replace"))
                    self._tail_chunks[0] = (trimmed, tb)
                    self._tail_bytes = tb
                    break

    def render(self) -> str:
        head = "".join(self._head_chunks)
        tail = "".join(text for text, _ in self._tail_chunks)
        if not self.truncated:
            return head + tail
        omitted = max(0, self.total_bytes - self._head_bytes - self._tail_bytes)
        notice = (
            f"\n... [output truncated to 32 MiB head+tail; "
            f"{omitted} bytes omitted out of {self.total_bytes} bytes] ...\n"
        )
        return head + notice + tail


def _bootstrap_pid1() -> dict[str, str]:
    if os.getpid() == 1:
        if not _mount("proc", "/proc", "proc", 0, "hidepid=2"):
            _mount("proc", "/proc", "proc")
        _mount("sysfs", "/sys", "sysfs")
        _mount("devtmpfs", "/dev", "devtmpfs")
        _mount("devpts", "/dev/pts", "devpts")

    cmdline = _parse_cmdline()
    clock_init_sec: int | None = None
    clock_init = cmdline.get("clock_init")
    if clock_init:
        try:
            clock_init_sec = int(clock_init)
            _set_realtime_clock(clock_init_sec, 0)
        except (ValueError, OSError) as exc:
            _log(f"initial clock_settime({clock_init}) failed: {exc}")

    if os.getpid() == 1:
        if not os.path.ismount("/dev/shm"):
            _mount("tmpfs", "/dev/shm", "tmpfs", 0, "mode=1777,size=512m")
        try:
            os.chmod("/dev/shm", 0o1777)
        except OSError:
            pass
        _mount("tmpfs", "/run", "tmpfs", 0, "mode=0755,size=64m")
        _mount("tmpfs", "/tmp", "tmpfs", 0, "mode=1777,size=512m")
        try:
            os.chmod("/tmp", 0o1777)
        except OSError:
            pass

    tz_init = cmdline.get("tz")
    if tz_init:
        _apply_timezone(tz_init)

    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    (WORKSPACE_ROOT / "notepad").mkdir(parents=True, exist_ok=True)
    CLOCK_DIR.mkdir(parents=True, exist_ok=True)
    BG_JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(BG_JOBS_ROOT.parent, 0, 0)
        os.chmod(BG_JOBS_ROOT.parent, 0o755)
        os.chown(BG_JOBS_ROOT, 0, 0)
        os.chmod(BG_JOBS_ROOT, 0o711)
        os.chown(WORKSPACE_ROOT, SCIENTIST_UID, SCIENTIST_GID)
        os.chown(WORKSPACE_ROOT / "notepad", SCIENTIST_UID, SCIENTIST_GID)
    except OSError:
        pass
    if clock_init_sec is not None and clock_init_sec > 0:
        init_ns = clock_init_sec * 1_000_000_000
        for stamp_path in (
            Path("/tmp"),
            Path("/run"),
            Path("/dev/shm"),
            Path("/home/scientist"),
            WORKSPACE_ROOT,
            WORKSPACE_ROOT / "notepad",
            WORKSPACE_ROOT.parent,
        ):
            if stamp_path.exists():
                _utime_with_immutable_preserve(stamp_path, (init_ns, init_ns))
    _write_inplace(SLEEP_CHARGED_PATH, "", mode=0o666)
    _mask_proc_cmdline()
    _harden_guest_kernel()
    _setup_network()
    return cmdline


def _find_virtio_port(timeout_seconds: float = 15.0) -> Path:
    deadline = time.monotonic() + timeout_seconds
    while True:
        named = Path("/dev/virtio-ports") / AGENT_PORT_NAME
        if named.exists():
            return named
        sys_dir = Path("/sys/class/virtio-ports")
        if sys_dir.is_dir():
            for port_dir in sorted(sys_dir.iterdir()):
                name_file = port_dir / "name"
                try:
                    if name_file.is_file() and name_file.read_text(encoding="utf-8").strip() == AGENT_PORT_NAME:
                        dev_path = Path("/dev") / port_dir.name
                        if dev_path.exists():
                            return dev_path
                except OSError:
                    continue
        fallback = Path("/dev/vport0p1")
        if fallback.exists():
            return fallback
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"virtio-serial port {AGENT_PORT_NAME!r} not found")
        time.sleep(0.05)


def _sample_linux_pgid_cpu_seconds(root_pid: int, pgid: int) -> float:
    """Sum utime+stime (seconds) for all Linux tasks in ``pgid`` or descended from ``root_pid``."""
    clk_tck = float(os.sysconf("SC_CLK_TCK"))
    children_map: dict[int, list[int]] = {}
    pgid_map: dict[int, int] = {}
    ticks_map: dict[int, int] = {}

    try:
        proc_entries = os.listdir("/proc")
    except OSError:
        return 0.0

    for entry in proc_entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen < 0:
            continue
        fields = raw[rparen + 2 :].split()
        if len(fields) < 15:
            continue
        try:
            ppid = int(fields[1])
            pgrp = int(fields[2])
            utime = int(fields[11])
            stime = int(fields[12])
        except ValueError:
            continue
        children_map.setdefault(ppid, []).append(pid)
        pgid_map[pid] = pgrp
        ticks_map[pid] = utime + stime

    target_pids: set[int] = {root_pid}
    for pid, pgrp in pgid_map.items():
        if pgrp == pgid:
            target_pids.add(pid)
    stack = list(target_pids)
    while stack:
        cur = stack.pop()
        for child in children_map.get(cur, ()):
            if child not in target_pids:
                target_pids.add(child)
                stack.append(child)

    total_ticks = sum(ticks_map.get(pid, 0) for pid in target_pids)
    return float(total_ticks) / clk_tck


def _read_regular_nofollow(path: Path, *, max_bytes: int) -> bytes | None:
    """Read a regular file without following symlinks (defense against guest->root symlink read)."""
    try:
        st = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    if st.st_size > max_bytes:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            return None
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)


def _workspace_manifest(root: Path) -> dict[str, tuple[int, int, int, int]]:
    manifest: dict[str, tuple[int, int, int, int]] = {}
    if not root.exists():
        return manifest
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not (cur_dir / d).is_symlink()]
        for fname in filenames:
            p = cur_dir / fname
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            crc = 0
            if st.st_size <= MAX_MANIFEST_CRC_BYTES:
                raw = _read_regular_nofollow(p, max_bytes=MAX_MANIFEST_CRC_BYTES)
                crc = zlib.crc32(raw) if raw is not None else 0
            rel = p.relative_to(root).as_posix()
            manifest[rel] = (st.st_mtime_ns, st.st_size, st.st_ino, crc)
    return manifest


class GuestAgent:
    def __init__(self, *, timezone: str = "America/New_York", equipment_endpoint: str | None = None) -> None:
        self._timezone = timezone
        self._equipment_endpoint = equipment_endpoint
        self._proc_uptime_mounted = False
        self._proc_stat_mounted = False
        self._proc_driver_rtc_mounted = False
        self._rtc_masked = False
        self._n_cpus = max(1, os.cpu_count() or 1)
        self._clock_base_ns: int | None = None
        self._mono_base_ns: int | None = None

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        raw = str(rel_path)
        if raw.startswith("/workspace/"):
            rel = raw[len("/workspace/") :]
        elif raw == "/workspace":
            rel = "."
        elif Path(raw).is_absolute():
            raise ValueError(f"path escapes workspace root: {rel_path}")
        else:
            rel = raw
        ws_real = WORKSPACE_ROOT.resolve()
        candidate = (ws_real / rel).resolve()
        if candidate != ws_real and ws_real not in candidate.parents:
            raise ValueError(f"path escapes workspace root: {rel_path}")
        return candidate

    def _exec_env(self) -> dict[str, str]:
        env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/home/scientist",
            "USER": "scientist",
            "LOGNAME": "scientist",
            "LANG": "C.UTF-8",
            "TERM": "dumb",
            "TZ": self._timezone,
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": "/opt/wheelhouse",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
        if self._equipment_endpoint:
            env["EQUIPMENT_ENDPOINT"] = self._equipment_endpoint
        return env

    def _handle_clock_settime(self, req: dict[str, Any]) -> dict[str, Any]:
        epoch_sec = int(req["epoch_sec"])
        epoch_nsec = int(req.get("epoch_nsec", 0))
        uptime_seconds = max(0.0, float(req.get("uptime_seconds", 0.0)))
        btime = int(req.get("btime", max(0, int(epoch_sec - uptime_seconds))))
        shift_remaining = max(0.0, float(req.get("shift_remaining_seconds", 14400.0)))
        tz = req.get("timezone")
        if isinstance(tz, str) and tz.strip():
            new_tz = tz.strip()
            if new_tz != self._timezone or not Path("/etc/localtime").exists():
                _apply_timezone(new_tz)
            self._timezone = new_tz
        eq_ep = req.get("equipment_endpoint")
        if isinstance(eq_ep, str) and eq_ep.strip():
            self._equipment_endpoint = eq_ep.strip()

        target_ns = epoch_sec * 1_000_000_000 + epoch_nsec
        preserve_elapsed = bool(req.get("preserve_elapsed", False))
        effective_sec = epoch_sec
        if (
            preserve_elapsed
            and self._clock_base_ns is not None
            and self._mono_base_ns is not None
            and target_ns == self._clock_base_ns
        ):
            elapsed_ns = max(0, time.monotonic_ns() - self._mono_base_ns)
            expected_ns = target_ns + elapsed_ns
            effective_sec = expected_ns // 1_000_000_000
            if abs(time.time_ns() - expected_ns) > 50_000_000:
                _set_realtime_clock(effective_sec, expected_ns % 1_000_000_000)
        else:
            _set_realtime_clock(epoch_sec, epoch_nsec)
            self._clock_base_ns = target_ns
            self._mono_base_ns = time.monotonic_ns()

        # Keep /proc/driver/rtc in sync with stepped CLOCK_REALTIME.
        if not self._proc_driver_rtc_mounted:
            rtc_updated = _set_hardware_rtc(effective_sec)
            if not rtc_updated and Path("/proc/driver/rtc").exists():
                _write_inplace(PROC_DRIVER_RTC_MASK, _format_synthetic_proc_driver_rtc(effective_sec), mode=0o444)
                self._proc_driver_rtc_mounted = _mount(str(PROC_DRIVER_RTC_MASK), "/proc/driver/rtc", "", MS_BIND)
        else:
            _write_inplace(PROC_DRIVER_RTC_MASK, _format_synthetic_proc_driver_rtc(effective_sec), mode=0o444)

        _write_inplace(SHIFT_REMAINING_PATH, f"{shift_remaining:.6f}\n", mode=0o644)
        if not SLEEP_CHARGED_PATH.exists():
            _write_inplace(SLEEP_CHARGED_PATH, "", mode=0o666)

        if req.get("mask_proc_uptime", True):
            uptime_text = f"{uptime_seconds:.2f} {uptime_seconds * 0.85:.2f}\n"
            _write_inplace(PROC_UPTIME_MASK, uptime_text, mode=0o644)
            if not self._proc_uptime_mounted and Path("/proc/uptime").exists():
                self._proc_uptime_mounted = _mount(str(PROC_UPTIME_MASK), "/proc/uptime", "", MS_BIND)

        if req.get("mask_proc_stat", True):
            stat_text = _format_synthetic_proc_stat(btime, uptime_seconds, n_cpus=self._n_cpus)
            _write_inplace(PROC_STAT_MASK, stat_text, mode=0o644)
            if not self._proc_stat_mounted and Path("/proc/stat").exists():
                self._proc_stat_mounted = _mount(str(PROC_STAT_MASK), "/proc/stat", "", MS_BIND)

        if not self._rtc_masked and Path("/sys/class/rtc").is_dir():
            self._rtc_masked = _mount("tmpfs", "/sys/class/rtc", "tmpfs", MS_RDONLY, "mode=0555")

        return {"ok": True, "epoch_sec": epoch_sec, "epoch_nsec": epoch_nsec}

    def _read_sleep_charged(self) -> float:
        total = 0.0
        if not SLEEP_CHARGED_PATH.exists():
            return total
        try:
            text = SLEEP_CHARGED_PATH.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return total
        for line in text.splitlines():
            try:
                val = float(line.strip())
            except ValueError:
                continue
            if math.isfinite(val) and val > 0.0:
                total += val
        return total

    def _handle_exec(self, req: dict[str, Any]) -> dict[str, Any]:
        command = str(req["command"])
        idle_timeout = max(0.05, float(req.get("idle_timeout_seconds", 60.0)))
        raw_max_wall = req.get("max_wall_seconds", 900.0)
        if raw_max_wall is None:
            max_wall: float | None = 900.0
        else:
            parsed_max_wall = float(raw_max_wall)
            max_wall = None if parsed_max_wall <= 0.0 else max(0.1, parsed_max_wall)

        _write_inplace(SLEEP_CHARGED_PATH, "", mode=0o666)
        pre_manifest = _workspace_manifest(WORKSPACE_ROOT)

        start_mono = time.monotonic()
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", command],
            cwd=str(WORKSPACE_ROOT),
            env=self._exec_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
            user=SCIENTIST_UID,
            group=SCIENTIST_GID,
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

        stdout_buf = _BoundedOutputBuffer(MAX_EXEC_OUTPUT_BYTES)
        stderr_buf = _BoundedOutputBuffer(MAX_EXEC_OUTPUT_BYTES)
        closed = 0
        timed_out_idle = False
        timed_out_wall = False
        poll_cap = min(idle_timeout, max_wall) if max_wall is not None else idle_timeout
        poll = min(0.1, max(0.02, poll_cap / 10.0))

        last_active = time.monotonic()
        last_sample = last_active
        last_active_cpu = _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid)
        max_sampled_cpu = last_active_cpu
        reaped = False
        wait_status = 0
        wait_rusage = None

        while closed < 2:
            try:
                tag, chunk = out_q.get(timeout=poll)
                if chunk is None:
                    closed += 1
                elif tag == "out":
                    stdout_buf.append(chunk)
                else:
                    stderr_buf.append(chunk)
                for _ in range(64):
                    try:
                        tag2, chunk2 = out_q.get_nowait()
                    except queue.Empty:
                        break
                    if chunk2 is None:
                        closed += 1
                    elif tag2 == "out":
                        stdout_buf.append(chunk2)
                    else:
                        stderr_buf.append(chunk2)
            except queue.Empty:
                pass

            if not reaped:
                try:
                    pid_done, st_done, ru_done = os.wait4(proc.pid, os.WNOHANG)
                    if pid_done != 0:
                        wait_status = st_done
                        wait_rusage = ru_done
                        reaped = True
                        if os.WIFEXITED(st_done):
                            proc.returncode = os.WEXITSTATUS(st_done)
                        elif os.WIFSIGNALED(st_done):
                            proc.returncode = -os.WTERMSIG(st_done)
                        else:
                            proc.returncode = 1
                        continue
                except ChildProcessError:
                    reaped = True
                    continue
            else:
                continue

            now_m = time.monotonic()
            if now_m - last_sample >= poll:
                last_sample = now_m
                cpu_now = _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid)
                if cpu_now > max_sampled_cpu:
                    max_sampled_cpu = cpu_now
                if cpu_now > last_active_cpu + 0.005:
                    last_active_cpu = cpu_now
                    last_active = now_m

            if max_wall is not None and now_m - start_mono >= max_wall:
                timed_out_wall = True
                max_sampled_cpu = max(
                    max_sampled_cpu,
                    _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid),
                )
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    if not reaped:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                grace_deadline = time.monotonic() + 2.0
                while not reaped and time.monotonic() < grace_deadline:
                    try:
                        pid_done, st_done, ru_done = os.wait4(proc.pid, os.WNOHANG)
                        if pid_done != 0:
                            wait_status = st_done
                            wait_rusage = ru_done
                            reaped = True
                            break
                    except ChildProcessError:
                        reaped = True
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
                break

            if now_m - last_active >= idle_timeout:
                timed_out_idle = True
                max_sampled_cpu = max(
                    max_sampled_cpu,
                    _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid),
                )
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    if not reaped:
                        proc.kill()
                break

        if not reaped:
            wait_deadline = time.monotonic() + 5.0
            while time.monotonic() < wait_deadline:
                try:
                    pid_done, st_done, ru_done = os.wait4(proc.pid, os.WNOHANG)
                    if pid_done != 0:
                        wait_status = st_done
                        wait_rusage = ru_done
                        reaped = True
                        break
                except ChildProcessError:
                    reaped = True
                    break
                time.sleep(0.02)
            if not reaped:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    _, wait_status, wait_rusage = os.wait4(proc.pid, 0)
                    reaped = True
                except ChildProcessError:
                    reaped = True

        if reaped and proc.returncode is None:
            if os.WIFEXITED(wait_status):
                proc.returncode = os.WEXITSTATUS(wait_status)
            elif os.WIFSIGNALED(wait_status):
                proc.returncode = -os.WTERMSIG(wait_status)
            else:
                proc.returncode = 1

        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        while not out_q.empty():
            tag, chunk = out_q.get_nowait()
            if chunk is not None:
                (stdout_buf if tag == "out" else stderr_buf).append(chunk)

        raw_wall = max(0.0, time.monotonic() - start_mono)
        ru_cpu = (
            float(wait_rusage.ru_utime) + float(wait_rusage.ru_stime)
            if wait_rusage is not None
            else 0.0
        )
        guest_cpu_seconds = max(0.0, ru_cpu, max_sampled_cpu)
        sleep_charged = self._read_sleep_charged()
        stdout_str = stdout_buf.render()
        stderr_str = stderr_buf.render()
        exit_code = int(proc.returncode if proc.returncode is not None else 124)
        if timed_out_idle:
            exit_code = 124
            notice = (
                "This command was stopped after 60 seconds without activity. "
                "To wait for something, use the wake tools.\n"
            )
            stderr_str = (
                f"{stderr_str}{notice}"
                if stderr_str.endswith("\n") or not stderr_str
                else f"{stderr_str}\n{notice}"
            )
        elif timed_out_wall:
            exit_code = 124
            limit_minutes = max(1, int(round((max_wall or 900.0) / 60.0)))
            notice = (
                f"This command reached the {limit_minutes}-minute limit for foreground commands and was stopped. "
                "Use a batch job for longer work.\n"
            )
            stderr_str = (
                f"{stderr_str}{notice}"
                if stderr_str.endswith("\n") or not stderr_str
                else f"{stderr_str}\n{notice}"
            )

        post_manifest = _workspace_manifest(WORKSPACE_ROOT)
        changed_files: dict[str, str] = {}
        for rel, meta in sorted(post_manifest.items()):
            if pre_manifest.get(rel) != meta:
                target = WORKSPACE_ROOT / rel
                if meta[1] <= MAX_INLINE_SYNC_FILE_BYTES:
                    raw_bytes = _read_regular_nofollow(target, max_bytes=MAX_INLINE_SYNC_FILE_BYTES)
                    if raw_bytes is not None:
                        try:
                            changed_files[rel] = raw_bytes.decode("utf-8")
                        except UnicodeDecodeError:
                            pass
        deleted_files = sorted(rel for rel in pre_manifest if rel not in post_manifest)

        return {
            "ok": True,
            "exit_code": exit_code,
            "stdout": stdout_str,
            "stderr": stderr_str,
            "raw_wall_seconds": raw_wall,
            "guest_cpu_seconds": guest_cpu_seconds,
            "sleep_charged_seconds": sleep_charged,
            "timed_out": bool(timed_out_idle or timed_out_wall),
            "timed_out_idle": timed_out_idle,
            "timed_out_wall": timed_out_wall,
            "changed_files": changed_files,
            "deleted_files": deleted_files,
        }

    def _handle_write_file(self, req: dict[str, Any]) -> dict[str, Any]:
        target = self._resolve_workspace_path(str(req["path"]))
        raw_b64 = req.get("content_b64")
        content = str(req.get("content", ""))
        sim_ns = req.get("sim_ns")
        readonly = bool(req.get("readonly", False))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            _set_immutable_flag(target, False)
        if raw_b64 is not None:
            target.write_bytes(base64.b64decode(str(raw_b64), validate=True))
        else:
            target.write_text(content, encoding="utf-8")
        try:
            cur = target.parent
            ws_real = WORKSPACE_ROOT.resolve()
            while cur != ws_real and ws_real in cur.parents:
                os.chown(cur, SCIENTIST_UID, SCIENTIST_GID)
                cur = cur.parent
            if readonly:
                os.chown(target, 0, 0)
                os.chmod(target, 0o444)
            else:
                os.chown(target, SCIENTIST_UID, SCIENTIST_GID)
                os.chmod(target, 0o644)
        except OSError:
            pass
        if sim_ns is not None and int(sim_ns) > 0:
            ns = int(sim_ns)
            os.utime(target, ns=(ns, ns))
        if readonly:
            _set_immutable_flag(target, True)
        return {"ok": True}

    def _handle_read_file(self, req: dict[str, Any]) -> dict[str, Any]:
        target = self._resolve_workspace_path(str(req["path"]))
        if not target.is_file():
            return {"error": f"file not found: {req['path']}"}
        if bool(req.get("allow_binary", False)):
            raw = target.read_bytes()
            if b"\x00" not in raw and b"\r" not in raw:
                try:
                    return {"ok": True, "content": raw.decode("utf-8")}
                except UnicodeDecodeError:
                    pass
            return {"ok": True, "content_b64": base64.b64encode(raw).decode("ascii")}
        return {"ok": True, "content": target.read_text(encoding="utf-8", errors="replace")}

    def _handle_delete_file(self, req: dict[str, Any]) -> dict[str, Any]:
        target = self._resolve_workspace_path(str(req["path"]))
        if target.is_file():
            _set_immutable_flag(target, False)
            target.unlink()
        return {"ok": True}

    def _handle_list_files(self, req: dict[str, Any]) -> dict[str, Any]:
        base = self._resolve_workspace_path(str(req.get("root", ".")))
        ws_real = WORKSPACE_ROOT.resolve()
        if not base.exists():
            return {"ok": True, "files": []}
        if base.is_file():
            return {"ok": True, "files": [base.relative_to(ws_real).as_posix()]}
        files = sorted(
            p.relative_to(ws_real).as_posix()
            for p in base.rglob("*")
            if p.is_file()
        )
        return {"ok": True, "files": files}

    def _handle_restamp_mtimes(self, req: dict[str, Any]) -> dict[str, Any]:
        sim_ns = int(req["sim_ns"])
        if sim_ns > 0:
            if WORKSPACE_ROOT.exists():
                for item in WORKSPACE_ROOT.rglob("*"):
                    _utime_with_immutable_preserve(item, (sim_ns, sim_ns))
                _utime_with_immutable_preserve(WORKSPACE_ROOT, (sim_ns, sim_ns))
            for extra_dir in (WORKSPACE_ROOT.parent, Path("/home/scientist")):
                if extra_dir.exists():
                    _utime_with_immutable_preserve(extra_dir, (sim_ns, sim_ns))
        return {"ok": True}

    def _handle_submit_background_job(self, req: dict[str, Any]) -> dict[str, Any]:
        job_id = str(req["job_id"])
        command = str(req["command"])
        snapshot_files = list(req.get("snapshot_files", ()))
        raw_max_wall = req.get("max_wall_seconds", 1800.0)
        if raw_max_wall is None:
            max_wall: float | None = 1800.0
        else:
            parsed_max_wall = float(raw_max_wall)
            max_wall = None if parsed_max_wall <= 0.0 else max(0.1, parsed_max_wall)

        BG_JOBS_ROOT.mkdir(parents=True, exist_ok=True)
        bg_real = BG_JOBS_ROOT.resolve()
        job_root = (bg_real / job_id).resolve()
        if job_root == bg_real or bg_real not in job_root.parents:
            return {"error": f"invalid job_id: {job_id!r}"}

        job_work = job_root / "work"
        if job_root.exists():
            shutil.rmtree(job_root)
        job_work.mkdir(parents=True, exist_ok=True)
        os.chown(BG_JOBS_ROOT.parent, 0, 0)
        os.chmod(BG_JOBS_ROOT.parent, 0o755)
        os.chown(BG_JOBS_ROOT, 0, 0)
        os.chmod(BG_JOBS_ROOT, 0o711)
        os.chown(job_root, 0, 0)
        os.chmod(job_root, 0o711)
        os.chown(job_work, SCIENTIST_UID, SCIENTIST_GID)
        os.chmod(job_work, 0o700)

        try:
            for rel in snapshot_files:
                src = self._resolve_workspace_path(str(rel))
                if not src.is_file():
                    return {"error": f"snapshot file not found: {rel}"}
                rel_posix = src.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
                dst = job_work / rel_posix
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                os.chown(dst, SCIENTIST_UID, SCIENTIST_GID)
                cur = dst.parent
                while cur != job_work and job_work in cur.parents:
                    os.chown(cur, SCIENTIST_UID, SCIENTIST_GID)
                    cur = cur.parent

            pre_manifest = _workspace_manifest(job_work)
            t0 = time.monotonic()

            proc = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=str(job_work),
                env=self._exec_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
                user=SCIENTIST_UID,
                group=SCIENTIST_GID,
            )
            out_buf = _BoundedOutputBuffer(MAX_EXEC_OUTPUT_BYTES)
            err_buf = _BoundedOutputBuffer(MAX_EXEC_OUTPUT_BYTES)

            def _read_all(stream: Any, target: _BoundedOutputBuffer) -> None:
                try:
                    while True:
                        chunk = stream.read(4096)
                        if not chunk:
                            break
                        target.append(chunk)
                finally:
                    stream.close()

            t_o = threading.Thread(target=_read_all, args=(proc.stdout, out_buf), daemon=True)
            t_e = threading.Thread(target=_read_all, args=(proc.stderr, err_buf), daemon=True)
            t_o.start()
            t_e.start()

            timed_out_wall = False
            status = 0
            rusage = None
            reaped = False
            max_sampled_cpu = 0.0

            if max_wall is None:
                _, status, rusage = os.wait4(proc.pid, 0)
                reaped = True
            else:
                deadline = t0 + max_wall
                last_cpu_sample = t0
                while True:
                    pid_done, st_done, ru_done = os.wait4(proc.pid, os.WNOHANG)
                    if pid_done != 0:
                        status = st_done
                        rusage = ru_done
                        reaped = True
                        break
                    now_m = time.monotonic()
                    if now_m - last_cpu_sample >= 0.25:
                        last_cpu_sample = now_m
                        max_sampled_cpu = max(
                            max_sampled_cpu,
                            _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid),
                        )
                    if now_m >= deadline:
                        timed_out_wall = True
                        max_sampled_cpu = max(
                            max_sampled_cpu,
                            _sample_linux_pgid_cpu_seconds(proc.pid, proc.pid),
                        )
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
                            pid_done, st_done, ru_done = os.wait4(proc.pid, os.WNOHANG)
                            if pid_done != 0:
                                status = st_done
                                rusage = ru_done
                                reaped = True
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
                            _, status, rusage = os.wait4(proc.pid, 0)
                            reaped = True
                        break
                    time.sleep(min(0.05, max(0.005, deadline - now_m)))

            t_o.join(timeout=5.0)
            t_e.join(timeout=5.0)

            wall_s = max(0.001, time.monotonic() - t0)
            ru_cpu = (float(rusage.ru_utime) + float(rusage.ru_stime)) if rusage is not None else 0.0
            cpu_s = max(0.001, ru_cpu, max_sampled_cpu)
            if os.WIFEXITED(status):
                exit_code = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                exit_code = -os.WTERMSIG(status)
            else:
                exit_code = 1
            proc.returncode = exit_code

            stderr_str = err_buf.render()
            if timed_out_wall:
                exit_code = 124
                limit_minutes = max(1, int(round((max_wall or 1800.0) / 60.0)))
                notice = f"This batch job reached the {limit_minutes}-minute limit and was stopped.\n"
                stderr_str = (
                    f"{stderr_str}{notice}"
                    if stderr_str.endswith("\n") or not stderr_str
                    else f"{stderr_str}\n{notice}"
                )

            post_manifest = _workspace_manifest(job_work)
            output_files: dict[str, str] = {}
            output_paths: list[str] = []
            for rel, meta in sorted(post_manifest.items()):
                if pre_manifest.get(rel) != meta:
                    output_paths.append(rel)
                    if meta[1] <= MAX_INLINE_SYNC_FILE_BYTES:
                        try:
                            output_files[rel] = (job_work / rel).read_bytes().decode("utf-8")
                        except (OSError, UnicodeDecodeError):
                            pass

            return {
                "ok": True,
                "exit_code": exit_code,
                "stdout": out_buf.render(),
                "stderr": stderr_str,
                "wall_seconds": wall_s,
                "cpu_seconds": cpu_s,
                "timed_out_wall": timed_out_wall,
                "output_paths": output_paths,
                "output_files": output_files,
            }
        finally:
            shutil.rmtree(job_root, ignore_errors=True)

    def _handle_exec_predictor(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run untrusted predictor code inside an isolated unprivileged child inside the guest VM."""
        import tempfile as _tempfile

        script_code = str(req.get("script_code", ""))
        runner_code = str(req.get("runner_code", ""))
        if not script_code.strip():
            return {"ok": True, "payload": {"import_error": "EmptyScript", "import_error_type": "ValueError"}}
        if not runner_code.strip():
            return {"error": "exec_predictor requires runner_code"}

        payload_req = {
            "air_gapped": bool(req.get("air_gapped", True)),
            "fail_fast": bool(req.get("fail_fast", True)),
            "sanitize_exceptions": bool(req.get("sanitize_exceptions", True)),
            "calls": list(req.get("calls", ())),
            "repeat_calls": list(req.get("repeat_calls", ())),
        }
        hash_seed = int(req.get("hash_seed", 0)) & 0xFFFFFFFF
        wall_timeout = max(5.0, float(req.get("wall_timeout_seconds", 60.0)))

        eval_root = Path(_tempfile.mkdtemp(prefix="ldb_pred_eval_", dir="/tmp"))
        try:
            os.chown(eval_root, SCIENTIST_UID, SCIENTIST_GID)
            os.chmod(eval_root, 0o700)
            script_path = eval_root / "submitted_forecast.py"
            runner_path = eval_root / "runner.py"
            req_path = eval_root / "request.json"
            out_path = eval_root / "response.json"
            script_path.write_text(script_code, encoding="utf-8")
            runner_path.write_text(runner_code, encoding="utf-8")
            req_path.write_text(json.dumps(payload_req), encoding="utf-8")
            for fpath in (script_path, runner_path, req_path):
                os.chown(fpath, SCIENTIST_UID, SCIENTIST_GID)
                os.chmod(fpath, 0o600)

            env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(eval_root),
                "TMPDIR": str(eval_root),
                "LANG": "C.UTF-8",
                "PYTHONHASHSEED": str(hash_seed),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "NO_PROXY": "*",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(runner_path), str(req_path), str(out_path), str(script_path)],
                    cwd=str(eval_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=wall_timeout,
                    check=False,
                    user=SCIENTIST_UID,
                    group=SCIENTIST_GID,
                )
            except subprocess.TimeoutExpired:
                return {"ok": True, "timed_out": True, "payload": None}

            raw_resp = _read_regular_nofollow(out_path, max_bytes=32 * 1024 * 1024)
            if raw_resp is None:
                return {
                    "ok": True,
                    "timed_out": False,
                    "exit_code": int(proc.returncode),
                    "payload": None,
                }
            return {
                "ok": True,
                "timed_out": False,
                "exit_code": int(proc.returncode),
                "payload": json.loads(raw_resp.decode("utf-8")),
            }
        finally:
            shutil.rmtree(eval_root, ignore_errors=True)

    def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("op", ""))
        try:
            if op == "ping":
                return {"ok": True, "pid": os.getpid(), "time": time.time()}
            if op == "clock_settime":
                return self._handle_clock_settime(req)
            if op == "exec":
                return self._handle_exec(req)
            if op == "exec_predictor":
                return self._handle_exec_predictor(req)
            if op == "write_file":
                return self._handle_write_file(req)
            if op == "read_file":
                return self._handle_read_file(req)
            if op == "delete_file":
                return self._handle_delete_file(req)
            if op == "list_files":
                return self._handle_list_files(req)
            if op == "restamp_mtimes":
                return self._handle_restamp_mtimes(req)
            if op == "submit_background_job":
                return self._handle_submit_background_job(req)
            return {"error": f"unknown op: {op!r}"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            n = os.write(fd, view)
            if n <= 0:
                time.sleep(0.01)
                continue
            view = view[n:]
        except OSError as exc:
            if exc.errno in (errno.EINTR, errno.EAGAIN):
                time.sleep(0.01)
                continue
            raise


def serve_forever() -> None:
    cmdline = _bootstrap_pid1()
    tz = cmdline.get("tz", "America/New_York")
    eq_ep = cmdline.get("equipment_endpoint")
    agent = GuestAgent(timezone=tz, equipment_endpoint=eq_ep)

    dev_path = _find_virtio_port()
    _log(f"ready on {dev_path} (pid={os.getpid()})")

    buf = bytearray()
    fd: int | None = None
    while True:
        try:
            if fd is None:
                fd = os.open(str(dev_path), os.O_RDWR)
            rlist, _, _ = select.select([fd], [], [], 0.25)
            _reap_orphans()
            if not rlist:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                # Host side disconnected; wait briefly before checking again.
                time.sleep(0.05)
                continue
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                raw_line = bytes(buf[:nl]).strip()
                del buf[: nl + 1]
                if not raw_line:
                    continue
                try:
                    req = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    resp: dict[str, Any] = {"error": f"invalid json: {exc}"}
                else:
                    if not isinstance(req, dict):
                        resp = {"error": "request must be a JSON object"}
                    else:
                        resp = agent.dispatch(req)
                out_bytes = (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")
                _write_all(fd, out_bytes)
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            _log(f"virtio-serial I/O error: {exc}; reopening")
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            buf.clear()
            time.sleep(0.1)


if __name__ == "__main__":
    serve_forever()
