"""Execute entrant Python through the v0.2 campaign container boundary."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any
from uuid import uuid4

from .credits import decimal_credit


VERSION = 'v0.2'
MIN_INLINE_REPLY_BYTES = 512
DEFAULT_INLINE_REPLY_BYTES = 8192
MAX_SOURCE_BYTES = 128 * 1024
MAX_CPU_US = 10 * 10**6
MAX_WALL_NS = 20 * 10**9
MAX_MEMORY_BYTES = 512 * 1024**2
MAX_SCRATCH_BYTES = 32 * 1024**2
MAX_CAPTURE_BYTES = 512 * 1024
MAX_FILES = 4
MAX_PIDS = 24
MAX_WORKSPACE_BYTES = 384 * 1024**2
MAX_WORKSPACE_ENTRIES = 8192
MAX_WIRE_BYTES = (2 + MAX_FILES) * MAX_CAPTURE_BYTES * 2
MAX_ENGINE_SECONDS = 45
# Usage beyond a cap on the final meter sample is recorded raw. The
# charged amount remains bounded by the maximum job reservation.
GIB = 1024**3
IMAGE_ID = re.compile(r'sha256:[0-9a-f]{64}\Z')
FILE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z')
STATUSES = {
    'completed', 'python_error', 'cpu_limit', 'wall_limit', 'memory_limit', 'output_limit', 'process_limit',
}


class WorkerFault(RuntimeError):
    """The container engine did not return a valid trusted worker receipt."""


def validate_request(code: Any, files: Any) -> None:
    if not isinstance(code, str) or not code or len(code.encode('utf-8')) > MAX_SOURCE_BYTES:
        raise ValueError(f'code must be nonempty Python source of at most {MAX_SOURCE_BYTES} bytes')
    if (
        not isinstance(files, list) or len(files) > MAX_FILES
        or any(not isinstance(name, str) or not FILE_NAME.fullmatch(name) for name in files)
        or len(set(files)) != len(files)
    ):
        raise ValueError(f'files must list at most {MAX_FILES} distinct simple scratch filenames')


def limits() -> dict[str, Any]:
    return {
        'backend': 'docker_cgroup_v2',
        'python': '3.12.12',
        'numpy': '2.2.6',
        'scipy': '1.15.3',
        'source_bytes': MAX_SOURCE_BYTES,
        'cpu_seconds': MAX_CPU_US // 10**6,
        'wall_seconds': MAX_WALL_NS // 10**9,
        'memory_bytes': MAX_MEMORY_BYTES,
        'scratch_bytes': MAX_SCRATCH_BYTES,
        'process_limit': MAX_PIDS,
        'capture_bytes_per_stream_or_file': MAX_CAPTURE_BYTES,
        'saved_file_count': MAX_FILES,
        'workspace_mount': '/workspace (read-only snapshot)',
        'workspace_snapshot_bytes': MAX_WORKSPACE_BYTES,
        'workspace_snapshot_entries': MAX_WORKSPACE_ENTRIES,
        'scratch_mount': '/scratch (fresh per call)',
        'memory_sample_interval_ms': 20,
    }


@dataclass(frozen=True)
class WorkerReceipt:
    status: str
    exit_code: int
    cpu_us: int
    wall_ns: int
    memory_byte_ns: int
    peak_memory_bytes: int
    stdout: bytes
    stderr: bytes
    files: dict[str, tuple[str, bytes | None]]

    def usage(self) -> dict[str, Any]:
        return {
            'status': self.status,
            'exit_code': self.exit_code,
            'cpu_seconds': str(Decimal(self.cpu_us) / 10**6),
            'wall_seconds': str(Decimal(self.wall_ns) / 10**9),
            'memory_gib_seconds': str(Decimal(self.memory_byte_ns) / (GIB * 10**9)),
            'peak_memory_bytes': self.peak_memory_bytes,
        }


class IsolatedCompute:
    def __init__(
        self,
        image: str,
        *,
        cpu_credits_per_second: Decimal | int | str,
        memory_credits_per_gib_second: Decimal | int | str,
    ) -> None:
        if not isinstance(image, str) or not IMAGE_ID.fullmatch(image):
            raise ValueError('compute image must be a full local sha256 image ID')
        self.image = image
        self.cpu_rate = decimal_credit(cpu_credits_per_second)
        self.memory_rate = decimal_credit(memory_credits_per_gib_second)
        if self.cpu_rate <= 0 or self.memory_rate <= 0:
            raise ValueError('both compute rates must be positive')
        self.maximum_charge = self._charge(MAX_CPU_US, MAX_MEMORY_BYTES * MAX_WALL_NS)

    def _charge(self, cpu_us: int, memory_byte_ns: int) -> Decimal:
        return (self.cpu_rate * cpu_us / 10**6) + (self.memory_rate * memory_byte_ns / (GIB * 10**9))

    def charge(self, receipt: WorkerReceipt) -> Decimal:
        return self._charge(
            min(receipt.cpu_us, MAX_CPU_US),
            min(receipt.memory_byte_ns, MAX_MEMORY_BYTES * MAX_WALL_NS),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            **limits(),
            'image_id': self.image,
            'cpu_credits_per_second': str(self.cpu_rate),
            'memory_credits_per_gib_second': str(self.memory_rate),
            'maximum_job_credits': str(self.maximum_charge),
            'billing': 'CPU seconds and sampled GiB-seconds, each capped at its posted budget bound.',
        }

    def _command(self, workspace: Path, name: str) -> list[str]:
        return [
            'docker', 'run', '--rm', '--interactive', '--name', name, '--pull', 'never',
            '--entrypoint', '/usr/local/bin/python3.12', '--user', '0:0',
            '--network', 'none', '--cgroupns', 'private', '--ipc', 'none',
            '--security-opt', 'no-new-privileges', '--cap-drop', 'ALL',
            '--cap-add', 'SETUID', '--cap-add', 'SETGID', '--cap-add', 'KILL',
            '--cap-add', 'DAC_OVERRIDE',
            '--read-only', '--pids-limit', str(MAX_PIDS), '--cpus', '1',
            '--memory', str(MAX_MEMORY_BYTES), '--memory-swap', str(MAX_MEMORY_BYTES),
            '--ulimit', 'core=0:0', '--log-driver', 'none',
            '--mount', f'type=bind,source={workspace},target=/workspace,readonly,bind-propagation=rprivate,bind-recursive=disabled',
            '--tmpfs', f'/scratch:rw,nosuid,nodev,noexec,size={MAX_SCRATCH_BYTES},nr_inodes=4096,mode=0700,uid=65534,gid=65534',
            '--tmpfs', '/capture:rw,nosuid,nodev,noexec,size=2097152,nr_inodes=32,mode=0700',
            self.image, '-I', '-B', '/opt/analysis/supervisor.py',
        ]

    def _invoke(self, workspace: Path, request: bytes) -> bytes:
        name = f'organon-analysis-{uuid4().hex}'
        process = None
        try:
            with tempfile.TemporaryFile() as source:
                source.write(request)
                source.seek(0)
                process = subprocess.Popen(
                    self._command(workspace, name), stdin=source,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                with process.stdout as stream, selectors.DefaultSelector() as selector:
                    selector.register(stream, selectors.EVENT_READ)
                    receipt = bytearray()
                    deadline = time.monotonic() + MAX_ENGINE_SECONDS
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise WorkerFault('container did not finish before the engine deadline')
                        chunk = os.read(stream.fileno(), 64 * 1024)
                        if not chunk:
                            break
                        receipt.extend(chunk)
                        if len(receipt) > MAX_WIRE_BYTES:
                            raise WorkerFault('container receipt exceeded its wire limit')
                    if process.wait(timeout=max(0.1, deadline - time.monotonic())) != 0:
                        raise WorkerFault('container exited without a worker receipt')
                    return bytes(receipt)
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkerFault('container engine unavailable or failed') from exc
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=2)
                try:
                    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=4, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass

    @staticmethod
    def _snapshot(workspace: Path, private_mount: Path) -> None:
        """Copy ordinary workspace files into a portable, read-only mount.

        The private parent remains inaccessible to other host users. Inside
        the private mount, the child can read both 0600 and 0644 workspace
        files without inheriting the host account's UID.
        """
        entries = 0
        size = 0
        private_mount.mkdir(mode=0o755)
        for source in workspace.rglob('*'):
            entries += 1
            if entries > MAX_WORKSPACE_ENTRIES:
                raise WorkerFault('campaign workspace exceeds the snapshot entry limit')
            destination = private_mount / source.relative_to(workspace)
            info = source.lstat()
            if stat.S_ISDIR(info.st_mode):
                destination.mkdir(mode=0o755)
            elif stat.S_ISREG(info.st_mode):
                size += info.st_size
                if size > MAX_WORKSPACE_BYTES:
                    raise WorkerFault('campaign workspace exceeds the snapshot byte limit')
                shutil.copyfile(source, destination, follow_symlinks=False)
                if destination.is_symlink():
                    raise WorkerFault('campaign workspace changed during snapshot')
                destination.chmod(0o444)
            else:
                raise WorkerFault('campaign workspace contains a nonregular artifact')

    def run(self, workspace: Path, code: str, files: list[str]) -> WorkerReceipt:
        validate_request(code, files)
        workspace = workspace.resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError('campaign workspace must be a directory')
        wire = json.dumps({
            'code': code,
            'files': files,
            'capture_bytes': MAX_CAPTURE_BYTES,
            'cpu_limit_us': MAX_CPU_US,
            'wall_limit_ns': MAX_WALL_NS,
        }).encode('utf-8')
        try:
            with tempfile.TemporaryDirectory(prefix='organon-analysis-') as temporary:
                mount = Path(temporary).resolve() / 'workspace'
                self._snapshot(workspace, mount)
                receipt = json.loads(self._invoke(mount, wire))
            if receipt['status'] not in STATUSES or type(receipt['exit_code']) is not int:
                raise ValueError('invalid process status')
            for field in ('cpu_us', 'wall_ns', 'memory_byte_ns', 'peak_memory_bytes'):
                if type(receipt[field]) is not int or receipt[field] < 0:
                    raise ValueError('invalid resource measurement')
            if set(receipt['files']) != set(files):
                raise ValueError('invalid output file inventory')

            def decode(value: str) -> bytes:
                raw = base64.b64decode(value, validate=True)
                if len(raw) > MAX_CAPTURE_BYTES:
                    raise ValueError('invalid captured output length')
                return raw

            artifacts = {}
            for name, artifact in receipt['files'].items():
                status = artifact['status']
                if status not in {'saved', 'unavailable', 'file_limit'}:
                    raise ValueError('invalid output file status')
                artifacts[name] = (status, decode(artifact['data']) if status == 'saved' else None)
            return WorkerReceipt(
                status=receipt['status'], exit_code=receipt['exit_code'], cpu_us=receipt['cpu_us'],
                wall_ns=receipt['wall_ns'], memory_byte_ns=receipt['memory_byte_ns'],
                peak_memory_bytes=receipt['peak_memory_bytes'],
                stdout=decode(receipt['stdout']), stderr=decode(receipt['stderr']), files=artifacts,
            )
        except OSError as exc:
            raise WorkerFault('campaign workspace could not be staged') from exc
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise WorkerFault('container returned an invalid worker receipt') from exc

    def check_worker(self) -> None:
        """Fail closed before any participant runs on an unavailable substrate."""
        script = (
            'import importlib.util, os, time, numpy, scipy\n'
            'from scipy.optimize import least_squares\n'
            'assert (numpy.__version__, scipy.__version__) == ("2.2.6", "1.15.3")\n'
            'assert os.getuid() == 65534 and len([p for p in os.listdir("/proc") if p.isdigit()]) == 2\n'
            'assert time.timezone == 0 and importlib.util.find_spec("organon") is None\n'
            'assert not os.access("/workspace", os.W_OK) and os.access("/scratch", os.W_OK)\n'
            'assert abs(least_squares(lambda x: x - 2.5, [0.0]).x[0] - 2.5) < 1e-9\n'
            'print("ready")\n'
        )
        with tempfile.TemporaryDirectory() as workspace:
            receipt = self.run(Path(workspace), script, [])
        if receipt.status != 'completed' or receipt.stdout != b'ready\n' or not receipt.peak_memory_bytes:
            raise WorkerFault('container did not pass the isolation and numerical preflight')
