"""Measure an unprivileged Python process from its trusted container supervisor."""

import base64
import json
import os
from pathlib import Path
import resource
import signal
import stat
import subprocess
import sys
import tempfile
import time


CGROUP = Path('/sys/fs/cgroup')
SCRATCH = Path('/scratch')
MEASUREMENT_INTERVAL = 0.02


def cgroup_counters(filename):
    return dict(line.split() for line in (CGROUP / filename).read_text().splitlines())


def usage_cpu_us():
    return int(cgroup_counters('cpu.stat')['usage_usec'])


def current_memory_bytes():
    return int((CGROUP / 'memory.current').read_text())


def kill_children():
    # The supervisor is PID 1 in a private PID namespace. This addresses only
    # its descendants, including any that started a new session.
    try:
        os.kill(-1, signal.SIGKILL)
    except ProcessLookupError:
        pass


def reap_children():
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break


def encode(data):
    return base64.b64encode(data).decode('ascii')


def read_artifact(name, limit):
    path = SCRATCH / name
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return {'status': 'unavailable'}
    with os.fdopen(descriptor, 'rb') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            return {'status': 'unavailable'}
        data = handle.read(limit + 1)
    if len(data) > limit:
        return {'status': 'file_limit'}
    return {'status': 'saved', 'data': encode(data)}


def run_job(request):
    output_limit = request['capture_bytes']
    cpu_limit_us = request['cpu_limit_us']
    wall_limit_ns = request['wall_limit_ns']
    initial_oom = int(cgroup_counters('memory.events')['oom_kill'])
    initial_pid_failures = int(cgroup_counters('pids.events')['max'])
    env = {
        'PATH': '/usr/local/bin:/usr/bin:/bin',
        'LANG': 'C.UTF-8',
        'TZ': 'Etc/UTC',
        'HOME': str(SCRATCH),
        'TMPDIR': str(SCRATCH),
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
    }
    # The user may reach the two inherited capture descriptors. The files are
    # anonymous and have a hard per-file size ceiling, independent of Python.
    resource.setrlimit(resource.RLIMIT_FSIZE, (output_limit + 1, output_limit + 1))
    with tempfile.TemporaryFile(dir='/capture') as source, \
         tempfile.TemporaryFile(dir='/capture') as stdout, \
         tempfile.TemporaryFile(dir='/capture') as stderr:
        source.write(request['code'].encode('utf-8'))
        source.seek(0)
        start = time.monotonic_ns()
        last = start
        initial_cpu = usage_cpu_us()
        last_bytes = current_memory_bytes()
        memory_byte_ns = 0
        worker = subprocess.Popen(
            [sys.executable, '-I', '-B', '-u', '-'], stdin=source,
            stdout=stdout, stderr=stderr, cwd='/workspace', env=env,
            user=65534, group=65534, extra_groups=[], start_new_session=True,
        )
        forced = None
        try:
            while worker.poll() is None:
                now = time.monotonic_ns()
                current_bytes = current_memory_bytes()
                memory_byte_ns += (now - last) * last_bytes
                last, last_bytes = now, current_bytes
                if usage_cpu_us() - initial_cpu >= cpu_limit_us:
                    forced = 'cpu_limit'
                    break
                if now - start >= wall_limit_ns:
                    forced = 'wall_limit'
                    break
                time.sleep(MEASUREMENT_INTERVAL)
        finally:
            kill_children()
            worker.wait()
            reap_children()
        now = time.monotonic_ns()
        memory_byte_ns += (now - last) * last_bytes
        cpu_us = usage_cpu_us() - initial_cpu
        peak_bytes = int((CGROUP / 'memory.peak').read_text())
        exit_code = worker.returncode
        stdout.seek(0)
        stderr.seek(0)
        out = stdout.read(output_limit + 1)
        err = stderr.read(output_limit + 1)
        if forced is not None:
            status = forced
        elif int(cgroup_counters('memory.events')['oom_kill']) > initial_oom:
            status = 'memory_limit'
        elif int(cgroup_counters('pids.events')['max']) > initial_pid_failures:
            status = 'process_limit'
        elif len(out) > output_limit or len(err) > output_limit:
            status = 'output_limit'
        elif exit_code == 0:
            status = 'completed'
        else:
            status = 'python_error'
        return {
            'status': status,
            'exit_code': exit_code,
            'cpu_us': cpu_us,
            'wall_ns': now - start,
            'memory_byte_ns': memory_byte_ns,
            'peak_memory_bytes': peak_bytes,
            'stdout': encode(out[:output_limit]),
            'stderr': encode(err[:output_limit]),
            'files': {name: read_artifact(name, output_limit) for name in request['files']},
        }


def main():
    if os.getpid() != 1 or os.getuid() != 0:
        raise RuntimeError('expected a private PID namespace and supervisor UID')
    request = json.load(sys.stdin)
    receipt = run_job(request)
    print(json.dumps(receipt, separators=(',', ':'), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
