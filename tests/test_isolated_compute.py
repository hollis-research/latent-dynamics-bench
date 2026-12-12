from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import threading

import pytest

from organon.labos import Board, CampaignSandbox, CheckpointEndpoint, CreditMeter, ProvenanceLedger
from organon.labos import isolated_compute
from organon.tool_router import CampaignToolRouter


def compute(image: str = 'sha256:' + '1' * 64) -> isolated_compute.IsolatedCompute:
    return isolated_compute.IsolatedCompute(
        image, cpu_credits_per_second='0.1', memory_credits_per_gib_second='0.001',
    )


def make_router(tmp_path: Path, worker: isolated_compute.IsolatedCompute, *, budget='5', cap=512):
    return CampaignToolRouter(
        simulator=None,
        sandbox=CampaignSandbox(tmp_path / 'workspace'),
        board=Board(tmp_path / 'board'),
        ledger=ProvenanceLedger(tmp_path / 'ledger.jsonl', b'test-key'),
        credits=CreditMeter(budget),
        checkpoint=CheckpointEndpoint(lambda _: {}),
        substrate_version='v0.2',
        isolated_compute=worker,
        inline_reply_bytes=cap,
        inference_status=lambda: {'starting_tokens': 500, 'remaining_tokens': 500},
    )


@pytest.fixture
def container_worker():
    image = os.environ.get('ORGANON_TEST_COMPUTE_IMAGE')
    if not image:
        pytest.skip('set ORGANON_TEST_COMPUTE_IMAGE to a locally built full image ID')
    return compute(image)


def test_analysis_reservation_settles_partial_work_and_refuses_concurrent_overdraw(tmp_path, monkeypatch):
    worker = compute()
    router = make_router(tmp_path, worker, budget=worker.maximum_charge, cap=1024)
    settled_receipt = isolated_compute.WorkerReceipt(
        status='cpu_limit',
        exit_code=-9,
        cpu_us=1_000_000,
        wall_ns=1_100_000_000,
        memory_byte_ns=(1024**3) * 20_000_000,
        peak_memory_bytes=64 * 1024**2,
        stdout=b'partial output',
        stderr=b'',
        files={},
    )
    running = threading.Event()
    release = threading.Event()

    def execute_job(*_):
        assert router.credits.reserved == worker.maximum_charge
        running.set()
        assert release.wait(5)
        return settled_receipt

    monkeypatch.setattr(worker, 'run', execute_job)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(router.execute, 'director', 'compute', {'code': 'print(1)'})
        assert running.wait(5)
        second = pool.submit(router.execute, 'coworker', 'compute', {'code': 'print(2)'})
        release.set()
        success, rejected = first.result(), second.result()

    assert success['error_code'] == 'compute_cpu_limit'
    assert not success['ok']
    assert success['stdout']['content'] == 'partial output'
    assert rejected['error_code'] == 'insufficient_credits'
    assert router.credits.spent == Decimal('0.10002')
    assert router.credits.reserved == 0
    charge, = router.credits.charges
    assert charge.metadata['peak_memory_bytes'] == 64 * 1024**2
    assert charge.metadata['reservation_amount'] == str(worker.maximum_charge)
    status = router.campaign_status('director')
    assert status['inference_budget']['remaining_tokens'] == 500
    assert status['budget']['account'] == 'lab'
    assert status['budget']['prices'] == {
        'per_experiment_run': '20',
        'per_instrument_build': '50',
        'per_record_per_member_scored': '0.1',
    }


def test_engine_failure_is_recorded_without_a_host_execution_fallback(tmp_path, monkeypatch):
    worker = compute()
    router = make_router(tmp_path, worker)

    def fail(*_):
        raise isolated_compute.WorkerFault('container exited without a worker receipt')

    monkeypatch.setattr(worker, 'run', fail)
    result = router.execute('director', 'compute', {'code': 'print(1)'})
    assert result['error_code'] == 'compute_worker_fault'
    assert router.credits.reserved == router.credits.spent == 0
    charge, = router.credits.charges
    assert charge.metadata['status'] == 'worker_fault'
    assert not charge.metadata['measurement_available']


def test_oversize_listing_stays_addressable_and_exact_repeats_still_collapse(tmp_path):
    router = make_router(tmp_path, compute())
    entries = [f'artefact-{index:04}.txt' for index in range(60)]
    for entry in entries:
        router.sandbox.write_text(entry, 'abc')

    result = router.execute('director', 'list_files', {})
    assert result['inline_truncated']
    assert len(router._reply_json(result).encode('utf-8')) <= 512
    path = result['full_output_path']
    full = router.sandbox.resolve_path(path).read_bytes()
    assert hashlib.sha256(full).hexdigest() == result['sha256']
    assert json.loads(full)['files'] == entries
    repeat = router.execute('director', 'list_files', {})
    assert repeat['unchanged']
    assert router.execute('director', 'write_file', {'path': path, 'content': 'replacement'})[
        'error_code'
    ] == 'reserved_workspace_path'

    cursor = 0
    pages = []
    while True:
        page = router.execute('director', 'read_file', {'path': path, 'start': cursor})
        assert len(router._reply_json(page).encode('utf-8')) <= 512
        pages.append(page['content'])
        if 'next_start' not in page:
            break
        assert page['next_start'] > cursor
        cursor = page['next_start']
    assert ''.join(pages).encode('utf-8') == full


def test_reply_cap_counts_serialized_unicode_bytes(tmp_path, monkeypatch):
    worker = compute()
    router = make_router(tmp_path, worker)
    content = 'λ😺' * 100
    monkeypatch.setattr(worker, 'run', lambda *_: isolated_compute.WorkerReceipt(
        'completed', 0, 10000, 15000000, 4000000, 2000000,
        content.encode('utf-8'), b'', {},
    ))
    result = router.execute('director', 'compute', {'code': 'print("λ😺" * 100)'})
    assert result['inline_truncated']
    full = router.sandbox.read_text(result['full_output_path'])
    assert json.loads(full)['stdout'] == {'encoding': 'utf-8', 'content': content}
    assert len(full.encode('utf-8')) == result['full_output_bytes']


def test_untrusted_output_names_and_unpinned_images_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='image ID'):
        compute('organon-analysis:latest')
    router = make_router(tmp_path, compute())
    result = router.execute('director', 'compute', {'code': 'print(1)', 'files': ['../escape']})
    assert result['error_code'] == 'invalid_arguments'
    assert router.credits.charges == ()


def test_workspace_snapshot_rejects_symlinks(tmp_path, monkeypatch):
    workspace = CampaignSandbox(tmp_path / 'workspace').root
    secret = tmp_path / 'trusted-marker'
    secret.write_text('outside the campaign')
    (workspace / 'link').symlink_to(secret)
    worker = compute()
    monkeypatch.setattr(worker, '_invoke', lambda *_: pytest.fail('must reject before launching'))
    with pytest.raises(isolated_compute.WorkerFault, match='nonregular'):
        worker.run(workspace, 'print(1)', [])


def test_local_image_meets_dependency_filesystem_network_and_process_bounds(tmp_path, container_worker):
    workspace = CampaignSandbox(tmp_path / 'workspace')
    workspace.write_text('curve.csv', 'x,y\n1,3\n2,5\n3,7\n')
    marker = 'other-campaign-test-marker-95823617'
    (tmp_path / 'other-campaign.txt').write_text(marker)
    container_worker.check_worker()
    router = make_router(tmp_path, container_worker, cap=4096)
    assert router.sandbox.root == workspace.root
    result = router.execute('director', 'compute', {'code': f"""
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import sysconfig
import time

import numpy as np
from scipy.optimize import least_squares

assert {{dist.name.lower() for dist in importlib.metadata.distributions()}} == {{'numpy', 'scipy'}}
assert not any(importlib.util.find_spec(name) for name in ('organon', 'hollis'))
for root in (Path('/opt'), Path(sysconfig.get_path('purelib')), Path('/workspace')):
    for path in root.rglob('*'):
        assert path.name not in {{'organon', 'MEASUREMENT_INVARIANTS.md', 'PROTOCOL-v0.2.md'}}
        if path.suffix == '.py':
            assert b'class SimulationUniverse' not in path.read_bytes()
assert not any(Path(path).exists() for path in (
    '/workspace/other-campaign.txt', '/workspace/harness', '/workspace/.git',
    '/run/docker.sock', '/var/run/docker.sock',
))
assert all(not os.access(path, os.W_OK) for path in ('/workspace', '/etc', '/sys/fs/cgroup'))
assert not any({marker!r} in key or {marker!r} in value for key, value in os.environ.items())
assert len([name for name in os.listdir('/proc') if name.isdigit()]) == 2
assert not os.access('/proc/1/environ', os.R_OK)
security = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
assert int(security['CapEff'].strip(), 16) == 0
assert security['NoNewPrivs'].strip() == '1'
assert security['Seccomp'].strip() == '2'
assert os.getuid() == 65534 and time.timezone == 0
assert int(Path('/sys/fs/cgroup/pids.max').read_text()) == 24
assert int(Path('/sys/fs/cgroup/memory.max').read_text()) == {isolated_compute.MAX_MEMORY_BYTES}
with socket.socket() as endpoint:
    endpoint.settimeout(1)
    try:
        endpoint.connect(('192.0.2.1', 443))
    except OSError:
        pass
    else:
        raise AssertionError('unexpected network route')
x, y = np.loadtxt('curve.csv', delimiter=',', skiprows=1).T
fit = least_squares(lambda b: b[0] + b[1] * x - y, [0.0, 0.0]).x
Path('/scratch/fit.json').write_text(json.dumps(fit.tolist()))
print(json.dumps(fit.tolist()))
""", 'files': ['fit.json']})
    assert result['ok'], result
    assert json.loads(result['stdout']['content']) == pytest.approx([1, 2])
    assert json.loads(result['files']['fit.json']['content']) == pytest.approx([1, 2])
    assert Decimal(result['cpu_seconds']) > 0
    assert Decimal(result['memory_gib_seconds']) > 0
    assert result['peak_memory_bytes'] > 0
    stored = workspace.resolve_path(result['full_output_path']).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == result['sha256']
    assert json.loads(stored)['files'] == result['files']
    assert not (workspace.root / 'fit.json').exists()


@pytest.mark.parametrize('expected,code,resources', [
    ('cpu_limit', 'print("partial"); sum(range(100_000_000))', {'MAX_CPU_US': 120000}),
    ('wall_limit', 'import time; print("partial"); time.sleep(2)', {'MAX_WALL_NS': 160000000}),
    ('memory_limit', 'print("partial"); bytearray(160 * 1024**2)', {'MAX_MEMORY_BYTES': 128 * 1024**2}),
    ('output_limit', 'import os; os.write(1, b"x" * 524289)', {}),
    ('python_error', 'print("partial"); raise ValueError("candidate failed")', {}),
    ('process_limit', 'import subprocess; print("partial"); jobs = [subprocess.Popen(["sleep", "5"]) for _ in range(24)]', {}),
])
def test_local_image_preserves_partial_work_across_process_dispositions(
    tmp_path, container_worker, monkeypatch, expected, code, resources,
):
    for name, value in resources.items():
        monkeypatch.setattr(isolated_compute, name, value)
    receipt = container_worker.run(tmp_path, code, [])
    assert receipt.status == expected
    assert receipt.cpu_us > 0 and receipt.memory_byte_ns > 0 and receipt.peak_memory_bytes > 0
    if expected == 'output_limit':
        assert len(receipt.stdout) == isolated_compute.MAX_CAPTURE_BYTES
    else:
        assert receipt.stdout == b'partial\n'
