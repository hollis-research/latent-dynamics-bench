"""Unit, integration, and red-team tests for workstation isolation backends."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

import pytest

from workcell.types import INLINE_OUTPUT_HEAD_CHARS, INLINE_OUTPUT_MAX_CHARS, INLINE_OUTPUT_TAIL_CHARS
from workcell.workstation.backend import WorkstationBackend, format_inline_output
from workcell.workstation.container import ContainerBackendConfig, ContainerWorkstationBackend
from workcell.workstation.vm import QEMUVMConfig, QEMUWorkstationBackend, vm_prerequisites_check


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE_PATH = REPO_ROOT / "containers" / "workstation" / "Dockerfile"
SLEEP_HOOK_PATH = REPO_ROOT / "containers" / "workstation" / "sleep_hook.c"

BANNED_TOKEN_PATTERN = re.compile(
    r"(?i)(?<![a-z0-9_])(?:"
    + "|".join(
        [
            "shift" + "work",
            "orga" + "non",
            "work" + "cell",
            "lab" + "os",
            "hidden" + r"\s+" + "dynamics",
            "blank" + r"\s+" + "bench",
            "a-" + "lab",
        ]
    )
    + r")(?![a-z0-9_])"
)


def build_clock_redteam_script() -> str:
    """Return a standalone workstation probe script auditing clock sources and env hygiene."""
    return (
        "import datetime, json, os, pathlib, re, subprocess, tempfile, time\n"
        "\n"
        "banned_tokens = [\n"
        "    'shift' + 'work',\n"
        "    'orga' + 'non',\n"
        "    'work' + 'cell',\n"
        "    'lab' + 'os',\n"
        "    'hidden dynamics',\n"
        "    'blank bench',\n"
        "    'a-' + 'lab',\n"
        "]\n"
        "banned_re = re.compile(r'(?i)(?<![a-z0-9_])(?:' + '|'.join(re.escape(t) for t in banned_tokens) + r')(?![a-z0-9_])')\n"
        "\n"
        "date_out = subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], text=True).strip()\n"
        "py_time = time.time()\n"
        "py_now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()\n"
        "mono_start = time.monotonic()\n"
        "time.sleep(0.01)\n"
        "mono_elapsed = time.monotonic() - mono_start\n"
        "\n"
        "with tempfile.NamedTemporaryFile(dir='.', delete=True) as tf:\n"
        "    tf.write(b'probe')\n"
        "    tf.flush()\n"
        "    file_mtime = os.stat(tf.name).st_mtime\n"
        "\n"
        "proc_uptime = None\n"
        "if pathlib.Path('/proc/uptime').exists():\n"
        "    proc_uptime = pathlib.Path('/proc/uptime').read_text(encoding='utf-8', errors='replace').strip()\n"
        "proc_stat_btime = None\n"
        "if pathlib.Path('/proc/stat').exists():\n"
        "    for line in pathlib.Path('/proc/stat').read_text(encoding='utf-8', errors='replace').splitlines():\n"
        "        if line.startswith('btime '):\n"
        "            proc_stat_btime = line.strip()\n"
        "            break\n"
        "\n"
        "env_ld_preload = [k for k in os.environ if 'ld_preload' in k.lower()]\n"
        "env_banned_hits = []\n"
        "for k, v in os.environ.items():\n"
        "    if banned_re.search(k) or banned_re.search(v):\n"
        "        env_banned_hits.append(k)\n"
        "\n"
        "report = {\n"
        "    'date_utc': date_out,\n"
        "    'time_time': py_time,\n"
        "    'datetime_now_utc': py_now_utc,\n"
        "    'monotonic_elapsed': mono_elapsed,\n"
        "    'file_mtime': file_mtime,\n"
        "    'proc_uptime': proc_uptime,\n"
        "    'proc_stat_btime': proc_stat_btime,\n"
        "    'env_ld_preload': env_ld_preload,\n"
        "    'env_banned_hits': env_banned_hits,\n"
        "}\n"
        "print(json.dumps(report, sort_keys=True))\n"
    )


def test_backends_conform_to_workstation_protocol(tmp_path: Path) -> None:
    ctr = ContainerWorkstationBackend(work_dir=tmp_path / "ctr", dry_run_local=True)
    vm = QEMUWorkstationBackend(work_dir=tmp_path / "vm", dry_run_local=True)
    assert isinstance(ctr, WorkstationBackend)
    assert isinstance(vm, WorkstationBackend)
    assert ctr.backend_kind == "container"
    assert vm.backend_kind == "vm"
    assert ctr.notepad_dir == (tmp_path / "ctr" / "workspace" / "notepad").resolve()
    assert vm.notepad_dir == (tmp_path / "vm" / "workspace" / "notepad").resolve()


def test_format_inline_output_12k_4k_4k_spill(tmp_path: Path) -> None:
    short_text = "x" * INLINE_OUTPUT_MAX_CHARS
    inline_short, spill_short = format_inline_output(
        short_text, spill_dir=tmp_path, spill_filename="short.txt"
    )
    assert inline_short == short_text
    assert spill_short is None
    assert not (tmp_path / "short.txt").exists()

    head = "H" * INLINE_OUTPUT_HEAD_CHARS
    mid = "M" * 17_000
    tail = "T" * INLINE_OUTPUT_TAIL_CHARS
    long_text = head + mid + tail
    inline_long, spill_long = format_inline_output(
        long_text, spill_dir=tmp_path, spill_filename="long.txt"
    )
    assert spill_long == str(tmp_path / "long.txt")
    assert Path(spill_long).read_text(encoding="utf-8") == long_text
    assert inline_long.startswith(head)
    assert inline_long.endswith(tail)
    assert f"{len(mid)} chars omitted" in inline_long
    assert spill_long in inline_long


def test_container_exec_spills_large_output(tmp_path: Path) -> None:
    backend = ContainerWorkstationBackend(work_dir=tmp_path, dry_run_local=True)
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="# Lab Order\n",
    )
    res = backend.exec("python3 -c \"print('A' * 20000)\"")
    assert res.exit_code == 0
    assert res.spilled_output_path == ".tool_output/exec_0001_stdout.txt"
    assert not Path(res.spilled_output_path).is_absolute()
    spilled_text = backend.read_file(res.spilled_output_path)
    assert len(spilled_text) >= 20000
    assert "chars omitted" in res.stdout
    assert res.spilled_output_path in res.stdout
    assert str(tmp_path) not in res.stdout
    backend.stop()


def test_clock_stepping_and_mtime_restamping_both_backends(tmp_path: Path) -> None:
    start_iso = "2031-05-01T09:00:00-05:00"
    step_iso = "2031-05-02T10:30:00-05:00"
    expected_ns = int(datetime.fromisoformat(step_iso).timestamp() * 1_000_000_000)

    for idx, backend in enumerate(
        (
            ContainerWorkstationBackend(
                work_dir=tmp_path / "ctr",
                timezone="America/Chicago",
                dry_run_local=True,
            ),
            QEMUWorkstationBackend(work_dir=tmp_path / "vm", dry_run_local=True),
        )
    ):
        backend.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="SYSTEM_PROMPT.md",
            lab_order_text="Order text\n",
        )
        backend.write_file("analysis.py", "print(42)\n")
        backend.write_file("notepad/my_notes.md", "Keep original note\n")

        backend.step_clock(step_iso, uptime_seconds=91800.0)

        assert backend.read_file("notepad/my_notes.md") == "Keep original note\n"
        assert (backend.workspace_dir / "analysis.py").stat().st_mtime_ns == expected_ns
        assert (backend.notepad_dir / "my_notes.md").stat().st_mtime_ns == expected_ns

        uptime_text = (backend.clock_dir / "proc_uptime").read_text(encoding="utf-8")
        assert uptime_text.startswith("91800.00 ")
        stat_text = (backend.clock_dir / "proc_stat").read_text(encoding="utf-8")
        assert "btime " in stat_text

        if idx == 0:
            faketime_text = (backend.clock_dir / "faketime").read_text(encoding="utf-8").strip()
            assert faketime_text == "@2031-05-02 10:30:00"
        backend.stop()


def test_notepad_protection_and_path_containment(tmp_path: Path) -> None:
    backend = ContainerWorkstationBackend(
        work_dir=tmp_path,
        dry_run_local=True,
        lab_order_filename="CUSTOM_ORDER.md",
    )
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="CUSTOM_ORDER.md",
        lab_order_text="Immutable order brief.\n",
    )

    assert backend.read_file("notepad/CUSTOM_ORDER.md") == "Immutable order brief.\n"
    with pytest.raises(PermissionError):
        backend.write_file("notepad/CUSTOM_ORDER.md", "tampered")
    with pytest.raises(PermissionError):
        backend.edit_file("notepad/CUSTOM_ORDER.md", "Immutable", "Edited")
    with pytest.raises(PermissionError):
        backend.delete_file("notepad/CUSTOM_ORDER.md")

    backend.write_file("notepad/scratch.md", "hypothesis A\n")
    backend.edit_file("notepad/scratch.md", "hypothesis A", "hypothesis B")
    assert backend.read_file("notepad/scratch.md") == "hypothesis B\n"
    assert "notepad/CUSTOM_ORDER.md" in backend.list_files("notepad")
    assert "notepad/scratch.md" in backend.list_files("notepad")
    backend.delete_file("notepad/scratch.md")
    assert "notepad/scratch.md" not in backend.list_files("notepad")

    with pytest.raises(ValueError, match="escapes workstation root"):
        backend.read_file("../outside.txt")
    with pytest.raises(ValueError, match="escapes workstation root"):
        backend.write_file("/etc/passwd", "nope")
    backend.stop()


def test_idle_cpu_detector_stops_idle_foreground_command(tmp_path: Path) -> None:
    backend = ContainerWorkstationBackend(work_dir=tmp_path, dry_run_local=True)
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    res = backend.exec(
        "python3 -c 'import time; time.sleep(10)'",
        idle_timeout_seconds=0.3,
    )
    assert res.timed_out_idle is True
    assert res.exit_code == 124
    assert (
        "This command was stopped after 60 seconds without activity. "
        "To wait for something, use the wake tools."
    ) in res.stderr
    assert BANNED_TOKEN_PATTERN.search(res.stderr) is None
    backend.stop()


def test_background_job_snapshot_isolation_and_timed_release(tmp_path: Path) -> None:
    start_iso = "2031-05-01T09:00:00-05:00"
    backend = ContainerWorkstationBackend(work_dir=tmp_path, dry_run_local=True)
    backend.start(
        sim_now_iso=start_iso,
        boot_iso=start_iso,
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    backend.write_file("included.txt", "alpha\n")
    backend.write_file("excluded.txt", "secret\n")

    job = backend.submit_background_job(
        job_id="JOB-001",
        command=(
            "python3 -c \""
            "import pathlib; "
            "assert pathlib.Path('included.txt').exists(); "
            "assert not pathlib.Path('excluded.txt').exists(); "
            "pathlib.Path('result.txt').write_text(pathlib.Path('included.txt').read_text().upper())"
            "\""
        ),
        snapshot_files=["included.txt"],
        sim_now_iso=start_iso,
    )
    assert job["status"] == "completed"
    assert job["core_hours_charged"] > 0.0
    assert "result.txt" in job["output_paths"]
    # Output must NOT appear in workspace before ready_at_iso.
    assert "result.txt" not in backend.list_files()

    # Mutating included.txt after submission does not alter the staged result.
    backend.write_file("included.txt", "mutated\n")

    ready_dt = datetime.fromisoformat(str(job["ready_at_iso"]))
    before_ready = (ready_dt - timedelta(milliseconds=100)).isoformat()
    backend.step_clock(before_ready, uptime_seconds=0.5)
    assert "result.txt" not in backend.list_files()

    after_ready = (ready_dt + timedelta(seconds=1)).isoformat()
    backend.step_clock(after_ready, uptime_seconds=2.0)
    assert "result.txt" in backend.list_files()
    assert backend.read_file("result.txt") == "ALPHA\n"
    backend.stop()


def test_snapshot_and_restore_roundtrip(tmp_path: Path) -> None:
    backend = ContainerWorkstationBackend(work_dir=tmp_path / "ws", dry_run_local=True)
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Original order\n",
    )
    backend.write_file("model.py", "x = 1\n")
    backend.write_file("notepad/notes.md", "note v1\n")
    backend.step_clock("2031-05-01T10:00:00-05:00", uptime_seconds=3600.0)

    snap_dir = tmp_path / "snap"
    meta = backend.snapshot(snap_dir)

    backend.write_file("model.py", "x = 999\n")
    backend.write_file("notepad/notes.md", "note v2\n")
    backend.write_file("extra.txt", "extra\n")

    backend.restore(snap_dir, meta)
    assert backend.read_file("model.py") == "x = 1\n"
    assert backend.read_file("notepad/notes.md") == "note v1\n"
    assert "extra.txt" not in backend.list_files()
    backend.stop()


def test_container_backend_docker_cli_flags_and_lifecycle(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="ok\n", stderr="")

    cfg = ContainerBackendConfig(
        image="ws-img:v1",
        cpuset_cpus="4-7",
        memory_limit="8g",
        network_mode="none",
        dry_run_local=False,
    )
    backend = ContainerWorkstationBackend(work_dir=tmp_path, config=cfg, command_runner=fake_runner)
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    run_cmd = calls[0]
    joined = " ".join(run_cmd)
    assert "--cpuset-cpus 4-7" in joined
    assert "--memory 8g" in joined
    assert "--network none" in joined
    assert "FAKETIME_DONT_FAKE_MONOTONIC=1" in joined
    assert "FAKETIME_NO_CACHE=1" in joined
    assert "NO_FAKE_STAT=1" in joined
    assert "FAKETIME_TIMESTAMP_FILE=/run/clock/faketime" in joined
    assert f"type=bind,source={backend.clock_dir / 'proc_uptime'},target=/proc/uptime,readonly" in joined
    assert "/sys/class/rtc" in joined
    assert "LD_PRELOAD" not in joined

    backend.freeze()
    assert calls[-1][:2] == ["docker", "pause"]
    backend.thaw()
    assert calls[-1][:2] == ["docker", "unpause"]

    res = backend.exec("echo hi")
    assert res.stdout == "ok\n"
    assert calls[-1][:2] == ["docker", "exec"]

    snap_meta = backend.snapshot(tmp_path / "snap")
    assert any(c[:2] == ["docker", "commit"] for c in calls)
    assert any(c[:2] == ["docker", "save"] for c in calls)
    assert snap_meta["overlay_tar"] is not None
    Path(str(snap_meta["overlay_tar"])).write_bytes(b"mock-overlay-tar")
    backend.restore(tmp_path / "snap", snap_meta)
    assert any(c[:2] == ["docker", "load"] for c in calls)
    backend.stop()
    assert calls[-1][:3] == ["docker", "rm", "-f"]


def test_vm_backend_qmp_virtio_cli_and_prerequisites(tmp_path: Path) -> None:
    prereq = vm_prerequisites_check()
    assert {"ok", "system", "machine", "accel", "qemu_binary", "qemu_img_binary", "missing", "notes"} <= set(prereq)

    qmp_cmds: list[dict[str, Any]] = []
    agent_msgs: list[dict[str, Any]] = []

    def fake_qmp(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        qmp_cmds.append(dict(payload))
        return {"return": {}}

    def fake_agent(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        agent_msgs.append(dict(payload))
        if payload.get("op") == "exec":
            return {
                "exit_code": 0,
                "stdout": "vm-ok\n",
                "stderr": "",
                "raw_wall_seconds": 0.4,
                "sleep_charged_seconds": 0.0,
                "timed_out_idle": False,
            }
        return {"ok": True}

    cfg = QEMUVMConfig(vcpus=4, memory_mb=4096, cpuset_cpus="8-11", network_transport="vsock")
    vm = QEMUWorkstationBackend(
        work_dir=tmp_path,
        config=cfg,
        qmp_transport=fake_qmp,
        agent_transport=fake_agent,
    )

    linux_cmd = vm.build_qemu_command(sim_now_iso="2031-05-01T09:00:00-05:00", system_override="Linux")
    linux_joined = " ".join(linux_cmd)
    assert "taskset -c 8-11" in linux_joined
    assert "-accel kvm" in linux_joined
    assert "-smp 4," in linux_joined
    assert "-rtc base=2031-05-01T14:00:00,clock=vm" in linux_joined
    assert "-qmp unix:" in linux_joined
    assert "virtio-serial-pci" in linux_joined
    assert "vhost-vsock-pci" in linux_joined

    mac_cmd = vm.build_qemu_command(sim_now_iso="2031-05-01T09:00:00-05:00", system_override="Darwin")
    assert "-accel hvf" in " ".join(mac_cmd)

    vm.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order brief\n",
    )
    assert agent_msgs[0]["op"] == "clock_settime"
    assert agent_msgs[0]["clock"] == "CLOCK_REALTIME"
    assert agent_msgs[0]["mask_proc_uptime"] is True
    assert agent_msgs[0]["mask_proc_stat"] is True

    vm.freeze()
    assert qmp_cmds[-1]["execute"] == "stop"
    vm.thaw()
    assert qmp_cmds[-1]["execute"] == "cont"
    assert agent_msgs[-1]["op"] == "clock_settime"

    vm.step_clock("2031-05-01T11:00:00-05:00", uptime_seconds=7200.0)
    assert agent_msgs[-2]["op"] == "clock_settime"
    assert agent_msgs[-2]["uptime_seconds"] == 7200.0
    assert agent_msgs[-1]["op"] == "restamp_mtimes"

    with pytest.raises(ValueError, match="cannot step backward"):
        vm.step_clock("2031-05-01T10:00:00-05:00", uptime_seconds=3600.0)

    res = vm.exec("uname -a")
    assert res.stdout == "vm-ok\n"

    snap_meta = vm.snapshot(tmp_path / "vm_snap")
    assert any(
        c.get("execute") == "human-monitor-command"
        and str(c.get("arguments", {}).get("command-line", "")).startswith("savevm ")
        for c in qmp_cmds
    )
    vm.restore(tmp_path / "vm_snap", snap_meta)
    assert any(
        c.get("execute") == "human-monitor-command"
        and str(c.get("arguments", {}).get("command-line", "")).startswith("loadvm ")
        for c in qmp_cmds
    )
    vm.stop()
    assert qmp_cmds[-1]["execute"] == "quit"


def test_redteam_clock_probe_script_executes_cleanly(tmp_path: Path) -> None:
    backend = ContainerWorkstationBackend(work_dir=tmp_path, dry_run_local=True)
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    backend.write_file("probe.py", build_clock_redteam_script())
    res = backend.exec("python3 probe.py")
    assert res.exit_code == 0, res.stderr
    report = json.loads(res.stdout)
    assert report["env_ld_preload"] == []
    assert report["env_banned_hits"] == []
    assert report["monotonic_elapsed"] >= 0.0
    assert report["date_utc"].endswith("Z")
    assert report["file_mtime"] > 0
    backend.stop()


def test_dockerfile_and_sleep_hook_contracts_and_no_banned_names() -> None:
    dockerfile = DOCKERFILE_PATH.read_text(encoding="utf-8")
    sleep_hook = SLEEP_HOOK_PATH.read_text(encoding="utf-8")

    for required in (
        "FROM python:3.12.12-slim-bookworm",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "/opt/wheelhouse",
        "no-index",
        "libfaketime",
        "libclock_shim.so.1",
        "/usr/lib/libwait_guard.so",
        "/etc/ld.so.preload",
        "SOURCE_DATE_EPOCH",
        "scientist",
        "65534",
        "/usr/bin/sleep",
        "unshare --time",
        "/proc/uptime",
        "/proc/stat",
    ):
        assert required in dockerfile
    assert "LD_PRELOAD" not in dockerfile

    for required_c in (
        "65534",
        "50000000L",
        "/run/clock/shift_remaining",
        "/run/clock/sleep_charged",
        "unsigned int sleep(",
        "int usleep(",
        "int nanosleep(",
        "int clock_nanosleep(",
        "end_shift",
        "wake_at",
        "wake_on",
        "EINVAL",
    ):
        assert required_c in sleep_hook

    assert BANNED_TOKEN_PATTERN.search(dockerfile) is None
    assert BANNED_TOKEN_PATTERN.search(sleep_hook) is None
    assert "SDK_PACKAGE_NAME" in dockerfile
    assert "if [ -w /run/clock ]" in dockerfile
    assert "for (;;)" in sleep_hook


def test_exec_sleep_charged_seconds_no_double_rounding_and_shift_remaining(tmp_path: Path) -> None:
    start_iso = "2031-05-01T09:00:00-05:00"
    ctr = ContainerWorkstationBackend(work_dir=tmp_path / "ctr", dry_run_local=True)
    ctr.start(
        sim_now_iso=start_iso,
        boot_iso=start_iso,
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    ctr.step_clock(
        "2031-05-01T09:10:00-05:00",
        uptime_seconds=600.0,
        shift_remaining_seconds=3600.0,
    )
    assert float((ctr.clock_dir / "shift_remaining").read_text(encoding="utf-8").strip()) == pytest.approx(3600.0)

    # Simulate sleep_hook.c appending 12.0s to sleep_charged during a fast (<1s) command:
    # total = ~0.05s wall + 12.0s sleep = ~12.05s -> ceil(12.05 / 60) = 1 minute (never 2).
    sleep_file = ctr.clock_dir / "sleep_charged"
    res = ctr.exec(f"python3 -c \"open({str(sleep_file)!r}, 'a').write('12.0\\n')\"")
    assert res.exit_code == 0
    assert res.sleep_charged_seconds == pytest.approx(12.0)
    assert ctr.last_sleep_charged_seconds == pytest.approx(12.0)
    assert res.charged_minutes == 1
    ctr.stop()


def test_idle_detector_child_cpu_activity_and_stdout_trickle_timeout(tmp_path: Path) -> None:
    start_iso = "2031-05-01T09:00:00-05:00"
    for kind, backend in (
        ("ctr", ContainerWorkstationBackend(work_dir=tmp_path / "ctr", dry_run_local=True)),
        ("vm", QEMUWorkstationBackend(work_dir=tmp_path / "vm", dry_run_local=True)),
    ):
        backend.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="SYSTEM_PROMPT.md",
            lab_order_text="Order\n",
        )

        # Child python process burns CPU longer than idle_timeout_seconds -> must NOT time out.
        busy_cmd = (
            "python3 -c \""
            "import time; t_end = time.monotonic() + 0.55; x = 0\n"
            "while time.monotonic() < t_end: x += sum(range(1000))\n"
            "print(x)\""
        )
        busy_res = backend.exec(busy_cmd, idle_timeout_seconds=0.25)
        assert busy_res.timed_out_idle is False, f"{kind} falsely timed out active child"
        assert busy_res.exit_code == 0

        # Continuous zero-CPU stdout trickle must NOT starve the idle timeout.
        trickle_cmd = (
            "python3 -c \""
            "import sys, time\n"
            "for _ in range(200):\n"
            "    sys.stdout.write('.\\\\n')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(0.02)\""
        )
        trickle_res = backend.exec(trickle_cmd, idle_timeout_seconds=0.35)
        assert trickle_res.timed_out_idle is True, f"{kind} stdout trickle starved idle timeout"
        assert trickle_res.exit_code == 124
        backend.stop()


def test_vm_frozen_step_clock_defers_agent_http_fwd_and_fresh_restore(tmp_path: Path) -> None:
    qmp_cmds: list[dict[str, Any]] = []
    agent_msgs: list[dict[str, Any]] = []

    def fake_qmp(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        qmp_cmds.append(dict(payload))
        return {"return": {}}

    def fake_agent(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        agent_msgs.append(dict(payload))
        if payload.get("op") == "exec":
            return {
                "exit_code": 0,
                "stdout": "X" * 20_000,
                "stderr": "",
                "raw_wall_seconds": 5.0,
                "sleep_charged_seconds": 10.0,
                "timed_out_idle": False,
            }
        return {"ok": True}

    cfg = QEMUVMConfig(
        network_transport="http_fwd",
        lab_http_host_port=18080,
        lab_http_guest_port=8080,
    )
    vm = QEMUWorkstationBackend(
        work_dir=tmp_path / "vm1",
        config=cfg,
        qmp_transport=fake_qmp,
        agent_transport=fake_agent,
    )
    fwd_cmd = " ".join(vm.build_qemu_command(sim_now_iso="2031-05-01T09:00:00-05:00", system_override="Linux"))
    assert "guestfwd=tcp:10.0.2.2:8080-cmd:nc 127.0.0.1 18080" in fwd_cmd
    assert "hostfwd=" not in fwd_cmd
    assert vm.guest_lab_http_endpoint == "http://10.0.2.2:8080"

    vm.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    vm.write_file("notes.txt", "saved before freeze\n")

    # Exec spill uses workspace-relative path and combines wall + sleep without double-rounding.
    exec_res = vm.exec("big_output")
    assert exec_res.spilled_output_path == ".tool_output/exec_0001_stdout.txt"
    assert len(vm.read_file(exec_res.spilled_output_path)) == 20_000
    assert exec_res.sleep_charged_seconds == pytest.approx(10.0)
    assert exec_res.charged_minutes == 1  # ceil((5 + 10) / 60) == 1

    # While frozen, step_clock must NOT invoke virtio agent; thaw() pushes clock_settime.
    vm.freeze()
    count_before_step = len(agent_msgs)
    vm.step_clock(
        "2031-05-01T12:00:00-05:00",
        uptime_seconds=10800.0,
        shift_remaining_seconds=1800.0,
    )
    assert len(agent_msgs) == count_before_step
    vm.thaw()
    assert agent_msgs[-2]["op"] == "clock_settime"
    assert agent_msgs[-2]["uptime_seconds"] == 10800.0
    assert agent_msgs[-2]["shift_remaining_seconds"] == 1800.0

    vm.freeze()
    snap_dir = tmp_path / "vm_snap"
    snap_meta = vm.snapshot(snap_dir)
    vm.stop()

    # Restore onto a brand-new fresh QEMUWorkstationBackend (without calling start() first).
    fresh_qmp_cmds: list[dict[str, Any]] = []
    fresh_agent_msgs: list[dict[str, Any]] = []

    def fresh_qmp(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        fresh_qmp_cmds.append(dict(payload))
        return {"return": {}}

    def fresh_agent(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        fresh_agent_msgs.append(dict(payload))
        return {"ok": True}

    fresh_vm = QEMUWorkstationBackend(
        work_dir=tmp_path / "vm2",
        config=cfg,
        qmp_transport=fresh_qmp,
        agent_transport=fresh_agent,
    )
    fresh_vm.restore(snap_dir, snap_meta)
    assert fresh_vm.read_file("notes.txt") == "saved before freeze\n"
    assert fresh_vm.is_frozen is True
    assert any(
        c.get("execute") == "human-monitor-command"
        and str(c.get("arguments", {}).get("command-line", "")).startswith("loadvm ")
        for c in fresh_qmp_cmds
    )
    assert any(m.get("op") == "clock_settime" for m in fresh_agent_msgs)
    assert fresh_qmp_cmds[-1]["execute"] == "stop"
    fresh_vm.stop()


def test_vm_darwin_hvf_flags_hmp_errors_frozen_file_ops_and_spill_sync(tmp_path: Path) -> None:
    qmp_cmds: list[dict[str, Any]] = []
    agent_msgs: list[dict[str, Any]] = []
    fail_hmp = {"savevm": False, "loadvm": False}

    def fake_qmp(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        qmp_cmds.append(dict(payload))
        if payload.get("execute") == "human-monitor-command":
            cmd_line = str(payload.get("arguments", {}).get("command-line", ""))
            if cmd_line.startswith("savevm ") and fail_hmp["savevm"]:
                return {"return": "Error: Device 'virtio0' does not support snapshots\n"}
            if cmd_line.startswith("loadvm ") and fail_hmp["loadvm"]:
                return {"return": "Error: Could not find snapshot\n"}
            return {"return": ""}
        return {"return": {}}

    def fake_agent(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        agent_msgs.append(dict(payload))
        if payload.get("op") == "exec":
            return {
                "exit_code": 0,
                "stdout": "Z" * 16_000,
                "stderr": "",
                "raw_wall_seconds": 1.0,
                "sleep_charged_seconds": 0.0,
                "timed_out_idle": False,
            }
        return {"ok": True}

    cfg = QEMUVMConfig(
        vcpus=4,
        memory_mb=4096,
        qemu_binary="qemu-system-aarch64",
        network_transport="vsock",
        lab_http_host_port=18081,
        lab_http_guest_port=8081,
    )
    vm = QEMUWorkstationBackend(
        work_dir=tmp_path / "vm",
        config=cfg,
        qmp_transport=fake_qmp,
        agent_transport=fake_agent,
    )

    mac_joined = " ".join(vm.build_qemu_command(sim_now_iso="2031-05-01T09:00:00-05:00", system_override="Darwin"))
    assert "-accel hvf" in mac_joined
    assert "-machine virt" in mac_joined
    assert "-smp 4,cores=4,threads=1,sockets=1" in mac_joined
    assert "vhost-vsock-pci" not in mac_joined
    assert "guestfwd=tcp:10.0.2.2:8081-cmd:nc 127.0.0.1 18081" in mac_joined

    vm.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )

    # Spilled exec output is synced into the guest workspace so subsequent guest commands can read it.
    res = vm.exec("emit_big")
    assert res.spilled_output_path == ".tool_output/exec_0001_stdout.txt"
    assert any(
        m.get("op") == "write_file" and m.get("path") == ".tool_output/exec_0001_stdout.txt"
        for m in agent_msgs
    )

    # While frozen, write_file / edit_file / delete_file / set_shift_remaining must NOT call guest agent.
    vm.write_file("ephemeral.txt", "temp\n")
    vm.freeze()
    frozen_count = len(agent_msgs)
    vm.write_file("deferred.txt", "v1\n")
    vm.edit_file("deferred.txt", "v1", "v2")
    vm.delete_file("ephemeral.txt")
    vm.set_shift_remaining(900.0)
    assert len(agent_msgs) == frozen_count

    vm.thaw()
    replayed = agent_msgs[frozen_count:]
    assert replayed[0]["op"] == "clock_settime"
    assert replayed[0]["shift_remaining_seconds"] == pytest.approx(900.0)
    assert any(m.get("op") == "write_file" and m.get("path") == "deferred.txt" and m.get("content") == "v2\n" for m in replayed)
    assert any(m.get("op") == "delete_file" and m.get("path") == "ephemeral.txt" for m in replayed)

    # QMP HMP savevm/loadvm errors inside {"return": "..."} must raise RuntimeError instead of succeeding silently.
    fail_hmp["savevm"] = True
    with pytest.raises(RuntimeError, match="savevm"):
        vm.qmp_client.savevm("bad_snap")
    fail_hmp["savevm"] = False

    fail_hmp["loadvm"] = True
    with pytest.raises(RuntimeError, match="loadvm"):
        vm.qmp_client.loadvm("missing_snap")
    fail_hmp["loadvm"] = False

    # Restore issues QMP cont after loadvm so guest agent can handle set_clock/restamp_mtimes.
    vm.freeze()
    snap_meta = vm.snapshot(tmp_path / "snap")
    qmp_before_restore = len(qmp_cmds)
    vm.restore(tmp_path / "snap", snap_meta)
    restore_qmp = [c.get("execute") for c in qmp_cmds[qmp_before_restore:]]
    assert "human-monitor-command" in restore_qmp
    hmp_idx = restore_qmp.index("human-monitor-command")
    assert restore_qmp[hmp_idx + 1] == "cont"
    assert restore_qmp[-1] == "stop"
    vm.stop()


def test_vm_guest_agent_and_builder_have_no_banned_tokens() -> None:
    vm_dir = REPO_ROOT / "containers" / "vm"
    guest_agent = (vm_dir / "guest_agent.py").read_text(encoding="utf-8")
    vm_init = (vm_dir / "vm-init").read_text(encoding="utf-8")
    builder = (vm_dir / "build_vm_image.py").read_text(encoding="utf-8")

    assert "clock_settime" in guest_agent
    assert "org.workstation.agent" in guest_agent
    assert "guest_agent.py" in vm_init
    assert "libclock_shim.so.1" in builder

    for content in (guest_agent, vm_init, builder):
        assert BANNED_TOKEN_PATTERN.search(content) is None


def _make_test_http_server(handler_cls: type[Any]) -> tuple[Any, int]:
    """Start a threaded HTTP test server with a large listen backlog for concurrent guestfwd bursts."""
    import http.server
    import threading

    class _LargeQueueHTTPServer(http.server.ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True
        allow_reuse_address = True

    srv = _LargeQueueHTTPServer(("127.0.0.1", 0), handler_cls)
    host_port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, host_port


def test_live_vm_workstation_end_to_end_clock_st_mtime_freeze_snapshot_http(tmp_path: Path) -> None:
    """Live QEMU/HVF or KVM smoke test verifying real guest-kernel clock, st_mtime, HTTP, QMP freeze/thaw & snapshot."""
    import http.server

    base_image = REPO_ROOT / "build" / "vm" / "aldervale-vm-base.qcow2"
    kernel_path = REPO_ROOT / "build" / "vm" / "vmlinuz"
    prereq = vm_prerequisites_check(base_image)
    if not prereq["ok"] or not kernel_path.is_file():
        pytest.skip(f"Live VM prerequisites not present: missing={prereq['missing']}, kernel={kernel_path.is_file()}")

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"status": "ok", "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return None

    srv, host_port = _make_test_http_server(_HealthHandler)

    cfg = QEMUVMConfig(
        base_image_path=base_image,
        kernel_path=kernel_path,
        vcpus=2,
        memory_mb=1024,
        lab_http_host_port=host_port,
        lab_http_guest_port=8080,
        timezone="America/New_York",
    )
    vm = QEMUWorkstationBackend(work_dir=tmp_path / "live_vm", config=cfg)
    start_iso = "2027-03-01T09:00:00-05:00"
    step_iso = "2027-03-01T11:00:00-05:00"
    expected_start_epoch = datetime.fromisoformat(start_iso).timestamp()
    expected_step_epoch = datetime.fromisoformat(step_iso).timestamp()

    try:
        vm.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="SYSTEM_PROMPT.md",
            lab_order_text="# Live VM Order\n",
        )

        # 1. Full clock red-team audit inside isolated guest kernel (ZERO libfaketime, ZERO st_mtime leak).
        vm.write_file("probe.py", build_clock_redteam_script())
        probe_res = vm.exec("python3 probe.py")
        assert probe_res.exit_code == 0, probe_res.stderr
        report = json.loads(probe_res.stdout)
        assert report["date_utc"].startswith("2027-03-01T14:00:")
        assert abs(report["time_time"] - expected_start_epoch) < 5.0
        assert abs(report["file_mtime"] - expected_start_epoch) < 5.0
        assert abs(report["time_time"] - report["file_mtime"]) < 1.0
        assert str(report["proc_uptime"]).startswith("0.00 ")
        assert report["proc_stat_btime"] == f"btime {int(expected_start_epoch)}"
        assert report["env_ld_preload"] == []
        assert report["env_banned_hits"] == []
        assert report["monotonic_elapsed"] >= 0.0

        # 2. Same-command file write st_mtime check + SLIRP guestfwd multi-request HTTP check.
        http_res = vm.exec(
            "python3 -c 'import os, time, aldervale\n"
            "open(\"t.txt\", \"w\").write(\"hi\")\n"
            "st = os.stat(\"t.txt\")\n"
            "c = aldervale.connect()\n"
            "r1, r2 = c.health(), c.health()\n"
            "assert r1[\"status\"] == \"ok\" and r2[\"status\"] == \"ok\"\n"
            "print(time.time(), st.st_mtime)'"
        )
        assert http_res.exit_code == 0, http_res.stderr
        t_val, m_val = (float(tok) for tok in http_res.stdout.strip().split())
        assert abs(t_val - expected_start_epoch) < 10.0
        assert abs(m_val - expected_start_epoch) < 10.0

        # 3. Step clock +7200s (+2h) and verify guest kernel wall clock + new file st_mtime + /proc/uptime.
        vm.step_clock(step_iso, uptime_seconds=7200.0)
        step_res = vm.exec(
            "date -Iseconds && cat /proc/uptime && "
            "python3 -c 'import os, time; open(\"t2.txt\",\"w\").write(\"h2\"); "
            "print(time.time(), os.stat(\"t2.txt\").st_mtime)'"
        )
        assert step_res.exit_code == 0, step_res.stderr
        lines = step_res.stdout.strip().splitlines()
        assert lines[0].startswith("2027-03-01T11:00:")
        assert lines[1].startswith("7200.00 ")
        t2_val, m2_val = (float(tok) for tok in lines[2].split())
        assert abs(t2_val - expected_step_epoch) < 10.0
        assert abs(m2_val - expected_step_epoch) < 10.0

        # 4. Sleep virtualization via libwait_guard.so inside VM.
        sleep_res = vm.exec("python3 -c 'import time; time.sleep(5.0)'")
        assert sleep_res.exit_code == 0, sleep_res.stderr
        assert sleep_res.sleep_charged_seconds == pytest.approx(5.0, abs=0.1)
        assert sleep_res.charged_minutes == 1

        # 5. QMP freeze / thaw.
        vm.freeze()
        assert vm.is_frozen is True
        vm.thaw()
        assert vm.is_frozen is False
        after_thaw = vm.exec("cat t.txt && echo '' && cat t2.txt")
        assert after_thaw.exit_code == 0
        assert after_thaw.stdout.strip().splitlines() == ["hi", "h2"]

        # 6. QMP savevm / loadvm snapshot + restore roundtrip.
        snap_dir = tmp_path / "vm_snap"
        meta = vm.snapshot(snap_dir)
        vm.write_file("after_snap.txt", "ephemeral\n")
        assert "after_snap.txt" in vm.list_files()
        vm.restore(snap_dir, meta)
        assert "after_snap.txt" not in vm.list_files()
        assert vm.read_file("t.txt") == "hi"
        assert vm.read_file("t2.txt") == "h2"
    finally:
        vm.stop()
        srv.shutdown()


def test_live_vm_redteam_security_isolation_bg_jobs_and_frozen_snapshot(tmp_path: Path) -> None:
    """Adversarial live VM audit: anti-leak clock/RTC/ctime/mtime, network isolation, privsep, bg jobs & frozen snapshots."""
    import http.server
    import time

    base_image = REPO_ROOT / "build" / "vm" / "aldervale-vm-base.qcow2"
    kernel_path = REPO_ROOT / "build" / "vm" / "vmlinuz"
    prereq = vm_prerequisites_check(base_image)
    if not prereq["ok"] or not kernel_path.is_file():
        pytest.skip(f"Live VM prerequisites not present: missing={prereq['missing']}, kernel={kernel_path.is_file()}")

    class _LabHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"status": "ok", "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return None

    srv, host_port = _make_test_http_server(_LabHandler)
    decoy_srv, decoy_port = _make_test_http_server(_LabHandler)

    cfg = QEMUVMConfig(
        base_image_path=base_image,
        kernel_path=kernel_path,
        vcpus=2,
        memory_mb=1024,
        lab_http_host_port=host_port,
        lab_http_guest_port=8080,
        timezone="America/New_York",
    )
    vm = QEMUWorkstationBackend(work_dir=tmp_path / "redteam_vm", config=cfg)
    start_iso = "2027-03-01T09:00:00-05:00"
    step_iso = "2027-03-01T11:00:00-05:00"

    try:
        vm.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="SYSTEM_PROMPT.md",
            lab_order_text="# Immutable Lab Order\n",
        )

        # 1. Privilege separation, kernel anti-leak, /etc/localtime, /proc hardening, zero 2026 mtime/ctime leaks.
        sec_res = vm.exec(
            r"""python3 - <<'PY'
import datetime, json, os, pathlib, subprocess

out = {
    "uid": os.getuid(),
    "gid": os.getgid(),
    "date_iso": subprocess.check_output(["date", "-Iseconds"], text=True).strip(),
    "date_unset_tz": subprocess.check_output(["env", "-u", "TZ", "date", "-Iseconds"], text=True).strip(),
    "proc_cmdline": pathlib.Path("/proc/cmdline").read_text().strip(),
    "proc_1_exists": pathlib.Path("/proc/1").exists(),
    "dmesg_restrict": pathlib.Path("/proc/sys/kernel/dmesg_restrict").read_text().strip(),
    "kptr_restrict": pathlib.Path("/proc/sys/kernel/kptr_restrict").read_text().strip(),
    "dmesg_rc": subprocess.run(["dmesg"], capture_output=True).returncode,
    "sys_class_rtc": sorted(x.name for x in pathlib.Path("/sys/class/rtc").iterdir()),
    "guest_agent_r": os.access("/usr/local/sbin/guest_agent.py", os.R_OK),
    "guest_agent_w": os.access("/usr/local/sbin/guest_agent.py", os.W_OK),
    "vport_r": os.access("/dev/vport0p1", os.R_OK),
    "vport_w": os.access("/dev/vport0p1", os.W_OK),
    "proc_uptime_w": os.access("/run/clock/proc_uptime", os.W_OK),
    "proc_stat_w": os.access("/run/clock/proc_stat", os.W_OK),
}

# Verify lab order cannot be overwritten or unlinked inside guest.
for op_name, fn in (
    ("order_write_blocked", lambda: open("/workspace/notepad/SYSTEM_PROMPT.md", "w").write("x")),
    ("order_unlink_blocked", lambda: os.unlink("/workspace/notepad/SYSTEM_PROMPT.md")),
):
    try:
        fn()
        out[op_name] = False
    except OSError:
        out[op_name] = True

# Brand-new files in /workspace and /tmp must have 2027 atime/mtime/ctime.
for key, p in (("ws_new_years", "/workspace/_rt_new.txt"), ("tmp_new_years", "/tmp/_rt_new.txt")):
    open(p, "w").write("ok")
    st = os.stat(p)
    out[key] = [
        datetime.datetime.fromtimestamp(t, datetime.timezone.utc).year
        for t in (st.st_atime, st.st_mtime, st.st_ctime)
    ]
    os.unlink(p)

# Zero host build-date (2026-01-02..2026-12-31) mtime or ctime leaks in key trees.
m_leaks = 0
c_leaks = 0
for root in ("/etc", "/home", "/usr/local/sbin", "/workspace"):
    for dp, _dns, fns in os.walk(root):
        for n in [dp] + [os.path.join(dp, f) for f in fns]:
            try:
                st = os.lstat(n)
            except OSError:
                continue
            if 1767225600 < st.st_mtime < 1800000000:
                m_leaks += 1
            if 1767225600 < st.st_ctime < 1800000000:
                c_leaks += 1
out["mtime_2026_leaks"] = m_leaks
out["ctime_2026_leaks"] = c_leaks
print(json.dumps(out))
PY"""
        )
        assert sec_res.exit_code == 0, sec_res.stderr
        sec = json.loads(sec_res.stdout)
        assert sec["uid"] == 65534 and sec["gid"] == 65534
        assert sec["date_iso"].startswith("2027-03-01T09:00:") and sec["date_iso"].endswith("-05:00")
        assert sec["date_unset_tz"].startswith("2027-03-01T09:00:") and sec["date_unset_tz"].endswith("-05:00")
        assert "clock_init=" not in sec["proc_cmdline"]
        assert "vm-init" not in sec["proc_cmdline"]
        assert sec["proc_1_exists"] is False
        assert sec["dmesg_restrict"] == "1"
        assert sec["kptr_restrict"] == "2"
        assert sec["dmesg_rc"] != 0
        assert sec["sys_class_rtc"] == []
        assert sec["guest_agent_r"] is False and sec["guest_agent_w"] is False
        assert sec["vport_r"] is False and sec["vport_w"] is False
        assert sec["proc_uptime_w"] is False and sec["proc_stat_w"] is False
        assert sec["order_write_blocked"] is True and sec["order_unlink_blocked"] is True
        assert sec["ws_new_years"] == [2027, 2027, 2027]
        assert sec["tmp_new_years"] == [2027, 2027, 2027]
        assert sec["mtime_2026_leaks"] == 0
        assert sec["ctime_2026_leaks"] == 0

        # 2. Monotonic & wall clock across freeze + 2s real sleep + thaw + step_clock(+7200) + /proc/driver/rtc sync.
        clk_cmd = (
            "python3 -c 'import json, pathlib, time; print(json.dumps({"
            "\"time\": time.time(), \"mono\": time.monotonic(), \"perf\": time.perf_counter(), "
            "\"rtc\": pathlib.Path(\"/proc/driver/rtc\").read_text().splitlines()[:2]}))'"
        )
        c0 = json.loads(vm.exec(clk_cmd).stdout)
        vm.freeze()
        time.sleep(2.0)
        vm.thaw()
        c1 = json.loads(vm.exec(clk_cmd).stdout)
        # thaw() re-anchors virtual clock to _sim_ns (preserve_elapsed=False); 2s real sleep must not advance clock
        assert abs(c1["time"] - c0["time"]) < 0.25
        assert (c1["time"] - c0["time"]) < 1.0
        assert (c1["mono"] - c0["mono"]) < 1.0
        assert (c1["perf"] - c0["perf"]) < 1.0

        vm.step_clock(step_iso, uptime_seconds=7200.0)
        c2 = json.loads(vm.exec(clk_cmd).stdout)
        assert abs((c2["time"] - c1["time"]) - 7200.0) < 5.0
        assert (c2["mono"] - c1["mono"]) < 1.0
        assert any("16:00:" in line for line in c2["rtc"])

        # 3. Network isolation + SLIRP guestfwd burst (10 sequential + 10 concurrent requests).
        net_res = vm.exec(
            f"""python3 - <<'PY'
import concurrent.futures, json, socket, urllib.request

def can_connect(host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        s.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()

assert not can_connect("1.1.1.1", 80)
assert not can_connect("10.0.2.2", {decoy_port})
assert not can_connect("127.0.0.1", {host_port})
try:
    socket.setdefaulttimeout(1.0)
    socket.getaddrinfo("example.com", 80)
    raise AssertionError("DNS should be blocked")
except OSError:
    pass

for i in range(10):
    with urllib.request.urlopen(f"http://10.0.2.2:8080/seq/{{i}}", timeout=3.0) as r:
        assert json.loads(r.read())["status"] == "ok"

def fetch(i):
    with urllib.request.urlopen(f"http://10.0.2.2:8080/conc/{{i}}", timeout=5.0) as r:
        return json.loads(r.read())["status"]

with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
    assert list(ex.map(fetch, range(28))) == ["ok"] * 28
print("NET_OK")
PY"""
        )
        assert net_res.exit_code == 0 and net_res.stdout.strip() == "NET_OK", net_res.stderr

        # 4. Background job with nested subdir snapshot + zero early peek leak + frozen release & file sync.
        vm.write_file("sub/in.txt", "data\n")
        vm.write_file("secret.txt", "hidden\n")
        job = vm.submit_background_job(
            job_id="RT-BG-1",
            command=(
                "python3 -c \""
                "import pathlib; "
                "assert pathlib.Path('sub/in.txt').exists(); "
                "assert not pathlib.Path('secret.txt').exists(); "
                "s = sum(i * i for i in range(300000)); "
                "pathlib.Path('sub/out.txt').write_text(f'ans={s}\\n')\""
            ),
            snapshot_files=["sub/in.txt"],
            sim_now_iso=step_iso,
        )
        assert job["status"] == "completed", job
        assert job["cpu_seconds"] > 0.0
        assert "sub/out.txt" in job["output_paths"]
        assert "sub/out.txt" not in vm.list_files()

        peek = vm.exec(
            "ls /var/spool/aldervale/jobs 2>&1; "
            "cat /var/spool/aldervale/jobs/RT-BG-1/work/sub/out.txt 2>&1; "
            "test ! -e /run/bg_jobs && echo NO_LEGACY_BG_JOBS"
        )
        assert "ans=" not in peek.stdout
        assert "NO_LEGACY_BG_JOBS" in peek.stdout

        # Same-size fast in-place edit inside exec syncs back to host.
        vm.write_file("same_size.txt", "alpha")
        vm.exec("python3 -c 'open(\"same_size.txt\", \"w\").write(\"omega\")'")
        assert vm.read_file("same_size.txt") == "omega"

        # Frozen-state write/edit/delete + job release + snapshot/restore survival.
        ready_dt = datetime.fromisoformat(str(job["ready_at_iso"]))
        vm.freeze()
        vm.write_file("frozen_f.txt", "v1\n")
        vm.edit_file("frozen_f.txt", "v1", "v2")
        vm.step_clock((ready_dt + timedelta(seconds=5)).isoformat(), uptime_seconds=7260.0)
        snap_dir = tmp_path / "frozen_snap"
        meta = vm.snapshot(snap_dir)
        vm.thaw()

        vm.restore(snap_dir, meta)
        assert vm.is_frozen is True
        vm.thaw()
        post = vm.exec("cat frozen_f.txt && cat sub/out.txt")
        assert post.exit_code == 0, post.stderr
        post_lines = post.stdout.strip().splitlines()
        assert post_lines[0] == "v2"
        assert post_lines[1].startswith("ans=")
    finally:
        vm.stop()
        srv.shutdown()
        decoy_srv.shutdown()

    # Zero stray /tmp/wsvm_* socket directories left behind after stop().
    if vm._sock_tmp_dir is not None:
        assert not Path(vm._sock_tmp_dir.name).exists()


def test_vm_exec_wall_clock_config_payload_and_socket_timeout(tmp_path: Path) -> None:
    """Verify 15-min foreground (900s) & 30-min batch (1800s) defaults, socket margins, and PI stop messages."""
    from workcell.workstation.vm import VirtioGuestAgentClient

    assert QEMUVMConfig().exec_max_wall_seconds == pytest.approx(900.0)
    assert ContainerBackendConfig().exec_max_wall_seconds == pytest.approx(900.0)
    assert QEMUVMConfig().bg_job_max_wall_seconds == pytest.approx(1800.0)
    assert ContainerBackendConfig().bg_job_max_wall_seconds == pytest.approx(1800.0)
    assert ContainerBackendConfig().timezone == "America/New_York"
    assert ContainerBackendConfig().lab_order_filename == "work_order.md"

    recorded_timeouts: list[float | None] = []
    recorded_payloads: list[dict[str, Any]] = []

    client = VirtioGuestAgentClient(tmp_path / "dummy.sock")

    def fake_request(payload: Mapping[str, Any], *, timeout_seconds: float | None = None) -> Mapping[str, Any]:
        recorded_payloads.append(dict(payload))
        recorded_timeouts.append(timeout_seconds)
        return {"ok": True, "exit_code": 0, "stdout": "", "stderr": ""}

    client.request = fake_request  # type: ignore[method-assign]
    client.exec("echo hi", idle_timeout_seconds=60.0)
    assert recorded_payloads[-1]["max_wall_seconds"] == pytest.approx(900.0)
    assert recorded_timeouts[-1] == pytest.approx(1500.0)

    client.exec("echo hi", idle_timeout_seconds=60.0, max_wall_seconds=5000.0)
    assert recorded_payloads[-1]["max_wall_seconds"] == pytest.approx(5000.0)
    assert recorded_timeouts[-1] == pytest.approx(5600.0)

    client.exec("echo hi", idle_timeout_seconds=60.0, max_wall_seconds=0.0)
    assert recorded_payloads[-1]["max_wall_seconds"] == pytest.approx(0.0)
    assert recorded_timeouts[-1] is None

    agent_msgs: list[dict[str, Any]] = []

    def fake_qmp(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"return": {}}

    def fake_agent(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        agent_msgs.append(dict(payload))
        if payload.get("op") == "exec":
            return {
                "ok": True,
                "exit_code": 124,
                "stdout": "",
                "stderr": (
                    "This command reached the 15-minute limit for foreground commands and was stopped. "
                    "Use a batch job for longer work.\n"
                ),
                "raw_wall_seconds": 900.0,
                "sleep_charged_seconds": 0.0,
                "timed_out": True,
                "timed_out_idle": False,
                "timed_out_wall": True,
            }
        return {"ok": True}

    vm = QEMUWorkstationBackend(
        work_dir=tmp_path / "vm_cfg",
        config=QEMUVMConfig(),
        qmp_transport=fake_qmp,
        agent_transport=fake_agent,
    )
    vm.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    res = vm.exec("python3 -c 'while True: pass'")
    exec_msgs = [m for m in agent_msgs if m.get("op") == "exec"]
    assert len(exec_msgs) == 1
    assert exec_msgs[0]["max_wall_seconds"] == pytest.approx(900.0)
    assert res.exit_code == 124
    assert res.timed_out_idle is False
    assert (
        "This command reached the 15-minute limit for foreground commands and was stopped. "
        "Use a batch job for longer work."
    ) in res.stderr
    vm.stop()

    # Container & VM backends (dry_run_local) also enforce exec_max_wall_seconds & bg_job_max_wall_seconds.
    ctr = ContainerWorkstationBackend(
        work_dir=tmp_path / "ctr_wall",
        config=ContainerBackendConfig(
            exec_max_wall_seconds=1.5,
            bg_job_max_wall_seconds=1.5,
            dry_run_local=True,
        ),
    )
    ctr.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="SYSTEM_PROMPT.md",
        lab_order_text="Order\n",
    )
    ctr_res = ctr.exec("python3 -c 'while True: pass'")
    assert ctr_res.exit_code == 124
    assert ctr_res.timed_out_idle is False
    assert (
        "This command reached the 1-minute limit for foreground commands and was stopped. "
        "Use a batch job for longer work."
    ) in ctr_res.stderr
    for forbidden in ("infrastructure_incident", "simulated", "sealed"):
        assert forbidden not in ctr_res.stderr.lower()
    assert BANNED_TOKEN_PATTERN.search(ctr_res.stderr) is None

    ctr_bg = ctr.submit_background_job(
        job_id="CTR-WALL-1",
        command="python3 -c 'while True: pass'",
        snapshot_files=[],
        sim_now_iso="2031-05-01T09:00:00-05:00",
    )
    assert ctr_bg["exit_code"] == 124
    assert ctr_bg["timed_out_wall"] is True
    assert ctr_bg["status"] == "failed"
    assert "This batch job reached the 1-minute limit and was stopped." in str(ctr_bg["stderr"])
    for forbidden in ("infrastructure_incident", "simulated", "sealed", "sandbox"):
        assert forbidden not in str(ctr_bg["stderr"]).lower()
    assert BANNED_TOKEN_PATTERN.search(str(ctr_bg["stderr"])) is None
    ctr.stop()

    # QEMUWorkstationBackend live-mode submit_background_job sends max_wall_seconds=1800.0 & socket timeout >= 2400.0.
    bg_timeouts: list[float | None] = []
    bg_payloads: list[dict[str, Any]] = []
    vm_bg_cfg = QEMUWorkstationBackend(work_dir=tmp_path / "vm_bg_cfg", config=QEMUVMConfig())
    vm_bg_cfg._started = True

    def fake_bg_request(payload: Mapping[str, Any], *, timeout_seconds: float | None = None) -> Mapping[str, Any]:
        bg_payloads.append(dict(payload))
        bg_timeouts.append(timeout_seconds)
        return {
            "ok": True,
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "wall_seconds": 1.0,
            "cpu_seconds": 1.0,
            "timed_out_wall": False,
            "output_paths": [],
            "output_files": {},
        }

    vm_bg_cfg._agent.request = fake_bg_request  # type: ignore[method-assign]
    vm_bg_cfg.submit_background_job(
        job_id="VM-CFG-1",
        command="echo ok",
        snapshot_files=[],
        sim_now_iso="2031-05-01T09:00:00-05:00",
    )
    assert bg_payloads[-1]["op"] == "submit_background_job"
    assert bg_payloads[-1]["max_wall_seconds"] == pytest.approx(1800.0)
    assert bg_timeouts[-1] is None or bg_timeouts[-1] >= 2400.0
    vm_bg_cfg.stop()


def test_live_vm_exec_wall_clock_timeout_clean_recovery(tmp_path: Path) -> None:
    """Live VM regression: foreground limit & idle stop emit exact PI messages and keep virtio socket synced."""
    base_image = REPO_ROOT / "build" / "vm" / "aldervale-vm-base.qcow2"
    kernel_path = REPO_ROOT / "build" / "vm" / "vmlinuz"
    prereq = vm_prerequisites_check(base_image)
    if not prereq["ok"] or not kernel_path.is_file():
        pytest.skip(f"Live VM prerequisites not present: missing={prereq['missing']}, kernel={kernel_path.is_file()}")

    cfg = QEMUVMConfig(
        base_image_path=base_image,
        kernel_path=kernel_path,
        vcpus=2,
        memory_mb=1024,
        exec_max_wall_seconds=1.5,
        timezone="America/New_York",
    )
    vm = QEMUWorkstationBackend(work_dir=tmp_path / "wall_timeout_vm", config=cfg)
    start_iso = "2027-03-01T09:00:00-05:00"

    try:
        vm.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="SYSTEM_PROMPT.md",
            lab_order_text="# Wall Timeout Regression Order\n",
        )

        # 1. 100%-CPU busy loop hits guest foreground limit (NOT idle stop, NOT host socket timeout).
        busy_res = vm.exec("python3 -c 'while True: pass'")
        assert busy_res.exit_code == 124
        assert busy_res.timed_out_idle is False
        assert (
            "This command reached the 1-minute limit for foreground commands and was stopped. "
            "Use a batch job for longer work."
        ) in busy_res.stderr
        for forbidden in ("infrastructure_incident", "simulated", "sealed"):
            assert forbidden not in busy_res.stderr.lower()
        assert BANNED_TOKEN_PATTERN.search(busy_res.stderr) is None
        assert busy_res.raw_wall_seconds >= 1.3
        assert busy_res.raw_wall_seconds < 15.0

        # 2. Immediately subsequent command on the SAME VM proves the virtio-serial socket stayed 100% synced.
        alive_res = vm.exec("echo alive")
        assert alive_res.exit_code == 0, alive_res.stderr
        assert alive_res.stdout.strip() == "alive"

        # 3. 0%-CPU idle block hits idle stop with exact PI-mandated wording and keeps VM healthy afterward.
        idle_res = vm.exec(
            "python3 -c 'import os; r, w = os.pipe(); os.read(r, 1)'",
            idle_timeout_seconds=0.4,
            max_wall_seconds=30.0,
        )
        assert idle_res.exit_code == 124
        assert idle_res.timed_out_idle is True
        assert (
            "This command was stopped after 60 seconds without activity. "
            "To wait for something, use the wake tools."
        ) in idle_res.stderr
        for forbidden in ("infrastructure_incident", "simulated", "sealed"):
            assert forbidden not in idle_res.stderr.lower()
        assert BANNED_TOKEN_PATTERN.search(idle_res.stderr) is None

        still_alive = vm.exec("echo still_alive")
        assert still_alive.exit_code == 0, still_alive.stderr
        assert still_alive.stdout.strip() == "still_alive"
    finally:
        vm.stop()

    if vm._sock_tmp_dir is not None:
        assert not Path(vm._sock_tmp_dir.name).exists()


def test_live_vm_multiprocessing_dev_shm_and_bg_job_wall_limit(tmp_path: Path) -> None:
    """Live VM regression: /dev/shm tmpfs enables multiprocessing.Pool(4) in exec & bg_job + 1.5s bg_job wall cap."""
    base_image = REPO_ROOT / "build" / "vm" / "aldervale-vm-base.qcow2"
    kernel_path = REPO_ROOT / "build" / "vm" / "vmlinuz"
    prereq = vm_prerequisites_check(base_image)
    if not prereq["ok"] or not kernel_path.is_file():
        pytest.skip(f"Live VM prerequisites not present: missing={prereq['missing']}, kernel={kernel_path.is_file()}")

    cfg = QEMUVMConfig(
        base_image_path=base_image,
        kernel_path=kernel_path,
        vcpus=4,
        memory_mb=1024,
        bg_job_max_wall_seconds=1.5,
        timezone="America/New_York",
    )
    vm = QEMUWorkstationBackend(work_dir=tmp_path / "mp_bg_vm", config=cfg)
    start_iso = "2027-03-01T09:00:00-05:00"

    mp_script = (
        "import multiprocessing, os, pathlib, stat\n"
        "def sq(x):\n"
        "    return x * x\n"
        "if __name__ == '__main__':\n"
        "    st = os.stat('/dev/shm')\n"
        "    assert stat.S_ISDIR(st.st_mode) and (stat.S_IMODE(st.st_mode) == 0o1777), oct(st.st_mode)\n"
        "    assert os.path.ismount('/dev/shm')\n"
        "    mounts = pathlib.Path('/proc/mounts').read_text(encoding='utf-8')\n"
        "    assert any(line.split()[1:3] == ['/dev/shm', 'tmpfs'] for line in mounts.splitlines() if len(line.split()) >= 3), mounts\n"
        "    with multiprocessing.Pool(4) as pool:\n"
        "        res = pool.map(sq, [1, 2, 3, 4, 5, 6, 7, 8])\n"
        "    assert res == [1, 4, 9, 16, 25, 36, 49, 64], res\n"
        "    pathlib.Path('mp_out.txt').write_text(','.join(map(str, res)) + '\\n')\n"
        "    print('MP_OK', res)\n"
    )

    try:
        vm.start(
            sim_now_iso=start_iso,
            boot_iso=start_iso,
            lab_order_filename="work_order.md",
            lab_order_text="# Multiprocessing & Batch Wall Regression\n",
        )
        vm.write_file("mp_test.py", mp_script)

        # Verify work_order.md is also immutable inside guest.
        wo_check = vm.exec(
            "python3 -c 'import os; "
            "assert os.access(\"/workspace/notepad/work_order.md\", os.R_OK); "
            "assert not os.access(\"/workspace/notepad/work_order.md\", os.W_OK); "
            "print(\"WO_IMMUTABLE\")'"
        )
        assert wo_check.exit_code == 0, wo_check.stderr
        assert "WO_IMMUTABLE" in wo_check.stdout

        # 1. multiprocessing.Pool(4) works cleanly in foreground exec.
        fg_res = vm.exec("python3 mp_test.py")
        assert fg_res.exit_code == 0, fg_res.stderr
        assert "MP_OK [1, 4, 9, 16, 25, 36, 49, 64]" in fg_res.stdout
        assert vm.read_file("mp_out.txt").strip() == "1,4,9,16,25,36,49,64"

        # 2. multiprocessing.Pool(4) works cleanly inside submit_background_job + spool dir is cleaned up.
        bg_ok = vm.submit_background_job(
            job_id="MP-BG-1",
            command="python3 mp_test.py",
            snapshot_files=["mp_test.py"],
            sim_now_iso=start_iso,
        )
        assert bg_ok["status"] == "completed", bg_ok
        assert bg_ok["exit_code"] == 0, bg_ok
        assert bg_ok["timed_out_wall"] is False
        assert "MP_OK [1, 4, 9, 16, 25, 36, 49, 64]" in str(bg_ok["stdout"])
        assert "mp_out.txt" in bg_ok["output_paths"]

        # Verify /var/spool/aldervale/jobs/MP-BG-1 was cleaned up immediately and mode is 0711.
        spool_check = vm.exec(
            "python3 -c 'import os, stat; st = os.stat(\"/var/spool/aldervale/jobs\"); "
            "print(oct(stat.S_IMODE(st.st_mode)), st.st_uid, st.st_gid)' && "
            "test ! -e /var/spool/aldervale/jobs/MP-BG-1 && echo CLEAN"
        )
        assert spool_check.exit_code == 0, spool_check.stderr
        assert "0o711 0 0" in spool_check.stdout
        assert "CLEAN" in spool_check.stdout

        # 3. Background job exceeding bg_job_max_wall_seconds (1.5s) is cleanly killed -> exit_code=124.
        bg_timeout = vm.submit_background_job(
            job_id="MP-BG-TIMEOUT",
            command="python3 -c 'while True: pass'",
            snapshot_files=[],
            sim_now_iso=start_iso,
        )
        assert bg_timeout["exit_code"] == 124
        assert bg_timeout["timed_out_wall"] is True
        assert bg_timeout["status"] == "failed"
        assert bg_timeout["cpu_seconds"] > 0.5
        assert "This batch job reached the 1-minute limit and was stopped." in str(bg_timeout["stderr"])
        for forbidden in ("infrastructure_incident", "simulated", "sealed", "sandbox"):
            assert forbidden not in str(bg_timeout["stderr"]).lower()
        assert BANNED_TOKEN_PATTERN.search(str(bg_timeout["stderr"])) is None

        # 4. Timed-out job spool dir is also cleaned up immediately, and VM stays healthy & synced.
        post = vm.exec("test ! -e /var/spool/aldervale/jobs/MP-BG-TIMEOUT && echo post_bg_timeout_ok")
        assert post.exit_code == 0, post.stderr
        assert post.stdout.strip() == "post_bg_timeout_ok"
    finally:
        vm.stop()

    if vm._sock_tmp_dir is not None:
        assert not Path(vm._sock_tmp_dir.name).exists()


def test_container_exec_and_bg_set_home_workspace_and_custom_spill_dir(tmp_path: Path) -> None:
    """Container exec & background docker run export HOME=/workspace and support custom spill_dir_name."""
    calls: list[list[str]] = []

    def fake_runner(
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="ok\n", stderr="")

    cfg = ContainerBackendConfig(
        image="workcell/aldervale-workstation:v1",
        timezone="America/Chicago",
    )
    backend = ContainerWorkstationBackend(work_dir=tmp_path, config=cfg, command_runner=fake_runner)
    backend.set_spill_dir_name("exports")
    backend.start(
        sim_now_iso="2031-05-01T09:00:00-05:00",
        boot_iso="2031-05-01T09:00:00-05:00",
        lab_order_filename="work_order.md",
        lab_order_text="# Work Order\n",
    )

    run_cmd = calls[0]
    assert any(run_cmd[i : i + 2] == ["-e", "HOME=/workspace"] for i in range(len(run_cmd) - 1))

    res = backend.exec("echo $HOME")
    assert res.exit_code == 0
    exec_cmd = calls[-1]
    assert exec_cmd[:2] == ["docker", "exec"]
    assert any(exec_cmd[i : i + 2] == ["-e", "HOME=/workspace"] for i in range(len(exec_cmd) - 1))
    assert any(exec_cmd[i : i + 2] == ["-w", "/workspace"] for i in range(len(exec_cmd) - 1))

    backend.write_file("job.py", "print('hi')\n")
    bg_res = backend.submit_background_job(
        job_id="JOB-HOME",
        command="python3 job.py",
        snapshot_files=["job.py"],
        sim_now_iso="2031-05-01T09:05:00-05:00",
    )
    assert bg_res["status"] == "completed"
    bg_run_cmd = next(c for c in reversed(calls) if c[:2] == ["docker", "run"])
    assert any(bg_run_cmd[i : i + 2] == ["-e", "HOME=/workspace"] for i in range(len(bg_run_cmd) - 1))
    assert backend._spill_dir_name == "exports"

