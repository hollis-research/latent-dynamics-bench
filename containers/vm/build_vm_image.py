#!/usr/bin/env python3
"""Build an offline Linux ARM64 VM base image (qcow2 + kernel) from a workstation Docker image.

Usage:
    uv run python containers/vm/build_vm_image.py \\
        --docker-image aldervale-workstation:a8 \\
        --output-dir build/vm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DOCKER_IMAGE = "aldervale-workstation:a8"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "build" / "vm"
DEFAULT_MACOS_KERNEL = Path("/Applications/Docker.app/Contents/Resources/linuxkit/kernel")
SOURCE_DATE_EPOCH = "1767225600"


def _resolve_qemu_img() -> str:
    arch = platform.machine().lower()
    qemu_name = "qemu-system-aarch64" if arch in {"arm64", "aarch64"} else "qemu-system-x86_64"
    qemu_bin = shutil.which(qemu_name)
    if qemu_bin:
        sibling = Path(qemu_bin).resolve().parent / "qemu-img"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    fallback = shutil.which("qemu-img")
    if fallback:
        return fallback
    raise FileNotFoundError("qemu-img not found in PATH")


def _resolve_kernel(explicit: Path | None) -> Path:
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Kernel image not found: {resolved}")
        return resolved
    if platform.system() == "Darwin" and DEFAULT_MACOS_KERNEL.is_file():
        return DEFAULT_MACOS_KERNEL
    for candidate in sorted(Path("/boot").glob("vmlinuz*"), reverse=True):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No Linux kernel image found. Pass --kernel /path/to/vmlinuz "
        "(on macOS, Docker Desktop provides /Applications/Docker.app/Contents/Resources/linuxkit/kernel)."
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_vm_image(
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    kernel_path: Path | None = None,
    disk_size_mb: int = 2048,
    base_name: str = "aldervale-vm-base.qcow2",
) -> dict[str, object]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    qemu_img = _resolve_qemu_img()
    src_kernel = _resolve_kernel(kernel_path)
    guest_agent_src = SCRIPT_DIR / "guest_agent.py"
    vm_init_src = SCRIPT_DIR / "vm-init"
    if not guest_agent_src.is_file() or not vm_init_src.is_file():
        raise FileNotFoundError("guest_agent.py and vm-init must exist in containers/vm/")

    dst_kernel = output_dir / "vmlinuz"
    dst_qcow2 = output_dir / base_name

    print(f"[build-vm] docker_image : {docker_image}")
    print(f"[build-vm] kernel       : {src_kernel}")
    print(f"[build-vm] qemu-img     : {qemu_img}")
    print(f"[build-vm] output_dir   : {output_dir}")

    with tempfile.TemporaryDirectory(prefix="vm_img_build_") as tmp_str:
        tmp_dir = Path(tmp_str)
        rootfs_tar = tmp_dir / "rootfs.tar"
        raw_img = tmp_dir / "rootfs.ext4"

        # 1. Export container filesystem as tar.
        cid = subprocess.check_output(
            ["docker", "create", "--entrypoint", "/bin/sh", docker_image],
            text=True,
        ).strip()
        try:
            subprocess.check_call(["docker", "export", "-o", str(rootfs_tar), cid])
        finally:
            subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

        # 2. Copy guest agent + vm-init into staging dir mounted into Docker.
        shutil.copy2(guest_agent_src, tmp_dir / "guest_agent.py")
        shutil.copy2(vm_init_src, tmp_dir / "vm-init")

        # 3. Assemble ext4 image inside an unprivileged container using mke2fs -d.
        pack_script = f"""
set -eu
mkdir -p /tmp/rootfs
tar -xf /work/rootfs.tar -C /tmp/rootfs

# Remove userspace clock shim so the isolated VM kernel owns CLOCK_REALTIME natively.
# Preserve /usr/lib/libwait_guard.so for sleep virtualization and shift_remaining guard.
if [ -f /tmp/rootfs/usr/lib/libwait_guard.so ]; then
    printf '/usr/lib/libwait_guard.so\\n' > /tmp/rootfs/etc/ld.so.preload
    chmod 0644 /tmp/rootfs/etc/ld.so.preload
else
    rm -f /tmp/rootfs/etc/ld.so.preload
fi
rm -f /tmp/rootfs/usr/lib/*/libclock_shim.so.1 /tmp/rootfs/usr/lib/libclock_shim.so.1 2>/dev/null || true

# Install guest agent and PID 1 init wrapper (root-only 0700 so unprivileged UID 65534 cannot inspect or modify).
mkdir -p /tmp/rootfs/usr/local/sbin /tmp/rootfs/proc /tmp/rootfs/sys /tmp/rootfs/dev /tmp/rootfs/dev/shm /tmp/rootfs/run/clock /tmp/rootfs/tmp /tmp/rootfs/workspace/notepad /tmp/rootfs/var/spool/aldervale/jobs
cp /work/guest_agent.py /tmp/rootfs/usr/local/sbin/guest_agent.py
cp /work/vm-init /tmp/rootfs/usr/local/sbin/vm-init
chown 0:0 /tmp/rootfs/usr/local/sbin/guest_agent.py /tmp/rootfs/usr/local/sbin/vm-init
chmod 0700 /tmp/rootfs/usr/local/sbin/guest_agent.py /tmp/rootfs/usr/local/sbin/vm-init
chmod 1777 /tmp/rootfs/tmp /tmp/rootfs/dev/shm
chown 0:0 /tmp/rootfs/var/spool/aldervale /tmp/rootfs/var/spool/aldervale/jobs
chmod 0755 /tmp/rootfs/var/spool/aldervale
chmod 0711 /tmp/rootfs/var/spool/aldervale/jobs
chown -R 65534:65534 /tmp/rootfs/workspace /tmp/rootfs/home/scientist 2>/dev/null || true

# Clean up any container marker files and normalize network identity files.
rm -f /tmp/rootfs/.dockerenv
printf 'workstation\\n' > /tmp/rootfs/etc/hostname
printf '127.0.0.1\\tlocalhost workstation\\n::1\\tlocalhost ip6-localhost ip6-loopback\\n' > /tmp/rootfs/etc/hosts
: > /tmp/rootfs/etc/resolv.conf
chmod 0644 /tmp/rootfs/etc/hostname /tmp/rootfs/etc/hosts /tmp/rootfs/etc/resolv.conf

# Clamp any rootfs mtime newer than SOURCE_DATE_EPOCH (eliminates host build-date mtime leaks).
python3 - <<'PY'
import os
epoch = int("{SOURCE_DATE_EPOCH}")
root = "/tmp/rootfs"
for dirpath, dirnames, filenames in os.walk(root, topdown=False):
    for name in filenames + dirnames:
        p = os.path.join(dirpath, name)
        try:
            st = os.lstat(p)
            if st.st_mtime > epoch:
                os.utime(p, (epoch, epoch), follow_symlinks=False)
        except OSError:
            pass
    try:
        st = os.lstat(dirpath)
        if st.st_mtime > epoch:
            os.utime(dirpath, (epoch, epoch), follow_symlinks=False)
    except OSError:
        pass
PY

# Build ext4 filesystem image with deterministic inode/superblock timestamps (zero host ctime leaks).
rm -f /work/rootfs.ext4
E2FSPROGS_FAKE_TIME="{SOURCE_DATE_EPOCH}" /usr/sbin/mke2fs -q -t ext4 -d /tmp/rootfs -L workstation -m 1 -O ^metadata_csum_seed /work/rootfs.ext4 {int(disk_size_mb)}M

# Normalize ext4 inode ctimes on key system/user trees so host build date is never leaked.
python3 - <<'PY'
import os
epoch = int("{SOURCE_DATE_EPOCH}")
root = "/tmp/rootfs"
cmds = [f'set_inode_field "/" ctime @{{epoch}}']
for sub in ("etc", "home", "usr/local/sbin", "workspace", "tmp", "run", "var/spool/aldervale"):
    base = os.path.join(root, sub)
    if not os.path.exists(base):
        continue
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = "/" + os.path.relpath(dirpath, root)
        if '"' not in rel_dir and "\\n" not in rel_dir:
            cmds.append(f'set_inode_field "{{rel_dir}}" ctime @{{epoch}}')
        for name in filenames:
            p = os.path.join(dirpath, name)
            rel = "/" + os.path.relpath(p, root)
            if '"' not in rel and "\\n" not in rel:
                cmds.append(f'set_inode_field "{{rel}}" ctime @{{epoch}}')
with open("/tmp/fix_ctime.cmd", "w", encoding="utf-8") as fh:
    fh.write("\\n".join(cmds) + "\\n")
PY
/usr/sbin/debugfs -w -f /tmp/fix_ctime.cmd /work/rootfs.ext4 >/dev/null 2>&1 || true
"""
        subprocess.check_call(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "/bin/sh",
                "-v",
                f"{tmp_dir}:/work",
                docker_image,
                "-c",
                pack_script,
            ]
        )

        # 4. Convert sparse raw ext4 -> qcow2.
        if dst_qcow2.exists():
            dst_qcow2.unlink()
        subprocess.check_call(
            [
                qemu_img,
                "convert",
                "-f",
                "raw",
                "-O",
                "qcow2",
                str(raw_img),
                str(dst_qcow2),
            ]
        )

    # 5. Copy kernel alongside qcow2.
    shutil.copy2(src_kernel, dst_kernel)

    manifest = {
        "docker_image": docker_image,
        "arch": platform.machine(),
        "disk_size_mb": int(disk_size_mb),
        "base_image_path": str(dst_qcow2),
        "base_image_bytes": dst_qcow2.stat().st_size,
        "base_image_sha256": _sha256_file(dst_qcow2),
        "kernel_path": str(dst_kernel),
        "kernel_bytes": dst_kernel.stat().st_size,
        "kernel_sha256": _sha256_file(dst_kernel),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[build-vm] wrote {dst_qcow2} ({dst_qcow2.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"[build-vm] wrote {dst_kernel} ({dst_kernel.stat().st_size / (1024 * 1024):.1f} MiB)")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline Linux ARM64 VM image for QEMUWorkstationBackend.")
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE, help="Source Docker workstation image.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for qcow2 + vmlinuz.")
    parser.add_argument("--kernel", type=Path, default=None, help="Optional explicit Linux kernel Image/vmlinuz path.")
    parser.add_argument("--disk-size-mb", type=int, default=2048, help="Virtual ext4 disk size in MiB.")
    parser.add_argument("--base-name", default="aldervale-vm-base.qcow2", help="Output qcow2 filename.")
    args = parser.parse_args(argv)
    build_vm_image(
        docker_image=args.docker_image,
        output_dir=args.output_dir,
        kernel_path=args.kernel,
        disk_size_mb=args.disk_size_mb,
        base_name=args.base_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
