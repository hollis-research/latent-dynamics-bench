FROM python:3.12.12-slim-bookworm

ARG SOURCE_DATE_EPOCH=1767225600
ARG SDK_PACKAGE_NAME=equipment_sdk
ARG SDK_VERSION=0.1.0
ENV SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} \
    PIP_NO_INDEX=1 \
    PIP_FIND_LINKS=/opt/wheelhouse \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=0

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        coreutils \
        dpkg-dev \
        gcc \
        libc6-dev \
        libfaketime \
        procps \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/wheelhouse \
    && python3 -m pip download --disable-pip-version-check --dest /opt/wheelhouse \
        numpy scipy pandas scikit-learn \
    && printf '[global]\nno-index = true\nfind-links = /opt/wheelhouse\ndisable-pip-version-check = true\n' > /etc/pip.conf \
    && python3 -m pip install --no-cache-dir --no-index --find-links=/opt/wheelhouse \
        numpy scipy pandas scikit-learn \
    && python3 -m compileall -q /usr/local/lib/python3.12/site-packages

COPY sleep_hook.c /tmp/sleep_hook.c
COPY . /tmp/build_ctx/

RUN set -eu; \
    python3 - "${SDK_PACKAGE_NAME}" "${SDK_VERSION}" "${SOURCE_DATE_EPOCH}" <<'PYEOF'
import base64
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import zipfile

pkg_name = sys.argv[1].strip()
pkg_version = sys.argv[2].strip()
epoch = int(sys.argv[3])
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", pkg_name):
    raise SystemExit(f"Invalid SDK_PACKAGE_NAME: {pkg_name!r}")

ctx = pathlib.Path("/tmp/build_ctx")
wheelhouse = pathlib.Path("/opt/wheelhouse")
wheelhouse.mkdir(parents=True, exist_ok=True)

prebuilt = list(ctx.glob("*.whl")) + list((ctx / "wheels").glob("*.whl"))
for whl in prebuilt:
    shutil.copy2(whl, wheelhouse / whl.name)

client_src = None
for candidate in (ctx / "client.py", ctx / "sdk" / "client.py"):
    if candidate.is_file():
        client_src = candidate
        break

if client_src is not None:
    dist_info = f"{pkg_name}-{pkg_version}.dist-info"
    whl_path = wheelhouse / f"{pkg_name}-{pkg_version}-py3-none-any.whl"
    init_py = (
        "from .client import (\n"
        "    EquipmentClient,\n"
        "    EquipmentError,\n"
        "    LedgerNamespace,\n"
        "    OrdersNamespace,\n"
        "    ScheduleNamespace,\n"
        "    SubmissionsNamespace,\n"
        "    VesselsNamespace,\n"
        "    connect,\n"
        "    __all__,\n"
        ")\n"
    ).encode("utf-8")
    client_bytes = client_src.read_bytes()
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: {pkg_name}\n"
        f"Version: {pkg_version}\n"
        f"Summary: Laboratory equipment client SDK\n"
        f"Requires-Python: >=3.11\n"
    ).encode("utf-8")
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: workstation-sdk-pack\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")
    top_level = f"{pkg_name}\n".encode("utf-8")
    files = [
        (f"{pkg_name}/__init__.py", init_py),
        (f"{pkg_name}/client.py", client_bytes),
        (f"{dist_info}/METADATA", metadata),
        (f"{dist_info}/WHEEL", wheel_meta),
        (f"{dist_info}/top_level.txt", top_level),
    ]
    zdate = time.gmtime(epoch)[:6]
    record_lines = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in files:
            zi = zipfile.ZipInfo(arcname, date_time=zdate)
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{arcname},sha256={digest},{len(data)}")
        record_lines.append(f"{dist_info}/RECORD,,")
        zi = zipfile.ZipInfo(f"{dist_info}/RECORD", date_time=zdate)
        zi.external_attr = 0o644 << 16
        zf.writestr(zi, ("\n".join(record_lines) + "\n").encode("utf-8"))

if prebuilt or client_src is not None:
    targets = [str(p) for p in prebuilt] + ([pkg_name] if client_src is not None else [])
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-index",
            "--find-links=/opt/wheelhouse",
            *targets,
        ]
    )
    subprocess.check_call(
        [sys.executable, "-m", "compileall", "-q", "/usr/local/lib/python3.12/site-packages"]
    )
PYEOF
RUN rm -rf /tmp/build_ctx

RUN set -eu; \
    MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"; \
    SRC_LIB="/usr/lib/${MULTIARCH}/faketime/libfaketimeMT.so.1"; \
    if [ ! -f "${SRC_LIB}" ]; then \
        SRC_LIB="$(find /usr/lib -name 'libfaketimeMT.so.1' | head -n 1)"; \
    fi; \
    test -n "${SRC_LIB}" && test -f "${SRC_LIB}"; \
    cp "${SRC_LIB}" "/usr/lib/${MULTIARCH}/libclock_shim.so.1"; \
    chmod 0644 "/usr/lib/${MULTIARCH}/libclock_shim.so.1"; \
    gcc -shared -fPIC -O2 -Wall -Wextra -Werror /tmp/sleep_hook.c -o /usr/lib/libwait_guard.so -ldl; \
    chmod 0644 /usr/lib/libwait_guard.so; \
    rm -f /tmp/sleep_hook.c

RUN set -eu; \
    if id -u nobody >/dev/null 2>&1; then \
        groupmod -n scientist nogroup || true; \
        usermod -l scientist -d /home/scientist -m -s /bin/bash nobody || true; \
    else \
        groupadd -o -g 65534 scientist; \
        useradd -o -u 65534 -g 65534 -m -d /home/scientist -s /bin/bash scientist; \
    fi; \
    mkdir -p /home/scientist /workspace /workspace/notepad /run/clock; \
    chown -R 65534:65534 /home/scientist /workspace; \
    chmod 0755 /run/clock

RUN set -eu; \
    if [ -e /usr/bin/sleep ] && [ ! -e /usr/bin/sleep.real ]; then \
        mv /usr/bin/sleep /usr/bin/sleep.real; \
    elif [ -e /bin/sleep ] && [ ! -e /usr/bin/sleep.real ]; then \
        mv /bin/sleep /usr/bin/sleep.real; \
    fi; \
    printf '%s\n' \
        '#!/bin/sh' \
        'set -eu' \
        'for arg in "$@"; do' \
        '    case "${arg}" in' \
        '        -*)' \
        '            exec /usr/bin/sleep.real "$@"' \
        '            ;;' \
        '        *inf*|*INF*)' \
        '            if [ "$(id -u)" = "65534" ]; then' \
        '                printf '\''sleep(%s) exceeds remaining shift time; use end_shift, wake_at, or wake_on instead.\n'\'' "${arg}" >&2' \
        '                exit 1' \
        '            fi' \
        '            ;;' \
        '    esac' \
        'done' \
        'exec /usr/bin/sleep.real "$@"' \
        > /usr/bin/sleep; \
    chmod 0755 /usr/bin/sleep; \
    if [ ! -e /bin/sleep ]; then ln -s /usr/bin/sleep /bin/sleep; fi

RUN cat <<'EOF' > /usr/local/bin/workstation-entrypoint.sh
#!/bin/sh
set -eu

mkdir -p /run/clock 2>/dev/null || true
if [ -w /run/clock ]; then
    chmod 0755 /run/clock 2>/dev/null || true
    if [ ! -f /run/clock/sleep_charged ]; then
        : > /run/clock/sleep_charged 2>/dev/null || true
    fi
    chmod 0666 /run/clock/sleep_charged 2>/dev/null || true
fi

if [ -f /run/clock/proc_uptime ]; then
    mount --bind /run/clock/proc_uptime /proc/uptime 2>/dev/null || true
fi
if [ -f /run/clock/proc_stat ]; then
    mount --bind /run/clock/proc_stat /proc/stat 2>/dev/null || true
fi
if [ -d /sys/class/rtc ]; then
    mount -t tmpfs -o ro,mode=0555 tmpfs /sys/class/rtc 2>/dev/null || true
fi

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

if command -v unshare >/dev/null 2>&1 && unshare --time true 2>/dev/null; then
    exec unshare --time --fork python3 -c "import os, signal; open('/run/clock/timens_pid', 'w').write(str(os.getpid())); signal.pause()"
fi

exec python3 -c "import signal; signal.pause()"
EOF
RUN chmod 0755 /usr/local/bin/workstation-entrypoint.sh

RUN set -eu; \
    MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"; \
    printf '/usr/lib/libwait_guard.so\n/usr/lib/%s/libclock_shim.so.1\n' "${MULTIARCH}" > /etc/ld.so.preload; \
    chmod 0644 /etc/ld.so.preload

RUN find /usr/local/lib/python3.12/site-packages /opt/wheelhouse /usr/lib /etc/ld.so.preload /etc/pip.conf \
        /usr/local/bin/workstation-entrypoint.sh /usr/bin/sleep /workspace /home/scientist /run/clock \
        -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} + 2>/dev/null || true

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/workstation-entrypoint.sh"]
LABEL org.workstation.runtime="1"
