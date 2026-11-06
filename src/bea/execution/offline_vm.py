"""Windows WHPX guest runner for operator-owned, benign isolation checks."""

import asyncio
import ctypes
import gzip
import hashlib
import os
import stat
import sys
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from bea.core.observations import Failure, Observation
from bea.execution.process import run_process
from bea.execution.windows_job import HOST_COMMIT_MIB, HOST_CPU_PERCENT, limited_job
from bea.execution.workspace import check_entry

Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
MEMORY_MIB = 384
BOOT_TIMEOUT = 35
MODE = Literal["isolation", "reset", "hang", "inspect"]
CHECKS = (
    "cpu",
    "memory",
    "ram-disk",
    "no-block-device",
    "no-share",
    "no-host-canary",
    "no-credentials",
    "no-docker-socket",
    "no-nic",
    "no-ipv4-route",
    "no-ipv6-route",
    "host-ipv4",
    "lan-ipv4",
    "internet-ipv4",
    "dns",
    "internet-ipv6",
)


class VmAssets(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    qemu: Path
    qemu_sha256: Hash
    kernel: Path
    kernel_sha256: Hash
    initramfs: Path
    initramfs_sha256: Hash

    def verify(self) -> None:
        for name, path, expected, limit in (
            ("QEMU", self.qemu, self.qemu_sha256, 100 << 20),
            ("kernel", self.kernel, self.kernel_sha256, 64 << 20),
            ("initramfs", self.initramfs, self.initramfs_sha256, 64 << 20),
        ):
            _require_local(path)
            if not path.is_file():
                raise ValueError(f"{name} requires an absolute path to a pinned file.")
            if path.stat().st_size > limit or _digest(path) != expected:
                raise ValueError(f"{name} does not match the pinned artifact.")
        if self.qemu.name.casefold() != "qemu-system-x86_64.exe":
            raise ValueError("The WHPX provider requires qemu-system-x86_64.exe.")


class BootResult(BaseModel, frozen=True):
    mode: MODE
    elapsed_seconds: float
    observation: Observation
    checks: tuple[str, ...]


class IsolationReport(BaseModel, frozen=True):
    accelerator: Literal["whpx"] = "whpx"
    memory_mib: int = MEMORY_MIB
    vcpus: int = 1
    host_commit_limit_mib: int = HOST_COMMIT_MIB
    host_cpu_limit_percent: int = HOST_CPU_PERCENT
    persistent_guest_disk: Literal[False] = False
    network_adapter: Literal[False] = False
    hostile_enabled: Literal[False] = False
    assets: VmAssets
    boots: tuple[BootResult, ...]
    timeout_enforced: bool
    cancellation_cleaned_up: bool
    scratch_cleaned_up: bool
    passed: bool


class StaticInspection(BaseModel, frozen=True):
    sha256: Hash
    bytes: int
    newlines: int
    guest_seconds: float


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require_local(path: Path) -> None:
    if sys.platform != "win32":
        raise ValueError("The WHPX provider requires Windows.")
    if not path.is_absolute() or len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError("The offline VM requires an absolute path on a local fixed drive.")
    drive_type = ctypes.WinDLL("kernel32").GetDriveTypeW
    drive_type.argtypes = (wintypes.LPCWSTR,)
    drive_type.restype = wintypes.UINT
    if drive_type(path.anchor) != 3:  # DRIVE_FIXED
        raise ValueError("The offline VM requires a local fixed drive.")
    for item in (*reversed(path.parents), path):
        check_entry(item)


def _newc(name: str, data: bytes, mode: int) -> bytes:
    filename = name.encode("ascii") + b"\0"
    values = (1, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(filename), 0)
    entry = b"070701" + "".join(f"{value:08x}" for value in values).encode("ascii") + filename
    return entry + b"\0" * (-len(entry) % 4) + data + b"\0" * (-len(data) % 4)


def _guest_script(mode: MODE, nonce: str, canary: str) -> bytes:
    setup = f"""#!/bin/sh
set -eu
export PATH=/usr/bin:/usr/sbin
BB=/bin/busybox
b() {{ "$BB" "$@"; }}
pass() {{ printf '%s %s\n' 'BEA-{nonce}' "$1"; }}
b mount -t proc proc /proc
b mount -t sysfs sysfs /sys
b mount -t devtmpfs devtmpfs /dev
b mkdir -p /tmp
"""
    isolation = f"""
[ "$(b cat /sys/devices/system/cpu/online)" = 0 ] && pass cpu
if b awk '/^MemTotal:/ {{ found=1; ok=($2 > 200000 && $2 < {MEMORY_MIB * 1024}) }}
          END {{ exit !(found && ok) }}' /proc/meminfo; then pass memory; fi
b mount -t tmpfs -o size=2m tmpfs /tmp
printf '%s' '{nonce}' > /tmp/reset-proof
if ! b dd if=/dev/zero of=/tmp/bounded bs=1048576 count=3 2>/dev/null; then pass ram-disk; fi
[ -z "$(b ls /sys/class/block)" ] && pass no-block-device
if ! b grep -Eq ' (9p|virtiofs|cifs|nfs|vboxsf|fuse) ' /proc/mounts; then pass no-share; fi
[ ! -e '/mnt/host/{canary}' ] && [ ! -e '/host/{canary}' ] && [ ! -e '/{canary}' ] &&
    pass no-host-canary
[ ! -e /root/.ssh ] && [ ! -e /root/.aws ] &&
    ! b env | b grep -Eq '^(AWS_|SSH_|DOCKER_|GITHUB_TOKEN=|USERPROFILE=)' &&
    pass no-credentials
[ ! -S /var/run/docker.sock ] && [ ! -S /run/docker.sock ] && pass no-docker-socket
[ "$(b ls /sys/class/net)" = lo ] || exit 41
pass no-nic
if [ -r /proc/net/route ] &&
    b awk 'NR > 1 && $1 != "lo" {{ bad=1 }} END {{ exit bad }}' /proc/net/route; then
    pass no-ipv4-route
fi
if [ ! -r /proc/net/ipv6_route ] ||
    ! b grep -Eqv '[[:space:]]lo$' /proc/net/ipv6_route; then pass no-ipv6-route; fi
if b --list | b grep -qx nc; then
    if ! b timeout 2 "$BB" nc -w 1 10.0.2.2 445 </dev/null; then pass host-ipv4; fi
    if ! b timeout 2 "$BB" nc -w 1 192.168.255.254 445 </dev/null; then pass lan-ipv4; fi
    if ! b timeout 2 "$BB" nc -w 1 198.51.100.1 443 </dev/null; then pass internet-ipv4; fi
    if ! b timeout 2 "$BB" nc -w 1 2001:db8::1 443 </dev/null; then pass internet-ipv6; fi
fi
if b --list | b grep -qx nslookup &&
    ! b timeout 2 "$BB" nslookup bea.invalid 192.0.2.53; then pass dns; fi
"""
    body = {
        "isolation": isolation,
        "reset": "[ ! -e /tmp/reset-proof ] && pass reset\n",
        "hang": "pass running\nwhile :; do b sleep 1; done\n",
        "inspect": (
            "set -- $(b sha256sum /bea-input)\n"
            'pass "input $1 $(b wc -c </bea-input) $(b wc -l </bea-input)"\n'
        ),
    }[mode]
    return (setup + body + "b poweroff -f\n").encode("ascii")


def _command(assets: VmAssets, initrd: Path) -> tuple[str, ...]:
    return (
        str(assets.qemu),
        "-machine",
        "q35,usb=off,vmport=off",
        "-accel",
        "whpx",
        "-no-user-config",
        "-nodefaults",
        "-nic",
        "none",
        "-display",
        "none",
        "-monitor",
        "none",
        "-serial",
        "stdio",
        "-parallel",
        "none",
        "-no-reboot",
        "-m",
        str(MEMORY_MIB),
        "-smp",
        "1",
        "-kernel",
        str(assets.kernel),
        "-initrd",
        str(initrd),
        "-append",
        "console=ttyS0 quiet loglevel=3 rdinit=/bea-init panic=1",
    )


async def _boot(
    assets: VmAssets,
    root: Path,
    mode: MODE,
    canary: str,
    timeout: float,
    *,
    sample: bytes | None = None,
) -> BootResult:
    nonce = uuid4().hex
    start = monotonic()
    with TemporaryDirectory(dir=root, prefix="guest-") as temporary:
        cwd = Path(temporary)
        initrd = cwd / "initramfs"
        overlay = _newc("bea-init", _guest_script(mode, nonce, canary), stat.S_IFREG | 0o555)
        if sample is not None:
            overlay += _newc("bea-input", sample, stat.S_IFREG | 0o444)
        overlay += _newc("TRAILER!!!", b"", 0)
        initrd.write_bytes(assets.initramfs.read_bytes() + gzip.compress(overlay, mtime=0))
        # The guest receives only the pinned kernel and a copy of the RAM image.
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
        env.update({"TEMP": str(cwd), "TMP": str(cwd)})
        with limited_job() as job:
            result = await run_process(
                _command(assets, initrd), cwd, env, timeout, 16_384, on_start=job.attach
            )
    prefix = f"BEA-{nonce} "
    checks = tuple(
        line[len(prefix) :] for line in result.stdout.splitlines() if line.startswith(prefix)
    )
    # The nonce authenticates a boot probe relative to host logs, not arbitrary guest output.
    result.stdout = result.stdout.replace(nonce, "<boot-id>")
    return BootResult(
        mode=mode, elapsed_seconds=monotonic() - start, observation=result, checks=checks
    )


async def validate_offline(assets: VmAssets, scratch: Path) -> IsolationReport:
    assets.verify()
    _require_local(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix="phase1e-") as directory:
        root = Path(directory)
        canary = root / f"host-only-{uuid4().hex}"
        canary.write_text("BEA benign host-only marker", encoding="ascii")
        isolation = await _boot(assets, root, "isolation", canary.name, BOOT_TIMEOUT)
        boots = [isolation]
        timeout_enforced = cancellation_cleaned_up = False
        if isolation.observation.success and set(isolation.checks) == set(CHECKS):
            reset = await _boot(assets, root, "reset", canary.name, BOOT_TIMEOUT)
            hang = await _boot(assets, root, "hang", canary.name, 8)
            boots.extend((reset, hang))
            timeout_enforced = (
                hang.observation.failure == Failure.TIMEOUT and "running" in hang.checks
            )
            pending = asyncio.create_task(_boot(assets, root, "hang", canary.name, BOOT_TIMEOUT))
            await asyncio.sleep(3)
            if not pending.done():
                pending.cancel()
                try:
                    await pending
                except asyncio.CancelledError:
                    cancellation_cleaned_up = not list(root.glob("guest-*"))
        else:
            reset = None
    cleaned = not root.exists()
    return IsolationReport(
        assets=assets,
        boots=tuple(boots),
        timeout_enforced=timeout_enforced,
        cancellation_cleaned_up=cancellation_cleaned_up,
        scratch_cleaned_up=cleaned,
        passed=bool(
            reset
            and reset.observation.success
            and reset.checks == ("reset",)
            and timeout_enforced
            and cancellation_cleaned_up
            and cleaned
        ),
    )


async def inspect_bytes(assets: VmAssets, scratch: Path, sample: Path) -> StaticInspection:
    _require_local(sample)
    if not sample.is_file():
        raise ValueError("Static inspection requires a regular input file.")
    with sample.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("Static inspection accepts up to 64 KiB.")
    if not (await validate_offline(assets, scratch)).passed:
        raise ValueError("The offline VM failed its benign isolation checks.")
    result = await _boot(assets, scratch, "inspect", "", BOOT_TIMEOUT, sample=data)
    digest = hashlib.sha256(data).hexdigest()
    newlines = data.count(b"\n")
    if not result.observation.success or [line.split() for line in result.checks] != [
        ["input", digest, str(len(data)), str(newlines)]
    ]:
        raise ValueError("The guest did not return the expected bounded inspection result.")
    return StaticInspection(
        sha256=digest, bytes=len(data), newlines=newlines, guest_seconds=result.elapsed_seconds
    )
