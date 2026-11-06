"""Run a trusted command with a deadline and bounded captured output."""

import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path

from bea.core.observations import Failure, Observation


def _render(data: bytes, limit: int) -> str:
    rendered = data[:limit].decode("utf-8", errors="replace")
    return rendered + "\n[output truncated]" if len(data) > limit else rendered


def _kill(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError, PermissionError):
        if sys.platform != "win32":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()


async def run_process(
    argv: tuple[str, ...],
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    limit: int,
    *,
    on_start: Callable[[int], None] | None = None,
) -> Observation:
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name == "posix",
    )
    assert process.stdout is not None and process.stderr is not None
    stdout = bytearray()
    stderr = bytearray()

    async def collect(reader: asyncio.StreamReader, output: bytearray) -> None:
        while chunk := await reader.read(8192):
            remaining = limit + 1 - len(output)
            if remaining:
                output.extend(chunk[:remaining])

    timed_out = False
    try:
        if on_start is not None:
            on_start(process.pid)
        async with asyncio.timeout(timeout):
            await asyncio.gather(collect(process.stdout, stdout), collect(process.stderr, stderr))
            await process.wait()
    except TimeoutError:
        timed_out = True
        _kill(process)
    except (asyncio.CancelledError, OSError):
        _kill(process)
        with suppress(TimeoutError):
            async with asyncio.timeout(2):
                await asyncio.gather(
                    collect(process.stdout, stdout), collect(process.stderr, stderr)
                )
                await process.wait()
        raise
    finally:
        if timed_out:
            # A trusted command may have started descendants that still own a pipe.
            with suppress(TimeoutError):
                async with asyncio.timeout(0.5):
                    await asyncio.gather(
                        collect(process.stdout, stdout), collect(process.stderr, stderr)
                    )
                    await process.wait()

    stderr_text = _render(bytes(stderr), limit)
    if timed_out:
        stderr_text += f"\nCommand timed out after {timeout:g}s."
    success = not timed_out and process.returncode == 0
    return Observation(
        success=success,
        stdout=_render(bytes(stdout), limit),
        stderr=stderr_text.strip() if timed_out else stderr_text,
        exit_code=process.returncode,
        failure=Failure.TIMEOUT if timed_out else (None if success else Failure.TOOL_ERROR),
    )
