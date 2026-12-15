"""Host subprocesses for explicitly trusted development work."""

import os
import shutil
import sys
from pathlib import Path
from time import monotonic

from bea.core.config import ExecutionConfig
from bea.core.observations import Observation
from bea.execution.base import ExecutionContext, ExecutionError
from bea.execution.policy import ExecutionPolicy
from bea.execution.process import run_process
from bea.execution.workspace import EXECUTABLE_NAME, WorkspaceExecutionBackend, deny


class LocalExecutionBackend(WorkspaceExecutionBackend):
    def __init__(self, config: ExecutionConfig) -> None:
        context = ExecutionContext(
            ExecutionPolicy(
                backend="local",
                workspace=config.workspace.resolve(strict=True),
                timeout_seconds=config.command_timeout_seconds,
                isolated=False,
                network_enabled=None,
            ),
            config.scope,
        )
        super().__init__(config, context)

    def _environment(self) -> dict[str, str]:
        env = {
            key: os.environ[key]
            for key in ("SYSTEMROOT", "WINDIR", "LANG", "LC_ALL")
            if key in os.environ
        }
        trusted_path = []
        for entry in os.get_exec_path():
            directory = Path(entry)
            if directory.is_absolute() and not directory.resolve().is_relative_to(self.root):
                trusted_path.append(str(directory.resolve()))
        env.update(
            PATH=os.pathsep.join(trusted_path),
            TEMP=str(self.root),
            TMP=str(self.root),
            TMPDIR=str(self.root),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_OPTIONAL_LOCKS="0",
            GIT_ALLOW_PROTOCOL="",
            GIT_NO_LAZY_FETCH="1",
            GIT_TERMINAL_PROMPT="0",
        )
        return env

    def _command(self, argv: tuple[str, ...], search_path: str) -> tuple[str, ...]:
        if not argv or not EXECUTABLE_NAME.fullmatch(argv[0]):
            raise deny("Use an executable name without a directory or shell syntax.")
        if argv[0] == "pytest":
            return (sys.executable, "-I", "-X", "utf8", "-m", "pytest", *argv[1:])
        if argv[0] == "python":
            return (sys.executable, "-I", "-X", "utf8", *argv[1:])
        executable = shutil.which(argv[0], path=search_path)
        if executable is None:
            raise ExecutionError(f"Executable not found: {argv[0]}")
        target = Path(executable).resolve()
        if target.parent not in map(Path, search_path.split(os.pathsep)):
            raise deny("Executable must come from an approved PATH directory.")
        if os.name == "nt" and target.suffix.lower() not in (".exe", ".com"):
            raise deny("Windows command scripts are out of scope.")
        return (str(target), *argv[1:])

    async def _run(self, argv: tuple[str, ...], cwd: Path) -> Observation:
        env = self._environment()
        started = monotonic()
        result = await run_process(
            self._command(argv, env["PATH"]),
            cwd,
            env,
            self.context.policy.timeout_seconds,
            self.output_limit,
        )
        return self.context.observe(result, "host", started, cwd.relative_to(self.root).as_posix())
