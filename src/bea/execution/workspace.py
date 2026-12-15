"""Shared workspace paths, file operations, and scoped command dispatch."""

import hashlib
import os
import re
import stat
from abc import abstractmethod
from collections.abc import Iterable
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import monotonic

from bea.core.config import ExecutionConfig
from bea.core.contracts import ObservedSource
from bea.core.observations import Artifact, Failure, Observation
from bea.execution.base import ExecutionBackend, ExecutionContext, ExecutionError, GitOperation

WINDOWS_DEVICE = re.compile(r"(?i)con|conin\$|conout\$|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]")
EXECUTABLE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
SEARCH_ENTRY_LIMIT = 512
SEARCH_FILE_BYTES = 16_384
GIT_ARGUMENTS: dict[GitOperation, tuple[str, ...]] = {
    "status": ("--short", "--ignore-submodules=all"),
    "diff": ("--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "--"),
    "log": ("--oneline", "--max-count=20", "--"),
    "show": ("--no-ext-diff", "--no-textconv", "HEAD", "--"),
}


def deny(message: str) -> ExecutionError:
    return ExecutionError(message, Failure.SCOPE_DENIED)


def _relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or any(
        part.casefold() in ("..", ".git")
        or any(character in ':<>"|?*' or ord(character) < 32 for character in part)
        or part.endswith((" ", "."))
        or WINDOWS_DEVICE.fullmatch(part.partition(".")[0].rstrip())
        for part in path.parts
    ):
        raise deny(f"Invalid workspace-relative path: {value!r}")
    return path


def check_entry(path: Path) -> None:
    try:
        details = path.lstat()
    except FileNotFoundError:
        return
    reparse = getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    regular = stat.S_ISREG(details.st_mode)
    if (
        reparse
        or (not regular and not stat.S_ISDIR(details.st_mode))
        or (regular and details.st_nlink != 1)
    ):
        raise deny(f"Links and special files are out of scope: {path.name!r}")


class WorkspaceExecutionBackend(ExecutionBackend):
    def __init__(self, config: ExecutionConfig, context: ExecutionContext) -> None:
        self.context = context
        self.root = context.policy.workspace
        if not self.root.is_dir():
            raise ValueError("workspace must be an existing directory")
        self.output_limit = config.output_limit_bytes
        self.protected = tuple(_relative_path(value) for value in self.scope.protected_paths)
        writable = self.scope.writable_paths
        self.writable = (
            None
            if writable is None
            else frozenset(os.path.normcase(_relative_path(value).as_posix()) for value in writable)
        )

    def _path(self, name: str, *, write: bool = False) -> Path:
        relative = _relative_path(name)
        path = self.root
        for part in relative.parts:
            path /= part
            check_entry(path)
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise deny(f"Path is outside the workspace: {name!r}")
        actual = _relative_path(path.relative_to(self.root).as_posix())
        if write:
            folded = PurePosixPath(actual.as_posix().casefold())
            if (
                self.writable is not None
                and os.path.normcase(actual.as_posix()) not in self.writable
            ):
                raise deny(f"Path is outside the write allowlist: {name!r}")
            if not actual.parts or any(
                folded.is_relative_to(PurePosixPath(path.as_posix().casefold()))
                for path in self.protected
            ):
                raise deny(f"Path is read-only: {name!r}")
        return path

    def _output(self, pieces: Iterable[str]) -> Observation:
        output = bytearray()
        for piece in pieces:
            data = piece.encode("utf-8", errors="replace")
            remaining = self.output_limit - len(output)
            output.extend(data[:remaining])
            if len(data) > remaining:
                return Observation(
                    success=True,
                    stdout=output.decode("utf-8", errors="replace") + "\n[output truncated]",
                )
        return Observation(success=True, stdout=output.decode("utf-8"))

    def _read(self, path: Path, limit: int | None = None) -> tuple[str, bool, str | None]:
        limit = self.output_limit if limit is None else min(limit, self.output_limit)
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        content = data[:limit].decode("utf-8", errors="replace")
        truncated = len(data) > limit
        digest = (
            hashlib.sha256(data).hexdigest() if not truncated and content.encode() == data else None
        )
        return content, truncated, digest

    async def read_file(self, path: str) -> Observation:
        started = monotonic()
        target = self._path(path)
        content, truncated, digest = self._read(target)
        source = (
            ObservedSource(
                path=target.relative_to(self.root).as_posix(), sha256=digest, text=content
            )
            if digest is not None
            else None
        )
        if truncated:
            content += "\n[output truncated]"
        return self.context.observe(
            Observation(success=True, stdout=content, source=source), "controller", started, "."
        )

    async def write_file(self, path: str, text: str) -> Observation:
        return self._write_file(path, text)

    async def write_observed_file(self, source: ObservedSource, text: str) -> Observation:
        return self._write_file(source.path, text, expected_sha256=source.sha256)

    def _write_file(
        self, path: str, text: str, *, expected_sha256: str | None = None
    ) -> Observation:
        started = monotonic()
        target = self._path(path, write=True)
        data = text.encode("utf-8")
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                if self.context.policy.isolated and os.name == "posix":
                    pending.chmod(target.stat().st_mode & 0o777 if target.exists() else 0o644)
                if expected_sha256 is not None and (
                    self._path(path, write=True) != target
                    or self._read(target)[2] != expected_sha256
                ):
                    raise ExecutionError("Patch source changed. Read the current file and retry.")
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
        artifact = Artifact(
            path=target.relative_to(self.root).as_posix(), sha256=hashlib.sha256(data).hexdigest()
        )
        return self.context.observe(
            Observation(success=True, stdout=f"Wrote {artifact.path}", artifacts=[artifact]),
            "controller",
            started,
            ".",
        )

    def authorize_file_write(self, path: str) -> str:
        """Resolve the same authorized destination used by the actual file write."""
        return self._path(path, write=True).relative_to(self.root).as_posix()

    def matches_observed_source(self, source: ObservedSource) -> bool:
        try:
            _, _, digest = self._read(self._path(source.path))
        except (ExecutionError, OSError):
            return False
        return digest == source.sha256

    async def list_directory(self, path: str) -> Observation:
        started = monotonic()
        directory = self._path(path)

        def entries() -> Iterable[str]:
            with os.scandir(directory) as listing:
                for index, entry in enumerate(listing):
                    if index >= 1000:
                        yield "[listing truncated]\n"
                        break
                    if entry.name.casefold() != ".git":
                        yield f"{entry.name}\n"

        return self.context.observe(self._output(entries()), "controller", started, ".")

    async def search_text(self, path: str, query: str) -> Observation:
        started = monotonic()
        target = self._path(path)
        matches = (
            self._search_directory(target, query)
            if target.is_dir()
            else self._search_file(target, query)
        )
        return self.context.observe(self._output(matches), "controller", started, ".")

    def _search_file(
        self, target: Path, query: str, *, directory_search: bool = False
    ) -> Iterable[str]:
        content, truncated, _ = self._read(target, SEARCH_FILE_BYTES if directory_search else None)
        if directory_search and "\0" in content:
            return
        name = target.relative_to(self.root).as_posix()
        lines = content.splitlines()
        if directory_search and truncated and lines and not content.endswith(("\n", "\r")):
            lines.pop()
        for index, line in enumerate(lines, start=1):
            if query in line:
                yield f"{name}:{index}: {line}\n"
        if truncated:
            yield (
                f"[search limited to the first bytes of {name}]\n"
                if directory_search
                else "[search limited to the first bytes of the file]\n"
            )

    def _search_directory(self, target: Path, query: str) -> Iterable[str]:
        pending = [target.relative_to(self.root).as_posix()]
        remaining = SEARCH_ENTRY_LIMIT
        capped = False
        skipped = False
        while pending and remaining:
            directory = pending.pop()
            try:
                with os.scandir(self._path(directory)) as listing:
                    names = sorted(entry.name for entry in islice(listing, remaining + 1))
            except (ExecutionError, OSError):
                if directory == target.relative_to(self.root).as_posix():
                    raise
                skipped = True
                continue
            capped |= len(names) > remaining
            names = names[:remaining]
            remaining -= len(names)
            children = []
            for name in names:
                if name.startswith(".") or name in {"__pycache__", "node_modules"}:
                    continue
                relative = (PurePosixPath(directory) / name).as_posix()
                try:
                    child = self._path(relative)
                    if child.is_dir():
                        children.append(relative)
                    else:
                        yield from self._search_file(child, query, directory_search=True)
                except (ExecutionError, OSError):
                    skipped = True
            pending.extend(reversed(children))
        if capped or pending:
            yield "[search stopped at the directory entry limit]\n"
        if skipped:
            yield "[search skipped inaccessible or out-of-scope entries]\n"

    def _require_process(self) -> None:
        if not self.process_tools_enabled:
            raise deny("Local subprocesses require explicit trust in the workspace and command.")

    def _execution_path(self, path: Path) -> str:
        return str(path)

    @abstractmethod
    async def _run(self, argv: tuple[str, ...], cwd: Path) -> Observation: ...

    async def run_command(self, argv: tuple[str, ...], cwd: str = ".") -> Observation:
        self._require_process()
        if argv not in self.scope.allowed_commands:
            raise deny("Command and arguments must match an allowed command exactly.")
        return await self._run(argv, self._path(cwd))

    async def run_verifier(self, argv: tuple[str, ...]) -> Observation:
        self._require_process()
        return await self._run(argv, self.root)

    async def run_python(self, script: str) -> Observation:
        self._require_process()
        if script not in self.scope.allowed_scripts:
            raise deny("Python script is not approved in the execution scope.")
        target = self._path(script)
        if target.suffix.lower() != ".py" or not target.is_file():
            raise ExecutionError("Python tool requires an existing .py file.")
        return await self._run(("python", self._execution_path(target)), self.root)

    async def run_git(self, operation: GitOperation, cwd: str) -> Observation:
        self._require_process()
        directory = self._path(cwd)
        metadata = directory / ".git"
        check_entry(metadata)
        if not metadata.is_dir():
            raise deny("Git requires a repository with its own .git directory in the workspace.")
        return await self._run(
            (
                "git",
                "--no-pager",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                f"--git-dir={self._execution_path(metadata)}",
                f"--work-tree={self._execution_path(directory)}",
                operation,
                *GIT_ARGUMENTS[operation],
            ),
            directory,
        )
