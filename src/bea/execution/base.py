"""Scope policy and execution boundary shared by tools and verifiers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict

from bea.core.actions import Argument
from bea.core.observations import Failure, Observation
from bea.core.state import ToolName
from bea.execution.policy import ExecutionMetadata, ExecutionPolicy, Executor

GitOperation = Literal["status", "diff", "log", "show"]


class AuthorizationScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed_tools: tuple[ToolName, ...] = ("files", "shell", "python", "git")
    allowed_commands: tuple[tuple[Argument, ...], ...] = (("pytest", "-q"),)
    allowed_scripts: tuple[Argument, ...] = ()
    protected_paths: tuple[Argument, ...] = ()
    writable_paths: tuple[Argument, ...] | None = None
    network_access: Literal[False] = False
    trusted_processes: bool = False


class ExecutionError(Exception):
    def __init__(self, message: str, failure: Failure = Failure.TOOL_ERROR) -> None:
        super().__init__(message)
        self.failure = failure


@dataclass(frozen=True)
class ExecutionContext:
    policy: ExecutionPolicy
    scope: AuthorizationScope

    def observe(
        self,
        observation: Observation,
        executor: Executor,
        started: float | None = None,
        cwd: str | None = None,
        sandbox_id: str | None = None,
    ) -> Observation:
        process = executor in ("host", "container")
        observation.execution = ExecutionMetadata(
            backend=self.policy.backend,
            executor=executor,
            sandbox_id=sandbox_id,
            network_enabled=self.policy.network_enabled if process else False,
            timeout_seconds=self.policy.timeout_seconds if process else None,
            duration_ms=round((monotonic() - started) * 1000) if started is not None else 0,
            resources=self.policy.resources if executor == "container" else None,
            working_directory=cwd,
        )
        return observation


class ExecutionBackend(ABC):
    context: ExecutionContext

    @property
    def scope(self) -> AuthorizationScope:
        return self.context.scope

    @property
    def process_tools_enabled(self) -> bool:
        return self.context.policy.isolated or self.scope.trusted_processes

    @abstractmethod
    async def run_command(self, argv: tuple[str, ...], cwd: str = ".") -> Observation: ...

    @abstractmethod
    async def run_verifier(self, argv: tuple[str, ...]) -> Observation: ...

    @abstractmethod
    async def run_python(self, script: str) -> Observation: ...

    @abstractmethod
    async def run_git(self, operation: GitOperation, cwd: str) -> Observation: ...

    @abstractmethod
    async def read_file(self, path: str) -> Observation: ...

    @abstractmethod
    async def write_file(self, path: str, text: str) -> Observation: ...

    @abstractmethod
    async def list_directory(self, path: str) -> Observation: ...

    @abstractmethod
    async def search_text(self, path: str, query: str) -> Observation: ...
