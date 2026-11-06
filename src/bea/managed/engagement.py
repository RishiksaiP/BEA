"""Load and enforce an operator-owned scope before starting an agent."""

from pathlib import Path
from typing import Annotated, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

from bea.core.actions import Argument
from bea.core.config import Config
from bea.core.state import ToolName
from bea.execution.base import AuthorizationScope, ExecutionBackend
from bea.execution.policy import ResourceLimits

Approval = Literal["write", "shell", "python"]
EngagementId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]


class HardwareVmProvider(Protocol):
    """An operator-provisioned, disposable hardware-virtualized execution backend."""

    def validate_isolation(self) -> None: ...

    def open(self, config: Config) -> ExecutionBackend: ...


class Engagement(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    engagement_id: EngagementId
    targets: Annotated[tuple[Path, ...], Field(min_length=1)]
    allowed_tools: Annotated[tuple[ToolName, ...], Field(min_length=1)]
    profile: Literal["trusted_docker", "hostile_vm"]
    network_destinations: tuple[str, ...] = ()
    write_files: bool = False
    protected_paths: tuple[Argument, ...] = ()
    required_approvals: tuple[Approval, ...] = ()
    allowed_commands: tuple[tuple[Argument, ...], ...] = ()
    verification_commands: tuple[tuple[Argument, ...], ...] = ()
    allowed_scripts: tuple[Argument, ...] = ()
    max_runtime_seconds: Annotated[float, Field(ge=1, le=7200)] = 180
    max_steps: Annotated[int, Field(ge=1, le=100)] = 20
    command_timeout_seconds: Annotated[float, Field(ge=1, le=300)] = 45
    resources: ResourceLimits = Field(default_factory=ResourceLimits)

    @classmethod
    def load(cls, manifest: Path) -> "Engagement":
        content = cls.model_validate(yaml.safe_load(manifest.read_text(encoding="utf-8")))
        targets = tuple((manifest.resolve().parent / path).resolve() for path in content.targets)
        return content.model_copy(update={"targets": targets})

    def enforce(
        self,
        config: Config,
        workspace: Path,
        ledger: Path,
        manifest: Path,
        approvals: tuple[Approval, ...],
        command: tuple[str, ...] | None,
        *,
        case_protected: tuple[str, ...] = (),
    ) -> Config:
        if self.profile == "hostile_vm":
            raise ValueError(
                "Hostile workloads require a validated hardware VM with a confined host process."
            )
        if self.network_destinations:
            raise ValueError(
                "Network destinations are denied until host egress enforcement exists."
            )
        if config.execution.backend != "docker":
            raise ValueError("Engagements require the trusted Docker profile.")
        target = workspace.resolve(strict=True)
        if not target.is_dir() or target not in self.targets:
            raise ValueError("Workspace is not an authorized repository target.")
        controller = Path(__file__).resolve().parents[1]
        if any(path.resolve().is_relative_to(target) for path in (controller, ledger, manifest)):
            raise ValueError("Controller, engagement and ledger must be outside the target.")
        if not set(approvals) <= set(self.required_approvals):
            raise ValueError("Approval does not match an engagement approval requirement.")
        if command is not None and command not in self.verification_commands:
            raise ValueError("Verifier argv is outside the engagement allowlist.")
        allowed = tuple(
            tool
            for tool in self.allowed_tools
            if tool not in self.required_approvals or tool in approvals
        )
        allow_writes = self.write_files and (
            "write" not in self.required_approvals or "write" in approvals
        )
        if not allowed:
            raise ValueError("No tool is authorized after applying the engagement approvals.")
        settings = config.model_copy(deep=True)
        settings.execution.workspace = target
        settings.execution.scope = AuthorizationScope(
            allowed_tools=allowed,
            allowed_commands=self.allowed_commands,
            allowed_scripts=self.allowed_scripts,
            protected_paths=(*self.protected_paths, *case_protected, *self.allowed_scripts)
            if allow_writes
            else (".",),
        )
        settings.execution.resources = self.resources
        settings.execution.command_timeout_seconds = self.command_timeout_seconds
        settings.agent.max_steps = min(config.agent.max_steps, self.max_steps)
        return settings
