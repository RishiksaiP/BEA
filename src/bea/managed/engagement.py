"""Load and enforce an operator-owned scope before starting an agent."""

from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

from bea.browser_workflow import BrowserSite, valid_path
from bea.core.actions import Argument
from bea.core.config import Config
from bea.core.state import ToolName
from bea.execution.base import AuthorizationScope, ExecutionBackend
from bea.execution.policy import ResourceLimits
from bea.execution.workspace import _relative_path
from bea.managed.native_audit import NativeAudit
from bea.research import validate_document_url

Approval = Literal[
    "write", "shell", "python", "browser_site", "python_audit", "java_audit", "native_audit"
]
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
    public_documents: Annotated[tuple[Argument, ...], Field(max_length=8)] = ()
    browser_site: BrowserSite | None = None
    browser_success_path: Argument | None = None
    browser_success_text: Argument | None = None
    browser_required_download: Argument | None = None
    python_audit_ruff: Path | None = None
    java_audit_jdk: Path | None = None
    java_audit_class: Argument | None = None
    native_audit: NativeAudit | None = None
    investigation_report: Argument | None = None
    native_required_outputs: Annotated[tuple[Argument, ...], Field(max_length=16)] = ()
    native_reference_outputs: bool = False
    native_require_output_attribution: bool = False
    native_canonical_explanations: bool = False
    repair_check: tuple[Argument, ...] = ()
    repair_inputs: Annotated[tuple[Argument, ...], Field(max_length=16)] = ()
    write_files: bool = False
    protected_paths: tuple[Argument, ...] = ()
    writable_paths: tuple[Argument, ...] | None = None
    required_approvals: tuple[Approval, ...] = ()
    allowed_commands: tuple[tuple[Argument, ...], ...] = ()
    verification_commands: tuple[tuple[Argument, ...], ...] = ()
    allowed_scripts: tuple[Argument, ...] = ()
    max_runtime_seconds: Annotated[float, Field(ge=1, le=7200)] = 180
    max_steps: Annotated[int, Field(ge=1, le=100)] = 20
    command_timeout_seconds: Annotated[float, Field(ge=1, le=300)] = 45
    resources: ResourceLimits = Field(default_factory=ResourceLimits)

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.writable_paths is None:
            data.pop("writable_paths", None)
        if not self.public_documents:
            data.pop("public_documents", None)
        if not self.repair_check:
            data.pop("repair_check", None)
        if not self.repair_inputs:
            data.pop("repair_inputs", None)
        if not self.native_required_outputs:
            data.pop("native_required_outputs", None)
        if not self.native_reference_outputs:
            data.pop("native_reference_outputs", None)
        if not self.native_require_output_attribution:
            data.pop("native_require_output_attribution", None)
        if not self.native_canonical_explanations:
            data.pop("native_canonical_explanations", None)
        for field in (
            "browser_site",
            "browser_success_path",
            "browser_success_text",
            "browser_required_download",
            "python_audit_ruff",
            "java_audit_jdk",
            "java_audit_class",
            "native_audit",
            "investigation_report",
        ):
            if data.get(field) is None:
                data.pop(field, None)
        return data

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
        if "python_audit" in self.allowed_tools:
            ruff = self.python_audit_ruff
            if (
                ruff is None
                or not ruff.is_absolute()
                or "python_audit" not in self.required_approvals
            ):
                raise ValueError(
                    "Python audit requires an absolute Ruff path and explicit approval."
                )
        elif self.python_audit_ruff is not None:
            raise ValueError("Authorize python_audit to use a Ruff executable.")
        if "java_audit" in self.allowed_tools:
            jdk, source = self.java_audit_jdk, self.java_audit_class
            if (
                jdk is None
                or not jdk.is_absolute()
                or jdk.resolve().is_relative_to(workspace.resolve())
                or source is None
                or _relative_path(source).suffix.lower() != ".class"
                or "java_audit" not in self.required_approvals
            ):
                raise ValueError(
                    "Java audit requires a trusted JDK outside the workspace, one declared "
                    "class file, and explicit approval."
                )
        elif self.java_audit_jdk is not None or self.java_audit_class is not None:
            raise ValueError("Authorize java_audit to use Java audit settings.")
        if "native_audit" in self.allowed_tools:
            if self.native_audit is None or "native_audit" not in self.required_approvals:
                raise ValueError("Native audit requires a pinned benign binary and approval.")
            self.native_audit.validate_scope(workspace)
        elif self.native_audit is not None:
            raise ValueError("Authorize native_audit to use native analysis settings.")
        if "browser_site" in self.allowed_tools:
            site, success = self.browser_site, self.browser_success_path
            if (
                site is None
                or not success
                or not valid_path(success)
                or not self.browser_success_text
                or "browser_site" not in self.required_approvals
                or not any(
                    r.method == "GET" and r.path == "/" and not r.download for r in site.routes
                )
                or any(r.method == "GET" and r.path == success for r in site.routes)
                or not any(
                    r.method == "POST" and r.path == success and not r.download for r in site.routes
                )
            ):
                raise ValueError(
                    "Browser sites require approval and a declared POST receipt and visible text."
                )
            if self.browser_required_download is not None and not any(
                r.method == "GET" and r.path == self.browser_required_download and r.download
                for r in site.routes
            ):
                raise ValueError("The required download must be a declared GET attachment.")
        elif (
            self.browser_site
            or self.browser_success_path
            or self.browser_success_text
            or self.browser_required_download is not None
        ):
            raise ValueError("Authorize browser_site to use local site settings.")
        if (
            set(self.allowed_tools).intersection(("research", "browser"))
            and not self.public_documents
        ):
            raise ValueError("Research and browser tools require exact approved public documents.")
        if self.public_documents:
            from urllib.parse import urlsplit

            if len(set(self.public_documents)) != len(self.public_documents):
                raise ValueError("Approved public documents must be distinct.")
            for url in self.public_documents:
                parsed = urlsplit(url)
                if parsed.query or parsed.fragment:
                    raise ValueError(
                        "Approved public documents cannot contain queries or fragments."
                    )
                validate_document_url(url, (parsed.hostname or "",))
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
        protected = (
            *self.protected_paths,
            *case_protected,
            *self.allowed_scripts,
            *((self.java_audit_class,) if self.java_audit_class is not None else ()),
            *((self.native_audit.source,) if self.native_audit is not None else ()),
        )
        writable: tuple[str, ...] | None = None
        if self.writable_paths is not None:
            blocked = tuple(
                PurePosixPath(_relative_path(path).as_posix().casefold()) for path in protected
            )
            normalized = tuple(_relative_path(path).as_posix() for path in self.writable_paths)
            writable = tuple(
                dict.fromkeys(
                    path
                    for path in normalized
                    if allow_writes
                    and path != "."
                    and not any(
                        PurePosixPath(path.casefold()).is_relative_to(prefix) for prefix in blocked
                    )
                )
            )
        settings.execution.scope = AuthorizationScope(
            allowed_tools=allowed,
            allowed_commands=self.allowed_commands,
            allowed_scripts=self.allowed_scripts,
            protected_paths=protected if allow_writes else (".",),
            writable_paths=writable,
        )
        settings.execution.resources = self.resources
        settings.execution.command_timeout_seconds = self.command_timeout_seconds
        settings.agent.max_steps = min(config.agent.max_steps, self.max_steps)
        return settings
