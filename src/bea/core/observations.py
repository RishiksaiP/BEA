"""Evidence produced by tools and verifiers."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from bea.core.contracts import ObservedSource
from bea.core.test_quality import PublicExampleResult
from bea.execution.policy import ExecutionMetadata


class Failure(StrEnum):
    MODEL_ERROR = "model_error"
    MALFORMED_ACTION = "malformed_action"
    INVALID_TOOL = "invalid_tool"
    REPEATED_ACTION = "repeated_action"
    SCOPE_DENIED = "scope_denied"
    SANDBOX_ERROR = "sandbox_error"
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"
    VERIFICATION_FAILED = "verification_failed"
    VERIFIER_ERROR = "verifier_error"


class Artifact(BaseModel, frozen=True):
    path: str
    sha256: str


class VerificationSignal(StrEnum):
    MATCH = "match"
    MISMATCH = "mismatch"
    SYNTAX_ERROR = "syntax_error"
    CANDIDATE_ERROR = "candidate_error"
    PROTOCOL_ERROR = "protocol_error"
    INTEGRITY_VIOLATION = "integrity_violation"
    MISSING_ARTIFACT = "missing_artifact"
    ENVIRONMENT_ERROR = "environment_error"


class IntegrityCheck(BaseModel, frozen=True):
    name: str
    passed: bool


class VerificationVerdict(StrEnum):
    FAILED = "failed"
    COMMAND_PASSED = "command_passed"
    VERIFIED_SUCCESS = "verified_success"


StageName = Literal["basic", "hidden", "boundary", "properties", "holdout", "sensitive_holdout"]


class VerificationStage(BaseModel, frozen=True):
    stage: StageName
    pass_number: int
    passed: bool
    checks: int
    matches: int
    signal: VerificationSignal


class ReportDiagnostic(BaseModel, frozen=True):
    requirement: str
    field: str
    detail: str
    available: tuple[str, ...] = ()
    tool: Literal["files", "python_audit", "research", "native_audit"] | None = None
    evidence_path: str | None = None
    needs_evidence: bool = False


class BrowserTabState(BaseModel, frozen=True):
    tab: int
    path: str
    observed_controls: str | None = None
    revision: str | None = None


class BrowserSiteState(BaseModel, frozen=True):
    active_tab: int
    tabs: tuple[BrowserTabState, ...]
    submissions: int
    attachment_observed: bool
    reused_tab: int | None = None


class PatchRejection(BaseModel, frozen=True):
    path: str
    revision: str
    proposal_sha256: str
    detail: str
    unchanged: bool = False


class Observation(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    artifacts: list[Artifact] = []
    source: ObservedSource | None = None
    sources: Annotated[tuple[ObservedSource, ...], Field(max_length=4)] = ()
    failure: Failure | None = None
    execution: ExecutionMetadata | None = None
    signal: VerificationSignal | None = None
    public_preflight: PublicExampleResult | None = None
    rejected_patch_path: str | None = None
    patch_rejection: PatchRejection | None = None
    document_tool: Literal["research", "browser"] | None = None
    browser_page: str | None = None
    browser_requires_root: bool = False
    browser_state: BrowserSiteState | None = None
    python_audit_scan: bool = False
    native_audit_result: str | None = None
    repair_verification: ExecutionMetadata | None = None
    report_diagnostic: ReportDiagnostic | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_provenance(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.sources:
            data.pop("sources", None)
        if self.document_tool is None:
            data.pop("document_tool", None)
        if self.browser_page is None:
            data.pop("browser_page", None)
        if not self.browser_requires_root:
            data.pop("browser_requires_root", None)
        if self.browser_state is None:
            data.pop("browser_state", None)
        if not self.python_audit_scan:
            data.pop("python_audit_scan", None)
        if self.native_audit_result is None:
            data.pop("native_audit_result", None)
        if self.repair_verification is None:
            data.pop("repair_verification", None)
        if self.report_diagnostic is None:
            data.pop("report_diagnostic", None)
        if self.patch_rejection is None:
            data.pop("patch_rejection", None)
        return data

    def source_records(self) -> tuple[ObservedSource, ...]:
        return (self.source,) if self.source is not None else self.sources


class ProjectVerificationReceipt(BaseModel, frozen=True):
    task_id: UUID
    specification_sha256: str
    workspace_sha256: str
    artifacts: dict[str, str]
    evaluator_sha256: str
    policy_sha256: str
    image_id: str
    stdout_sha256: str
    stderr_sha256: str
    checks: tuple[str, ...]
    failed: tuple[str, ...]
    evaluator_version: Literal["python-project-boundary-v1"] = "python-project-boundary-v1"


class VerificationResult(BaseModel):
    passed: bool
    evidence: str
    observation: Observation
    verification_method: Literal["command", "isolated_oracle"] = "command"
    trusted_verifier: bool = False
    verification_environment: tuple[ExecutionMetadata, ...] = ()
    reproduction_attempts: int = 0
    reproduction_count: int = 0
    reproduction_success: bool | None = None
    integrity_checks: tuple[IntegrityCheck, ...] = ()
    snapshot_sha256: str | None = None
    verifier_sha256: str | None = None
    cached: bool = False
    verdict: VerificationVerdict | None = None
    visible_tests_passed: bool | None = None
    hidden_tests_passed: bool | None = None
    boundary_tests_passed: bool | None = None
    property_checks_passed: bool | None = None
    replay_passed: bool | None = None
    integrity_checks_passed: bool | None = None
    failure_reason: str | None = None
    stages: tuple[VerificationStage, ...] = ()
    suspicious_paths: tuple[str, ...] = ()
    verifier_version: str | None = None
    manifest_sha256: str | None = None
    controller_sha256: str | None = None
    project_receipt: ProjectVerificationReceipt | None = None

    @model_serializer(mode="wrap")
    def serialize_project_receipt(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        payload: dict[str, object] = handler(self)
        if self.project_receipt is None:
            payload.pop("project_receipt", None)
        return payload

    @property
    def public_evidence(self) -> str:
        if self.verification_method == "isolated_oracle":
            return (
                "Independent verification confirmed the candidate."
                if self.passed
                else "Independent verification rejected the candidate."
            )
        return self.evidence
