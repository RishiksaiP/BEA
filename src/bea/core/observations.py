"""Evidence produced by tools and verifiers."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from bea.core.contracts import ObservedSource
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


class Observation(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    artifacts: list[Artifact] = []
    source: ObservedSource | None = None
    failure: Failure | None = None
    execution: ExecutionMetadata | None = None
    signal: VerificationSignal | None = None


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

    @property
    def public_evidence(self) -> str:
        if self.verification_method == "isolated_oracle":
            return (
                "Independent verification confirmed the candidate."
                if self.passed
                else "Independent verification rejected the candidate."
            )
        return self.evidence
