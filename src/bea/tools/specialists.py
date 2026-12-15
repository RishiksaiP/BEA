"""Capability descriptors and redacted receipts for existing specialist dispatch."""

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from bea.core.observations import Failure

Subtask = Literal["read_sources", "synthesize_evidence"]
TRANSPORTS: dict[Subtask, tuple[str, Literal["structured", "native"]]] = {
    "read_sources": ("gemma-4-12b-unified", "structured"),
    "synthesize_evidence": ("gpt-oss-20b", "native"),
}


class DispatchReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    subtask: Subtask
    model: str
    revision: str = Field(pattern=r"^[a-f0-9]{7,64}$")
    inference_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    transport: Literal["structured", "native"]
    seconds: float = Field(ge=0, allow_inf_nan=False)
    prompt_tokens: int = Field(ge=0)
    generated_tokens: int = Field(ge=0)
    accepted_proposal: bool
    failure_category: Literal["runtime_error", "invalid_proposal"] | None = None

    @model_validator(mode="after")
    def check_role(self) -> "DispatchReceipt":
        if (self.model, self.transport) != TRANSPORTS[self.subtask]:
            raise ValueError("The model and transport must match the experimental subtask.")
        return self


@dataclass(frozen=True)
class SpecialistDescriptor:
    id: str
    domain: str
    verification: str
    version: int = 1
    implementation: Literal["deterministic_tool", "resident_model"] = "deterministic_tool"


DESKTOP_SPECIALISTS = {
    "utility": SpecialistDescriptor("local_utility", "runtime", "direct_result"),
    "memory": SpecialistDescriptor("preferences", "memory", "scoped_ledger"),
    "evidence": SpecialistDescriptor("citation_recall", "research", "scoped_receipt"),
    "browser.pointer": SpecialistDescriptor("windows_pointer", "perception", "window_ownership"),
    "browser": SpecialistDescriptor("gecko_observation", "perception", "document_binding"),
    "files": SpecialistDescriptor("project_inspection", "engineering", "workspace_scope"),
    "git": SpecialistDescriptor("git_inspection", "engineering", "workspace_scope"),
    "research": SpecialistDescriptor("public_retrieval", "research", "source_receipt"),
    "report": SpecialistDescriptor(
        "resident_synthesis", "response", "response_contract", implementation="resident_model"
    ),
    "conversation": SpecialistDescriptor(
        "resident_conversation", "response", "response_completed", implementation="resident_model"
    ),
}


def desktop_specialist(tool: str) -> SpecialistDescriptor | None:
    return DESKTOP_SPECIALISTS.get(tool) or DESKTOP_SPECIALISTS.get(tool.partition(".")[0])


@dataclass(frozen=True)
class DesktopProcedure:
    id: str
    instruction: str
    version: int = 1


DESKTOP_PROCEDURES = {
    "research": DesktopProcedure(
        "research-evidence",
        "Map the question to sources before synthesis. Read the original text for each requested "
        "comparison subject. Match each exact value and identifier to its supporting passage.",
    ),
    "files": DesktopProcedure(
        "repository-understanding",
        "Identify one likely entry point, then read the implementation and the caller when their "
        "relationship matters. Quote exact relative paths and observed behavior.",
    ),
    "recovery": DesktopProcedure(
        "root-cause-recovery",
        "Use the latest failed path and the current listing to narrow the cause. Try one relevant "
        "observed alternative under the same scope.",
    ),
    "report": DesktopProcedure(
        "independent-coverage-review",
        "Before submitting, compare the answer against every named requirement and the observed "
        "evidence. Indicate gaps explicitly and leave completion to the controller's checks.",
    ),
}


@dataclass(frozen=True)
class SubtaskReceipt:
    id: UUID
    operation: str
    specialist: SpecialistDescriptor
    reason: Literal["authorized_dispatch", "exact_request", "native_chat"]
    attempt: int
    phase: Literal["started", "completed", "failed"]
    duration_ms: int | None
    skill_id: str | None = None
    skill_version: int | None = None

    def payload(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "id": str(self.id),
            "subtask_type": self.operation,
            "failure_category": "operation_failed" if self.phase == "failed" else None,
        }


@dataclass(frozen=True)
class RoutingOutcome:
    """Redacted, turn-level labels for rules and evaluation of specialist routing."""

    revision: str | None
    inference_sha256: str | None
    runtime: str | None
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: int
    outcome_check: str
    failure_categories: tuple[Failure, ...]
    delegations: tuple[dict[str, Any], ...] = ()
    unavailable_specialists: tuple[Subtask, ...] = ()

    @classmethod
    def from_trace(cls, trace: dict[str, Any], elapsed_ms: int) -> "RoutingOutcome":
        def digest(value: object, minimum: int) -> str | None:
            if isinstance(value, str) and minimum <= len(value) <= 64:
                return value if re.fullmatch(r"[a-f0-9]+", value) else None
            return None

        def tokens(value: object) -> int | None:
            return value if type(value) is int and value >= 0 else None

        modes = {
            "saved_citations": "saved_receipt",
            "utility": "exact_result",
            "pointer": "window_ownership",
            "memory": "local_ledger",
            "native_chat": "response_completed",
        }
        mode = trace.get("mode")
        runtime = trace.get("runtime_adapter")
        failures = trace.get("failure_categories", ())
        delegations = []
        candidates = trace.get("delegations")
        unavailable = trace.get("unavailable_specialists")
        if isinstance(candidates, list):
            for item in candidates[: len(TRANSPORTS)]:
                try:
                    delegations.append(DispatchReceipt.model_validate(item).model_dump())
                except ValidationError:
                    continue
        return cls(
            revision=digest(trace.get("revision"), 7),
            inference_sha256=digest(trace.get("inference_sha256"), 64),
            runtime=runtime if runtime in ("llama-server", "ollama") else None,
            input_tokens=tokens(trace.get("prompt_tokens")),
            output_tokens=tokens(trace.get("generated_tokens")),
            elapsed_ms=elapsed_ms,
            outcome_check=modes.get(mode, "response_contract")
            if isinstance(mode, str)
            else "response_contract",
            failure_categories=tuple(
                sorted(
                    member
                    for member in Failure
                    if isinstance(failures, list) and member in failures
                )
            ),
            delegations=tuple(delegations),
            unavailable_specialists=tuple(
                name for name in TRANSPORTS if isinstance(unavailable, list) and name in unavailable
            ),
        )


class RoutingReceipts:
    """Correlate repeated operations without retaining their arguments or results."""

    def __init__(self) -> None:
        self.pending: dict[str, SubtaskReceipt] = {}
        self.counts: dict[str, int] = {}
        self.finished: list[SubtaskReceipt] = []

    def record(
        self,
        operation: str,
        phase: str,
        elapsed: int | None,
        procedure: DesktopProcedure | None = None,
    ) -> SubtaskReceipt | None:
        descriptor = desktop_specialist(operation)
        if not descriptor:
            return None
        if phase == "started":
            reason: Literal["authorized_dispatch", "exact_request", "native_chat"]
            if operation == "conversation":
                reason = "native_chat"
            elif (
                operation.startswith(("utility.", "memory.", "evidence."))
                or operation == "browser.pointer"
            ):
                reason = "exact_request"
            else:
                reason = "authorized_dispatch"
            attempt = self.counts.get(operation, 0) + 1
            self.counts[operation] = attempt
            receipt = SubtaskReceipt(
                uuid4(),
                operation,
                descriptor,
                reason,
                attempt,
                "started",
                None,
                procedure.id if procedure else None,
                procedure.version if procedure else None,
            )
            self.pending[operation] = receipt
            return receipt
        if phase not in ("completed", "failed"):
            return None
        previous = self.pending.pop(operation, None)
        if previous is None:
            return None
        receipt = SubtaskReceipt(
            previous.id,
            operation,
            descriptor,
            previous.reason,
            previous.attempt,
            "completed" if phase == "completed" else "failed",
            elapsed,
            previous.skill_id,
            previous.skill_version,
        )
        self.finished.append(receipt)
        return receipt
