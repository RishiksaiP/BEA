"""Typed claims, evidence, and hypotheses in the agent's world state."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from bea.core.actions import ShortText, ToolCall
from bea.core.observations import VerificationSignal

HypothesisId = Annotated[str, StringConstraints(pattern=r"^H[1-9][0-9]*$", max_length=5)]
Confidence = Annotated[float, Field(ge=0, le=1)]
Witness = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=160)]
EvidenceSource = Literal["tool", "verifier"]
EvidenceRelationship = Literal["neutral", "supports", "contradicts"]
HypothesisStatus = Literal["pending", "active", "supported", "rejected", "resolved"]


class EvidenceRef(BaseModel, frozen=True):
    source_step: Annotated[int, Field(ge=0)]
    source: Literal["tool", "verifier", "legacy"]
    excerpt: str


class EvidenceRule(BaseModel, frozen=True):
    """Literal checks against a real observation, proposed before an action runs."""

    model_config = ConfigDict(extra="forbid")

    source: EvidenceSource
    discriminating_test: ToolCall | None = None
    supports: Witness | None = None
    contradicts: Witness | None = None
    supports_signal: VerificationSignal | None = None
    contradicts_signal: VerificationSignal | None = None
    supports_exit_code: int | None = None
    contradicts_exit_code: int | None = None

    @model_validator(mode="after")
    def require_expected_outcome(self) -> Self:
        if self.discriminating_test is not None and all(
            value is None
            for value in (
                self.supports,
                self.contradicts,
                self.supports_signal,
                self.contradicts_signal,
                self.supports_exit_code,
                self.contradicts_exit_code,
            )
        ):
            raise ValueError("A discriminating test needs a predeclared outcome.")
        return self


class HypothesisProposal(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    id: HypothesisId
    description: ShortText
    reason: ShortText
    confidence: Confidence
    evidence_rule: EvidenceRule | None = None


class Hypothesis(HypothesisProposal, frozen=True):
    status: HypothesisStatus = "pending"
    supporting_evidence: tuple[EvidenceRef, ...] = ()
    contradicting_evidence: tuple[EvidenceRef, ...] = ()
    attempts: Annotated[int, Field(ge=0)] = 0
    created_step: Annotated[int, Field(ge=0)] = 0
    updated_step: Annotated[int, Field(ge=0)] = 0


class Fact(BaseModel, frozen=True):
    id: str
    statement: ShortText
    source_step: Annotated[int, Field(ge=0)]
    evidence: EvidenceRef
    confidence: Confidence
    status: Literal["observed", "inferred", "verified", "rejected"]


class Unknown(BaseModel, frozen=True):
    id: str
    question: str
    opened_step: int = 0
    resolved_step: int | None = None


class FailureType(StrEnum):
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"
    INVALID_ACTION = "invalid_action"
    REPEATED_ACTION = "repeated_action"
    WRONG_HYPOTHESIS = "wrong_hypothesis"
    NO_PROGRESS = "no_progress"
    VERIFICATION_FAILED = "verification_failed"
    MODEL_OUTPUT_ERROR = "model_output_error"
    ENVIRONMENT_ERROR = "environment_error"


class StepFailure(BaseModel, frozen=True):
    step: int
    category: FailureType
    detail: str
    hypothesis_id: HypothesisId | None = None


class ProgressSignal(StrEnum):
    NEW_FACT = "new_fact"
    NEW_ARTIFACT = "new_artifact"
    NEW_TEST_RESULT = "new_test_result"
    HYPOTHESIS_CHANGED = "hypothesis_changed"
    DIFFERENT_FAILURE = "different_failure"
    VERIFICATION_IMPROVED = "verification_improved"


class Progress(BaseModel, frozen=True):
    score: int = 0
    signals: tuple[ProgressSignal, ...] = ()
    stagnant_steps: int = 0
    reconsidered: bool = False


def _legacy_facts(value: object) -> object:
    if not isinstance(value, list):
        return value
    return [
        Fact(
            id=f"F{index}",
            statement=entry[:500].strip() or "Legacy note",
            source_step=0,
            evidence=EvidenceRef(source_step=0, source="legacy", excerpt=entry[:500]),
            confidence=0.5,
            status="inferred",
        )
        if isinstance(entry, str)
        else entry
        for index, entry in enumerate(value, start=1)
    ]


def _legacy_hypotheses(value: object) -> object:
    if not isinstance(value, list):
        return value
    return [
        {
            "id": f"H{index}",
            "description": entry.get("description", "Legacy hypothesis"),
            "reason": "Imported from a legacy trajectory.",
            "confidence": 0.5,
            "supporting_evidence": [
                {"source_step": 0, "source": "legacy", "excerpt": note}
                for note in entry.get("evidence", [])
            ],
        }
        if isinstance(entry, dict) and "id" not in entry
        else entry
        for index, entry in enumerate(value, start=1)
    ]


Facts = Annotated[list[Fact], BeforeValidator(_legacy_facts)]
Hypotheses = Annotated[list[Hypothesis], BeforeValidator(_legacy_hypotheses)]
