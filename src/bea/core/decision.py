"""Structured model proposal. Only the normalized action reaches the tools."""

from typing import Annotated

from pydantic import Field

from bea.core.actions import Action, ShortText, ToolCall
from bea.core.audit import AuditFinding
from bea.core.world import HypothesisId, HypothesisProposal


class Decision(ToolCall):
    hypothesis_id: HypothesisId
    goal: ShortText
    reason: ShortText
    expected_evidence: ShortText
    candidates: Annotated[list[HypothesisProposal], Field(max_length=3)]

    def action(self) -> Action:
        return Action(
            tool=self.tool,
            arguments=self.arguments,
            reason=self.reason,
            expected_result=self.expected_evidence,
        )


class NextAction(ToolCall):
    """One useful action with optional reasoning annotations."""

    reason: ShortText
    finding: AuditFinding | None = None
    hypothesis_id: HypothesisId | None = None
    goal: ShortText | None = None
    expected_evidence: ShortText | None = None
    candidates: Annotated[list[HypothesisProposal], Field(max_length=3)] = Field(
        default_factory=list
    )

    def action(self) -> Action:
        return Action(
            tool=self.tool,
            arguments=self.arguments,
            reason=self.reason,
            expected_result=self.expected_evidence or "Make progress toward the task",
        )


Proposal = Decision | NextAction
