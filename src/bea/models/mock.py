"""Deterministic model for tests and CPU-only development."""

from collections.abc import Sequence

from bea.core.actions import Action
from bea.core.decision import Decision
from bea.core.state import AgentState
from bea.core.world import HypothesisProposal
from bea.models.base import ModelBackend, ModelError


class MockModel(ModelBackend):
    identity = "mock:scripted"

    def __init__(self, responses: Sequence[Action | Decision | str]) -> None:
        self.responses = tuple(responses)

    async def generate_action(self, state: AgentState) -> str:
        index = state.step_number - 1
        if not 0 <= index < len(self.responses):
            raise ModelError("The mock action script has been exhausted.")
        response = self.responses[index]
        if isinstance(response, str):
            return response
        if isinstance(response, Decision):
            return response.model_dump_json()
        viable = [idea for idea in state.hypotheses if idea.status not in ("rejected", "resolved")]
        selected = next((idea for idea in viable if idea.id == state.active_hypothesis), None)
        candidate = selected or (viable[0] if viable else None)
        candidates = []
        if candidate is None:
            ids = {idea.id for idea in state.hypotheses}
            hypothesis_id = next(
                f"H{number}" for number in range(1, len(ids) + 2) if f"H{number}" not in ids
            )
            candidates.append(
                HypothesisProposal(
                    id=hypothesis_id,
                    description=f"Scripted strategy {hypothesis_id}",
                    reason="Follow the deterministic mock scenario.",
                    confidence=0.5,
                )
            )
        else:
            hypothesis_id = candidate.id
        return Decision(
            tool=response.tool,
            arguments=response.arguments,
            goal=response.reason,
            reason=response.reason,
            expected_evidence=response.expected_result,
            hypothesis_id=hypothesis_id,
            candidates=candidates,
        ).model_dump_json()
