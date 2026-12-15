"""Model backend contract. Providers supply one raw structured response."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, SerializerFunctionWrapHandler, model_serializer

from bea.core.procedures import ProcedureActivation
from bea.core.state import AgentState
from bea.models.registry import ModelProvenance


class ModelError(Exception):
    """An expected inference or transport failure."""


class ModelBudgetError(Exception):
    """Inference could not safely proceed under a configured token budget."""


class PromptBudgetError(ModelBudgetError):
    """No generation started because the prompt and output reserve cannot fit."""


class InferenceTiming(BaseModel, frozen=True):
    context_bytes: int
    prompt_tokens: int
    generated_tokens: int
    tokenize_ms: float | None = None
    prefill_ms: float | None = None
    prefill_tokens: int | None = None
    decode_ms: float | None = None
    finish_reason: str | None = None
    output_token_limit: int | None = None
    initial_prompt_tokens: int | None = None
    reserved_generation_tokens: int | None = None
    recovery_feedback: str | None = None
    recovery_feedback_ms: float = 0
    procedure_activation: ProcedureActivation | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.procedure_activation is None:
            data.pop("procedure_activation", None)
        return data


class ModelBackend(ABC):
    identity: str
    provenance: ModelProvenance | None = None
    prompt_sha256: str | None = None
    last_timing: InferenceTiming | None = None
    supports_token_budget: bool = False

    @abstractmethod
    async def generate_action(self, state: AgentState) -> str: ...

    async def generate_budgeted_action(self, state: AgentState, remaining_tokens: int) -> str:
        raise ModelBudgetError("The model backend cannot enforce a run-wide token limit.")
