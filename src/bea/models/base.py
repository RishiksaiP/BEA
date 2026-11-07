"""Model backend contract. Providers supply one raw structured response."""

from abc import ABC, abstractmethod

from pydantic import BaseModel

from bea.core.state import AgentState
from bea.models.registry import ModelProvenance


class ModelError(Exception):
    """An expected inference or transport failure."""


class InferenceTiming(BaseModel, frozen=True):
    context_bytes: int
    prompt_tokens: int
    generated_tokens: int
    tokenize_ms: float
    prefill_ms: float | None = None
    prefill_tokens: int | None = None
    decode_ms: float | None = None
    finish_reason: str | None = None
    output_token_limit: int | None = None
    recovery_feedback: str | None = None
    recovery_feedback_ms: float = 0


class ModelBackend(ABC):
    identity: str
    provenance: ModelProvenance | None = None
    prompt_sha256: str | None = None
    last_timing: InferenceTiming | None = None

    @abstractmethod
    async def generate_action(self, state: AgentState) -> str: ...
