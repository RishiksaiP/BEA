"""Model backend contract. Providers supply one raw structured response."""

from abc import ABC, abstractmethod

from bea.core.state import AgentState
from bea.models.registry import ModelProvenance


class ModelError(Exception):
    """An expected inference or transport failure."""


class ModelBackend(ABC):
    identity: str
    provenance: ModelProvenance | None = None
    prompt_sha256: str | None = None

    @abstractmethod
    async def generate_action(self, state: AgentState) -> str: ...
