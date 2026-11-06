"""Independent task verification interface."""

from abc import ABC, abstractmethod

from bea.core.observations import VerificationResult
from bea.core.state import AgentState, Task


class Verifier(ABC):
    @abstractmethod
    async def verify(self, task: Task, state: AgentState) -> VerificationResult: ...
