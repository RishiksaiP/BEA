"""Typed argument validation before dispatching a tool."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from pydantic import JsonValue, TypeAdapter, ValidationError

from bea.core.actions import validation_details
from bea.core.observations import Failure, Observation
from bea.core.state import ToolName
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.tools.specialists import SpecialistDescriptor


@dataclass(frozen=True)
class PreparedTool:
    key: tuple[str, bytes]
    execute: Callable[[], Awaitable[Observation]]


class Tool[Args]:
    def __init__(
        self,
        name: ToolName,
        description: str,
        arguments: TypeAdapter[Args],
        handler: Callable[[Args, ExecutionBackend], Awaitable[Observation]],
        *,
        controller_only: bool = False,
        specialist: SpecialistDescriptor | None = None,
        generation_schema: dict[str, Any] | None = None,
        evidence_handler: (
            Callable[[Args, ExecutionBackend, Sequence[Observation]], Awaitable[Observation]] | None
        ) = None,
    ) -> None:
        self.name = name
        self.description = description
        self.arguments = arguments
        self.handler = handler
        self.controller_only = controller_only
        self.specialist = specialist
        self.generation_schema = generation_schema
        self.evidence_handler = evidence_handler

    def prepare(
        self,
        arguments: dict[str, JsonValue],
        backend: ExecutionBackend,
        observations: Sequence[Observation] = (),
    ) -> PreparedTool:
        try:
            validated = self.arguments.validate_python(arguments)
        except ValidationError as error:
            raise ExecutionError(validation_details(error), Failure.INVALID_TOOL) from error
        return PreparedTool(
            key=(self.name, self.arguments.dump_json(validated)),
            execute=(
                partial(self.evidence_handler, validated, backend, observations)
                if self.evidence_handler
                else partial(self.handler, validated, backend)
            ),
        )

    async def execute(
        self, arguments: dict[str, JsonValue], backend: ExecutionBackend
    ) -> Observation:
        return await self.prepare(arguments, backend).execute()
