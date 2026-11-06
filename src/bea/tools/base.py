"""Typed argument validation before dispatching a tool."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

from pydantic import JsonValue, TypeAdapter, ValidationError

from bea.core.actions import validation_details
from bea.core.observations import Failure, Observation
from bea.core.state import ToolName
from bea.execution.base import ExecutionBackend, ExecutionError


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
    ) -> None:
        self.name = name
        self.description = description
        self.arguments = arguments
        self.handler = handler

    def prepare(self, arguments: dict[str, JsonValue], backend: ExecutionBackend) -> PreparedTool:
        try:
            validated = self.arguments.validate_python(arguments)
        except ValidationError as error:
            raise ExecutionError(validation_details(error), Failure.INVALID_TOOL) from error
        return PreparedTool(
            key=(self.name, self.arguments.dump_json(validated)),
            execute=partial(self.handler, validated, backend),
        )

    async def execute(
        self, arguments: dict[str, JsonValue], backend: ExecutionBackend
    ) -> Observation:
        return await self.prepare(arguments, backend).execute()
