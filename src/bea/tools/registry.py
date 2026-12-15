"""Tool discovery, validation, and authorization."""

from collections.abc import Iterable, Sequence
from typing import Any

from bea.core.actions import ToolCall
from bea.core.observations import Failure, Observation
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.tools.base import PreparedTool, Tool
from bea.tools.builtin import builtin_tools
from bea.tools.specialists import SpecialistDescriptor


class ToolRegistry:
    def __init__(
        self, tools: Iterable[Tool[Any]] | None = None, *, batch_source_reads: bool = False
    ) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in (
            builtin_tools(batch_source_reads=batch_source_reads) if tools is None else tools
        ):
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def available(self, backend: ExecutionBackend) -> list[Tool[Any]]:
        return [
            tool
            for tool in self._tools.values()
            if tool.name in backend.scope.allowed_tools
            and (tool.name == "files" or tool.controller_only or backend.process_tools_enabled)
            and (tool.name != "python" or backend.scope.allowed_scripts)
            and (tool.name != "shell" or backend.scope.allowed_commands)
        ]

    @property
    def tools(self) -> tuple[Tool[Any], ...]:
        return tuple(self._tools.values())

    def available_specialists(self, backend: ExecutionBackend) -> tuple[SpecialistDescriptor, ...]:
        return tuple(
            tool.specialist for tool in self.available(backend) if tool.specialist is not None
        )

    def prepare(
        self,
        call: ToolCall,
        backend: ExecutionBackend,
        observations: Sequence[Observation] = (),
    ) -> PreparedTool:
        tool = self._tools.get(call.tool)
        if tool is None:
            raise ExecutionError(f"Unknown tool: {call.tool}", Failure.INVALID_TOOL)
        if tool not in self.available(backend):
            raise ExecutionError(
                f"Tool is outside the execution scope: {tool.name}", Failure.SCOPE_DENIED
            )
        return tool.prepare(call.arguments, backend, observations)

    async def execute(self, call: ToolCall, backend: ExecutionBackend) -> Observation:
        return await self.prepare(call, backend).execute()
