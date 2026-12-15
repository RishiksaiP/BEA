"""Typed discovery and execution over existing specialist identities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from bea.core.budgets import RunLimits, RunUsage
from bea.core.state import ToolName
from bea.execution.base import AuthorizationScope
from bea.tools.specialists import SpecialistDescriptor

CapabilityKind = Literal[
    "deterministic",
    "tool",
    "procedure",
    "symbolic",
    "language_model",
    "multimodal",
    "neural_network",
    "adapter",
    "retrieval",
    "simulation",
    "composite",
]
Availability = Literal["available", "experimental", "unavailable", "incompatible", "validated"]
MemoryMiB = Annotated[int, Field(ge=0)]


class ResourceEstimate(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    ram_mib: MemoryMiB = 0
    vram_mib: MemoryMiB = 0
    load_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0


class CapabilityDescriptor(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    specialist: SpecialistDescriptor
    kind: CapabilityKind
    objectives: tuple[str, ...]
    tools: tuple[ToolName, ...] = ()
    approvals: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    backend: Literal["controller", "docker", "gecko"] = "controller"
    model: str | None = None
    resource: ResourceEstimate = Field(default_factory=ResourceEstimate)
    status: Availability = "experimental"
    read_only: bool = True
    min_tools: Annotated[int, Field(ge=0)] = 0
    limitations: tuple[str, ...] = ()
    provenance: str | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.provenance is None:
            data.pop("provenance", None)
        return data


class CapabilityEnvironment(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    scope: AuthorizationScope
    approvals: frozenset[str] = frozenset()
    dependencies: frozenset[str] = frozenset()
    backends: frozenset[str] = frozenset({"controller"})
    models: frozenset[str] = frozenset()
    resident_models: frozenset[str] = frozenset()
    ram_mib: MemoryMiB = 0
    vram_mib: MemoryMiB = 0
    experimental: bool = False


@dataclass(frozen=True)
class Invocation:
    objective: str
    budget: RunLimits
    delegate: Callable[[str, dict[str, JsonValue]], Awaitable[CapabilityResult]] | None = None
    evidence: tuple[str, ...] = ()
    subtask: str | None = None


@dataclass(frozen=True)
class Product[Output: BaseModel]:
    value: Output
    usage: RunUsage = field(default_factory=RunUsage)
    revision: str | None = None


class CapabilityFailure(RuntimeError):
    """A failed invocation with measured work already spent."""

    def __init__(self, message: str, usage: RunUsage) -> None:
        super().__init__(message)
        if min(usage.prompt_tokens, usage.generated_tokens, usage.tool_executions) < 0:
            raise ValueError("Capability usage must be nonnegative.")
        self.usage = usage


class CapabilityResult(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    capability: str
    version: int
    value: dict[str, JsonValue]
    verified: bool = False
    evidence: str | None = None
    revision: str | None = None
    usage: RunUsage
    seconds: float


@dataclass(frozen=True)
class Capability[Input: BaseModel, Output: BaseModel]:
    descriptor: CapabilityDescriptor
    request: type[Input]
    response: type[Output]
    run: Callable[[Input, Invocation], Awaitable[Product[Output]]]
    verify: Callable[[Input, Output], str | None] | None = None

    async def execute(
        self, arguments: dict[str, JsonValue], context: Invocation
    ) -> CapabilityResult:
        request = self.request.model_validate_json(
            json.dumps(arguments, allow_nan=False), strict=True
        )
        started = monotonic()
        result = await self.run(request, context)
        if not isinstance(result.value, self.response):
            raise ValueError("Capability result has the wrong response type.")
        value = self.response.model_validate(result.value.model_dump(), strict=True)
        body = value.model_dump_json().encode()
        if len(body) > 65536:
            raise ValueError("Capability evidence exceeds the inline result limit.")
        usage = result.usage
        if min(usage.prompt_tokens, usage.generated_tokens, usage.tool_executions) < 0:
            raise ValueError("Capability usage must be nonnegative.")
        evidence = self.verify(request, value) if self.verify else None
        identity = self.descriptor.specialist
        return CapabilityResult(
            capability=identity.id,
            version=identity.version,
            value=value.model_dump(mode="json"),
            verified=evidence is not None,
            evidence=(
                hashlib.sha256(
                    b"\0".join(
                        (
                            identity.id.encode(),
                            str(identity.version).encode(),
                            request.model_dump_json().encode(),
                            body,
                            evidence.encode(),
                        )
                    )
                ).hexdigest()
                if evidence is not None
                else None
            ),
            revision=result.revision,
            usage=usage,
            seconds=monotonic() - started,
        )


class CapabilityRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, Capability[Any, Any]] = {}

    def register[Input: BaseModel, Output: BaseModel](
        self, capability: Capability[Input, Output]
    ) -> None:
        identity = capability.descriptor.specialist.id
        if identity in self._entries:
            raise ValueError(f"Duplicate capability: {identity}")
        self._entries[identity] = capability

    def resolve(self, identity: str) -> Capability[Any, Any]:
        try:
            return self._entries[identity]
        except KeyError as error:
            raise ValueError(f"Unknown capability: {identity}") from error

    @staticmethod
    def ineligible(reason: CapabilityDescriptor, environment: CapabilityEnvironment) -> str | None:
        match reason.status:
            case "unavailable" | "incompatible":
                return reason.status
            case "experimental" if not environment.experimental:
                return "experimental profile is disabled"
        if not set(reason.tools).issubset(environment.scope.allowed_tools):
            return "required tool scope is absent"
        if not set(reason.approvals).issubset(environment.approvals):
            return "required approval is absent"
        if not set(reason.dependencies).issubset(environment.dependencies):
            return "required dependency is absent"
        if reason.backend not in environment.backends:
            return "execution backend is unavailable"
        if reason.model and reason.model not in environment.models:
            return "registered local model is unavailable"
        if reason.model and environment.resident_models - {reason.model}:
            return "another managed model already occupies the inference slot"
        if reason.resource.ram_mib > environment.ram_mib or (
            reason.model not in environment.resident_models
            and reason.resource.vram_mib > environment.vram_mib
        ):
            return "insufficient measured memory headroom"
        return None

    def discover(
        self,
        environment: CapabilityEnvironment,
        performance: dict[str, tuple[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                **item.descriptor.model_dump(mode="json"),
                "input": item.request.model_json_schema(),
                "output": item.response.model_json_schema(),
                "ineligible": self.ineligible(item.descriptor, environment),
                "historical_verified": (performance or {}).get(
                    item.descriptor.specialist.id,
                    (performance or {}).get(item.descriptor.model or "", (0, 0)),
                ),
            }
            for item in self._entries.values()
        ]

    def select(
        self,
        objective: str,
        arguments: dict[str, JsonValue],
        environment: CapabilityEnvironment,
        performance: dict[str, tuple[int, int]] | None = None,
    ) -> Capability[Any, Any]:
        eligible = []
        for item in self._entries.values():
            if objective not in item.descriptor.objectives or self.ineligible(
                item.descriptor, environment
            ):
                continue
            try:
                item.request.model_validate_json(
                    json.dumps(arguments, allow_nan=False), strict=True
                )
            except ValueError:
                continue
            eligible.append(item)
        if not eligible:
            raise ValueError(f"No eligible implementation for {objective}.")

        def priority(item: Capability[Any, Any]) -> tuple[bool, bool, float, float, str]:
            record = item.descriptor
            history = performance or {}
            wins, trials = history.get(
                record.specialist.id, history.get(record.model or "", (0, 0))
            )
            rate = wins / trials if trials > 0 else 0.0
            return (
                record.model is not None,
                record.model is not None and record.model not in environment.resident_models,
                -rate if isfinite(rate) else 0.0,
                record.resource.load_seconds,
                record.specialist.id,
            )

        return min(eligible, key=priority)
