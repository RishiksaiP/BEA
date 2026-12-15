"""Real deterministic and authorized tool capabilities."""

from fractions import Fraction
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from bea.core.actions import Action
from bea.core.budgets import RunUsage
from bea.core.observations import Observation
from bea.desktop_context import calculate
from bea.execution.base import ExecutionBackend
from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityRegistry,
    Invocation,
    Product,
)
from bea.managed.learning import PracticeExperience
from bea.managed.ledger import Ledger
from bea.tools.registry import ToolRegistry
from bea.tools.specialists import DESKTOP_SPECIALISTS, SpecialistDescriptor


class ArithmeticRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    expression: Annotated[str, Field(min_length=1, max_length=128)]


class RationalResult(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    numerator: int
    denominator: Annotated[int, Field(gt=0)]


async def arithmetic(request: ArithmeticRequest, _: Invocation) -> Product[RationalResult]:
    value = calculate(request.expression)
    return Product(RationalResult(numerator=value.numerator, denominator=value.denominator))


def check_arithmetic(request: ArithmeticRequest, answer: RationalResult) -> str | None:
    exact = calculate(request.expression)
    received = Fraction(answer.numerator, answer.denominator)
    return f"Exact rational evaluation of {request.expression!r}" if received == exact else None


class PartitionRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    total: Annotated[int, Field(ge=0, le=10**30)]
    width: Annotated[int, Field(gt=0, le=10**30)]
    denominator: Literal[1] = 1


class PartitionResult(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    complete: Annotated[int, Field(ge=0)]
    leftover: Annotated[int, Field(ge=0)]


async def partition(request: PartitionRequest, _: Invocation) -> Product[PartitionResult]:
    complete, leftover = divmod(request.total, request.width)
    return Product(PartitionResult(complete=complete, leftover=leftover))


def check_partition(request: PartitionRequest, answer: PartitionResult) -> str | None:
    if answer.complete < 0 or not 0 <= answer.leftover < request.width:
        return None
    if answer.complete * request.width + answer.leftover != request.total:
        return None
    return "Integer partition conservation and remainder bounds"


def install_arithmetic(registry: CapabilityRegistry) -> None:
    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor(
                    "exact-arithmetic", "mathematical", "exact-rational"
                ),
                kind="deterministic",
                objectives=("evaluate_arithmetic",),
                status="validated",
                limitations=("Reuses the bounded desktop arithmetic grammar.",),
            ),
            ArithmeticRequest,
            RationalResult,
            arithmetic,
            check_arithmetic,
        )
    )


def install_partition(registry: CapabilityRegistry) -> None:
    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor(
                    "integer-partition", "mathematical", "partition-invariant"
                ),
                kind="deterministic",
                objectives=("partition_integer",),
                status="available",
            ),
            PartitionRequest,
            PartitionResult,
            partition,
            check_partition,
        )
    )


class ToolRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    arguments: dict[str, JsonValue]


def install_read_tools(
    registry: CapabilityRegistry, tools: ToolRegistry, backend: ExecutionBackend
) -> None:
    """Use the prepared-tool dispatcher and its existing execution permissions."""
    for tool in tools.available(backend):
        if tool.name not in {"files", "research", "browser", "memory", "browser_site"}:
            continue

        async def observe(
            request: ToolRequest, _: Invocation, name: str = tool.name
        ) -> Product[Observation]:
            operation = request.arguments.get("operation")
            if name in {"files", "browser_site"} and operation not in {
                "read",
                "list",
                "search",
                "inspect",
            }:
                raise ValueError("Only scoped observations are available through this capability.")
            action = Action.model_validate(
                {
                    "tool": name,
                    "arguments": request.arguments,
                    "reason": "Approved scope observation",
                    "expected_result": "Observation",
                }
            )
            value = await tools.execute(action, backend)
            if not value.success:
                raise ValueError(value.stderr or "Scoped observation failed.")
            return Product(value, RunUsage(tool_executions=1))

        descriptor = tool.specialist or SpecialistDescriptor(tool.name, "tool", "dispatcher")
        registry.register(
            Capability(
                CapabilityDescriptor(
                    specialist=SpecialistDescriptor(
                        f"tool-{tool.name}", descriptor.domain, descriptor.verification
                    ),
                    kind="tool",
                    objectives=(f"observe_{tool.name}",),
                    tools=(tool.name,),
                    backend=backend.context.policy.backend
                    if backend.context.policy.backend == "docker"
                    else "controller",
                    status="available",
                    min_tools=1,
                    limitations=("Tool output is scoped evidence.",),
                ),
                ToolRequest,
                Observation,
                observe,
            )
        )


class PracticeLookup(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    task_id: Annotated[str, Field(min_length=36, max_length=36)]


def install_practice_review(
    registry: CapabilityRegistry, ledger: Ledger, approved: frozenset[UUID]
) -> None:
    """Expose preapproved, redacted practice results through the existing ledger."""
    if not approved:
        return

    def load(request: PracticeLookup) -> PracticeExperience:
        identity = UUID(request.task_id)
        if identity not in approved:
            raise ValueError("Practice experience is outside the approved review scope.")
        return ledger.practice_experience(identity)

    async def review(request: PracticeLookup, _: Invocation) -> Product[PracticeExperience]:
        return Product(load(request))

    def check_record(request: PracticeLookup, record: PracticeExperience) -> str | None:
        if not record.private_passed or record != load(request):
            return None
        return record.trajectory_sha256

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor(
                    "gym-practice-review", "learning", "redacted-ledger"
                ),
                kind="retrieval",
                objectives=("review_practice",),
                approvals=("practice-review",),
                status="available",
                limitations=("Read-only review of preapproved practice outcomes.",),
            ),
            PracticeLookup,
            PracticeExperience,
            review,
            check_record,
        )
    )


class PreferenceLookup(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=80)]


class PreferenceObservation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: str


def install_preference_reader(
    registry: CapabilityRegistry, ledger: Ledger, approved: frozenset[str]
) -> None:
    if not approved:
        return

    def load(request: PreferenceLookup) -> str:
        if request.name not in approved:
            raise ValueError("Preference is outside the approved retrieval scope.")
        value = ledger.desktop_preference("read", request.name, "")
        if value is None:
            raise ValueError("The approved preference was not recorded.")
        return value

    async def read(request: PreferenceLookup, _: Invocation) -> Product[PreferenceObservation]:
        value = load(request)
        return Product(PreferenceObservation(name=request.name, value=value))

    def check(request: PreferenceLookup, result: PreferenceObservation) -> str | None:
        return (
            "approved saved preference"
            if result.name == request.name and result.value == load(request)
            else None
        )

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=DESKTOP_SPECIALISTS["memory"],
                kind="retrieval",
                objectives=("recall_preference",),
                approvals=("preference-read",),
                status="available",
                limitations=("Existing SQLite preferences, with an explicit per-name allowlist.",),
            ),
            PreferenceLookup,
            PreferenceObservation,
            read,
            check,
        )
    )
