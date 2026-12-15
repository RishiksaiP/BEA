"""Bounded local execution of typed capability plans."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from time import monotonic
from typing import Annotated, Literal, Protocol, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from bea.core.budgets import RunLimits, RunUsage
from bea.execution.base import ExecutionError
from bea.managed.intelligence import (
    CapabilityEnvironment,
    CapabilityFailure,
    CapabilityRegistry,
    CapabilityResult,
    Invocation,
)

NodeId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
NodePhase = Literal["pending", "running", "verified", "proposed", "failed", "blocked", "cancelled"]


class InputReference(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    node: NodeId
    field: str
    require_verified: bool = True


class CapabilityNode(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    objective: Annotated[str, Field(min_length=1, max_length=80)]
    capability: str | None = None
    fallback: str | None = None
    delegates: Annotated[tuple[str, ...], Field(max_length=3)] = ()
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    references: dict[str, InputReference] = Field(default_factory=dict)
    dependencies: tuple[NodeId, ...] = ()


class CapabilityPlan(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    objective: Annotated[str, Field(min_length=1, max_length=4000)]
    nodes: Annotated[tuple[CapabilityNode, ...], Field(min_length=1, max_length=12)]
    finals: Annotated[tuple[NodeId, ...], Field(min_length=1)]
    budget: RunLimits
    verification_reserve: RunLimits | None = None
    deliverables: dict[NodeId, Annotated[str, Field(min_length=1, max_length=480)]] = Field(
        default_factory=dict
    )

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.verification_reserve is None:
            data.pop("verification_reserve", None)
        if not self.deliverables:
            data.pop("deliverables", None)
        return data

    @model_validator(mode="after")
    def check_graph(self) -> Self:
        if self.budget.elapsed_seconds is None:
            raise ValueError("Capability execution requires a wall-time budget.")
        if self.deliverables and self.deliverables.keys() != set(self.finals):
            raise ValueError("Every named deliverable must have a final verification node.")
        if self.verification_reserve is not None:
            if self.verification_reserve.model_fields_set - {"elapsed_seconds", "tool_executions"}:
                raise ValueError("Reserve only time and tool calls for final verification.")
            for amount, maximum in (
                (self.verification_reserve.elapsed_seconds, self.budget.elapsed_seconds),
                (self.verification_reserve.tool_executions, self.budget.tool_executions),
            ):
                if amount is not None and (maximum is None or amount > maximum):
                    raise ValueError("Verification reserve exceeds the workflow budget.")
        by_id = {node.id: node for node in self.nodes}
        if len(by_id) != len(self.nodes) or len(set(self.finals)) != len(self.finals):
            raise ValueError("Capability nodes and final requirements must be unique.")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(key: str) -> None:
            if key not in by_id or key in visiting:
                raise ValueError("Capability graph has a missing dependency or a cycle.")
            if key in visited:
                return
            node = by_id[key]
            dependencies = set(node.dependencies)
            if (
                len(dependencies) != len(node.dependencies)
                or node.arguments.keys() & node.references.keys()
            ):
                raise ValueError("Capability node has duplicate dependencies or input bindings.")
            if any(item.node not in dependencies for item in node.references.values()):
                raise ValueError("Evidence references must name an explicit dependency.")
            if len(set(node.delegates)) != len(node.delegates) or (
                node.capability and node.fallback == node.capability
            ):
                raise ValueError("A capability fallback or delegation is duplicated.")
            visiting.add(key)
            for dependency in node.dependencies:
                visit(dependency)
            visiting.remove(key)
            visited.add(key)

        for key in self.finals:
            visit(key)
        if visited != set(by_id):
            raise ValueError("Every node must contribute to a final requirement.")
        inputs = [
            (node.objective, node.capability, node.arguments, node.references)
            for node in self.nodes
        ]
        if any(item in inputs[:index] for index, item in enumerate(inputs)):
            raise ValueError("Capability graph contains duplicate work.")
        return self


class NodeState(BaseModel):
    phase: NodePhase = "pending"
    capability: str | None = None
    result: CapabilityResult | None = None
    failure: str | None = None
    replan: str | None = None
    prior_failure: str | None = None
    delegated: list[CapabilityResult] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.prior_failure is None:
            data.pop("prior_failure", None)
        return data


class GraphState(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    binding: str
    nodes: dict[NodeId, NodeState]
    finals: tuple[NodeId, ...]
    elapsed: float = 0
    usage: RunUsage = Field(default_factory=RunUsage)
    replans: int = 0
    cancelled: bool = False
    deliverables: dict[NodeId, str] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.deliverables:
            data.pop("deliverables", None)
        if not self.cancelled:
            data.pop("cancelled", None)
        return data

    @property
    def unresolved(self) -> dict[str, str]:
        return {
            key: requirement
            for key, requirement in self.deliverables.items()
            if self.nodes[key].phase != "verified"
        }

    @property
    def complete(self) -> bool:
        return (
            not self.cancelled
            and bool(self.finals)
            and all(self.nodes[key].phase == "verified" for key in self.finals)
        )


class GraphJournal(Protocol):
    def workflow_lease(self, workflow: UUID) -> AbstractContextManager[None]: ...
    def load_workflow(self, workflow: UUID) -> GraphState | None: ...
    def save_workflow(self, state: GraphState, previous: str | None) -> str: ...
    def workflow_cancelled(self, workflow: UUID) -> bool: ...


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def is_complete(plan: CapabilityPlan, state: GraphState) -> bool:
    return state.finals == plan.finals and state.complete


async def run_plan(
    plan: CapabilityPlan,
    registry: CapabilityRegistry,
    environment: CapabilityEnvironment,
    journal: GraphJournal,
    *,
    workflow: UUID,
    cancelled: Callable[[], bool] = lambda: False,
    current: Callable[[CapabilityResult], bool] = lambda result: result.revision is None,
    performance: dict[str, tuple[int, int]] | None = None,
) -> GraphState:
    with journal.workflow_lease(workflow):
        return await _run_plan(
            plan,
            registry,
            environment,
            journal,
            workflow=workflow,
            cancelled=lambda: cancelled() or journal.workflow_cancelled(workflow),
            current=current,
            performance=performance,
        )


async def _run_plan(
    plan: CapabilityPlan,
    registry: CapabilityRegistry,
    environment: CapabilityEnvironment,
    journal: GraphJournal,
    *,
    workflow: UUID,
    cancelled: Callable[[], bool],
    current: Callable[[CapabilityResult], bool],
    performance: dict[str, tuple[int, int]] | None,
) -> GraphState:
    scope = environment.scope.model_dump(mode="json")
    found = registry.discover(environment)
    bound = fingerprint(
        {
            "plan": plan.model_dump(mode="json"),
            "scope": scope,
            "approvals": sorted(environment.approvals),
            "contracts": [
                {key: value for key, value in item.items() if key != "ineligible"} for item in found
            ],
        }
    )
    state = journal.load_workflow(workflow)
    previous = fingerprint(state.model_dump(mode="json")) if state else None
    if state is None:
        state = GraphState(
            id=workflow,
            binding=bound,
            nodes={node.id: NodeState() for node in plan.nodes},
            finals=plan.finals,
            deliverables=plan.deliverables,
        )
    elif state.binding != bound:
        raise ValueError("Capability plan, authorization or registered contracts changed.")
    checkpoint = state
    started = monotonic() - state.elapsed

    def save() -> None:
        nonlocal previous
        checkpoint.elapsed = monotonic() - started
        previous = journal.save_workflow(checkpoint, previous)

    def account(usage: RunUsage) -> None:
        state.usage.prompt_tokens += usage.prompt_tokens
        state.usage.generated_tokens += usage.generated_tokens
        state.usage.tool_executions += usage.tool_executions

    for state_node in state.nodes.values():
        if state_node.phase == "running":
            state_node.phase, state_node.failure = "blocked", "previous dispatch interrupted"
        if state_node.result and state_node.result.revision and not current(state_node.result):
            state_node.phase, state_node.failure = "blocked", "source revision changed"
    for _ in plan.nodes:
        for node in plan.nodes:
            record = state.nodes[node.id]
            if record.phase in {"proposed", "verified"} and any(
                state.nodes[parent].phase not in {"proposed", "verified"}
                for parent in node.dependencies
            ):
                record.phase, record.failure = (
                    "blocked",
                    "completed dependency is no longer current",
                )
    save()
    pending = {node.id: node for node in plan.nodes if state.nodes[node.id].phase == "pending"}
    for node in plan.nodes:
        if (
            node.fallback
            and node.objective not in registry.resolve(node.fallback).descriptor.objectives
        ):
            raise ValueError("A fallback must support the same objective.")
    while pending:
        for key, node in tuple(pending.items()):
            if any(dependency in pending for dependency in node.dependencies):
                continue
            pending.pop(key)
            record = state.nodes[key]
            if cancelled():
                state.cancelled = True
                record.phase, record.failure = "cancelled", "operator cancelled"
                save()
                continue
            if any(
                state.nodes[dependency].phase not in {"proposed", "verified"}
                for dependency in node.dependencies
            ):
                record.phase, record.failure = "blocked", "dependency did not complete"
                save()
                continue
            remaining = (plan.budget.elapsed_seconds or 0) - (monotonic() - started)
            tokens = (
                None
                if plan.budget.model_tokens is None
                else plan.budget.model_tokens - state.usage.model_tokens
            )
            tools = (
                None
                if plan.budget.tool_executions is None
                else plan.budget.tool_executions - state.usage.tool_executions
            )
            if (reserve := plan.verification_reserve) and key not in plan.finals:
                remaining -= reserve.elapsed_seconds or 0
                if tools is not None:
                    tools -= reserve.tool_executions or 0
            if remaining <= 0:
                record.phase, record.failure = "blocked", "workflow budget exhausted"
                save()
                continue
            capability = None
            try:
                arguments = dict(node.arguments)
                evidence = []
                for name, reference in node.references.items():
                    result = state.nodes[reference.node].result
                    if (
                        not result
                        or (reference.require_verified and not result.verified)
                        or not current(result)
                    ):
                        raise ValueError("Required evidence is unavailable, stale or unverified.")
                    arguments[name] = result.value[reference.field]
                    if result.evidence is not None:
                        evidence.append(result.evidence)
                selected = record.replan or node.capability
                capability = (
                    registry.resolve(selected)
                    if selected
                    else registry.select(node.objective, arguments, environment, performance)
                )
                if node.objective not in capability.descriptor.objectives:
                    raise ValueError("Capability does not support this objective.")
                if reason := registry.ineligible(capability.descriptor, environment):
                    raise ValueError(reason)
                if (
                    tokens is not None and tokens <= 0 and capability.descriptor.model is not None
                ) or (tools is not None and tools < capability.descriptor.min_tools):
                    record.phase, record.failure = "blocked", "workflow budget exhausted"
                    save()
                    continue
                record.capability = capability.descriptor.specialist.id
                record.phase = "running"
                save()
                if state.cancelled:
                    continue

                ticket = {"used": False, "revoked": False}

                async def delegate(
                    identity: str,
                    data: dict[str, JsonValue],
                    allowed: tuple[str, ...] = node.delegates,
                    target: NodeState = record,
                    permission: dict[str, bool] = ticket,
                    deadline: float = monotonic() + remaining,
                    referenced_evidence: tuple[str, ...] = tuple(evidence),
                ) -> CapabilityResult:
                    if (
                        cancelled()
                        or permission["used"]
                        or permission["revoked"]
                        or identity not in allowed
                        or identity == target.capability
                    ):
                        raise ValueError("Delegation is outside the node's allowance.")
                    permission["used"] = True
                    worker = registry.resolve(identity)
                    if (
                        not worker.descriptor.read_only
                        or worker.descriptor.model is not None
                        or worker.descriptor.tools
                        or registry.ineligible(worker.descriptor, environment)
                    ):
                        raise ValueError(
                            "Delegation requires an eligible deterministic read-only capability."
                        )
                    child = await worker.execute(
                        data,
                        Invocation(
                            plan.objective,
                            RunLimits(elapsed_seconds=min(deadline - monotonic(), 7200)),
                            evidence=referenced_evidence,
                            subtask=identity,
                        ),
                    )
                    if (
                        not child.verified
                        or child.usage.model_tokens
                        or child.usage.tool_executions
                    ):
                        raise ValueError("Delegated verification failed or exceeded its allowance.")
                    if permission["revoked"] or cancelled():
                        raise ValueError("Delegation expired with the parent capability.")
                    target.delegated.append(child)
                    save()
                    if state.cancelled:
                        raise ValueError("Delegation expired with operator cancellation.")
                    return child

                invocation = Invocation(
                    plan.objective,
                    RunLimits(
                        elapsed_seconds=remaining,
                        model_tokens=tokens or None,
                        tool_executions=tools or None,
                    ),
                    delegate if node.delegates else None,
                    evidence=tuple(evidence),
                    subtask=node.objective,
                )
                async with asyncio.timeout(remaining):
                    task = asyncio.create_task(capability.execute(arguments, invocation))
                    try:
                        while not task.done():
                            if cancelled():
                                break
                            await asyncio.wait({task}, timeout=0.1)
                        if cancelled():
                            state.cancelled = True
                            record.phase, record.failure = "cancelled", "operator cancelled"
                        else:
                            result = task.result()
                            account(result.usage)
                            if (tokens is not None and result.usage.model_tokens > tokens) or (
                                tools is not None and result.usage.tool_executions > tools
                            ):
                                record.phase = "blocked"
                                record.failure = "Capability exceeded its assigned resource budget."
                            else:
                                record.result = result
                                record.phase = "verified" if result.verified else "proposed"
                                if not result.verified and (
                                    capability.verify or key in plan.finals
                                ):
                                    record.phase, record.failure = (
                                        "failed",
                                        "required verification was rejected",
                                    )
                    finally:
                        ticket["revoked"] = True
                        if not task.done():
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
            except TimeoutError:
                record.phase, record.failure = "blocked", "capability expired"
            except CapabilityFailure as error:
                account(error.usage)
                record.phase, record.failure = "failed", str(error)[:600]
                if (tokens is not None and error.usage.model_tokens > tokens) or (
                    tools is not None and error.usage.tool_executions > tools
                ):
                    record.phase = "blocked"
            except (ArithmeticError, ExecutionError, KeyError, OSError, ValueError) as error:
                record.phase, record.failure = "failed", str(error)[:600]
            except asyncio.CancelledError:
                state.cancelled = True
                record.phase, record.failure = "cancelled", "caller cancelled"
                save()
                raise
            if (
                record.phase == "failed"
                and (record.capability is None or (capability and capability.descriptor.read_only))
                and node.fallback
                and node.fallback != record.capability
                and record.replan is None
                and state.replans < (plan.budget.retries or 0)
            ):
                alternate = registry.resolve(node.fallback)
                if alternate.descriptor.read_only and not registry.ineligible(
                    alternate.descriptor, environment
                ):
                    state.replans += 1
                    record.prior_failure, record.failure = record.failure, None
                    record.phase, record.replan, record.result = "pending", node.fallback, None
                    pending[key] = node
            save()
    return state
