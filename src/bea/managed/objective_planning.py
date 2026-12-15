"""Translate a conversation turn through trusted, scope-specific planning recipes."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from bea.core.budgets import RunLimits
from bea.desktop_context import SessionEnvelope, arithmetic_expression
from bea.managed.capability_graph import CapabilityNode, CapabilityPlan, InputReference, NodeId

_ALLOCATION = re.compile(
    r"(?:calculate|compute|work out)\s+([^,]{1,128}),?\s+then\s+"
    r"(?:split|divide|pack)\s+(?:the total|the result|it)\s+into\s+"
    r"(?:groups|batches|sets|boxes|crates|packs)\s+of\s+([1-9][0-9]{0,29})[.!?]?",
    re.IGNORECASE,
)


class ObjectiveShape(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    nodes: tuple[CapabilityNode, ...]
    deliverables: dict[NodeId, str]
    constraints: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObjectiveRoute:
    """A host-owned recognizer and plan builder, never executable model output."""

    name: str
    match: Callable[[SessionEnvelope], ObjectiveShape | None]


class PlanningDecision(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    route: str | None = None
    objective: ObjectiveShape | None = None
    plan: CapabilityPlan | None = None
    unresolved: tuple[str, ...] = Field(default=())


def plan_objective(
    turn: SessionEnvelope,
    routes: Iterable[ObjectiveRoute],
    budget: RunLimits,
    *,
    verification_reserve: RunLimits | None = None,
) -> PlanningDecision:
    matches = [(route.name, shape) for route in routes if (shape := route.match(turn))]
    if len(matches) != 1:
        return PlanningDecision(
            unresolved=(
                ("Several approved workflows match the request. Select its intended scope.",)
                if matches
                else ("No approved workflow covers the current objective.",)
            )
        )
    route, objective = matches[0]
    if objective.unknowns:
        return PlanningDecision(route=route, objective=objective, unresolved=objective.unknowns)
    plan = CapabilityPlan(
        objective=turn.latest.content,
        nodes=objective.nodes,
        finals=tuple(objective.deliverables),
        budget=budget,
        verification_reserve=verification_reserve,
        deliverables=objective.deliverables,
    )
    return PlanningDecision(route=route, objective=objective, plan=plan)


def exact_arithmetic(turn: SessionEnvelope) -> ObjectiveShape | None:
    expression = arithmetic_expression(turn.latest.content.strip(), word_arithmetic=True)
    if expression is None or len(expression) > 128:
        return None
    return ObjectiveShape(
        nodes=(
            CapabilityNode(
                id="result",
                objective="evaluate_arithmetic",
                arguments={"expression": expression},
            ),
        ),
        deliverables={"result": "Return the exact rational result."},
        entities=(expression,),
    )


def exact_allocation(turn: SessionEnvelope) -> ObjectiveShape | None:
    match = _ALLOCATION.fullmatch(turn.latest.content.strip())
    if match is None:
        return None
    expression, width = match.groups()
    normalized = arithmetic_expression(f"Calculate {expression}", word_arithmetic=True)
    if normalized is None:
        return ObjectiveShape(
            nodes=(),
            deliverables={},
            unknowns=("Provide a supported arithmetic expression for the total.",),
        )
    return allocation_shape(normalized, int(width))


def allocation_shape(expression: str, width: int) -> ObjectiveShape:
    """Compose the exact calculator and integer partitioner from typed arguments."""
    return ObjectiveShape(
        nodes=(
            CapabilityNode(
                id="total",
                objective="evaluate_arithmetic",
                arguments={"expression": expression},
            ),
            CapabilityNode(
                id="groups",
                objective="partition_integer",
                dependencies=("total",),
                arguments={"width": width},
                references={
                    "total": InputReference(node="total", field="numerator"),
                    "denominator": InputReference(node="total", field="denominator"),
                },
            ),
        ),
        deliverables={"groups": "Return the whole group count and leftover quantity."},
        constraints=("The calculated total must be a nonnegative integer.",),
        entities=(expression, str(width)),
    )
