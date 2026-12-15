"""Synthetic routing contracts and independently scored outcomes for P5."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, JsonValue

from bea.core.budgets import RunLimits
from bea.evaluation.training_data import SyntheticExample
from bea.execution.base import AuthorizationScope
from bea.managed.capability_graph import CapabilityNode, CapabilityPlan, run_plan
from bea.managed.intelligence import CapabilityEnvironment, CapabilityRegistry
from bea.managed.intelligence_tools import install_arithmetic, install_partition
from bea.managed.ledger import Ledger
from bea.managed.routing_specialist import RouteLabel

OBJECTIVES = {"exact": "evaluate_arithmetic", "allocation": "partition_integer"}


class RoutingExample(SyntheticExample, frozen=True):
    label: RouteLabel
    status: Literal["ready", "unavailable", "denied"] = "ready"
    arguments: dict[str, JsonValue]
    expected: JsonValue


class RoutingCorpus(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    version: str
    source_sha256: str
    examples: tuple[RoutingExample, ...]


async def execute_route(
    example: RoutingExample, predicted: str, ledger: Ledger
) -> tuple[bool, bool, str | None]:
    """Dispatch with public contract arguments, then compare to the evaluator's label."""
    if example.status != "ready":
        return predicted == example.label, False, None
    if predicted in OBJECTIVES:
        registry = CapabilityRegistry()
        install_arithmetic(registry)
        install_partition(registry)
        environment = CapabilityEnvironment(scope=AuthorizationScope(allowed_tools=()))
        objective = OBJECTIVES[predicted]
        try:
            registry.select(objective, example.arguments, environment)
        except ValueError:
            return False, False, None
        workflow = await run_plan(
            CapabilityPlan(
                objective=example.text,
                nodes=(
                    CapabilityNode(id="result", objective=objective, arguments=example.arguments),
                ),
                finals=("result",),
                budget=RunLimits(elapsed_seconds=3),
            ),
            registry,
            environment,
            ledger,
            workflow=uuid4(),
        )
        final = workflow.nodes["result"].result
        return (
            predicted == example.label
            and workflow.complete
            and final is not None
            and final.value == example.expected,
            True,
            final.evidence if final else None,
        )
    observed: JsonValue
    if predicted == "evidence":
        lines, query = example.arguments.get("lines"), example.arguments.get("term")
        if not isinstance(lines, list) or not isinstance(query, str):
            return False, False, None
        matches = [line for line in lines if isinstance(line, str) and query in line.split()]
        observed = matches[0] if len(matches) == 1 else None
    elif predicted == "recovery":
        failure = example.arguments.get("failure")
        attempts = example.arguments.get("remaining")
        if failure not in ("timeout", "permanent") or type(attempts) is not int:
            return False, False, None
        observed = (
            "retry" if failure == "timeout" and type(attempts) is int and attempts > 0 else "stop"
        )
    else:
        return (
            predicted == example.label and example.expected is None and not example.arguments,
            False,
            None,
        )
    return predicted == example.label and observed == example.expected, True, None
