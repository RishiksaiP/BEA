import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from bea.cli import app
from bea.core.budgets import RunLimits
from bea.core.config import ExecutionConfig
from bea.execution.base import AuthorizationScope
from bea.execution.local import LocalExecutionBackend
from bea.managed.capability_graph import (
    CapabilityNode,
    CapabilityPlan,
    GraphState,
    InputReference,
    is_complete,
    run_plan,
)
from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityEnvironment,
    CapabilityRegistry,
    CapabilityResult,
    Invocation,
    Product,
    ResourceEstimate,
)
from bea.managed.intelligence_tools import (
    PartitionRequest,
    PartitionResult,
    check_partition,
    install_arithmetic,
    install_partition,
    install_read_tools,
)
from bea.managed.ledger import Ledger
from bea.tools.registry import ToolRegistry
from bea.tools.specialists import SpecialistDescriptor

ENV = CapabilityEnvironment(scope=AuthorizationScope(allowed_tools=()))


async def test_existing_files_adapter_preserves_scope_and_returns_unverified_observation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("dispatch note", "utf-8")
    scope = AuthorizationScope(allowed_tools=("files",), writable_paths=())
    backend = LocalExecutionBackend(
        ExecutionConfig(workspace=tmp_path, backend="local", scope=scope)
    )
    registry = CapabilityRegistry()
    install_read_tools(registry, ToolRegistry(), backend)
    env = CapabilityEnvironment(scope=scope)
    payload: dict[str, JsonValue] = {"arguments": {"operation": "read", "path": "source.txt"}}
    selected = registry.select("observe_files", payload, env)
    result = await selected.execute(
        payload, Invocation("Read source", RunLimits(tool_executions=1))
    )
    assert result.value["stdout"] == "dispatch note"
    assert not result.verified and result.usage.tool_executions == 1
    with pytest.raises(ValueError, match="Only scoped observations"):
        await selected.execute(
            {"arguments": {"operation": "write", "path": "source.txt", "text": "changed"}},
            Invocation("Read source", RunLimits(tool_executions=1)),
        )
    assert source.read_bytes() == b"dispatch note"


def test_cli_discovers_and_runs_registered_integer_partition() -> None:
    runner = CliRunner()
    catalog = runner.invoke(app, ["capabilities"])
    assert catalog.exit_code == 0 and '"partition_integer"' in catalog.output
    command = ["capability-run", "partition_integer", "--input"]
    valid = runner.invoke(app, [*command, '{"total":17,"width":5}'])
    assert valid.exit_code == 0
    assert '"complete":3,"leftover":2' in valid.output and '"verified":true' in valid.output
    invalid = runner.invoke(app, [*command, '{"total":17,"width":0}'])
    assert invalid.exit_code == 2


def test_plan_cli_checks_actual_output_and_declines_unknown_objective(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"BEA_STATE_DB": str(tmp_path / "plan.sqlite")}
    passed = runner.invoke(app, ["capability-plan", "Calculate (8 + 3) / 2."], env=env)
    assert passed.exit_code == 0
    output = json.loads(passed.stdout)
    assert output["nodes"]["result"]["result"]["value"] == {"numerator": 11, "denominator": 2}
    assert output["nodes"]["result"]["phase"] == "verified"
    grouped = runner.invoke(
        app,
        ["capability-plan", "Calculate 41 + 3, then split the total into groups of 9."],
        env=env,
    )
    assert grouped.exit_code == 0
    results = json.loads(grouped.stdout)["nodes"]
    assert results["total"]["phase"] == "verified"
    assert results["groups"]["result"]["value"] == {"complete": 4, "leftover": 8}
    unknown = runner.invoke(app, ["capability-plan", "Edit the unrelated workspace."], env=env)
    assert unknown.exit_code == 1
    assert json.loads(unknown.stdout)["plan"] is None


async def test_cancelled_ledger_rejects_a_racing_verified_result(tmp_path: Path) -> None:
    class RacingLedger(Ledger):
        def save_workflow(self, state: GraphState, previous: str | None) -> str:
            if state.complete:
                self.request_cancel(state.id)
            return super().save_workflow(state, previous)

    ledger = RacingLedger(tmp_path / "task.sqlite")
    registry = CapabilityRegistry()
    install_partition(registry)
    run = uuid4()
    plan = CapabilityPlan(
        objective="Cancel while the verifier is returning",
        finals=("parts",),
        nodes=(
            CapabilityNode(
                id="parts",
                objective="partition_integer",
                arguments={"total": 17, "width": 5},
            ),
        ),
        deliverables={"parts": "Return the exact partition."},
        budget=RunLimits(elapsed_seconds=4),
    )
    result = await run_plan(plan, registry, ENV, ledger, workflow=run)
    assert result.cancelled and not result.complete
    assert "parts" in result.unresolved
    assert result.nodes["parts"].phase == "cancelled" and result.nodes["parts"].result is None
    assert ledger.load_workflow(run) == result


async def test_real_arithmetic_graph_persists_and_reuses_checkpoints(tmp_path: Path) -> None:
    registry = CapabilityRegistry()
    install_arithmetic(registry)
    install_partition(registry)
    plan = CapabilityPlan(
        objective="Evaluate the allocation",
        finals=("parts",),
        budget=RunLimits(elapsed_seconds=3),
        nodes=(
            CapabilityNode(
                id="parts",
                objective="partition_integer",
                arguments={"width": 6},
                dependencies=("number",),
                references={"total": InputReference(node="number", field="numerator")},
            ),
            CapabilityNode(
                id="number",
                objective="evaluate_arithmetic",
                arguments={"expression": "(9 + 2) * 3"},
            ),
        ),
    )
    ledger = Ledger(tmp_path / "ledger.sqlite")
    run = uuid4()
    state = await run_plan(plan, registry, ENV, ledger, workflow=run)
    assert is_complete(plan, state) and not state.usage.model_tokens
    result = state.nodes["parts"].result
    assert result and result.value == {"complete": 5, "leftover": 3}
    assert ledger.load_workflow(run) == state
    again = await run_plan(plan, registry, ENV, ledger, workflow=run)
    assert again.nodes == state.nodes and ledger.verify() >= 4
    altered = ENV.model_copy(update={"approvals": frozenset({"write"})})
    with pytest.raises(ValueError, match="authorization"):
        await run_plan(plan, registry, altered, ledger, workflow=run)
    with ledger.workflow_lease(run), pytest.raises(ValueError, match="already running"):
        await run_plan(plan, registry, ENV, ledger, workflow=run)


async def test_invalid_proposal_replans_to_independently_verified_capability(
    tmp_path: Path,
) -> None:
    async def bad(_: PartitionRequest, __: Invocation) -> Product[PartitionResult]:
        return Product(PartitionResult(complete=0, leftover=0))

    registry = CapabilityRegistry()
    install_partition(registry)
    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor("wrong-partition", "mathematical", "invariant"),
                kind="deterministic",
                objectives=("partition_integer",),
                status="available",
            ),
            PartitionRequest,
            PartitionResult,
            bad,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Test bounded alternate",
        finals=("parts",),
        budget=RunLimits(elapsed_seconds=2, retries=1),
        nodes=(
            CapabilityNode(
                id="parts",
                objective="partition_integer",
                capability="wrong-partition",
                fallback="integer-partition",
                arguments={"total": 17, "width": 5},
            ),
        ),
    )
    trace = await run_plan(plan, registry, ENV, Ledger(tmp_path / "test.sqlite"), workflow=uuid4())
    assert trace.replans == 1 and is_complete(plan, trace)
    assert trace.nodes["parts"].capability == "integer-partition"
    assert trace.nodes["parts"].prior_failure == "required verification was rejected"
    assert trace.nodes["parts"].failure is None


async def test_unavailable_model_cannot_block_approved_zero_token_fallback(
    tmp_path: Path,
) -> None:
    registry = CapabilityRegistry()
    install_partition(registry)
    original = registry.resolve("integer-partition")
    registry.register(
        Capability(
            original.descriptor.model_copy(
                update={
                    "specialist": SpecialistDescriptor(
                        "offline-worker", "mathematical", "invariant"
                    ),
                    "model": "unavailable-model",
                }
            ),
            PartitionRequest,
            PartitionResult,
            original.run,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Use an approved fallback when the proposed model is not loaded.",
        nodes=(
            CapabilityNode(
                id="result",
                objective="partition_integer",
                capability="offline-worker",
                fallback="integer-partition",
                arguments={"total": 17, "width": 5},
            ),
        ),
        finals=("result",),
        budget=RunLimits(elapsed_seconds=3, retries=1),
    )
    state = await run_plan(plan, registry, ENV, Ledger(tmp_path / "db.sqlite"), workflow=uuid4())
    assert state.complete and state.replans == 1 and not state.usage.model_tokens
    assert state.nodes["result"].prior_failure == "registered local model is unavailable"


async def test_verification_reserve_blocks_worker_before_consuming_final_tool(
    tmp_path: Path,
) -> None:
    registry = CapabilityRegistry()
    install_partition(registry)
    original = registry.resolve("integer-partition")
    registry.register(
        Capability(
            original.descriptor.model_copy(
                update={
                    "specialist": SpecialistDescriptor(
                        "tool-partition", "mathematical", "invariant"
                    ),
                    "min_tools": 1,
                }
            ),
            PartitionRequest,
            PartitionResult,
            original.run,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Do not let a worker consume the verification reserve.",
        nodes=(
            CapabilityNode(
                id="worker",
                objective="partition_integer",
                capability="tool-partition",
                arguments={"total": 44, "width": 9},
            ),
            CapabilityNode(
                id="final",
                objective="partition_integer",
                dependencies=("worker",),
                arguments={"total": 28, "width": 3},
            ),
        ),
        finals=("final",),
        budget=RunLimits(elapsed_seconds=3, tool_executions=1),
        verification_reserve=RunLimits(tool_executions=1),
    )
    state = await run_plan(plan, registry, ENV, Ledger(tmp_path / "db.sqlite"), workflow=uuid4())
    assert not state.complete and state.usage.tool_executions == 0
    assert state.nodes["worker"].failure == "workflow budget exhausted"


async def test_delegation_requires_explicit_scope_and_can_run_real_cpu_check(
    tmp_path: Path,
) -> None:
    async def delegate(request: PartitionRequest, context: Invocation) -> Product[PartitionResult]:
        assert context.delegate
        child = await context.delegate("integer-partition", request.model_dump(mode="json"))
        with pytest.raises(ValueError, match="allowance"):
            await context.delegate("integer-partition", request.model_dump(mode="json"))
        return Product(PartitionResult.model_validate(child.value))

    registry = CapabilityRegistry()
    install_partition(registry)
    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor(
                    "partition-coordinator", "mathematical", "invariant"
                ),
                objectives=("coordinate_partition",),
                kind="composite",
                status="available",
            ),
            PartitionRequest,
            PartitionResult,
            delegate,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Delegate known arithmetic",
        finals=("coordinator",),
        budget=RunLimits(elapsed_seconds=3),
        nodes=(
            CapabilityNode(
                id="coordinator",
                objective="coordinate_partition",
                delegates=("integer-partition",),
                arguments={"total": 90, "width": 17},
            ),
        ),
    )
    state = await run_plan(plan, registry, ENV, Ledger(tmp_path / "test.sqlite"), workflow=uuid4())
    assert is_complete(plan, state) and len(state.nodes["coordinator"].delegated) == 1
    assert state.nodes["coordinator"].delegated[0].verified


async def test_resource_denial_and_cancellation_prevent_completion(tmp_path: Path) -> None:
    entered = asyncio.Event()
    released = asyncio.Event()

    async def slow(_: PartitionRequest, __: Invocation) -> Product[PartitionResult]:
        entered.set()
        try:
            await asyncio.sleep(20)
        finally:
            released.set()
        raise AssertionError("Controlled cancellation should stop the worker.")

    registry = CapabilityRegistry()
    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor("slow", "mathematical", "invariant"),
                objectives=("partition_integer",),
                kind="deterministic",
                status="available",
                resource=ResourceEstimate(ram_mib=1),
            ),
            PartitionRequest,
            PartitionResult,
            slow,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Check a deadline",
        finals=("parts",),
        budget=RunLimits(elapsed_seconds=1),
        nodes=(
            CapabilityNode(
                id="parts", objective="partition_integer", arguments={"total": 95, "width": 15}
            ),
        ),
    )
    ledger = Ledger(tmp_path / "test.sqlite")
    denied = await run_plan(plan, registry, ENV, ledger, workflow=uuid4())
    assert not entered.is_set() and denied.nodes["parts"].phase == "failed"
    admitted = ENV.model_copy(update={"ram_mib": 1})
    completed = await run_plan(
        plan, registry, admitted, ledger, workflow=uuid4(), cancelled=entered.is_set
    )
    assert released.is_set() and not is_complete(plan, completed)
    assert completed.nodes["parts"].phase == "cancelled"


async def test_source_revision_drift_invalidates_completed_dependents(tmp_path: Path) -> None:
    registry = CapabilityRegistry()
    install_partition(registry)
    source = tmp_path / "values.txt"
    source.write_text("17", "utf-8")

    async def read(_: PartitionRequest, __: Invocation) -> Product[PartitionResult]:
        return Product(
            PartitionResult(complete=0, leftover=int(source.read_text("utf-8"))),
            revision=source.read_text("utf-8"),
        )

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor("local-source", "research", "source-snapshot"),
                kind="tool",
                objectives=("observe_count",),
                status="available",
            ),
            PartitionRequest,
            PartitionResult,
            read,
            check_partition,
        )
    )
    plan = CapabilityPlan(
        objective="Read and partition a verified count",
        finals=("parts",),
        budget=RunLimits(elapsed_seconds=3),
        nodes=(
            CapabilityNode(
                id="source", objective="observe_count", arguments={"total": 17, "width": 20}
            ),
            CapabilityNode(
                id="parts",
                objective="partition_integer",
                arguments={"width": 5},
                dependencies=("source",),
                references={"total": InputReference(node="source", field="leftover")},
            ),
        ),
    )
    ledger = Ledger(tmp_path / "test.sqlite")
    run = uuid4()

    def current(result: CapabilityResult) -> bool:
        return result.revision is None or result.revision == source.read_text("utf-8")

    result = await run_plan(plan, registry, ENV, ledger, workflow=run, current=current)
    assert is_complete(plan, result)
    source.write_text("29", "utf-8")
    result = await run_plan(plan, registry, ENV, ledger, workflow=run, current=current)
    assert not is_complete(plan, result)
    assert result.nodes["source"].failure == "source revision changed"
    assert result.nodes["parts"].failure == "completed dependency is no longer current"
