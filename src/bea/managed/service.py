"""Engagement-scoped agent sessions and interruption-safe resume."""

import asyncio
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter

from bea.core.agent import Agent, RunResult
from bea.core.config import Config
from bea.core.observations import Observation
from bea.core.state import RunStatus, Task
from bea.evaluation.cases import CASES, Case
from bea.execution.base import ExecutionBackend
from bea.managed.engagement import Approval, Engagement
from bea.managed.ledger import Ledger, digest
from bea.runtime import build_agent
from bea.tools.base import Tool
from bea.tools.registry import ToolRegistry
from bea.trajectories.models import Trajectory


class Binding(BaseModel):
    config: Config
    manifest_path: Path
    manifest_digest: str
    approvals: tuple[Approval, ...]
    task: Task


class MemoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(min_length=1, max_length=160)]


def namespace(engagement: Engagement) -> str:
    return f"{engagement.engagement_id}:{digest(engagement.model_dump(mode='json'))}"


def _registry(ledger: Ledger, engagement: Engagement) -> ToolRegistry:
    async def search(query: MemoryQuery, backend: ExecutionBackend) -> Observation:
        results = ledger.search(namespace(engagement), query.query)
        return backend.context.observe(
            Observation(success=True, stdout=json.dumps(results, ensure_ascii=True)), "controller"
        )

    memory = Tool(
        "memory", "Search verified summaries in this engagement.", TypeAdapter(MemoryQuery), search
    )
    return ToolRegistry((*ToolRegistry().tools, memory))


class SessionJournal:
    def __init__(self, ledger: Ledger, task_id: UUID) -> None:
        self.ledger = ledger
        self.task_id = task_id

    def save(self, trajectory: Trajectory) -> Path:
        if trajectory.trajectory_id != self.task_id:
            raise ValueError("Task checkpoint belongs to a different session.")
        self.ledger.checkpoint(trajectory)
        return self.ledger.path

    def load(self, path: Path) -> Trajectory:
        if path != self.ledger.path:
            raise ValueError("Checkpoint is outside the session ledger.")
        _, checkpoint, _, _ = self.ledger.read(self.task_id)
        if checkpoint is None:
            raise ValueError("Task has no checkpoint.")
        return checkpoint

    def before_action(self, step: int, tool: str, arguments: bytes) -> None:
        self.ledger.begin(
            self.task_id,
            step,
            {
                "tool": tool,
                "arguments": json.loads(arguments),
                "policy_decision": "schema_and_category_passed",
            },
        )


@contextmanager
def lease(ledger: Ledger, task: UUID) -> Iterator[None]:
    path = ledger.path.with_name(f"{ledger.path.name}.{task}.lock")
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("The task is already running.") from error
        yield


def find_case(name: str | None) -> Case | None:
    if name is None:
        return None
    for case in CASES:
        if case.id == name:
            return case
    raise ValueError(f"Unknown trusted case {name!r}.")


def binding_for(
    config: Config,
    task: Task,
    manifest: Path,
    ledger: Ledger,
    approvals: tuple[Approval, ...],
    workspace: Path | None,
) -> tuple[Binding, Engagement]:
    path = manifest.resolve(strict=True)
    engagement = Engagement.load(path)
    case = find_case(task.benchmark_task_id)
    target = workspace or (engagement.targets[0] if len(engagement.targets) == 1 else None)
    if target is None:
        raise ValueError("Select an authorized target with --workspace.")
    settings = engagement.enforce(
        config,
        target,
        ledger.path,
        path,
        approvals,
        task.verify_command if case is None else None,
        case_protected=case.protected if case else (),
    )
    if settings.model.model_file is not None:
        settings.model.model_file = settings.model.model_file.resolve()
    return Binding(
        config=settings,
        manifest_path=path,
        manifest_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        approvals=approvals,
        task=task,
    ), engagement


async def _execute(
    agent: Agent,
    binding: Binding,
    ledger: Ledger,
    task_id: UUID,
    previous: Trajectory | None,
    seconds: float,
    pause_after: int | None,
) -> RunResult:
    deadline = monotonic() + seconds - (previous.runtime_seconds if previous else 0)
    future = asyncio.create_task(
        agent.run(
            binding.task,
            task_id=task_id,
            resume=previous,
            pause_after=pause_after,
        )
    )
    terminal: RunStatus = "timed_out"
    try:
        while (remaining := deadline - monotonic()) > 0:
            if ledger.cancelled(task_id):
                terminal = "cancelled"
                break
            done, _ = await asyncio.wait({future}, timeout=min(0.25, remaining))
            if done:
                try:
                    return future.result()
                except ValueError:
                    if not ledger.cancelled(task_id):
                        raise
                    terminal = "cancelled"
                    break
    finally:
        if not future.done():
            future.cancel()
            with suppress(asyncio.CancelledError):
                await future
    _, checkpoint, _, _ = ledger.read(task_id)
    if checkpoint is None:
        raise ValueError("Task stopped before its first checkpoint.")
    checkpoint.final_outcome = terminal
    checkpoint.final_state.status = terminal
    reason = "operator cancellation" if terminal == "cancelled" else "engagement runtime exhausted"
    checkpoint.termination_reason = reason
    ledger.checkpoint(checkpoint)
    return RunResult(checkpoint.final_state, ledger.path, reason)


def execute(
    ledger: Ledger,
    task_id: UUID,
    binding: Binding | None = None,
    engagement: Engagement | None = None,
    *,
    pause_after: int | None = None,
) -> RunResult:
    with lease(ledger, task_id):
        ledger.verify()
        is_new = binding is not None
        previous = None
        if binding is None:
            raw, previous, pending, cancel = ledger.read(task_id)
            if pending or cancel:
                raise ValueError(
                    "An unfinished dispatch or cancellation prevents automatic resume."
                )
            if previous and previous.final_outcome not in ("running", "interrupted"):
                raise ValueError("Only interrupted tasks can resume.")
            binding = Binding.model_validate(raw)
            # A stored binding predating Phase 1G must resume with its original behavior.
            reasoning = binding.config.agent.reasoning
            if "artifact_context_v2" not in reasoning.model_fields_set:
                reasoning.artifact_context_v2 = False
            if "artifact_validation_v2" not in reasoning.model_fields_set:
                reasoning.artifact_validation_v2 = False
            if (
                hashlib.sha256(binding.manifest_path.read_bytes()).hexdigest()
                != binding.manifest_digest
            ):
                raise ValueError("The original engagement manifest has changed.")
            binding, engagement = binding_for(
                binding.config,
                binding.task,
                binding.manifest_path,
                ledger,
                binding.approvals,
                binding.config.execution.workspace,
            )
        assert engagement is not None
        case = find_case(binding.task.benchmark_task_id)
        agent = build_agent(
            binding.config,
            oracle=case.oracle if case else None,
            tools=_registry(ledger, engagement),
        )
        if is_new:
            ledger.create(task_id, namespace(engagement), binding.model_dump(mode="json"))
        journal = SessionJournal(ledger, task_id)
        agent.storage = journal
        agent.journal = journal
        return asyncio.run(
            _execute(
                agent,
                binding,
                ledger,
                task_id,
                previous,
                engagement.max_runtime_seconds,
                pause_after,
            )
        )
