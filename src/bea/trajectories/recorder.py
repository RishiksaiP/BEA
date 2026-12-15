"""Snapshot a run after each attempt and on completion."""

import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from bea.core.config import Config
from bea.core.state import AgentState
from bea.execution.base import ExecutionContext
from bea.models.base import ModelBackend
from bea.trajectories.models import (
    PhaseEvent,
    RunEnvironment,
    TaskPhase,
    Trajectory,
    TrajectoryStep,
)
from bea.trajectories.storage import TrajectoryStorage


class Recorder:
    def __init__(
        self,
        config: Config,
        state: AgentState,
        model: ModelBackend,
        storage: TrajectoryStorage | None,
        context: ExecutionContext,
        *,
        task_id: UUID | None = None,
        resume: Trajectory | None = None,
    ) -> None:
        self.storage = storage
        self.started = time.monotonic() - (resume.runtime_seconds if resume is not None else 0)
        if resume is not None:
            if (
                resume.model != model.identity
                or resume.model_provenance != model.provenance
                or resume.prompt_sha256 != model.prompt_sha256
                or resume.environment.execution != context.policy
                or resume.configuration.execution.scope != context.scope
            ):
                raise ValueError("The original model or execution policy has changed.")
            self.trajectory = resume.model_copy(deep=True)
            self.trajectory.termination_reason = None
            self.path: Path | None = None
            self.phase(TaskPhase.RUNNING, state.step_number)
            self._checkpoint(state)
            return
        self.trajectory = Trajectory(
            trajectory_id=task_id or uuid4(),
            task=state.task,
            benchmark_task_id=state.task.benchmark_task_id,
            trial_seed=state.task.trial_seed,
            evaluation_strategy=state.task.evaluation_strategy,
            started_at=datetime.now(UTC),
            model=model.identity,
            model_provenance=model.provenance,
            prompt_sha256=model.prompt_sha256,
            configuration=config.model_copy(deep=True),
            environment=RunEnvironment(
                platform=platform.platform(),
                python=platform.python_version(),
                workspace=context.policy.workspace,
                execution=context.policy,
            ),
            final_state=state.model_copy(deep=True),
        )
        self.trajectory.configuration.execution.backend = context.policy.backend
        self.trajectory.configuration.execution.scope = context.scope
        self.phase(TaskPhase.PENDING, 0)
        self.path = storage.save(self.trajectory) if storage is not None else None

    def phase(self, phase: TaskPhase, step: int) -> None:
        if not self.trajectory.phases or self.trajectory.phases[-1].phase != phase:
            self.trajectory.phases.append(PhaseEvent(phase=phase, step=step))

    def _checkpoint(self, state: AgentState) -> None:
        self.trajectory.final_state = state.model_copy(deep=True)
        self.trajectory.final_outcome = state.status
        self.trajectory.runtime_seconds = time.monotonic() - self.started
        self.trajectory.number_of_actions = len(state.attempted_actions)
        if self.storage is not None:
            self.path = self.storage.save(self.trajectory)

    def append(self, step: TrajectoryStep, state: AgentState) -> None:
        self.trajectory.steps.append(step)
        self._checkpoint(state)

    def finish(self, state: AgentState, reason: str) -> None:
        match state.status:
            case "success":
                phase = TaskPhase.COMPLETED
            case "command_passed":
                phase = TaskPhase.PARTIAL_SUCCESS
            case "blocked":
                phase = TaskPhase.BLOCKED
            case "interrupted":
                phase = TaskPhase.INTERRUPTED
            case "cancelled":
                phase = TaskPhase.CANCELLED
            case "timed_out":
                phase = TaskPhase.BUDGET_EXHAUSTED
            case _:
                if reason == "sandbox cleanup failed":
                    phase = TaskPhase.BLOCKED
                elif reason.startswith("progress window") or "unproductive" in reason:
                    phase = TaskPhase.STALLED
                elif "limit" in reason or "budget" in reason.lower():
                    phase = TaskPhase.BUDGET_EXHAUSTED
                elif state.verification and not state.verification.passed:
                    phase = TaskPhase.FAILED_VERIFICATION
                else:
                    phase = TaskPhase.STALLED
        self.phase(phase, state.step_number)
        self.trajectory.termination_reason = reason
        self._checkpoint(state)
