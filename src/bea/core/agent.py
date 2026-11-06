"""Bounded action, execution, verification, and recording loop."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError

from bea.core.actions import Action, validation_details
from bea.core.config import Config
from bea.core.contracts import (
    ArtifactStatus,
    RetryLimit,
    configuration_preflight,
    preflight,
    validate_evidence_refs,
)
from bea.core.decision import Decision, NextAction, Proposal
from bea.core.observations import Failure, Observation, VerificationResult, VerificationVerdict
from bea.core.path_recovery import path_recovery
from bea.core.planning import rank_actions, remember
from bea.core.reasoning import WorldTracker
from bea.core.state import AgentState, Task
from bea.core.testgen import truncated_test_feedback
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.models.base import ModelBackend, ModelError
from bea.tools.registry import ToolRegistry
from bea.trajectories.models import StateSnapshot, StepTiming, Trajectory, TrajectoryStep
from bea.trajectories.recorder import Recorder
from bea.trajectories.storage import TrajectoryStorage
from bea.verification.base import Verifier

logger = logging.getLogger(__name__)
MAX_MODEL_RESPONSE = 100_000


class DispatchJournal(Protocol):
    def before_action(self, step: int, tool: str, arguments: bytes) -> None: ...


@dataclass(frozen=True)
class RunResult:
    state: AgentState
    trajectory_path: Path | None
    termination_reason: str


@dataclass(frozen=True)
class Attempt:
    raw: str | None
    action: Action | None
    observation: Observation
    dispatched: bool = False
    decision: Proposal | None = None
    tool_key: tuple[str, bytes] | None = None
    repeated: bool = False
    inference_ms: float = 0
    tool_ms: float = 0


class RepetitionGuard:
    def __init__(self, *, structured: bool = True) -> None:
        self.structured = structured
        self.revision = 0
        self.seen: dict[tuple[str, tuple[str, bytes]], int] = {}
        self.last_failed: tuple[int, tuple[str, bytes]] | None = None

    def repeated(self, hypothesis: str | None, key: tuple[str, bytes]) -> bool:
        hypothesis = (hypothesis or "") if self.structured else ""
        return self.seen.get((hypothesis, key)) == self.revision or self.last_failed == (
            self.revision,
            key,
        )

    def record(self, attempt: Attempt, changed: bool) -> None:
        if changed:
            self.revision += 1
        if attempt.dispatched and attempt.tool_key is not None and attempt.decision is not None:
            hypothesis = (attempt.decision.hypothesis_id or "") if self.structured else ""
            self.seen[hypothesis, attempt.tool_key] = self.revision
            self.last_failed = (
                None if attempt.observation.success else (self.revision, attempt.tool_key)
            )

    def restore(
        self, hypothesis: str | None, key: tuple[str, bytes], success: bool, changed: bool
    ) -> None:
        self.revision += int(changed)
        self.seen[(hypothesis or "") if self.structured else "", key] = self.revision
        self.last_failed = None if success else (self.revision, key)


class Agent:
    def __init__(
        self,
        config: Config,
        model: ModelBackend,
        registry: ToolRegistry,
        backend: ExecutionBackend,
        verifier: Verifier,
        storage: TrajectoryStorage | None,
        journal: DispatchJournal | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.registry = registry
        self.backend = backend
        self.verifier = verifier
        self.storage = storage
        self.journal = journal

    async def _attempt(
        self,
        state: AgentState,
        guard: RepetitionGuard,
        world: WorldTracker,
    ) -> Attempt:
        policy = world.policy
        started = perf_counter()
        try:
            raw = await self.model.generate_action(state)
        except ModelError as error:
            return Attempt(
                None,
                None,
                Observation(
                    success=False,
                    stderr=str(error),
                    failure=Failure.MODEL_ERROR,
                ),
                inference_ms=(perf_counter() - started) * 1000,
            )

        inference_ms = (perf_counter() - started) * 1000
        if len(raw) > MAX_MODEL_RESPONSE:
            return Attempt(
                raw[:MAX_MODEL_RESPONSE],
                None,
                Observation(
                    success=False,
                    stderr="Model output exceeded the response limit.",
                    failure=Failure.MALFORMED_ACTION,
                ),
                inference_ms=inference_ms,
            )
        try:
            decision = (
                NextAction.model_validate_json(raw)
                if policy is not None
                else Decision.model_validate_json(raw)
            )
        except ValidationError as error:
            return Attempt(
                raw,
                None,
                Observation(
                    success=False,
                    stderr=validation_details(error),
                    failure=Failure.MALFORMED_ACTION,
                ),
                inference_ms=inference_ms,
            )
        action = decision.action()
        try:
            tool = self.registry.prepare(action, self.backend)
            world.select(state, decision)
        except (ExecutionError, ValueError) as error:
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr=str(error),
                    failure=error.failure
                    if isinstance(error, ExecutionError)
                    else Failure.INVALID_TOOL,
                ),
                decision=decision,
                inference_ms=inference_ms,
            )
        recovery = (
            path_recovery(state)
            if policy is not None
            and policy.path_reporting_recovery
            and action.tool == "files"
            and action.arguments.get("operation") in ("write", "write_json")
            else None
        )
        if (
            recovery
            and recovery.source is not None
            and action.arguments.get("path") != recovery.source_path
            and action.arguments.get("path") in recovery.failed_workspace_reads
        ):
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr="That guessed path already failed. Inspect path construction in "
                    "the requested source file before creating it.",
                    failure=Failure.REPEATED_ACTION,
                ),
                decision=decision,
                repeated=True,
                inference_ms=inference_ms,
            )
        repeated = guard.repeated(decision.hypothesis_id, tool.key)
        if repeated and (policy is None or policy.repetition_guard):
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr="That tool call already ran without a relevant state change. "
                    "Choose a different action.",
                    failure=Failure.REPEATED_ACTION,
                ),
                decision=decision,
                repeated=True,
                inference_ms=inference_ms,
            )
        if self.journal is not None:
            self.journal.before_action(state.step_number, *tool.key)
        started = perf_counter()
        try:
            observation = await tool.execute()
        except ExecutionError as error:
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr=str(error),
                    failure=error.failure,
                ),
                decision=decision,
                inference_ms=inference_ms,
                tool_ms=(perf_counter() - started) * 1000,
            )
        except (OSError, UnicodeError) as error:
            observation = Observation(success=False, stderr=str(error), failure=Failure.TOOL_ERROR)
        return Attempt(
            raw,
            action,
            observation,
            dispatched=True,
            decision=decision,
            tool_key=tool.key,
            repeated=repeated,
            inference_ms=inference_ms,
            tool_ms=(perf_counter() - started) * 1000,
        )

    def _preflight(self, state: AgentState, attempt: Attempt) -> ArtifactStatus | None:
        contract = state.task.public_contract
        path = (
            state.task.verify_artifact
            if contract
            else next(
                (
                    item.path
                    for item in attempt.observation.artifacts
                    if item.path in state.original_json_keys
                ),
                None,
            )
        )
        if path is None or attempt.action is None:
            return None
        artifact = next((item for item in attempt.observation.artifacts if item.path == path), None)
        if artifact is None:
            return None
        arguments = attempt.action.arguments
        content = (
            attempt.observation.stdout
            if arguments.get("operation") == "write_json"
            else arguments.get("text")
        )
        if (
            not isinstance(content, str)
            or hashlib.sha256(content.encode()).hexdigest() != artifact.sha256
        ):
            return ArtifactStatus(
                path=path,
                stage="contract_error",
                errors=("Rewrite the artifact through the file tool.",),
            )
        if contract is not None:
            reasoning = self.config.agent.reasoning
            strict = reasoning.artifact_validation_v2
            status = preflight(
                contract,
                path,
                content,
                state.observed_sources,
                strict=strict,
                parser_feedback=reasoning.test_generation != "legacy",
                reporting_feedback=reasoning.path_reporting_recovery,
            )
            if reasoning.audit_workflow and contract.audit_report and status.stage == "ready":
                errors = validate_evidence_refs(status.evidence, state.observed_sources)
                if errors:
                    status = status.model_copy(update={"stage": "contract_error", "errors": errors})
            return status.model_copy(update={"artifact_sha256": artifact.sha256})
        return configuration_preflight(
            path,
            content,
            state.original_json_keys[path],
            RetryLimit.declared(state.task.description),
        )

    async def _verify(self, state: AgentState, attempt: Attempt) -> VerificationResult | None:
        after = state.task.verify_after
        artifact = state.task.verify_artifact
        if (
            not attempt.dispatched
            or (after is not None and (attempt.action is None or attempt.action.tool != after))
            or (
                artifact is not None
                and all(item.path != artifact for item in attempt.observation.artifacts)
            )
        ):
            return None
        result = await self.verifier.verify(state.task, state)
        state.verification = result
        state.verification_history.append(result)
        if (
            result.passed
            and result.trusted_verifier
            and result.verdict == VerificationVerdict.VERIFIED_SUCCESS
        ):
            state.status = "success"
        elif result.passed and result.verdict == VerificationVerdict.COMMAND_PASSED:
            state.status = "command_passed"
        return result

    async def run(
        self,
        task: Task,
        *,
        task_id: UUID | None = None,
        resume: Trajectory | None = None,
        pause_after: int | None = None,
    ) -> RunResult:
        structured = task.evaluation_strategy != "simple"
        settings = self.config.agent.reasoning
        policy = settings if structured and not settings.legacy else None
        state = (
            resume.final_state.model_copy(update={"status": "running"}, deep=True)
            if resume is not None
            else AgentState.start(
                task,
                self.config.agent.max_steps,
                track_hypotheses=policy is None or policy.hypotheses,
            )
        )
        recorder = Recorder(
            self.config,
            state,
            self.model,
            self.storage,
            self.backend.context,
            task_id=task_id,
            resume=resume,
        )
        guard = RepetitionGuard(structured=structured and policy is None)
        world = WorldTracker(structured=structured, policy=policy)
        available = tuple(tool.name for tool in self.registry.available(self.backend))
        start = len(resume.steps) if resume is not None else 0
        if resume is not None:
            world.restore(state, resume.steps)
            state.failed_attempts = state.retries_after_failure = 0
            state.previous_attempt_failed = False
            for prior in resume.steps:
                state.record_attempt(prior.failure is not None)
                if prior.action is None or not prior.dispatched:
                    continue
                try:
                    tool = self.registry.prepare(prior.action, self.backend)
                except ExecutionError:
                    continue
                guard.restore(
                    prior.active_hypothesis,
                    tool.key,
                    prior.observation.success,
                    prior.state_before.artifacts != prior.state_after.artifacts,
                )
        reason = "step limit reached"
        try:
            for step in range(start + 1, self.config.agent.max_steps + 1):
                state.step_number = step
                if policy is not None and policy.action_scoring:
                    state.action_scores = rank_actions(state, available)
                before = StateSnapshot.capture(state)
                attempt = await self._attempt(state, guard, world)
                timing = self.model.last_timing
                if (
                    policy is not None
                    and policy.test_generation == "adaptive"
                    and task.public_contract
                    and task.public_contract.kind == "python_test"
                    and task.verify_artifact
                ):
                    if (
                        timing
                        and timing.finish_reason == "length"
                        and attempt.raw is not None
                        and attempt.observation.failure == Failure.MALFORMED_ACTION
                    ):
                        state.test_draft = truncated_test_feedback(
                            attempt.raw, task.verify_artifact
                        )
                    elif attempt.dispatched:
                        state.test_draft = None
                active = state.active_hypothesis
                if attempt.observation.execution is None:
                    self.backend.context.observe(attempt.observation, "none")
                artifact_changed = any(
                    state.artifacts.get(a.path) != a for a in attempt.observation.artifacts
                )
                state.update(attempt.action, attempt.observation)
                if policy is not None and attempt.dispatched and attempt.action is not None:
                    remember(state, attempt.action, attempt.observation)
                previous_verification = state.verification
                started = perf_counter()
                contract = self._preflight(state, attempt)
                preflight_ms = (perf_counter() - started) * 1000
                if contract:
                    state.artifact_status = contract
                started = perf_counter()
                verification = (
                    None
                    if contract and contract.stage == "contract_error"
                    else await self._verify(state, attempt)
                )
                verification_ms = (perf_counter() - started) * 1000
                if contract and verification:
                    state.artifact_status = contract.model_copy(
                        update={
                            "stage": "verified"
                            if state.status == "success"
                            else ("ready" if verification.passed else "rejected"),
                        }
                    )
                verification_changed = (
                    previous_verification is not None
                    and verification is not None
                    and (previous_verification.passed, previous_verification.observation.exit_code)
                    != (verification.passed, verification.observation.exit_code)
                )
                if policy is not None and previous_verification and verification:
                    verification_changed |= (
                        previous_verification.observation.signal != verification.observation.signal
                    )
                guard.record(attempt, artifact_changed or verification_changed)
                failure = attempt.observation.failure
                if contract and contract.errors:
                    failure = failure or Failure.VERIFICATION_FAILED
                if verification is not None and not verification.passed:
                    verification_failure = verification.observation.failure
                    if verification_failure == Failure.SANDBOX_ERROR:
                        failure = verification_failure
                    elif verification_failure in (Failure.TIMEOUT, Failure.VERIFIER_ERROR):
                        if failure is None:
                            state.failures += 1
                        failure = failure or verification_failure
                    else:
                        failure = failure or Failure.VERIFICATION_FAILED
                state.record_attempt(failure is not None)
                assessment = world.update(
                    state,
                    attempt.decision,
                    attempt.observation,
                    attempt.dispatched,
                    verification,
                    failure,
                    artifact_changed,
                )
                if failure == Failure.SANDBOX_ERROR:
                    state.status = "failure"
                    reason = "sandbox cleanup failed"
                elif self.journal is not None and failure == Failure.SCOPE_DENIED:
                    state.status = "blocked"
                    reason = "engagement policy denied the action"
                elif state.status == "success":
                    reason = "verifier passed"
                elif state.status == "command_passed":
                    reason = "operator command passed"
                elif state.failures >= self.config.agent.max_failures:
                    state.status = "failure"
                    reason = "failure limit reached"
                elif step == self.config.agent.max_steps:
                    state.status = "failure"
                elif pause_after is not None and step - start >= pause_after:
                    state.status = "interrupted"
                    reason = "paused after a completed checkpoint"

                before_hypotheses = {idea.id: idea for idea in before.hypotheses}
                recorder.append(
                    TrajectoryStep(
                        number=step,
                        state_before=before,
                        raw_model_output=attempt.raw,
                        action=attempt.action,
                        observation=attempt.observation,
                        verification=verification,
                        failure=failure,
                        failure_type=assessment.failure_type,
                        audit_finding=attempt.decision.finding
                        if isinstance(attempt.decision, NextAction)
                        else None,
                        active_hypothesis=active,
                        expected_evidence=(
                            attempt.decision.expected_evidence if attempt.decision else None
                        ),
                        evidence_relationship=assessment.relationship,
                        facts_added=state.known_facts[len(before.known_facts) :],
                        hypotheses_added=[
                            idea for idea in state.hypotheses if idea.id not in before_hypotheses
                        ],
                        hypotheses_changed=[
                            idea
                            for idea in state.hypotheses
                            if idea.id in before_hypotheses and idea != before_hypotheses[idea.id]
                        ],
                        progress=state.progress,
                        action_scores=state.action_scores,
                        repeated_action=attempt.repeated,
                        dispatched=attempt.dispatched,
                        timing=StepTiming(
                            inference_ms=attempt.inference_ms,
                            tool_ms=attempt.tool_ms,
                            preflight_ms=preflight_ms,
                            verification_ms=verification_ms,
                            native=self.model.last_timing,
                        ),
                        state_after=StateSnapshot.capture(state),
                    ),
                    state,
                )
                logger.info(
                    "agent_step",
                    extra={
                        "step": step,
                        "tool": attempt.action.tool if attempt.action is not None else None,
                        "argv": attempt.action.arguments.get("argv")
                        if (attempt.action is not None and attempt.action.tool == "shell")
                        else None,
                        "exit_code": attempt.observation.exit_code,
                        "failure": failure,
                        "failure_type": assessment.failure_type,
                        "hypothesis": active,
                        "execution": attempt.observation.execution,
                        "scope_reason": attempt.observation.stderr
                        if failure == Failure.SCOPE_DENIED
                        else "",
                        "status": state.status,
                    },
                )
                if state.status != "running":
                    break
        except BaseException as error:
            state.status = "interrupted"
            recorder.finish(state, f"{type(error).__name__}: {error}")
            raise
        recorder.finish(state, reason)
        return RunResult(state=state, trajectory_path=recorder.path, termination_reason=reason)
