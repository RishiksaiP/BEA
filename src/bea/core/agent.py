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
from bea.core.artifact_recovery import ArtifactRecovery, CandidateRevision
from bea.core.audit import AuditFinding, check_finding
from bea.core.config import Config
from bea.core.contracts import (
    ArtifactStatus,
    RetryLimit,
    configuration_preflight,
    preflight,
    validate_evidence_refs,
)
from bea.core.decision import Decision, NextAction, Proposal
from bea.core.observations import (
    Failure,
    Observation,
    VerificationResult,
    VerificationSignal,
    VerificationVerdict,
)
from bea.core.path_recovery import path_recovery
from bea.core.planning import rank_actions, remember
from bea.core.reasoning import WorldTracker
from bea.core.state import AgentState, Task
from bea.core.testgen import TestDraftFeedback, truncated_test_feedback
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.workspace import WorkspaceExecutionBackend
from bea.models.base import ModelBackend, ModelError
from bea.tools.builtin import WriteJson
from bea.tools.registry import ToolRegistry
from bea.trajectories.models import StateSnapshot, StepTiming, Trajectory, TrajectoryStep
from bea.trajectories.recorder import Recorder
from bea.trajectories.storage import TrajectoryStorage
from bea.verification.base import Verifier
from bea.verification.public_tests import check_public_test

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
    candidate: CandidateRevision | None = None
    prechecked: ArtifactStatus | None = None
    candidate_ms: float = 0
    candidate_hash_ms: float = 0
    source_binding_ms: float = 0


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

    def _candidate(
        self,
        state: AgentState,
        action: Action,
        prepared: bytes,
        finding: AuditFinding | None,
        *,
        track: bool,
        minimal: bool,
    ) -> tuple[CandidateRevision | None, ArtifactStatus | None, float, float]:
        contract = state.task.public_contract
        target = state.task.verify_artifact or (contract.artifact_path if contract else None)
        operation = action.arguments.get("operation")
        path = action.arguments.get("path")
        if (
            action.tool != "files"
            or operation not in ("write", "write_json")
            or not isinstance(path, str)
            or not isinstance(self.backend, WorkspaceExecutionBackend)
            or not (target and contract or state.original_json_keys)
        ):
            return None, None, 0, 0
        authorized = self.backend.authorize_file_write(path)
        if (contract and authorized != target) or (
            not contract and authorized not in state.original_json_keys
        ):
            return None, None, 0, 0
        content = (
            WriteJson.model_validate_json(prepared).render()
            if operation == "write_json"
            else action.arguments.get("text")
        )
        if not isinstance(content, str):
            return None, None, 0, 0
        started = perf_counter()
        digest = hashlib.sha256(content.encode()).hexdigest()
        hash_ms = (perf_counter() - started) * 1000
        inputs = self._source_revisions(state) if track else ()
        started = perf_counter()
        changed = (
            tuple(
                path
                for path in contract.sources
                if (source := state.observed_sources.get(path))
                and not self.backend.matches_observed_source(source)
            )
            if contract
            else ()
        )
        source_ms = (perf_counter() - started) * 1000
        for path in changed:
            del state.observed_sources[path]
            state.recent_files.pop(path, None)
            if state.file_evidence and state.file_evidence.path == path:
                state.file_evidence = None
            if state.latest_useful_observation and state.latest_useful_observation.path == path:
                state.latest_useful_observation = None
        if changed:
            state.stale_sources = tuple(dict.fromkeys((*state.stale_sources, *changed)))
        if state.stale_sources:
            status = ArtifactStatus(
                path=authorized,
                stage="contract_error",
                errors=(f"Re-read the changed source {state.stale_sources[0]!r} before writing.",),
            )
        elif contract:
            status = self._contract_status(state, authorized, content, finding)
        else:
            status = configuration_preflight(
                authorized,
                content,
                state.original_json_keys[authorized],
                RetryLimit.declared(state.task.description),
            )
        status = status.model_copy(update={"artifact_sha256": digest})
        if not track or not contract:
            return None, status, hash_ms, source_ms
        history = state.artifact_recovery or ArtifactRecovery(path=authorized)
        if minimal:
            inputs = (
                *inputs,
                ("", hashlib.sha256(contract.model_dump_json().encode()).hexdigest()),
            )
        return (
            history.propose(content, status, inputs, digest=digest, minimal=minimal),
            status,
            hash_ms,
            source_ms,
        )

    def _minimal_recovery(self, state: AgentState) -> bool:
        contract = state.task.public_contract
        return bool(contract and self.config.agent.reasoning.tracks_candidate(contract))

    @staticmethod
    def _source_revisions(state: AgentState) -> tuple[tuple[str, str], ...]:
        return tuple(
            sorted((path, source.sha256) for path, source in state.observed_sources.items())
        )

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
            detail = validation_details(error)
            revision = None
            if (
                policy
                and policy.rewrite_recovery
                and state.task.public_contract
                and state.task.verify_artifact
            ):
                history = state.artifact_recovery or ArtifactRecovery(
                    path=state.task.verify_artifact
                )
                revision = history.propose(
                    raw, None, self._source_revisions(state), parse_error=detail[:240]
                )
            return Attempt(
                raw,
                None,
                Observation(
                    success=False,
                    stderr=detail,
                    failure=Failure.MALFORMED_ACTION,
                ),
                inference_ms=inference_ms,
                candidate=revision,
                repeated=bool(revision and revision.repeated),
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
        candidate = None
        checked = None
        candidate_ms = 0.0
        hash_ms = 0.0
        source_ms = 0.0
        rewrite = bool(policy and policy.rewrite_recovery)
        audit_check = bool(policy and self._audit_consistency(state))
        minimal = bool(policy and self._minimal_recovery(state))
        if state.task.public_contract or state.original_json_keys:
            started = perf_counter()
            try:
                candidate, checked, hash_ms, source_ms = self._candidate(
                    state,
                    action,
                    tool.key[1],
                    decision.finding if isinstance(decision, NextAction) else None,
                    track=rewrite or audit_check or minimal,
                    minimal=minimal,
                )
            except (ExecutionError, UnicodeError) as error:
                return Attempt(
                    raw,
                    action,
                    Observation(
                        success=False,
                        stderr=str(error),
                        failure=error.failure
                        if isinstance(error, ExecutionError)
                        else Failure.TOOL_ERROR,
                    ),
                    decision=decision,
                    inference_ms=inference_ms,
                )
            candidate_ms = (perf_counter() - started) * 1000
            blocked_repeat = bool(candidate and candidate.repeated and (rewrite or minimal))
            if checked and (checked.errors or blocked_repeat):
                return Attempt(
                    raw,
                    action,
                    Observation(
                        success=False,
                        stderr="These exact bytes were already rejected."
                        if blocked_repeat
                        else checked.errors[0],
                        failure=Failure.REPEATED_ACTION
                        if blocked_repeat
                        else Failure.VERIFICATION_FAILED,
                    ),
                    decision=decision,
                    repeated=blocked_repeat,
                    inference_ms=inference_ms,
                    candidate=candidate,
                    prechecked=checked,
                    candidate_ms=candidate_ms,
                    candidate_hash_ms=hash_ms,
                    source_binding_ms=source_ms,
                )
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
                candidate=candidate.model_copy(update={"repeated": True}) if candidate else None,
                prechecked=checked,
                candidate_ms=candidate_ms,
                candidate_hash_ms=hash_ms,
                source_binding_ms=source_ms,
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
            candidate=candidate,
            prechecked=checked,
            candidate_ms=candidate_ms,
            candidate_hash_ms=hash_ms,
            source_binding_ms=source_ms,
        )

    def _preflight(self, state: AgentState, attempt: Attempt) -> ArtifactStatus | None:
        if not attempt.dispatched and attempt.prechecked and attempt.prechecked.errors:
            return attempt.prechecked
        contract = state.task.public_contract
        path = (
            state.task.verify_artifact or contract.artifact_path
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
            finding = attempt.decision.finding if isinstance(attempt.decision, NextAction) else None
            return attempt.prechecked or self._contract_status(
                state, path, content, finding
            ).model_copy(update={"artifact_sha256": artifact.sha256})
        return attempt.prechecked or configuration_preflight(
            path,
            content,
            state.original_json_keys[path],
            RetryLimit.declared(state.task.description),
        )

    def _audit_consistency(self, state: AgentState) -> bool:
        contract = state.task.public_contract
        reasoning = self.config.agent.reasoning
        return bool(
            contract
            and contract.audit_report
            and reasoning.audit_consistency
            and reasoning.audit_workflow
            and "verdict" in contract.fields
            and (
                contract.shortest_evidence
                or not contract.location_is_path
                or reasoning.audit_workflow is True
            )
        )

    def _contract_status(
        self, state: AgentState, path: str, content: str, finding: AuditFinding | None
    ) -> ArtifactStatus:
        contract = state.task.public_contract
        assert contract is not None
        reasoning = self.config.agent.reasoning
        status = preflight(
            contract,
            path,
            content,
            state.observed_sources,
            strict=reasoning.artifact_validation_v2,
            parser_feedback=reasoning.test_generation != "legacy",
            reporting_feedback=reasoning.path_reporting_recovery
            and not (reasoning.audit_workflow == "focused" and contract.audit_report),
            test_adequacy=reasoning.test_adequacy or reasoning.compact_behavior_tests,
        )
        if contract.kind == "report" and status.stage == "ready":
            errors = validate_evidence_refs(status.evidence, state.observed_sources)
            if not errors and self._audit_consistency(state):
                errors = check_finding(content, finding)
            if errors:
                status = status.model_copy(update={"stage": "contract_error", "errors": errors})
        return status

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
        source_digests: dict[str, str] = {}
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
                source = prior.observation.source
                source_changed = bool(
                    source
                    and source.path in source_digests
                    and source_digests[source.path] != source.sha256
                )
                if source:
                    source_digests[source.path] = source.sha256
                guard.restore(
                    prior.active_hypothesis,
                    tool.key,
                    prior.observation.success,
                    prior.state_before.artifacts != prior.state_after.artifacts or source_changed,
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
                    and (
                        policy.test_generation in ("adaptive", "repair")
                        or policy.rewrite_recovery
                        or policy.compact_behavior_tests
                        or policy.minimal_recovery
                    )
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
                        state.test_draft = (
                            TestDraftFeedback(
                                syntax="Length stop. Submit one complete test module."
                            )
                            if policy.compact_behavior_tests or policy.minimal_recovery
                            else truncated_test_feedback(attempt.raw, task.verify_artifact)
                        )
                    elif attempt.dispatched or (attempt.prechecked is not None):
                        state.test_draft = None
                active = state.active_hypothesis
                if attempt.observation.execution is None:
                    self.backend.context.observe(attempt.observation, "none")
                artifact_changed = any(
                    state.artifacts.get(a.path) != a for a in attempt.observation.artifacts
                )
                source = attempt.observation.source
                source_changed = bool(
                    source
                    and source.path in source_digests
                    and source_digests[source.path] != source.sha256
                )
                if source:
                    source_digests[source.path] = source.sha256
                state.update(
                    attempt.action,
                    attempt.observation,
                    count_failure=not (
                        attempt.prechecked is not None
                        and bool(attempt.prechecked.errors)
                        and not attempt.repeated
                    ),
                )
                if policy is not None and attempt.dispatched and attempt.action is not None:
                    remember(state, attempt.action, attempt.observation)
                previous_verification = state.verification
                started = perf_counter()
                contract = self._preflight(state, attempt)
                preflight_ms = (perf_counter() - started) * 1000 + attempt.candidate_ms
                public = None
                if (
                    policy is not None
                    and policy.test_adequacy
                    and contract
                    and contract.stage == "ready"
                    and task.public_contract
                    and task.public_contract.public_reference
                    and attempt.action
                    and isinstance(content := attempt.action.arguments.get("text"), str)
                ):
                    public = await check_public_test(
                        self.backend,
                        task.public_contract,
                        state.observed_sources,
                        contract.path,
                        content,
                    )
                    if public:
                        contract = contract.model_copy(
                            update={
                                "public_check": public,
                                "stage": "rejected"
                                if public.status == "rejected"
                                else contract.stage,
                            }
                        )
                if contract:
                    state.artifact_status = contract
                started = perf_counter()
                verification = (
                    None
                    if (contract and contract.stage == "contract_error")
                    or (public and public.status == "sandbox_error")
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
                candidate_state_ms = 0.0
                if attempt.candidate and attempt.prechecked:
                    artifact_path = attempt.prechecked.path
                    started = perf_counter()
                    rejected = bool(
                        verification
                        and not verification.passed
                        and (
                            not self._minimal_recovery(state)
                            or verification.observation.signal
                            in (
                                VerificationSignal.MISMATCH,
                                VerificationSignal.CANDIDATE_ERROR,
                                VerificationSignal.SYNTAX_ERROR,
                            )
                        )
                    )
                    candidate = attempt.candidate.model_copy(
                        update={
                            "written": any(
                                item.path == artifact_path
                                and item.sha256 == attempt.candidate.sha256
                                for item in attempt.observation.artifacts
                            ),
                            "rejected": attempt.candidate.repeated
                            or rejected
                            or bool(public and public.status == "rejected"),
                        }
                    )
                    history = state.artifact_recovery or ArtifactRecovery(path=artifact_path)
                    state.artifact_recovery = history.record(candidate)
                    candidate_state_ms = (perf_counter() - started) * 1000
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
                guard.record(attempt, artifact_changed or verification_changed or source_changed)
                failure = attempt.observation.failure
                if public and public.status == "sandbox_error":
                    failure = Failure.SANDBOX_ERROR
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
                            candidate_hash_ms=attempt.candidate_hash_ms,
                            candidate_state_ms=candidate_state_ms,
                            source_binding_ms=attempt.source_binding_ms,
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
