"""Bounded action, execution, verification, and recording loop."""

import ast
import asyncio
import hashlib
import json
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import partial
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
    ObservedSource,
    RetryLimit,
    configuration_preflight,
    preflight,
    validate_evidence_refs,
)
from bea.core.decision import Decision, NextAction, Proposal
from bea.core.engineering import validate_python_change
from bea.core.observations import (
    Failure,
    Observation,
    PatchRejection,
    VerificationResult,
    VerificationSignal,
    VerificationVerdict,
)
from bea.core.path_recovery import path_recovery
from bea.core.planning import rank_actions, remember
from bea.core.public_configuration import (
    PublicConfiguration,
    check_configuration,
    explicit_configuration,
    json_object,
)
from bea.core.reasoning import WorldTracker
from bea.core.state import AgentState, Task
from bea.core.test_quality import PublicExampleResult
from bea.core.testgen import TestDraftFeedback, truncated_test_feedback
from bea.core.world import ProgressSignal
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.execution.workspace import WorkspaceExecutionBackend
from bea.models.base import ModelBackend, ModelBudgetError, ModelError, PromptBudgetError
from bea.repository_map import top_level_symbols
from bea.tools.base import PreparedTool
from bea.tools.builtin import PatchFile, PatchValidationError, WriteJson
from bea.tools.registry import ToolRegistry
from bea.trajectories.models import StateSnapshot, StepTiming, TaskPhase, Trajectory, TrajectoryStep
from bea.trajectories.recorder import Recorder
from bea.trajectories.storage import TrajectoryStorage
from bea.verification.base import Verifier
from bea.verification.public_tests import (
    check_project_examples,
    check_public_examples,
    check_public_test,
    public_example_cache_key,
)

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
    unchanged_read: bool = False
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


def _configuration_key(
    key: tuple[str, bytes], status: ArtifactStatus | None, state: AgentState
) -> tuple[str, bytes]:
    if (
        key[0] != "files"
        or not status
        or not (status.requirement_checks or status.path in state.original_json_keys)
    ):
        return key
    arguments = json.loads(key[1])
    path = arguments.get("path")
    operation = arguments.get("operation")
    if (
        not isinstance(path, str)
        or os.path.normcase(os.path.normpath(path))
        != os.path.normcase(os.path.normpath(status.path))
        or operation not in ("write", "write_json")
    ):
        return key
    content = (
        WriteJson.model_validate_json(key[1]).render()
        if operation == "write_json"
        else arguments["text"]
    )
    document = json_object(content)
    if document is None:
        return key
    return key[0], json.dumps((status.path, document), sort_keys=True).encode()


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
        self.repair_guard: (
            Callable[[Action, str | None, AgentState], Awaitable[Observation | None]] | None
        ) = None

    def _prepare_patch(self, state: AgentState, action: Action) -> tuple[Action, PreparedTool]:
        reasoning = self.config.agent.reasoning
        if not (reasoning.source_patching or reasoning.patch_only) or not isinstance(
            self.backend, WorkspaceExecutionBackend
        ):
            raise ExecutionError("Source-bound patches are disabled.", Failure.INVALID_TOOL)
        patch = PatchFile.model_validate(action.arguments)
        path = self.backend.authorize_file_write(patch.path)
        source = (
            state.recorded_source(path)
            if reasoning.scoped_regression_recovery
            else state.file_reads(path)[1]
        )
        artifact = state.artifacts.get(path)
        if source is None or (artifact is not None and source.sha256 != artifact.sha256):
            raise ExecutionError("Read the complete current file before patching it.")
        try:
            text = patch.model_copy(update={"path": path}).apply(source.text)
        except PatchValidationError as error:
            lines = source.text.splitlines()
            if reasoning.scoped_regression_recovery:
                requested = next((edit.line for edit in patch.edits if edit.line), None)
                start = max(0, min(requested or 1, len(lines)) - 5)
                excerpt = (
                    lines
                    if len(lines) <= 24 and len(source.text) <= 1600
                    else lines[start : start + 12]
                )
                first = 1 if excerpt is lines else start + 1
                numbered = "\n".join(f"{n}: {line[:160]}" for n, line in enumerate(excerpt, first))
                absent = [
                    str(n) for n, edit in enumerate(patch.edits, 1) if edit.old not in source.text
                ]
                hint = (
                    f"\nAnchors absent from this revision for edits {', '.join(absent)}."
                    if absent
                    else ""
                )
                raise PatchValidationError(
                    path,
                    f"{error}{hint}\nObserved source lines:\n{numbered}",
                    unchanged=error.unchanged,
                ) from error
            if len(lines) <= 24 and len(source.text) <= 1600:
                numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(lines, 1))
                raise PatchValidationError(
                    path, f"{error}\nObserved source lines:\n{numbered}"
                ) from error
            raise
        if text == source.text:
            raise PatchValidationError(path, "The patch leaves the file unchanged.", unchanged=True)
        if Path(path).suffix.casefold() == ".py":
            try:
                compile(text, path, "exec", dont_inherit=True)
            except SyntaxError as error:
                raise PatchValidationError(
                    path, f"Patched Python is invalid at line {error.lineno}: {error.msg}."
                ) from error
            except (ValueError, RecursionError, UnicodeError) as error:
                raise PatchValidationError(path, "Patched Python could not be compiled.") from error
        write = action.model_copy(
            update={"arguments": {"operation": "write", "path": path, "text": text}}
        )
        prepared = self.registry.prepare(write, self.backend)
        return write, replace(
            prepared, execute=partial(self.backend.write_observed_file, source, text)
        )

    def _check_mapped_edit(self, state: AgentState, action: Action) -> tuple[str, str] | None:
        inventory = state.task.repository_map
        path, text = action.arguments.get("path"), action.arguments.get("text")
        if (
            not inventory
            or action.tool != "files"
            or action.arguments.get("operation") != "write"
            or not isinstance(path, str)
            or not isinstance(text, str)
            or not isinstance(self.backend, WorkspaceExecutionBackend)
        ):
            return None
        target = self.backend.authorize_file_write(path)
        if not target.endswith(".py"):
            return None
        # The map is a startup snapshot. Bind decisions to a current complete read.
        source = state.recorded_source(target)
        if (
            source is None
            and (target in state.artifacts or any(file.path == target for file in inventory.files))
            or source is not None
            and not self.backend.matches_observed_source(source)
        ):
            return target, f"Read the complete current source at {target} before editing it."
        if source is None:
            return None
        try:
            added = set(top_level_symbols(text)) - set(top_level_symbols(source.text))
        except (SyntaxError, ValueError, RecursionError):
            return None
        for symbol in sorted(added):
            owners = [file.path for file in inventory.files if symbol in file.symbols]
            if len(owners) != 1 or owners[0] == target:
                continue
            owner = owners[0]
            _, definition = state.file_reads(owner)
            if definition is None or not self.backend.matches_observed_source(definition):
                return (
                    owner,
                    f"{symbol} is mapped to {owner}. "
                    f"Read that definition before adding it to {target}.",
                )
        return None

    async def _check_edit_examples(
        self, state: AgentState, action: Action
    ) -> PublicExampleResult | None:
        examples = state.task.public_examples
        path = action.arguments.get("path")
        text = action.arguments.get("text")
        if (
            not self.config.agent.reasoning.public_example_preflight
            or examples is None
            or action.tool != "files"
            or action.arguments.get("operation") != "write"
            or not isinstance(path, str)
            or not isinstance(text, str)
        ):
            return None
        if isinstance(self.backend, WorkspaceExecutionBackend):
            path = self.backend.authorize_file_write(path)
        if os.path.normcase(path) != os.path.normcase(examples.path):
            return None
        key = public_example_cache_key(self.backend, examples, text)
        if key is not None:
            for observation in reversed(state.observations):
                previous = observation.public_preflight
                if previous and previous.status == "rejected" and previous.cache_key == key:
                    return previous.model_copy(update={"elapsed_ms": 0.0, "reused": True})
        result = await check_public_examples(self.backend, examples, text)
        return result.model_copy(update={"cache_key": key if result.status == "rejected" else None})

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
        requirements, clarification = (
            explicit_configuration(state.task.description)
            if self.config.agent.reasoning.explicit_configuration_check
            else (None, None)
        )
        target = state.task.verify_artifact or (contract.artifact_path if contract else None)
        operation = action.arguments.get("operation")
        path = action.arguments.get("path")
        if (
            action.tool != "files"
            or operation not in ("write", "write_json")
            or not isinstance(path, str)
            or not isinstance(self.backend, WorkspaceExecutionBackend)
            or not (
                target and contract or state.original_json_keys or requirements or clarification
            )
        ):
            return None, None, 0, 0
        authorized = self.backend.authorize_file_write(path)
        declared = (
            requirements.model_copy(update={"file": authorized})
            if requirements and os.path.normcase(requirements.file) == os.path.normcase(authorized)
            else None
        )
        validates_artifact = bool(contract and authorized == target)
        if not (
            validates_artifact
            or authorized in state.original_json_keys
            or declared
            or clarification
            and authorized.casefold().endswith(".json")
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
        elif validates_artifact:
            status = self._contract_status(state, authorized, content, finding)
        elif authorized in state.original_json_keys and declared is None:
            status = configuration_preflight(
                authorized,
                content,
                state.original_json_keys[authorized],
                RetryLimit.declared(state.task.description),
            )
        else:
            status = ArtifactStatus(path=authorized, stage="ready")
        if clarification and authorized.casefold().endswith(".json"):
            status = status.model_copy(
                update={"stage": "contract_error", "errors": (*status.errors, clarification)}
            )
        elif declared is not None:
            status = self._configuration_status(state, declared, content, status)
        status = status.model_copy(update={"artifact_sha256": digest})
        if not track or not contract or not validates_artifact:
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

    def _configuration_status(
        self, state: AgentState, declared: PublicConfiguration, content: str, status: ArtifactStatus
    ) -> ArtifactStatus:
        assert isinstance(self.backend, WorkspaceExecutionBackend)
        original, latest = state.file_reads(declared.file)
        errors = list(status.errors)
        written = state.artifacts.get(declared.file)
        if written is not None and (latest is None or latest.sha256 != written.sha256):
            latest = ObservedSource(path=declared.file, sha256=written.sha256, text="")
        if latest and not self.backend.matches_observed_source(latest):
            errors.append(
                "Configuration changed outside this run. Start a fresh task from its current state."
            )
        schema = None
        if declared.schema_file is not None:
            _, source = state.file_reads(declared.schema_file)
            if declared.schema_file not in self.backend.scope.protected_paths:
                errors.append("Authorize the repository schema as a protected input.")
            elif source is None or not self.backend.matches_observed_source(source):
                errors.append("Read the protected repository schema before writing.")
            else:
                schema = source
        checks, issues = check_configuration(
            declared,
            content,
            original.text if original else None,
            schema.text if schema else None,
            current=latest.text if latest else None,
        )
        errors.extend(issues)
        incomplete = any(check.status not in ("satisfied", "optional_absent") for check in checks)
        return status.model_copy(
            update={
                "stage": "contract_error" if errors else "partial" if incomplete else "ready",
                "errors": tuple(errors),
                "requirement_checks": checks,
                "configuration_schema_sha256": schema.sha256 if schema else None,
            }
        )

    def _minimal_recovery(self, state: AgentState) -> bool:
        contract = state.task.public_contract
        return bool(contract and self.config.agent.reasoning.tracks_candidate(contract))

    @staticmethod
    def _source_revisions(state: AgentState) -> tuple[tuple[str, str], ...]:
        return tuple(
            sorted((path, source.sha256) for path, source in state.observed_sources.items())
        )

    def _final_verification_action(
        self, state: AgentState, *, next_step: int | None = None, prompt_cannot_fit: bool = False
    ) -> NextAction | None:
        task = state.task
        scope = self.backend.scope
        limits = self.config.agent.limits
        step = state.step_number if next_step is None else next_step
        last_action = step == state.step_limit
        last_tool = (
            limits.tool_executions is not None
            and state.usage.tool_executions + 1 == limits.tool_executions
        )
        inference_exhausted = (
            limits.model_tokens is not None and state.usage.model_tokens >= limits.model_tokens
        )
        if (
            not self.config.agent.reasoning.scoped_final_verification
            or not (last_action or last_tool or inference_exhausted or prompt_cannot_fit)
            or task.verify_after != "shell"
            or task.verify_artifact is not None
            or task.public_contract is not None
            or not scope.writable_paths
            or "shell" not in scope.allowed_tools
            or task.verify_command not in scope.allowed_commands
            or not any(
                observation.artifacts
                for observation in state.observations[state.last_public_test_step or 0 :]
            )
        ):
            return None
        return NextAction(
            tool="shell",
            arguments={"argv": list(task.verify_command)},
            reason="Controller reserved the final action to verify pending edits.",
        )

    async def _attempt(
        self,
        state: AgentState,
        guard: RepetitionGuard,
        world: WorldTracker,
        deadline: float | None = None,
    ) -> Attempt:
        policy = world.policy
        started = perf_counter()
        self.model.last_timing = None
        reserved = self._final_verification_action(state) if policy is not None else None
        if (
            reserved is None
            and policy is not None
            and policy.offline_browser_start_recovery
            and state.task.verify_after == "browser_site"
            and self.backend.scope.allowed_tools == ("browser_site",)
            and state.observations
            and state.observations[-1].browser_requires_root
            and not any(item.browser_requires_root for item in state.observations[:-1])
        ):
            reserved = NextAction(
                tool="browser_site",
                arguments={"operation": "navigate", "path": "/"},
                reason="Controller opened the offline start page after the browser requested it.",
            )
        try:
            limit = self.config.agent.limits.model_tokens
            if reserved is not None:
                raw = None
            elif limit is None:
                raw = await self.model.generate_action(state)
            else:
                remaining = limit - state.usage.model_tokens
                raw = await self.model.generate_budgeted_action(state, remaining)
                timing = self.model.last_timing
                if timing is None or timing.prompt_tokens + timing.generated_tokens > remaining:
                    raise ModelBudgetError("The model runtime did not report bounded token usage.")
        except PromptBudgetError:
            reserved = (
                self._final_verification_action(state, prompt_cannot_fit=True)
                if policy is not None and self.model.last_timing is None
                else None
            )
            if reserved is None:
                raise
            raw = None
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
        if raw is not None and len(raw) > MAX_MODEL_RESPONSE:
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
            if reserved is not None:
                decision: Proposal = reserved
            else:
                assert raw is not None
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
                and raw is not None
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
        patch_digest = None
        project_source: ObservedSource | None = None
        patch_readback = False
        stale_patch_readback = False
        patch_rejection = None
        patch_identity: tuple[str, str, str] | None = None
        try:
            if (
                self.config.agent.reasoning.patch_only
                and action.tool == "files"
                and action.arguments.get("operation") in ("write", "write_json")
            ):
                raise ExecutionError(
                    "This run requires exact-anchor patches.", Failure.INVALID_TOOL
                )
            tool = self.registry.prepare(action, self.backend, state.observations)
            if action.tool == "files" and action.arguments.get("operation") == "patch":
                scoped_recovery = self.config.agent.reasoning.scoped_regression_recovery
                if (
                    scoped_recovery or self.repair_guard or state.task.repository_map is not None
                ) and isinstance(self.backend, WorkspaceExecutionBackend):
                    patch = PatchFile.model_validate(action.arguments)
                    path = self.backend.authorize_file_write(patch.path)
                    original = (
                        state.recorded_source(path)
                        if scoped_recovery
                        else state.file_reads(path)[1]
                    )
                    if (
                        self.config.agent.reasoning.source_patching
                        or self.config.agent.reasoning.patch_only
                    ) and (original is None or not self.backend.matches_observed_source(original)):
                        # Spend this action on the missing prerequisite. Let the model
                        # review the new bytes and decide whether to propose another edit.
                        action = action.model_copy(
                            update={"arguments": {"operation": "read", "path": path}}
                        )
                        tool = self.registry.prepare(action, self.backend)
                        patch_readback = True
                        stale_patch_readback = scoped_recovery and original is not None
                    else:
                        patch_digest = original.sha256 if original else None
                        if scoped_recovery and patch_digest is not None:
                            canonical = patch.model_copy(update={"path": path}).model_dump_json()
                            identity = hashlib.sha256(canonical.encode()).hexdigest()
                            patch_identity = (path, patch_digest, identity)
                            patch_rejection = next(
                                (
                                    rejected
                                    for item in reversed(state.observations)
                                    if (rejected := item.patch_rejection) is not None
                                    and (rejected.path, rejected.revision, rejected.proposal_sha256)
                                    == patch_identity
                                ),
                                None,
                            )
                            if patch_rejection is not None:
                                raise ExecutionError(
                                    "This exact patch was rejected on the current revision. "
                                    "Use the recorded rejection to change the anchor or action.",
                                    Failure.REPEATED_ACTION,
                                )
                        action, tool = self._prepare_patch(state, action)
                else:
                    action, tool = self._prepare_patch(state, action)
            if (
                (
                    self.config.agent.reasoning.validate_python_edits
                    or self.config.agent.reasoning.python_project_precheck
                    and state.task.python_project_checks is not None
                )
                and action.tool == "files"
                and action.arguments.get("operation") == "write"
                and isinstance(python_path := action.arguments.get("path"), str)
                and python_path.casefold().endswith(".py")
                and isinstance(content := action.arguments.get("text"), str)
                and isinstance(self.backend, WorkspaceExecutionBackend)
            ):
                python_path = self.backend.authorize_file_write(python_path)
                try:
                    ast.parse(content, filename=python_path)
                except SyntaxError as error:
                    raise ExecutionError(
                        f"Python syntax error in {python_path} on line {error.lineno}: "
                        f"{error.msg}. No edit was applied. Correct the proposed text.",
                        Failure.INVALID_TOOL,
                    ) from error
                checks = state.task.python_project_checks
                if self.config.agent.reasoning.python_project_precheck and checks:
                    exports = tuple(
                        item.function for item in checks.exports if item.path == python_path
                    )
                    if exports:
                        source = (await self.backend.read_file(python_path)).source
                        project_error = (
                            validate_python_change(python_path, source.text, content, exports)
                            if source is not None
                            else f"Read the complete current source of {python_path}."
                        )
                        if project_error:
                            raise ExecutionError(
                                project_error + " No edit was applied.", Failure.INVALID_TOOL
                            )
                        project_source = source
                        if source is not None and patch_digest is None:
                            patch_digest = source.sha256
            world.select(state, decision)
        except (ExecutionError, ValueError) as error:
            if isinstance(error, PatchValidationError) and patch_identity is not None:
                path, rejected_revision, proposal = patch_identity
                patch_rejection = PatchRejection(
                    path=path,
                    revision=rejected_revision,
                    proposal_sha256=proposal,
                    detail=str(error)[:1800],
                    unchanged=error.unchanged,
                )
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr=str(error),
                    failure=error.failure
                    if isinstance(error, ExecutionError)
                    else Failure.INVALID_TOOL,
                    rejected_patch_path=error.path
                    if isinstance(error, PatchValidationError)
                    else None,
                    patch_rejection=patch_rejection,
                ),
                decision=decision,
                inference_ms=inference_ms,
                repeated=bool(
                    isinstance(error, ExecutionError) and error.failure == Failure.REPEATED_ACTION
                ),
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
        candidate = None
        checked = None
        candidate_ms = 0.0
        hash_ms = 0.0
        source_ms = 0.0
        rewrite = bool(policy and policy.rewrite_recovery)
        audit_check = bool(policy and self._audit_consistency(state))
        minimal = bool(policy and self._minimal_recovery(state))
        if (
            state.task.public_contract
            or state.original_json_keys
            or self.config.agent.reasoning.explicit_configuration_check
            and "```bea-config" in state.task.description
        ):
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
        guard_key = _configuration_key(tool.key, checked, state)
        if action.tool == "report":
            previous_report_diagnostic = next(
                (
                    item.report_diagnostic
                    for item in reversed(state.observations)
                    if item.report_diagnostic
                    and item.report_diagnostic.field.startswith("output_references.")
                ),
                None,
            )
            diagnostic = (
                previous_report_diagnostic
                if previous_report_diagnostic
                else state.verification.observation.report_diagnostic
                if state.verification
                else None
            )
            if diagnostic and diagnostic.needs_evidence and diagnostic.tool:
                latest_evidence = next(
                    (
                        index
                        for index, item in reversed(list(enumerate(state.observations)))
                        if item.success
                        and (
                            diagnostic.tool == "files"
                            and item.source is not None
                            and item.source.path == diagnostic.evidence_path
                            or diagnostic.tool == "python_audit"
                            and item.python_audit_scan
                            or diagnostic.tool == "research"
                            and item.document_tool == "research"
                            or diagnostic.tool == "native_audit"
                            and item.native_audit_result
                        )
                    ),
                    None,
                )
                if latest_evidence is not None:
                    guard_key = (
                        guard_key[0],
                        guard_key[1] + f":evidence:{latest_evidence}".encode(),
                    )
        if (
            self.repair_guard is not None
            and action.tool == "files"
            and action.arguments.get("operation") == "write"
            and isinstance(repair_path := action.arguments.get("path"), str)
        ):
            baseline, _ = state.file_reads(repair_path)
            if baseline and state.has_audit_revision(repair_path, baseline.sha256):
                guard_key = (guard_key[0], guard_key[1] + f":audit:{baseline.sha256}".encode())
        repeated = guard.repeated(decision.hypothesis_id, guard_key)
        unchanged_read = False
        if (
            state.task.verify_artifact
            and action.tool == "files"
            and action.arguments.get("operation") == "read"
            and isinstance(self.backend, WorkspaceExecutionBackend)
            and isinstance(read_path := action.arguments.get("path"), str)
        ):
            _, prior_read = state.file_reads(read_path)
            unchanged_read = bool(prior_read and self.backend.matches_observed_source(prior_read))
            if prior_read is not None:
                repeated = unchanged_read
        refresh_browser = (
            action.tool == "browser_site" and action.arguments.get("operation") == "inspect"
        )
        if (
            repeated
            and not refresh_browser
            and not stale_patch_readback
            and (policy is None or policy.repetition_guard)
        ):
            repeated_write = None
            if (
                state.task.repository_map is not None
                and action.tool == "files"
                and action.arguments.get("operation") == "write"
                and isinstance(self.backend, WorkspaceExecutionBackend)
                and isinstance(write_path := action.arguments.get("path"), str)
                and isinstance(body := action.arguments.get("text"), str)
                and (artifact := state.artifacts.get(write_path)) is not None
                and artifact.sha256 == hashlib.sha256(body.encode()).hexdigest()
                and self.backend.matches_observed_source(
                    ObservedSource(path=write_path, sha256=artifact.sha256, text="")
                )
            ):
                repeated_write = write_path
            cached = next(
                (
                    item
                    for item in reversed(state.observations)
                    if item.success
                    and (
                        action.tool == "python_audit"
                        and item.python_audit_scan
                        and action.arguments.get("evidence") is None
                    )
                ),
                None,
            )
            # The model context holds full evidence and freshness. A blocked action
            # has no new evidence provenance and cannot count as a successful scan.
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stdout=(
                        "Previously recorded result (use its original provenance):\n"
                        + cached.stdout[:1500]
                        if cached is not None
                        else ""
                    ),
                    stderr=(
                        f"{repeated_write} already contains this exact edit. "
                        "Use the latest verification result to continue the remaining work."
                        if repeated_write
                        else "This source revision is already available. Use the recorded read "
                        "and choose an outstanding deliverable or verification step."
                        if unchanged_read
                        else "Use the recorded audit and workflow progress to address an "
                        "unfinished deliverable. Rescan after the source changes."
                        if cached is not None
                        else "That tool call already ran without a relevant state change. "
                        "Choose a different action."
                    ),
                    failure=Failure.REPEATED_ACTION,
                ),
                decision=decision,
                repeated=True,
                inference_ms=inference_ms,
                candidate=candidate.model_copy(update={"repeated": True}) if candidate else None,
                unchanged_read=unchanged_read,
                prechecked=checked,
                candidate_ms=candidate_ms,
                candidate_hash_ms=hash_ms,
                source_binding_ms=source_ms,
            )
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("run elapsed-time limit reached")
        try:
            mapped_error = self._check_mapped_edit(state, action)
            public_check = None if mapped_error else await self._check_edit_examples(state, action)
        except (ExecutionError, OSError) as error:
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
        if mapped_error is not None:
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    failure=Failure.TOOL_ERROR,
                    stderr=mapped_error[1],
                    rejected_patch_path=mapped_error[0],
                ),
                decision=decision,
                inference_ms=inference_ms,
            )
        if public_check is not None:
            candidate_ms += public_check.elapsed_ms
            if public_check.status != "passed":
                return Attempt(
                    raw,
                    action,
                    Observation(
                        success=False,
                        stderr=public_check.detail,
                        failure={
                            "rejected": Failure.VERIFICATION_FAILED,
                            "unavailable": Failure.VERIFIER_ERROR,
                            "sandbox_error": Failure.SANDBOX_ERROR,
                        }[public_check.status],
                        public_preflight=public_check,
                    ),
                    decision=decision,
                    inference_ms=inference_ms,
                    candidate_ms=candidate_ms,
                )
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("run elapsed-time limit reached")
        paths = action.arguments.get("paths")
        cost = (
            len(paths)
            if action.tool == "files"
            and action.arguments.get("operation") == "read_many"
            and isinstance(paths, list)
            else 1
        )
        limit = self.config.agent.limits.tool_executions
        if limit is not None and state.usage.tool_executions + cost > limit:
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    failure=Failure.INVALID_TOOL,
                    stderr="The batch exceeds remaining tool executions. Read fewer files.",
                ),
                decision=decision,
                inference_ms=inference_ms,
            )
        if self.journal is not None:
            self.journal.before_action(state.step_number, *tool.key)
        state.usage.tool_executions += cost
        started = perf_counter()
        try:
            guarded = (
                await self.repair_guard(action, patch_digest, state)
                if self.repair_guard is not None
                and action.tool == "files"
                and action.arguments.get("operation") == "write"
                else None
            )
            if guarded is not None:
                observation = guarded
            elif project_source is not None:
                assert isinstance(self.backend, WorkspaceExecutionBackend)
                project_text = action.arguments["text"]
                assert isinstance(project_text, str)
                observation = await self.backend.write_observed_file(project_source, project_text)
            else:
                observation = await tool.execute()
        except ExecutionError as error:
            return Attempt(
                raw,
                action,
                Observation(
                    success=False,
                    stderr=str(error),
                    failure=error.failure,
                    public_preflight=public_check,
                ),
                decision=decision,
                inference_ms=inference_ms,
                tool_ms=(perf_counter() - started) * 1000,
            )
        except (OSError, UnicodeError) as error:
            observation = Observation(success=False, stderr=str(error), failure=Failure.TOOL_ERROR)
        observation.public_preflight = public_check
        if patch_readback and observation.success:
            detail = (
                "The proposed edit was not applied. Review the source before choosing an edit."
                if observation.source is not None
                else "The complete file is unavailable. Choose a different authorized action."
            )
            observation.stdout += "\n" + detail
        if checked and checked.requirement_checks and observation.success:
            assert isinstance(self.backend, WorkspaceExecutionBackend)
            try:
                readback = await self.backend.read_file(checked.path)
                if (
                    readback.success
                    and readback.source
                    and readback.source.sha256 == checked.artifact_sha256
                ):
                    observation.source = readback.source
            except (ExecutionError, OSError, UnicodeError):
                pass
        return Attempt(
            raw,
            action,
            observation,
            dispatched=True,
            decision=decision,
            tool_key=guard_key,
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
            attempt.prechecked.path
            if attempt.prechecked is not None
            else state.task.verify_artifact or contract.artifact_path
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
            or attempt.prechecked
            and attempt.prechecked.requirement_checks
            and (
                attempt.observation.source is None
                or attempt.observation.source.path != path
                or attempt.observation.source.sha256 != artifact.sha256
            )
        ):
            return ArtifactStatus(
                path=path,
                stage="contract_error",
                errors=("Read back and confirm the written bytes before verification.",),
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

    async def _verify(
        self, state: AgentState, attempt: Attempt, recorder: Recorder
    ) -> VerificationResult | None:
        after = state.task.verify_after
        artifact = state.task.verify_artifact
        if (
            not attempt.dispatched
            or (after is not None and (attempt.action is None or attempt.action.tool != after))
            or (
                after == "shell"
                and attempt.action is not None
                and attempt.action.arguments.get("argv") != list(state.task.verify_command)
            )
            or (
                artifact is not None
                and all(item.path != artifact for item in attempt.observation.artifacts)
                and not (
                    state.task.public_contract is None
                    and artifact in state.artifacts
                    and attempt.observation.python_audit_scan
                )
            )
        ):
            return None
        if self.config.agent.reasoning.explicit_configuration_check:
            declared, clarification = explicit_configuration(state.task.description)
            if clarification:
                return None
            if declared:
                status = state.artifact_status
                if (
                    not status
                    or os.path.normcase(status.path) != os.path.normcase(declared.file)
                    or status.stage != "ready"
                    or not status.requirement_checks
                    or not isinstance(self.backend, WorkspaceExecutionBackend)
                    or not status.artifact_sha256
                    or not self.backend.matches_observed_source(
                        ObservedSource(path=status.path, sha256=status.artifact_sha256, text="")
                    )
                ):
                    return None
                if declared.schema_file and (
                    not status.configuration_schema_sha256
                    or not self.backend.matches_observed_source(
                        ObservedSource(
                            path=declared.schema_file,
                            sha256=status.configuration_schema_sha256,
                            text="",
                        )
                    )
                ):
                    return None
        recorder.phase(TaskPhase.VERIFYING, state.step_number)
        result = await self.verifier.verify(state.task, state)
        if (
            result.passed
            and result.verdict == VerificationVerdict.COMMAND_PASSED
            and self.config.agent.reasoning.python_boundary_checks
            and state.task.python_project_checks is not None
        ):
            if not isinstance(self.backend, DockerExecutionBackend):
                raise ValueError("Project boundary checks require Docker.")
            result = await check_project_examples(
                self.backend,
                state.task,
                recorder.trajectory.trajectory_id,
                state.task.python_project_checks,
            )
        if not result.passed:
            recorder.phase(TaskPhase.FAILED_VERIFICATION, state.step_number)
        if (
            self.config.agent.reasoning.skill_distinct_rejection_fallback
            and state.skill_lookup is not None
            and attempt.observation.success
            and result.verification_method == "isolated_oracle"
            and result.trusted_verifier
            and result.integrity_checks_passed
            and result.snapshot_sha256
            and not result.passed
            and result.observation.signal
            in (
                VerificationSignal.MISMATCH,
                VerificationSignal.CANDIDATE_ERROR,
                VerificationSignal.SYNTAX_ERROR,
            )
        ):
            state.oracle_rejected_writes += tuple(
                artifact
                for artifact in attempt.observation.artifacts
                if artifact not in state.oracle_rejected_writes
            )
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
        limits = self.config.agent.limits
        if limits.model_tokens is not None and not self.model.supports_token_budget:
            raise ValueError("Select a model backend with run-wide token budgeting.")
        if resume is not None and (
            resume.configuration.agent.limits != limits
            or resume.configuration.agent.max_steps != self.config.agent.max_steps
            or resume.configuration.agent.progress_window != self.config.agent.progress_window
            or resume.configuration.agent.max_failures != self.config.agent.max_failures
        ):
            raise ValueError("The original run limits have changed.")
        elapsed = limits.elapsed_seconds
        if elapsed is not None:
            elapsed = max(0, elapsed - (resume.runtime_seconds if resume else 0))
        async with asyncio.timeout(elapsed) as timeout:
            return await self._run(task, task_id, resume, pause_after, timeout)

    def _budget_stop(self, state: AgentState, *, inference_required: bool = True) -> str | None:
        limits = self.config.agent.limits
        if (
            limits.verification_attempts is not None
            and len(state.verification_history) >= limits.verification_attempts
        ):
            return "verification attempt limit reached"
        if (
            limits.tool_executions is not None
            and state.usage.tool_executions >= limits.tool_executions
        ):
            return "tool execution limit reached"
        if (
            inference_required
            and limits.model_tokens is not None
            and state.usage.model_tokens >= limits.model_tokens
        ):
            return "model token limit reached"
        if (
            limits.retries is not None
            and state.previous_attempt_failed
            and state.retries_after_failure >= limits.retries
        ):
            return "retry limit reached"
        if (
            limits.unproductive_steps is not None
            and state.usage.unproductive_steps >= limits.unproductive_steps
        ):
            return "consecutive unproductive step limit reached"
        return None

    def _record_inference_usage(self, state: AgentState) -> None:
        timing = self.model.last_timing
        if timing is not None:
            state.usage.prompt_tokens += timing.prompt_tokens
            state.usage.generated_tokens += timing.generated_tokens

    async def _run(
        self,
        task: Task,
        task_id: UUID | None,
        resume: Trajectory | None,
        pause_after: int | None,
        timeout: asyncio.Timeout,
    ) -> RunResult:
        structured = task.evaluation_strategy != "simple"
        settings = self.config.agent.reasoning
        policy = settings if structured and not settings.legacy else None
        ceiling = self.config.agent.max_steps
        window = self.config.agent.progress_window
        state = (
            resume.final_state.model_copy(update={"status": "running"}, deep=True)
            if resume is not None
            else AgentState.start(
                task,
                min(ceiling, window) if window is not None else ceiling,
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
                sources = prior.observation.source_records()
                source_changed = any(
                    source_digests.get(source.path, source.sha256) != source.sha256
                    for source in sources
                )
                source_digests.update((source.path, source.sha256) for source in sources)
                guard.restore(
                    prior.active_hypothesis,
                    _configuration_key(tool.key, prior.state_after.artifact_contract, state),
                    prior.observation.success,
                    prior.state_before.artifacts != prior.state_after.artifacts or source_changed,
                )
        reason = "step limit reached"
        try:
            for step in range(start + 1, ceiling + 1):
                deadline = timeout.when()
                if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError("run elapsed-time limit reached")
                reserved = (
                    policy is not None
                    and self._final_verification_action(state, next_step=step) is not None
                )
                if (stop := self._budget_stop(state, inference_required=not reserved)) is not None:
                    state.status = "failure"
                    reason = stop
                    break
                state.step_number = step
                recorder.phase(TaskPhase.RUNNING, step)
                if policy is not None and policy.action_scoring:
                    state.action_scores = rank_actions(state, available)
                before = StateSnapshot.capture(state)
                try:
                    attempt = await self._attempt(state, guard, world, timeout.when())
                finally:
                    self._record_inference_usage(state)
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
                browser_changed = bool(
                    attempt.action
                    and attempt.action.tool == "browser_site"
                    and attempt.observation.success
                    and (
                        state.latest_useful_observation is None
                        or state.latest_useful_observation.tool != "browser_site"
                        or state.latest_useful_observation.output != attempt.observation.stdout
                    )
                )
                if (current_site := attempt.observation.browser_state) and current_site.reused_tab:
                    browser_changed = False
                elif current_site is not None and policy and policy.browser_state_context:
                    previous_site = next(
                        (
                            item.browser_state
                            for item in reversed(state.observations)
                            if item.browser_state and item.browser_state.reused_tab is None
                        ),
                        None,
                    )
                    browser_changed = (
                        current_site.reused_tab is None and current_site != previous_site
                    )
                artifact_changed = any(
                    state.artifacts.get(a.path) != a for a in attempt.observation.artifacts
                )
                sources = attempt.observation.source_records()
                source_changed = any(
                    source_digests.get(source.path, source.sha256) != source.sha256
                    for source in sources
                )
                source_digests.update((source.path, source.sha256) for source in sources)
                # A failing public behavior test is useful feedback. Keep its failed
                # verdict and charge its action, time, and verification budgets.
                behavior_failure = (
                    task.repository_map is not None
                    and task.verify_after == "shell"
                    and task.verify_command[0] == "pytest"
                    and attempt.dispatched
                    and attempt.action is not None
                    and attempt.action.tool == "shell"
                    and attempt.action.arguments.get("argv") == list(task.verify_command)
                    and attempt.observation.exit_code == 1
                    and attempt.observation.failure == Failure.TOOL_ERROR
                )
                state.update(
                    attempt.action,
                    attempt.observation,
                    count_failure=not (
                        attempt.unchanged_read
                        or behavior_failure
                        or (
                            attempt.prechecked is not None
                            and bool(attempt.prechecked.errors)
                            and not attempt.repeated
                        )
                        or (
                            attempt.observation.public_preflight is not None
                            and attempt.observation.public_preflight.status == "rejected"
                        )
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
                    if (contract and contract.stage in {"contract_error", "partial"})
                    or (public and public.status == "sandbox_error")
                    else await self._verify(state, attempt, recorder)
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
                guard.record(
                    attempt,
                    artifact_changed or verification_changed or source_changed or browser_changed,
                )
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
                if state.recoveries > before.recoveries or verification and not verification.passed:
                    recorder.phase(TaskPhase.REPLANNING, step)
                productive = (
                    source_changed
                    or browser_changed
                    or any(
                        signal
                        in (
                            ProgressSignal.NEW_FACT,
                            ProgressSignal.NEW_ARTIFACT,
                            ProgressSignal.NEW_TEST_RESULT,
                            ProgressSignal.VERIFICATION_IMPROVED,
                        )
                        for signal in state.progress.signals
                    )
                )
                state.usage.unproductive_steps = (
                    0 if productive else state.usage.unproductive_steps + 1
                )
                if failure == Failure.SANDBOX_ERROR:
                    state.status = "failure"
                    reason = "sandbox cleanup failed"
                elif deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    state.status = "timed_out"
                    reason = "run elapsed-time limit reached"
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
                elif step == state.step_limit:
                    proved = (
                        state.newly_passing_tests(step - window)
                        if window and step < ceiling
                        else ()
                    )
                    if proved and window is not None:
                        state.step_limit = min(ceiling, step + window)
                        state.budget_extensions = (*state.budget_extensions, (step, proved))
                    else:
                        if window is not None and step < ceiling:
                            reason = "progress window ended without a newly passing current test"
                        state.status = "failure"
                if (
                    state.status == "running"
                    and pause_after is not None
                    and step - start >= pause_after
                ):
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
            else:
                state.status = "failure"
        except ModelBudgetError as error:
            state.status = "failure"
            reason = str(error)
        except (asyncio.CancelledError, TimeoutError) as error:
            deadline = timeout.when()
            elapsed = timeout.expired() or (
                isinstance(error, TimeoutError)
                and deadline is not None
                and asyncio.get_running_loop().time() >= deadline
            )
            if not elapsed:
                state.status = "interrupted"
                recorder.finish(state, f"{type(error).__name__}: {error}")
                raise
            state.status = "timed_out"
            reason = "run elapsed-time limit reached"
        except BaseException as error:
            state.status = "interrupted"
            recorder.finish(state, f"{type(error).__name__}: {error}")
            raise
        recorder.finish(state, reason)
        return RunResult(state=state, trajectory_path=recorder.path, termination_reason=reason)
