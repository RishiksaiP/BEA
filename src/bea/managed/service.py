"""Engagement-scoped agent sessions and interruption-safe resume."""

import asyncio
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, AsyncExitStack, ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import gettempdir
from time import monotonic
from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    StringConstraints,
    TypeAdapter,
    model_serializer,
)

from bea.core.actions import Action
from bea.core.agent import Agent, RunResult
from bea.core.config import Config, ModelConfig
from bea.core.contracts import ObservedSource
from bea.core.engineering import validate_python_change
from bea.core.handoff import WorkspaceRevision
from bea.core.observations import Failure, Observation, VerificationResult
from bea.core.state import AgentState, RunStatus, Task
from bea.evaluation.cases import CASES, Case
from bea.evaluation.development_cases import DEVELOPMENT_CASES
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.execution.workspace import _relative_path, check_entry
from bea.managed.audit_report import InvestigationVerifier, report_tool
from bea.managed.browser_session import BROWSER_VERIFIER, BrowserSession
from bea.managed.engagement import Approval, Engagement
from bea.managed.handoff import approved_model, capture, check_scope, switch_checkpoint
from bea.managed.java_audit import java_audit_tool
from bea.managed.ledger import Ledger, digest
from bea.managed.native_audit import native_audit_tool
from bea.managed.public_tools import public_tools
from bea.managed.python_audit import python_audit_tool
from bea.managed.repair_guard import RepairGuard
from bea.managed.routing import EngineeringRoute, select_engineering
from bea.managed.skills import REPAIR_SKILL
from bea.repository_map import map_python_sources
from bea.runtime import build_agent
from bea.tools.base import Tool
from bea.tools.registry import ToolRegistry
from bea.trajectories.models import PhaseEvent, TaskPhase, Trajectory
from bea.verification.public_tests import check_project_examples


class Binding(BaseModel):
    config: Config
    manifest_path: Path
    manifest_digest: str
    approvals: tuple[Approval, ...]
    task: Task
    route: EngineeringRoute | None = None
    workspace_origin: WorkspaceRevision | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.route is None:
            data.pop("route", None)
        if self.workspace_origin is None:
            data.pop("workspace_origin", None)
        return data


class MemoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(min_length=1, max_length=160)]


def namespace(engagement: Engagement) -> str:
    return f"{engagement.engagement_id}:{digest(engagement.model_dump(mode='json'))}"


def _registry(
    ledger: Ledger,
    engagement: Engagement,
    browser: BrowserSession | None = None,
    *,
    batch_source_reads: bool = False,
) -> ToolRegistry:
    async def search(query: MemoryQuery, backend: ExecutionBackend) -> Observation:
        scope = namespace(engagement)
        if query.query.startswith("skill:"):
            try:
                skill = (
                    ledger.repair_skill(scope) if query.query == f"skill:{REPAIR_SKILL}" else None
                )
            except (ValueError, sqlite3.Error) as error:
                raise ExecutionError("The scoped skill record could not be verified.") from error
            output = skill.model_dump_json() if skill else "null"
        else:
            output = json.dumps(ledger.recall_verified(scope, query.query), ensure_ascii=True)
        return backend.context.observe(Observation(success=True, stdout=output), "controller")

    memory = Tool(
        "memory",
        "Search verified summaries in this engagement. To retrieve repair guidance, use the "
        "exact query 'skill:verified-file-repair', then use the returned steps.",
        TypeAdapter(MemoryQuery),
        search,
    )
    return ToolRegistry(
        (
            *ToolRegistry(batch_source_reads=batch_source_reads).tools,
            memory,
            *public_tools(engagement.public_documents),
            *(
                (
                    report_tool(
                        engagement.investigation_report,
                        native="native_audit" in engagement.allowed_tools,
                        required_outputs=engagement.native_required_outputs,
                        reference_outputs=engagement.native_reference_outputs,
                        canonical=engagement.native_canonical_explanations,
                    ),
                )
                if engagement.investigation_report and "report" in engagement.allowed_tools
                else ()
            ),
            *((native_audit_tool(engagement.native_audit),) if engagement.native_audit else ()),
            *(
                (java_audit_tool(engagement.java_audit_jdk, engagement.java_audit_class),)
                if engagement.java_audit_jdk and engagement.java_audit_class
                else ()
            ),
            *(
                (python_audit_tool(engagement.python_audit_ruff),)
                if engagement.python_audit_ruff
                else ()
            ),
            *((browser.tool(),) if browser else ()),
        )
    )


class SessionJournal:
    def __init__(
        self,
        ledger: Ledger,
        task_id: UUID,
        binding: Binding | None = None,
        resume: Trajectory | None = None,
    ) -> None:
        self.ledger = ledger
        self.task_id = task_id
        self.root = binding.config.execution.workspace if binding else None
        self.writable = (binding.config.execution.scope.writable_paths or ()) if binding else ()
        self.expected = (
            resume.workspace_revision if resume else binding.workspace_origin if binding else None
        )
        self.steps = len(resume.steps) if resume else 0

    def save(self, trajectory: Trajectory) -> Path:
        if trajectory.trajectory_id != self.task_id:
            raise ValueError("Task checkpoint belongs to a different session.")
        if self.root is not None and self.expected is not None:
            actual = capture(self.root)
            hashes = self.expected.hashes
            if len(trajectory.steps) > self.steps:
                for artifact in trajectory.steps[-1].observation.artifacts:
                    if artifact.path not in self.writable or artifact.path not in hashes:
                        raise ValueError(
                            "A shared workspace edit exceeded the declared file scope."
                        )
                    hashes[artifact.path] = artifact.sha256
            if actual.hashes != hashes or actual.directories != self.expected.directories:
                raise ValueError("The shared workspace changed outside the audited file actions.")
            trajectory.workspace_revision = actual
            self.expected = actual
        self.ledger.checkpoint(trajectory)
        self.steps = len(trajectory.steps)
        return self.ledger.path

    def load(self, path: Path) -> Trajectory:
        if path != self.ledger.path:
            raise ValueError("Checkpoint is outside the session ledger.")
        _, checkpoint, _, _ = self.ledger.read(self.task_id)
        if checkpoint is None:
            raise ValueError("Task has no checkpoint.")
        return checkpoint

    def before_action(self, step: int, tool: str, arguments: bytes) -> None:
        if (
            self.root is not None
            and self.expected is not None
            and capture(self.root) != self.expected
        ):
            raise ValueError("The shared workspace no longer matches the last checkpoint.")
        self.ledger.begin(
            self.task_id,
            step,
            {
                "tool": tool,
                "arguments": json.loads(arguments),
                "policy_decision": "schema_and_category_passed",
            },
        )

    async def write_shared(self, backend: DockerExecutionBackend, action: Action) -> Observation:
        path, text = action.arguments.get("path"), action.arguments.get("text")
        if not isinstance(path, str) or not isinstance(text, str) or self.expected is None:
            raise ValueError("A full shared source revision is required before editing.")
        name = backend.authorize_file_write(path)
        if name not in self.writable or name not in self.expected.files:
            raise ValueError("Shared edits require an existing declared file.")
        source = ObservedSource(
            path=name, sha256=self.expected.hashes[name], text=self.expected.files[name]
        )
        return await backend.write_observed_file(source, text)


@contextmanager
def _file_lease(path: Path, busy: str) -> Iterator[None]:
    check_entry(path)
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
            raise ValueError(busy) from error
        yield


def lease(ledger: Ledger, task: UUID) -> AbstractContextManager[None]:
    return _file_lease(
        ledger.path.with_name(f"{ledger.path.name}.{task}.lock"), "The task is already running."
    )


def workspace_lease(root: Path) -> AbstractContextManager[None]:
    directory = Path(gettempdir()) / "bea-managed-workspace-leases"
    directory.mkdir(exist_ok=True)
    check_entry(directory)
    key = hashlib.sha256(os.path.normcase(str(root.resolve(strict=True))).encode()).hexdigest()
    return _file_lease(directory / f"{key}.lock", "The workspace is in use by a managed task.")


def find_case(name: str | None) -> Case | None:
    if name is None:
        return None
    for case in (*CASES, *DEVELOPMENT_CASES):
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
    *,
    map_source: str | None = None,
    map_symbol: str | None = None,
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
        task.verify_command if case is None and task.verify_command != BROWSER_VERIFIER else None,
        case_protected=case.protected if case else (),
    )
    if map_source is not None:
        if case is not None or "files" not in settings.execution.scope.allowed_tools:
            raise ValueError("A project map requires authorized file access on a managed task.")
        inventory = map_python_sources(settings.execution.workspace, map_source, symbol=map_symbol)
        task = task.model_copy(update={"repository_map": inventory})
    if task.verify_command == BROWSER_VERIFIER and (
        task.verify_after != "browser_site"
        or "browser_site" not in settings.execution.scope.allowed_tools
        or case is not None
    ):
        raise ValueError("Browser receipt verification requires the approved browser site tool.")
    if (
        "browser_site" in settings.execution.scope.allowed_tools
        and task.verify_command != BROWSER_VERIFIER
    ):
        raise ValueError("Use browser receipt verification with an approved offline browser site.")
    if task.verify_command == BROWSER_VERIFIER and config.agent.browser_max_steps is not None:
        settings.agent.max_steps = min(config.agent.browser_max_steps, engagement.max_steps)
    if task.verify_after == "shell" and (
        "shell" not in settings.execution.scope.allowed_tools
        or task.verify_command not in settings.execution.scope.allowed_commands
    ):
        raise ValueError(
            "Shell-triggered verification requires the exact authorized shell command."
        )
    if settings.model.model_file is not None:
        settings.model.model_file = settings.model.model_file.resolve()
    if engagement.repair_check or engagement.repair_inputs:
        scope = settings.execution.scope
        inputs = tuple(_relative_path(item).as_posix() for item in engagement.repair_inputs)
        writable = set(scope.writable_paths or ())
        if (
            case is not None
            or not inputs
            or not engagement.repair_check
            or engagement.repair_check not in engagement.verification_commands
            or len(set(inputs)) != len(inputs)
            or "." in inputs
            or not writable.intersection(inputs)
            or not (set(inputs) - writable)
            or any(
                not item.endswith(".py") or item not in inputs
                for item in writable
                if item != engagement.investigation_report
            )
            or any(item not in scope.protected_paths for item in set(inputs) - writable)
        ):
            raise ValueError(
                "Repair checks need declared Python targets and protected test inputs."
            )
    if "report" in engagement.allowed_tools and not engagement.investigation_report:
        raise ValueError("The report tool requires a declared investigation report.")
    if report := engagement.investigation_report:
        scope = settings.execution.scope
        native = "native_audit" in scope.allowed_tools
        source = {"python_audit", "research"}.issubset(scope.allowed_tools)
        if (
            case is not None
            or task.verify_command == BROWSER_VERIFIER
            or report not in (scope.writable_paths or ())
            or native == source
            or ("report" in scope.allowed_tools and not report.casefold().endswith(".json"))
            or (
                "report" in scope.allowed_tools
                and native != ("native_audit" in engagement.allowed_tools)
            )
        ):
            raise ValueError(
                "An investigation report requires a writable path and one kind of evidence."
            )
        task = task.model_copy(update={"verify_artifact": report})
    if engagement.native_required_outputs and (
        not engagement.investigation_report
        or "native_audit" not in settings.execution.scope.allowed_tools
        or len(set(engagement.native_required_outputs)) != len(engagement.native_required_outputs)
    ):
        raise ValueError("Required outputs need an approved native investigation report.")
    if engagement.native_reference_outputs and (
        not engagement.native_required_outputs
        or "report" not in settings.execution.scope.allowed_tools
    ):
        raise ValueError("Native output references require structured reporting and output keys.")
    if engagement.native_require_output_attribution and not engagement.native_reference_outputs:
        raise ValueError("Output attribution requires the native reference profile.")
    if (
        engagement.native_canonical_explanations
        and not engagement.native_require_output_attribution
    ):
        raise ValueError("Canonical explanations require the native output attribution profile.")
    if settings.agent.shared_handoff:
        if "write" not in approvals:
            raise ValueError("Shared handoff requires explicit write approval.")
        if engagement.repair_check:
            raise ValueError("Shared handoff requires the standard public repair verifier.")
        check_scope(settings, task)
    if task.python_project_checks and (
        case is not None
        or settings.execution.backend != "docker"
        or "write" not in approvals
        or task.verify_after != "shell"
        or task.verify_artifact is not None
        or any(
            rule.path not in (settings.execution.scope.writable_paths or ())
            for rule in task.python_project_checks.exports
        )
    ):
        raise ValueError("Public Python project checks require an approved mapped Docker repair.")
    route = select_engineering(settings, task) if case is None and "write" in approvals else None
    if route and settings.engineering_specialist:
        settings.model = settings.engineering_specialist.model_copy(deep=True)
        if settings.model.model_file is not None:
            settings.model.model_file = settings.model.model_file.resolve()
    settings.engineering_specialist = None
    return Binding(
        config=settings,
        manifest_path=path,
        manifest_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        approvals=approvals,
        task=task,
        route=route,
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
    phase = TaskPhase.CANCELLED if terminal == "cancelled" else TaskPhase.BUDGET_EXHAUSTED
    if not checkpoint.phases or checkpoint.phases[-1].phase != phase:
        checkpoint.phases.append(PhaseEvent(phase=phase, step=checkpoint.final_state.step_number))
    ledger.checkpoint(checkpoint)
    return RunResult(checkpoint.final_state, ledger.path, reason)


async def _review_inherited_python(
    agent: Agent, checkpoint: Trajectory, initial: WorkspaceRevision
) -> None:
    state, revision = checkpoint.final_state, checkpoint.workspace_revision
    handoff = state.specialist_handoff
    checks = state.task.python_project_checks
    if (
        not handoff
        or not checks
        or not revision
        or not isinstance(agent.backend, DockerExecutionBackend)
    ):
        return
    pending = tuple(rule for rule in checks.exports if rule.path in handoff.modified)
    if not pending:
        return
    diagnostics = []
    for path in dict.fromkeys(rule.path for rule in pending):
        exports = tuple(rule.function for rule in pending if rule.path == path)
        detail = validate_python_change(path, initial.files[path], revision.files[path], exports)
        if detail:
            diagnostics.append(detail)
    result = None
    available = min(
        float(handoff.remaining.get("elapsed_seconds") or 0),
        agent.backend.context.policy.timeout_seconds,
        8.0,
    )
    started = monotonic()
    dispatched = (
        not diagnostics
        and available > 0
        and all(
            handoff.remaining.get(key) is None or (handoff.remaining.get(key) or 0) > 0
            for key in ("tool_executions", "verification_attempts")
        )
    )
    if dispatched:
        try:
            async with asyncio.timeout(available):
                result = await check_project_examples(
                    agent.backend,
                    state.task,
                    checkpoint.trajectory_id,
                    checks.model_copy(update={"exports": pending}),
                )
        except TimeoutError:
            result = VerificationResult(
                passed=False,
                evidence="Inherited public checks exhausted the allocated wall time.",
                observation=Observation(success=False, failure=Failure.TIMEOUT),
            )
        state.usage.tool_executions += 1
    elapsed = monotonic() - started
    checkpoint.runtime_seconds += elapsed
    if result:
        if result.observation.failure == Failure.SANDBOX_ERROR:
            raise ValueError("Inherited project verifier sandbox cleanup failed.")
        state.verification_history.append(result)
        diagnostics.append(result.evidence)
    state.specialist_handoff = handoff.model_copy(
        update={
            "contract_diagnostics": tuple(diagnostics),
            "contract_receipt": result.project_receipt if result else None,
            "remaining": {
                **handoff.remaining,
                "elapsed_seconds": round(
                    max(0, float(handoff.remaining.get("elapsed_seconds") or 0) - elapsed), 3
                ),
                "tool_executions": None
                if handoff.remaining["tool_executions"] is None
                else max(0, int(handoff.remaining["tool_executions"] or 0) - dispatched),
                "verification_attempts": None
                if handoff.remaining["verification_attempts"] is None
                else max(0, int(handoff.remaining["verification_attempts"] or 0) - bool(result)),
            },
        }
    )


def execute(
    ledger: Ledger,
    task_id: UUID,
    binding: Binding | None = None,
    engagement: Engagement | None = None,
    *,
    pause_after: int | None = None,
    handoff: ModelConfig | None = None,
) -> RunResult:
    with lease(ledger, task_id), ExitStack() as leases:
        ledger.verify()
        is_new = binding is not None
        if is_new and handoff is not None:
            raise ValueError("A specialist can take over only a paused managed task.")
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
            route, origin = binding.route, binding.workspace_origin
            binding, engagement = binding_for(
                binding.config,
                binding.task,
                binding.manifest_path,
                ledger,
                binding.approvals,
                binding.config.execution.workspace,
            )
            binding.route = route
            binding.workspace_origin = origin
        assert engagement is not None
        if binding.config.execution.scope.writable_paths != ():
            leases.enter_context(workspace_lease(binding.config.execution.workspace))
        shared = binding.config.agent.shared_handoff
        if handoff is not None and (
            not shared or previous is None or previous.final_outcome != "interrupted"
        ):
            raise ValueError("Pause an opted-in shared workspace run before switching workers.")
        if shared:
            current = capture(binding.config.execution.workspace)
            if is_new:
                binding.workspace_origin = current
                if (
                    not set(binding.config.execution.scope.writable_paths or ())
                    <= current.files.keys()
                ):
                    raise ValueError("Shared handoff requires existing declared writable files.")
            elif previous is None or previous.workspace_revision != current:
                raise ValueError("The shared workspace no longer matches the last checkpoint.")
            if handoff is not None:
                if previous is None or previous.specialist_switch is not None:
                    raise ValueError("Only one specialist switch is supported per managed task.")
                binding.config.model = approved_model(binding.config.model, handoff)
            elif previous is not None and previous.specialist_switch is not None:
                binding.config.model = previous.configuration.model

        async def run() -> RunResult:
            async with AsyncExitStack() as stack:
                browser = None
                if binding.task.verify_command == BROWSER_VERIFIER:
                    if not is_new or pause_after is not None:
                        raise ValueError(
                            "Browser receipt tasks require a fresh uninterrupted session."
                        )
                    browser = BrowserSession(
                        engagement,
                        stack,
                        state_context=binding.config.agent.reasoning.browser_state_context,
                        reuse_read_tabs=binding.config.agent.reasoning.browser_reuse_read_tabs,
                    )
                case = find_case(binding.task.benchmark_task_id)
                agent = build_agent(
                    binding.config,
                    oracle=case.oracle if case else None,
                    tools=_registry(
                        ledger,
                        engagement,
                        browser,
                        batch_source_reads=binding.config.agent.reasoning.batch_source_reads,
                    ),
                )
                if browser is not None:
                    await browser.open()
                    agent.verifier = browser
                if report := engagement.investigation_report:
                    agent.verifier = InvestigationVerifier(
                        agent.verifier,
                        agent.backend,
                        report,
                        native="native_audit" in binding.config.execution.scope.allowed_tools,
                        required_outputs=engagement.native_required_outputs,
                        reference_outputs=engagement.native_reference_outputs,
                        native_artifact=engagement.native_audit,
                        require_output_attribution=engagement.native_require_output_attribution,
                        canonical=engagement.native_canonical_explanations,
                    )
                if engagement.repair_check:
                    if not isinstance(agent.backend, DockerExecutionBackend):
                        raise ValueError("Repair checks require the isolated Docker backend.")
                    agent.repair_guard = RepairGuard(
                        agent.backend,
                        tuple(_relative_path(item).as_posix() for item in engagement.repair_inputs),
                        engagement.repair_check,
                        require_original_audit=bool(
                            engagement.investigation_report
                            and "python_audit" in binding.config.execution.scope.allowed_tools
                            and "native_audit" not in binding.config.execution.scope.allowed_tools
                        ),
                    )
                active_checkpoint = previous
                if handoff is not None:
                    assert previous is not None and binding.workspace_origin is not None
                    active_checkpoint = switch_checkpoint(
                        previous,
                        binding.workspace_origin,
                        binding.config,
                        agent.model,
                        engagement.max_runtime_seconds,
                    )
                    if binding.config.agent.reasoning.python_handoff_checks:
                        await _review_inherited_python(
                            agent, active_checkpoint, binding.workspace_origin
                        )
                if is_new:
                    ledger.create(task_id, namespace(engagement), binding.model_dump(mode="json"))
                journal = SessionJournal(
                    ledger, task_id, binding if shared else None, active_checkpoint
                )
                agent.storage = journal
                agent.journal = journal
                if shared:
                    backend = agent.backend
                    if not isinstance(backend, DockerExecutionBackend):
                        raise ValueError("A shared handoff requires the Docker execution backend.")

                    async def write_bound(
                        action: Action, _: str | None, _state: AgentState
                    ) -> Observation:
                        return await journal.write_shared(backend, action)

                    agent.repair_guard = write_bound
                return await _execute(
                    agent,
                    binding,
                    ledger,
                    task_id,
                    active_checkpoint,
                    engagement.max_runtime_seconds,
                    pause_after,
                )

        return asyncio.run(run())


def export_shared_checkpoint(
    ledger: Ledger, task_id: UUID, destination: Path, *, original: bool = False
) -> Path:
    """Recover the pre-switch workspace into a new isolated candidate directory."""
    with lease(ledger, task_id):
        ledger.verify()
        raw, checkpoint, _, _ = ledger.read(task_id)
        binding = Binding.model_validate(raw)
        revision = (
            binding.workspace_origin
            if original
            else checkpoint.specialist_switch.revision
            if checkpoint and checkpoint.specialist_switch
            else checkpoint.workspace_revision
            if checkpoint
            else None
        )
        if revision is None:
            raise ValueError("An audited shared workspace checkpoint is required.")
        destination = destination.resolve()
        root = binding.config.execution.workspace
        if destination.is_relative_to(root) or root.is_relative_to(destination):
            raise ValueError("Export to a new directory outside the shared workspace.")
        for name in (*revision.directories, *revision.files):
            if _relative_path(name).as_posix() != name or not _relative_path(name).parts:
                raise ValueError("The checkpoint contains an invalid filename.")
        destination.mkdir(exist_ok=False)
        for name in revision.directories:
            (destination / name).mkdir(parents=True, exist_ok=True)
        for name, text in revision.files.items():
            with (destination / name).open("xb") as stream:
                stream.write(text.encode("utf-8"))
        return destination
