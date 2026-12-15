"""Workspace revision checks for operator-authorized engineering handoffs."""

from itertools import islice
from pathlib import Path

from bea.core.config import Config, ModelConfig
from bea.core.handoff import HandoffContext, WorkspaceRevision
from bea.core.state import Task
from bea.execution.docker import _check_name, _validate_root
from bea.execution.workspace import _relative_path, check_entry
from bea.models.base import ModelBackend
from bea.trajectories.models import SpecialistSwitch, Trajectory

MAX_FILES = 96
MAX_ENTRIES = 160
MAX_FILE_BYTES = 65536
MAX_TOTAL_BYTES = 512 * 1024


def capture(root: Path) -> WorkspaceRevision:
    _validate_root(root)
    check_entry(root)
    pending = [root]
    directories: list[str] = []
    files: dict[str, str] = {}
    entries = 0
    size = 0
    while pending:
        directory = pending.pop()
        check_entry(directory)
        items = sorted(islice(directory.iterdir(), MAX_ENTRIES - entries + 1))
        entries += len(items)
        if entries > MAX_ENTRIES:
            raise ValueError("Shared handoff workspace exceeds the entry limit.")
        for path in items:
            _check_name(path.name)
            check_entry(path)
            name = path.relative_to(root).as_posix()
            if _relative_path(name).as_posix() != name:
                raise ValueError("Shared handoff path is not a canonical workspace path.")
            if path.is_dir():
                directories.append(name)
                pending.append(path)
                continue
            if not path.is_file() or len(files) >= MAX_FILES:
                raise ValueError("Shared handoff requires regular files within the snapshot limit.")
            with path.open("rb") as stream:
                data = stream.read(MAX_FILE_BYTES + 1)
            size += len(data)
            if len(data) > MAX_FILE_BYTES or size > MAX_TOTAL_BYTES or b"\0" in data:
                raise ValueError("Shared handoff workspace exceeds the text snapshot limits.")
            files[name] = data.decode("utf-8")
    if not files:
        raise ValueError("Shared handoff needs a nonempty source workspace.")
    return WorkspaceRevision(files=files, directories=tuple(sorted(directories)))


def check_scope(config: Config, task: Task) -> None:
    scope = config.execution.scope
    if (
        config.execution.backend != "docker"
        or config.model.provider != "llama"
        or set(scope.allowed_tools) != {"files", "shell"}
        or not scope.writable_paths
        or task.repository_map is None
        or task.benchmark_task_id is not None
        or task.verify_after != "shell"
        or task.verify_artifact is not None
        or task.public_contract is not None
        or task.verify_command[0] != "pytest"
        or scope.allowed_commands != (task.verify_command,)
        or config.agent.limits.model_tokens is None
        or config.agent.limits.elapsed_seconds is None
        or config.engineering_specialist is not None
    ):
        raise ValueError("Shared handoff requires a mapped, write-approved, bounded Docker repair.")


def approved_model(original: ModelConfig, requested: ModelConfig) -> ModelConfig:
    pinned = original.registered_model()
    if requested.provider != "llama":
        raise ValueError("Shared handoff requires a registered token-budgeting llama runtime.")
    candidate = requested.model_copy(
        update={
            "allowed_models": original.allowed_models,
            "refusal_preference": original.refusal_preference,
        }
    )
    if candidate.registered_model().model_id == pinned.model_id:
        raise ValueError("Use ordinary resume to continue the original checkpoint.")
    if candidate.model_file is None:
        raise ValueError("Select the specialist's pinned local model file.")
    return candidate.model_copy(update={"model_file": candidate.model_file.resolve(strict=True)})


def switch_checkpoint(
    paused: Trajectory,
    initial: WorkspaceRevision,
    config: Config,
    model: ModelBackend,
    max_runtime: float,
) -> Trajectory:
    revision, prior, selected = paused.workspace_revision, paused.model_provenance, model.provenance
    if (
        revision is None
        or prior is None
        or selected is None
        or paused.specialist_switch is not None
    ):
        raise ValueError("Shared handoff needs an attested paused run with an unused switch.")
    record = config.model.registered_model()
    if (
        record.model_id != selected.model_id
        or record.inference_artifact != selected.inference_artifact
    ):
        raise ValueError("The new worker did not attest the selected artifact.")
    checkpoint = paused.model_copy(deep=True)
    state = checkpoint.final_state
    scope = config.execution.scope
    limits = config.agent.limits
    paths = scope.writable_paths or ()
    modified, diff = HandoffContext.changed(initial, revision)
    elapsed = max(
        0.0, min(limits.elapsed_seconds or max_runtime, max_runtime) - paused.runtime_seconds
    )
    state.specialist_handoff = HandoffContext(
        after_step=len(paused.steps),
        revision=revision.sha256,
        modified=modified,
        diff=diff,
        previous_worker=prior.model_id,
        approved_writes=paths,
        tools=scope.allowed_tools,
        verifier_argv=state.task.verify_command,
        public_checks=state.public_pytest_progress(paths),
        failed_attempts=tuple(
            {
                "step": step.number,
                "tool": step.action.tool if step.action else None,
                "failure": step.failure.value,
                "path": str(step.action.arguments.get("path", ""))[:128] if step.action else None,
            }
            for step in [s for s in paused.steps if s.failure is not None][-4:]
            if step.failure is not None
        ),
        remaining={
            "actions": state.step_limit - len(paused.steps),
            "model_tokens": (limits.model_tokens or 0) - state.usage.model_tokens,
            "elapsed_seconds": round(elapsed, 3),
            "tool_executions": None
            if limits.tool_executions is None
            else limits.tool_executions - state.usage.tool_executions,
            "verification_attempts": None
            if limits.verification_attempts is None
            else limits.verification_attempts - len(state.verification_history),
        },
    )
    checkpoint.specialist_switch = SpecialistSwitch(
        after_step=len(paused.steps),
        from_identity=paused.model,
        from_provenance=prior,
        from_profile=paused.configuration.model,
        from_prompt_sha256=paused.prompt_sha256,
        to_provenance=selected,
        revision=revision,
    )
    checkpoint.model = model.identity
    checkpoint.model_provenance = selected
    checkpoint.prompt_sha256 = model.prompt_sha256
    checkpoint.configuration.model = config.model
    return checkpoint
