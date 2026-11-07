"""Evidence for path-resolution recovery without disclosing private oracle inputs."""

import re
from pathlib import PurePosixPath

from pydantic import BaseModel

from bea.core.observations import VerificationSignal
from bea.core.state import AgentState

_REPAIR_FILE = re.compile(r"^\s*repair\s+([a-z0-9_./-]+\.py)(?=[\s.,:]|$)", re.IGNORECASE)


class PathRecovery(BaseModel, frozen=True):
    source_path: str | None
    source: str | None
    workspace_root: str = "."
    verifier_working_directory: str | None
    source_directory: str
    directory_entries: str | None
    exception: str = "FileNotFoundError"
    attempted_path: str | None = None  # The oracle deliberately withholds its private arguments.
    failed_workspace_reads: tuple[str, ...]
    remaining_steps: int


def path_recovery(state: AgentState) -> PathRecovery | None:
    verification = state.verification
    if (
        verification is None
        or verification.passed
        or not verification.trusted_verifier
        or verification.verification_method != "isolated_oracle"
        or verification.observation.signal != VerificationSignal.CANDIDATE_ERROR
        or "Candidate execution raised FileNotFoundError." not in verification.evidence
    ):
        return None
    match = _REPAIR_FILE.match(state.task.description)
    path = state.task.verify_artifact or (match[1] if match else None)
    if path:
        parts = PurePosixPath(path).parts
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*\.py", path) or any(
            part.casefold() in ("..", ".git") for part in parts
        ):
            path = None
    source = None
    file = state.file_evidence
    if path and file is not None and file.path == path:
        source = file.output
    elif path:
        for observation in reversed(state.observations):
            if any(item.path == path for item in observation.artifacts):
                break
            if observation.source and observation.source.path == path:
                source = observation.source.text[:1800]
                break
    execution = verification.observation.execution
    directory = PurePosixPath(path).parent.as_posix() if path else "."
    return PathRecovery(
        source_path=path,
        source=source,
        verifier_working_directory=execution.working_directory if execution else None,
        source_directory=directory,
        directory_entries=state.directory_observations.get(directory),
        failed_workspace_reads=tuple(dict.fromkeys(state.failed_reads)),
        remaining_steps=state.step_limit - state.step_number + 1,
    )
