"""Bind independently replayed project artifacts to a managed repair trajectory."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from bea.core.observations import Failure
from bea.evaluation.project_candidate import ProjectReview, replay_project
from bea.evaluation.source_candidate import MAX_REVIEW_BYTES, MAX_SOURCE_BYTES, _read_artifact
from bea.trajectories.models import Trajectory


def _verify_binding(trace: Trajectory, review: ProjectReview, archive: Path) -> None:
    policy = trace.environment.execution
    if (
        trace.final_outcome != "command_passed"
        or trace.task.benchmark_task_id is not None
        or policy is None
        or policy.backend != "docker"
        or not policy.isolated
        or policy.network_enabled is not False
        or policy.workspace_read_only is not True
        or any(
            step.failure in (Failure.SCOPE_DENIED, Failure.SANDBOX_ERROR) for step in trace.steps
        )
    ):
        raise ValueError("Project proof requires a completed, scoped Docker repair.")
    initial_reads: dict[str, str] = {}
    final_writes: dict[str, str] = {}
    for step in trace.steps:
        if not step.dispatched or not step.observation.success or not step.action:
            continue
        if step.action.tool != "files":
            continue
        source = step.observation.source
        if (
            source
            and step.action.arguments.get("operation") == "read"
            and source.path not in final_writes
        ):
            initial_reads[source.path] = source.sha256
        for artifact in step.observation.artifacts:
            final_writes[artifact.path] = artifact.sha256
    if not review.changed_files or set(final_writes) != set(review.changed_files):
        raise ValueError("The project changes do not match the recorded file writes.")
    for name in final_writes:
        baseline = _read_artifact(archive / "baseline" / name, MAX_SOURCE_BYTES)
        candidate = _read_artifact(archive / "candidate" / name, MAX_SOURCE_BYTES)
        if (
            initial_reads.get(name) != hashlib.sha256(baseline).hexdigest()
            or final_writes[name] != hashlib.sha256(candidate).hexdigest()
        ):
            raise ValueError(f"The reviewed source for {name!r} does not match the audited repair.")


async def verify_project_experience(
    trace: Trajectory, manifest: Path, archive: Path, scratch: Path
) -> ProjectReview:
    prior = ProjectReview.model_validate_json(
        _read_artifact(archive / "review.json", MAX_REVIEW_BYTES)
    )
    if prior.status != "review_required":
        raise ValueError("The archived project did not pass independent verification.")
    # A previously written artifact, without the baseline read, is insufficient evidence.
    _verify_binding(trace, prior, archive)
    with TemporaryDirectory(prefix="bea-project-proof-", dir=scratch) as temporary:
        fresh = Path(temporary) / "review"
        review = await replay_project(manifest, archive, fresh)
        if review.status != "review_required" or review.manifest_sha256 != prior.manifest_sha256:
            raise ValueError("The audited repair did not pass fresh project verification.")
        _verify_binding(trace, review, fresh)
        return review
