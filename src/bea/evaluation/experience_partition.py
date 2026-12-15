"""Lock project-level partitions for reviewed experience metadata."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from bea.evaluation.development_cases import DEVELOPMENT_CASES
from bea.evaluation.source_candidate import _read_artifact
from bea.models.registry import ModelProvenance, model_registry

SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
GroupName = Annotated[str, Field(pattern=r"^(development|project):[a-z][a-z0-9-]{0,63}$")]
MAX_INDEX_BYTES = 4 * 1024 * 1024


class SnapshotIdentity(BaseModel, frozen=True):
    source_sha256: SHA256


class ProjectIdentity(BaseModel, frozen=True):
    project: str
    status: Literal["review_required"]
    baseline: SnapshotIdentity
    candidate: SnapshotIdentity


class ProjectEvidence(BaseModel, frozen=True):
    review: ProjectIdentity


class VerifiedRecord(BaseModel, frozen=True):
    task_id: UUID
    trajectory_sha256: SHA256
    snapshot_sha256: SHA256
    independently_verified: Literal[True]
    model: ModelProvenance
    development_case: str | None = None
    project_proof: ProjectEvidence | None = None


class ExperienceIndex(BaseModel, frozen=True):
    format_version: Literal[1]
    verified: Annotated[tuple[VerifiedRecord, ...], Field(min_length=2, max_length=10_000)]


class PartitionRow(BaseModel, frozen=True):
    task_id: UUID
    group: GroupName
    partition: Literal["development", "holdout"]
    trajectory_sha256: SHA256
    snapshot_sha256: SHA256
    model_provenance_sha256: SHA256
    source_hashes: tuple[SHA256, ...] = ()


class ExperiencePartition(BaseModel, frozen=True):
    format_version: Literal[1] = 1
    index_sha256: SHA256
    previous_sha256: SHA256 | None = None
    rows: tuple[PartitionRow, ...]


def _group(record: VerifiedRecord) -> tuple[str, tuple[str, ...]]:
    if record.project_proof is not None and record.development_case is None:
        review = record.project_proof.review
        return f"project:{review.project}", (
            review.baseline.source_sha256,
            review.candidate.source_sha256,
        )
    if record.development_case is not None and record.project_proof is None:
        if record.development_case not in {case.id for case in DEVELOPMENT_CASES}:
            raise ValueError("Frozen or unknown evaluation cases are excluded from partitions.")
        return f"development:{record.development_case}", ()
    raise ValueError("Each verified record needs exactly one development case or project proof.")


def partition_experience(
    index: Path, holdout_groups: tuple[str, ...], previous: Path | None = None
) -> ExperiencePartition:
    raw = _read_artifact(index, MAX_INDEX_BYTES)
    records = ExperienceIndex.model_validate_json(raw).verified
    previous_raw = _read_artifact(previous, MAX_INDEX_BYTES) if previous else None
    earlier = ExperiencePartition.model_validate_json(previous_raw) if previous_raw else None
    held = set(holdout_groups)
    if earlier:
        held.update(row.group for row in earlier.rows if row.partition == "holdout")
    rows: dict[UUID, PartitionRow] = {}
    trajectories: set[str] = set()
    identities: dict[str, str] = {}
    registry = model_registry()
    for record in records:
        group, sources = _group(record)
        model = record.model
        registered = registry.resolve(model.model_id)
        if (
            model.model_id not in registry.allowed_models
            or model.abliterated != registered.abliterated
            or model.role != registered.role
            or model.source_repo != registered.source_repo
            or model.revision != registered.revision
            or model.inference_artifact != registered.inference_artifact
        ):
            raise ValueError("A verified record does not match an allowlisted model checkpoint.")
        if record.task_id in rows or record.trajectory_sha256 in trajectories:
            raise ValueError("Duplicate task or trajectory in the verified index.")
        trajectories.add(record.trajectory_sha256)
        for identity in (record.snapshot_sha256, *sources):
            if identities.setdefault(identity, group) != group:
                raise ValueError("Related snapshots or sources appear under different groups.")
        rows[record.task_id] = PartitionRow(
            task_id=record.task_id,
            group=group,
            partition="holdout" if group in held else "development",
            trajectory_sha256=record.trajectory_sha256,
            snapshot_sha256=record.snapshot_sha256,
            model_provenance_sha256=hashlib.sha256(model.model_dump_json().encode()).hexdigest(),
            source_hashes=tuple(sorted(set(sources))),
        )
    groups = {row.group for row in rows.values()}
    if not held or not held < groups:
        raise ValueError("Choose known holdout groups and retain a separate development group.")
    if earlier and any(rows.get(row.task_id) != row for row in earlier.rows):
        raise ValueError("An existing assignment or verified artifact changed or disappeared.")
    return ExperiencePartition(
        index_sha256=hashlib.sha256(raw).hexdigest(),
        previous_sha256=hashlib.sha256(previous_raw).hexdigest() if previous_raw else None,
        rows=tuple(sorted(rows.values(), key=lambda row: (row.group, row.task_id))),
    )
