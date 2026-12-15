"""Explicit activation and rollback for independently verified source releases."""

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from pydantic import BaseModel

from bea.evaluation.project_candidate import ProjectReview, project_payload, replay_project
from bea.evaluation.source_candidate import (
    MAX_REVIEW_BYTES,
    SourceReview,
    _read_artifact,
    archived_payload,
    replay_source,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS source_versions (
    revision INTEGER PRIMARY KEY,
    fixture TEXT NOT NULL,
    parent INTEGER REFERENCES source_versions(revision),
    sha256 TEXT NOT NULL,
    source BLOB NOT NULL,
    review TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_activations (
    event INTEGER PRIMARY KEY,
    fixture TEXT NOT NULL,
    revision INTEGER REFERENCES source_versions(revision),
    operation TEXT NOT NULL CHECK (operation IN ('promote', 'rollback')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TRIGGER IF NOT EXISTS source_versions_no_update BEFORE UPDATE ON source_versions
BEGIN SELECT RAISE(ABORT, 'source versions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS source_versions_no_delete BEFORE DELETE ON source_versions
BEGIN SELECT RAISE(ABORT, 'source versions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS source_activations_no_update BEFORE UPDATE ON source_activations
BEGIN SELECT RAISE(ABORT, 'source activations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS source_activations_no_delete BEFORE DELETE ON source_activations
BEGIN SELECT RAISE(ABORT, 'source activations are append-only'); END;
"""


class ActiveSource(BaseModel, frozen=True):
    case: str
    activation: int
    revision: int | None
    source_sha256: str | None


@contextmanager
def _transaction(path: Path, *, write: bool) -> Iterator[sqlite3.Connection]:
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    target = path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(target, uri=True, isolation_level=None)) as database:
        database.execute("PRAGMA foreign_keys=ON")
        if write:
            unrelated = database.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name NOT IN ('source_versions', 'source_activations') LIMIT 1"
            ).fetchone()
            if unrelated:
                raise ValueError("Choose a dedicated source release registry.")
            database.executescript(SCHEMA)
        database.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with database:
            yield database


def _active(database: sqlite3.Connection, case: str) -> ActiveSource:
    row = database.execute(
        "SELECT a.event, a.revision, v.sha256, v.source FROM source_activations a "
        "LEFT JOIN source_versions v ON v.revision = a.revision AND v.fixture = a.fixture "
        "WHERE a.fixture = ? ORDER BY a.event DESC LIMIT 1",
        (case,),
    ).fetchone()
    if row is None:
        return ActiveSource(case=case, activation=0, revision=None, source_sha256=None)
    activation, revision, sha256, source = row
    if revision is not None and (source is None or hashlib.sha256(source).hexdigest() != sha256):
        raise ValueError("The active release does not match its source hash.")
    return ActiveSource(case=case, activation=activation, revision=revision, source_sha256=sha256)


def active_source(registry: Path, case: str, export: Path | None = None) -> ActiveSource:
    with _transaction(registry, write=False) as database:
        active = _active(database, case)
        if export is not None:
            if active.revision is None:
                raise ValueError("There is no active source to export.")
            source = database.execute(
                "SELECT source FROM source_versions WHERE revision = ?", (active.revision,)
            ).fetchone()[0]
            with export.open("xb") as stream:
                stream.write(source)
        return active


def approved_project_source(registry: Path, raw_manifest: bytes) -> tuple[ActiveSource, bytes, str]:
    """Load an approved source and bind it to its original operator manifest."""
    from bea.evaluation.project_candidate import ProjectManifest

    project = ProjectManifest.model_validate_json(raw_manifest).project
    case = f"project:{project}"
    with _transaction(registry, write=False) as database:
        active = _active(database, case)
        if active.revision is None:
            raise ValueError("The project has no approved executable release.")
        source, evidence = database.execute(
            "SELECT source, review FROM source_versions WHERE revision = ? AND fixture = ?",
            (active.revision, case),
        ).fetchone()
    review = ProjectReview.model_validate_json(evidence)
    if (
        review.project != project
        or review.manifest_sha256 != hashlib.sha256(raw_manifest).hexdigest()
        or review.status != "review_required"
        or review.candidate.source_sha256 != active.source_sha256
    ):
        raise ValueError("The active source does not match the independently reviewed manifest.")
    return active, source, review.candidate.docker_image_id


def _activate(
    registry: Path,
    case: str,
    source: bytes,
    review: SourceReview | ProjectReview,
    approved_hash: str,
    expected_activation: int,
) -> ActiveSource:
    if (
        review.status != "review_required"
        or review.candidate.source_sha256 != approved_hash
        or hashlib.sha256(source).hexdigest() != approved_hash
    ):
        raise ValueError("The approved candidate did not pass fresh verification.")
    with _transaction(registry, write=True) as database:
        current = _active(database, case)
        if current.activation != expected_activation:
            raise ValueError("The active release changed. Read its current activation first.")
        cursor = database.execute(
            "INSERT INTO source_versions (fixture, parent, sha256, source, review) "
            "VALUES (?,?,?,?,?)",
            (case, current.revision, approved_hash, source, review.model_dump_json()),
        )
        database.execute(
            "INSERT INTO source_activations (fixture, revision, operation) VALUES (?,?,'promote')",
            (case, cursor.lastrowid),
        )
        return _active(database, case)


def _validate_approval(review: SourceReview | ProjectReview, approved_hash: str) -> None:
    if review.status != "review_required" or approved_hash != review.candidate.source_sha256:
        raise ValueError("Approval must identify a candidate that passed review by its SHA-256.")


async def promote_source(
    archive: Path, evidence: Path, registry: Path, approved_hash: str, expected_activation: int
) -> ActiveSource:
    prior = SourceReview.model_validate_json(
        _read_artifact(archive / "review.json", MAX_REVIEW_BYTES)
    )
    _validate_approval(prior, approved_hash)
    review = await replay_source(archive, evidence)
    if review.case != prior.case:
        raise ValueError("The archived fixture changed before verification.")
    source = archived_payload(review.case, evidence)
    return _activate(registry, review.case, source, review, approved_hash, expected_activation)


async def promote_project(
    manifest: Path,
    archive: Path,
    evidence: Path,
    registry: Path,
    approved_hash: str,
    expected_activation: int,
) -> ActiveSource:
    prior = ProjectReview.model_validate_json(
        _read_artifact(archive / "review.json", MAX_REVIEW_BYTES)
    )
    _validate_approval(prior, approved_hash)
    review = await replay_project(manifest, archive, evidence)
    if review.project != prior.project or review.manifest_sha256 != prior.manifest_sha256:
        raise ValueError("The archived project changed before verification.")
    source = project_payload(manifest, evidence, review.manifest_sha256)
    return _activate(
        registry, f"project:{review.project}", source, review, approved_hash, expected_activation
    )


def rollback_source(registry: Path, case: str, expected_activation: int) -> ActiveSource:
    if not registry.is_file():
        raise ValueError("No source release registry exists.")
    with _transaction(registry, write=True) as database:
        current = _active(database, case)
        if current.activation != expected_activation or current.revision is None:
            raise ValueError("Rollback requires the current active release activation.")
        parent = database.execute(
            "SELECT parent FROM source_versions WHERE revision = ? AND fixture = ?",
            (current.revision, case),
        ).fetchone()[0]
        database.execute(
            "INSERT INTO source_activations (fixture, revision, operation) VALUES (?,?,'rollback')",
            (case, parent),
        )
        return _active(database, case)
