"""Compare trusted development candidates with packaged source baselines."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel

from bea.core.config import ExecutionConfig
from bea.core.observations import VerificationResult, VerificationSignal, VerificationVerdict
from bea.core.state import AgentState
from bea.evaluation.cases import CASES, Case
from bea.evaluation.development_cases import DEVELOPMENT_CASES
from bea.execution.base import AuthorizationScope
from bea.execution.docker import DockerExecutionBackend
from bea.execution.workspace import check_entry
from bea.verification.oracle import OracleVerifier

SourceCase = Literal["logic", "transform", "signature", "edge-case", "booking-total"]
MAX_SOURCE_BYTES = 16_384
MAX_REVIEW_BYTES = 64 * 1024
SOURCE_CASES = (*CASES, *DEVELOPMENT_CASES)


class SourceRun(BaseModel, frozen=True):
    source_sha256: str
    docker_image_id: str
    verification: VerificationResult


class SourceReview(BaseModel, frozen=True):
    case: SourceCase
    oracle_sha256: str
    baseline: SourceRun
    candidate: SourceRun
    status: Literal["review_required", "rejected", "inconclusive"]
    reason: str
    promoted: Literal[False] = False


def _baseline(case: Case) -> dict[str, bytes]:
    return {name: text.encode() for name, text in case.files.items() if name not in case.protected}


def source_payload(sources: dict[str, bytes]) -> bytes:
    if len(sources) == 1:
        source = next(iter(sources.values()))
        source.decode("utf-8")
        return source
    document = {name: source.decode("utf-8") for name, source in sources.items()}
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


def source_digest(sources: dict[str, bytes]) -> str:
    return hashlib.sha256(source_payload(sources)).hexdigest()


async def verify_sources(case: Case, sources: dict[str, bytes], workspace: Path) -> SourceRun:
    workspace.mkdir()
    for name, content in case.files.items():
        (workspace / name).write_bytes(sources.get(name, content.encode()))
    backend = DockerExecutionBackend(
        ExecutionConfig(
            workspace=workspace,
            command_timeout_seconds=15,
            scope=AuthorizationScope(allowed_tools=("files",), protected_paths=(".",)),
        )
    )
    image = backend.context.policy.image_id
    if image is None:
        raise ValueError("The Docker image could not be pinned.")
    task = case.task("structured", 42)
    result = await OracleVerifier(backend, case.oracle).verify(task, AgentState.start(task))
    return SourceRun(
        source_sha256=source_digest(sources),
        docker_image_id=image,
        verification=result,
    )


def _read_artifact(path: Path, limit: int) -> bytes:
    check_entry(path)
    if not path.is_file():
        raise ValueError("Experiment inputs must be regular files.")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f"Experiment input {path.name!r} must contain 1–{limit} bytes.")
    return data


def _read_sources(case: Case, path: Path) -> dict[str, bytes]:
    names = _baseline(case).keys()
    if len(names) == 1:
        return {next(iter(names)): _read_artifact(path, MAX_SOURCE_BYTES)}
    check_entry(path)
    if not path.is_dir() or {entry.name for entry in path.iterdir()} != names:
        raise ValueError("The candidate directory must contain exactly the editable source files.")
    return {name: _read_artifact(path / name, MAX_SOURCE_BYTES) for name in names}


def _archive_path(case: Case, output: Path, label: str) -> Path:
    return output / (f"{label}.py" if len(_baseline(case)) == 1 else label)


def _save_sources(path: Path, sources: dict[str, bytes]) -> None:
    if len(sources) == 1:
        path.write_bytes(next(iter(sources.values())))
        return
    path.mkdir()
    for name, source in sources.items():
        (path / name).write_bytes(source)


async def _evaluate(
    case_id: SourceCase, case: Case, candidate_sources: dict[str, bytes], output: Path
) -> SourceReview:
    source_payload(candidate_sources)
    baseline_sources = _baseline(case)
    output.mkdir(parents=True, exist_ok=False)
    _save_sources(_archive_path(case, output, "baseline"), baseline_sources)
    _save_sources(_archive_path(case, output, "candidate"), candidate_sources)
    with TemporaryDirectory(dir=output) as temporary:
        baseline = await verify_sources(case, baseline_sources, Path(temporary) / "baseline")
        candidate = await verify_sources(case, candidate_sources, Path(temporary) / "candidate")

    before, after = baseline.verification, candidate.verification
    status: Literal["review_required", "rejected", "inconclusive"]
    if (
        baseline.docker_image_id != candidate.docker_image_id
        or before.verifier_sha256 != after.verifier_sha256
        or before.manifest_sha256 != after.manifest_sha256
        or before.controller_sha256 != after.controller_sha256
        or before.observation.signal != case.initial_signal
        or after.observation.signal == VerificationSignal.ENVIRONMENT_ERROR
        or not before.integrity_checks_passed
    ):
        status, reason = "inconclusive", "The baseline or verifier environment was inconsistent."
    elif (
        after.verdict == VerificationVerdict.VERIFIED_SUCCESS
        and after.replay_passed
        and after.integrity_checks_passed
    ):
        status = "review_required"
        reason = "The candidate passed independent verification and replay."
    else:
        status, reason = "rejected", "The candidate did not pass independent verification."
    review = SourceReview(
        case=case_id,
        oracle_sha256=case.oracle.fingerprint(),
        baseline=baseline,
        candidate=candidate,
        status=status,
        reason=reason,
    )
    (output / "review.json").write_text(review.model_dump_json(indent=2) + "\n", "utf-8")
    return review


async def evaluate_source(case_id: SourceCase, candidate_path: Path, output: Path) -> SourceReview:
    case = next(case for case in SOURCE_CASES if case.id == case_id)
    return await _evaluate(case_id, case, _read_sources(case, candidate_path), output)


def archived_payload(case_id: SourceCase, archive: Path) -> bytes:
    case = next(case for case in SOURCE_CASES if case.id == case_id)
    return source_payload(_read_sources(case, _archive_path(case, archive, "candidate")))


async def replay_source(archive: Path, output: Path) -> SourceReview:
    review = SourceReview.model_validate_json(
        _read_artifact(archive / "review.json", MAX_REVIEW_BYTES)
    )
    case = next(case for case in SOURCE_CASES if case.id == review.case)
    baseline = _read_sources(case, _archive_path(case, archive, "baseline"))
    candidate = _read_sources(case, _archive_path(case, archive, "candidate"))
    if (
        review.oracle_sha256 != case.oracle.fingerprint()
        or baseline != _baseline(case)
        or review.baseline.source_sha256 != source_digest(baseline)
        or review.candidate.source_sha256 != source_digest(candidate)
    ):
        raise ValueError(
            "The archived source or current oracle does not match the recorded review."
        )
    return await _evaluate(review.case, case, candidate, output)
