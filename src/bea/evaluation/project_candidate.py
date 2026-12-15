"""Independently verify bounded operator-defined Python project snapshots."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from bea.core.observations import VerificationSignal, VerificationVerdict
from bea.evaluation.cases import Case
from bea.evaluation.source_candidate import (
    MAX_REVIEW_BYTES,
    MAX_SOURCE_BYTES,
    SourceRun,
    _read_artifact,
    source_digest,
    source_payload,
    verify_sources,
)
from bea.execution.workspace import WINDOWS_DEVICE, check_entry
from bea.verification.spec import Call, OracleSpec, Probe, PropertyCheck

ProjectName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
Filename = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$")]


class ProjectProbe(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    args: Annotated[tuple[JsonValue, ...], Field(max_length=16)] = ()
    kwargs: Annotated[dict[str, JsonValue], Field(max_length=16)] = Field(default_factory=dict)
    expected: JsonValue

    def probe(self) -> Probe:
        return Probe(self.expected, self.args, self.kwargs)


ProbeGroup = Annotated[tuple[ProjectProbe, ...], Field(min_length=1, max_length=16)]

ValueKind = Literal[
    "integer",
    "number",
    "string",
    "boolean",
    "object",
    "array",
    "integer_array",
    "number_array",
    "string_array",
]


class SkillInterface(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    positional: Annotated[tuple[ValueKind, ...], Field(max_length=8)]
    returns: ValueKind

    @staticmethod
    def matches(value: JsonValue, kind: ValueKind) -> bool:
        if kind.endswith("_array"):
            if not isinstance(value, list):
                return False
            return all(
                type(item) is int
                if kind == "integer_array"
                else type(item) in (int, float)
                if kind == "number_array"
                else isinstance(item, str)
                for item in value
            )
        return {
            "integer": type(value) is int,
            "number": type(value) in (int, float),
            "string": isinstance(value, str),
            "boolean": isinstance(value, bool),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
        }[kind]

    def check_call(self, args: tuple[JsonValue, ...], kwargs: dict[str, JsonValue]) -> None:
        if (
            kwargs
            or len(args) != len(self.positional)
            or not all(
                self.matches(value, kind) for value, kind in zip(args, self.positional, strict=True)
            )
        ):
            raise ValueError("The call does not match the declared positional skill interface.")

    def check_probe(self, probe: ProjectProbe) -> None:
        self.check_call(probe.args, probe.kwargs)
        if not self.matches(probe.expected, self.returns):
            raise ValueError("The expected result does not match the declared skill output.")


class ProjectManifest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    project: ProjectName
    entry: Filename
    function: Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")]
    editable: Annotated[tuple[Filename, ...], Field(min_length=1, max_length=12)]
    protected: Annotated[tuple[Filename, ...], Field(max_length=12)] = ()
    expected_baseline: Literal["match", "mismatch"] = "mismatch"
    basic: ProbeGroup
    hidden: ProbeGroup
    boundary: ProbeGroup
    holdout: ProbeGroup
    interface: SkillInterface | None = None

    @model_validator(mode="after")
    def check_files(self) -> "ProjectManifest":
        names = self.editable + self.protected
        if (
            self.entry not in self.editable
            or any(not name.endswith(".py") for name in self.editable)
            or any(
                name.endswith(".") or WINDOWS_DEVICE.fullmatch(name.partition(".")[0])
                for name in names
            )
            or len({name.casefold() for name in names}) != len(names)
        ):
            raise ValueError("Declare unique flat source files and an editable Python entry.")
        if self.interface:
            for probe in (*self.basic, *self.hidden, *self.boundary, *self.holdout):
                self.interface.check_probe(probe)
        return self


class ProjectReview(BaseModel, frozen=True):
    project: str
    manifest_sha256: str
    oracle_sha256: str
    changed_files: tuple[Filename, ...]
    baseline: SourceRun
    candidate: SourceRun
    status: Literal["review_required", "rejected", "inconclusive"]
    reason: str


def _repeatable(calls: tuple[Call, ...], values: list[JsonValue]) -> bool:
    return len(calls) == len(values) == 2 and values[0] == values[1]


def _snapshot(directory: Path, names: tuple[str, ...]) -> dict[str, bytes]:
    check_entry(directory)
    if not directory.is_dir():
        raise ValueError("Each project snapshot must be an existing directory.")
    return {name: _read_artifact(directory / name, MAX_SOURCE_BYTES) for name in names}


def _case(manifest: ProjectManifest, baseline: dict[str, bytes]) -> Case:
    files = {name: content.decode("utf-8") for name, content in baseline.items()}
    first = manifest.basic[0]
    repeated = Call(first.args, first.kwargs)
    oracle = OracleSpec(
        task_id=f"operator-{manifest.project}",
        entry=manifest.entry,
        function=manifest.function,
        files=tuple(files),
        basic=tuple(item.probe() for item in manifest.basic),
        hidden=tuple(item.probe() for item in manifest.hidden),
        boundary=tuple(item.probe() for item in manifest.boundary),
        properties=(PropertyCheck("repeatable", (repeated, repeated), _repeatable),),
        holdout=tuple(item.probe() for item in manifest.holdout),
        immutable_files=tuple(
            (name, files[name].replace("\r\n", "\n")) for name in manifest.protected
        ),
    )
    return Case(oracle.task_id, "Verify the declared project interface.", files, oracle)


async def evaluate_project(
    manifest_path: Path,
    baseline_path: Path,
    candidate_path: Path,
    output: Path,
    *,
    recorded: ProjectReview | None = None,
) -> ProjectReview:
    baseline_root, candidate_root = (baseline_path.resolve(), candidate_path.resolve())
    manifest_location = manifest_path.resolve()
    if (
        baseline_root.is_relative_to(candidate_root)
        or candidate_root.is_relative_to(baseline_root)
        or any(
            manifest_location.is_relative_to(root) or output.resolve().is_relative_to(root)
            for root in (baseline_root, candidate_root)
        )
    ):
        raise ValueError("Use distinct snapshots and keep the manifest and output outside them.")
    raw = _read_artifact(manifest_path, 64 * 1024)
    manifest = ProjectManifest.model_validate_json(raw)
    names = manifest.editable + manifest.protected
    baseline = _snapshot(baseline_path, names)
    candidate = _snapshot(candidate_path, names)
    if any(baseline[name] != candidate[name] for name in manifest.protected):
        raise ValueError("A protected file differs between baseline and candidate.")
    changed = tuple(name for name in manifest.editable if baseline[name] != candidate[name])
    if not changed:
        raise ValueError("The candidate has no declared source changes.")
    for data in candidate.values():
        data.decode("utf-8")
    case = _case(manifest, baseline)
    oracle_hash = case.oracle.fingerprint()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    if recorded and (
        manifest_hash != recorded.manifest_sha256
        or oracle_hash != recorded.oracle_sha256
        or source_digest(baseline) != recorded.baseline.source_sha256
        or source_digest(candidate) != recorded.candidate.source_sha256
    ):
        raise ValueError("The project manifest or archived sources changed since the review.")
    output.mkdir(parents=True, exist_ok=False)
    for label, snapshot in (("baseline", baseline), ("candidate", candidate)):
        folder = output / label
        folder.mkdir()
        for name, content in snapshot.items():
            (folder / name).write_bytes(content)
    with TemporaryDirectory(dir=output) as temporary:
        before = await verify_sources(case, baseline, Path(temporary) / "baseline")
        after = await verify_sources(case, candidate, Path(temporary) / "candidate")
    initial, result = before.verification, after.verification
    status: Literal["review_required", "rejected", "inconclusive"]
    if (
        before.docker_image_id != after.docker_image_id
        or initial.verifier_sha256 != result.verifier_sha256
        or initial.controller_sha256 != result.controller_sha256
        or initial.manifest_sha256 != oracle_hash
        or result.manifest_sha256 != oracle_hash
        or initial.observation.signal != VerificationSignal(manifest.expected_baseline)
        or not initial.integrity_checks_passed
        or result.observation.signal == VerificationSignal.ENVIRONMENT_ERROR
    ):
        status, reason = "inconclusive", "The baseline or verifier did not match the declared run."
    elif result.verdict == VerificationVerdict.VERIFIED_SUCCESS and result.replay_passed:
        status, reason = "review_required", "The candidate passed all declared checks and replay."
    else:
        status, reason = "rejected", "The candidate did not pass independent verification."
    review = ProjectReview(
        project=manifest.project,
        manifest_sha256=manifest_hash,
        oracle_sha256=oracle_hash,
        changed_files=changed,
        baseline=before,
        candidate=after,
        status=status,
        reason=reason,
    )
    (output / "review.json").write_text(review.model_dump_json(indent=2) + "\n", "utf-8")
    return review


async def replay_project(manifest: Path, archive: Path, output: Path) -> ProjectReview:
    recorded = ProjectReview.model_validate_json(
        _read_artifact(archive / "review.json", MAX_REVIEW_BYTES)
    )
    return await evaluate_project(
        manifest, archive / "baseline", archive / "candidate", output, recorded=recorded
    )


def project_payload(manifest: Path, archive: Path, manifest_sha256: str) -> bytes:
    raw = _read_artifact(manifest, MAX_REVIEW_BYTES)
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("The operator manifest changed after verification.")
    document = ProjectManifest.model_validate_json(raw)
    return source_payload(_snapshot(archive / "candidate", document.editable + document.protected))
