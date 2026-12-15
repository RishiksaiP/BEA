"""Redacted practice evidence and bounded candidate repair skills."""

from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bea.core.observations import Failure, VerificationSignal
from bea.core.procedures import ProcedureActivation
from bea.evaluation.project_candidate import ProjectReview
from bea.managed.intelligence import CapabilityEnvironment, CapabilityRegistry
from bea.models.registry import Sha256
from bea.trajectories.models import Trajectory


class PracticeExperience(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    task: UUID
    exercise: str
    version: int
    category: str
    model: str
    artifact_sha256: str
    trajectory_sha256: str
    oracle_sha256: str
    candidate_sha256: str | None
    transport: str
    actions: tuple[str, ...]
    failures: tuple[str, ...]
    public_passed: bool
    private_passed: bool
    category_of_failure: Literal[
        "public_private_gap", "public_incomplete", "public_unreplayed", "verified"
    ]


class CandidateProcedure(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    name: Literal["published-numeric-boundaries"] = "published-numeric-boundaries"
    version: Literal[1] = 1
    experiences: tuple[UUID, ...]
    purpose: str = "Preserve published integer boundary behavior while repairing a calculation."
    applicability: str
    evidence: str
    tools: tuple[str, ...] = ("files", "shell")
    expected_behavior: str = "Check the revised result for ordinary and exceptional inputs."
    steps: tuple[str, ...]
    limitations: str
    status: Literal["candidate"] = "candidate"


class TransferReview(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    study_sha256: str
    procedure: str
    arm: str
    seed: int
    cases: int
    baseline_passed: int
    candidate_passed: int
    gains: tuple[str, ...]
    regressions: tuple[str, ...]
    status: Literal["rejected", "repeat_required"]


class LearningActivation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    study_sha256: str
    task: UUID
    fixture: str
    arm: str
    step: int
    activation: ProcedureActivation
    model: str
    prompt_tokens: int
    inference_ms: float
    dispatched: bool
    verified: bool


class CapabilityNeed(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    objective: Annotated[str, Field(min_length=1, max_length=80)]
    components: Annotated[tuple[str, ...], Field(max_length=8)] = ()
    hypothesis: Annotated[str, Field(min_length=12, max_length=320)]
    acceptance: Annotated[str, Field(min_length=12, max_length=320)]


class CapabilityGap(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    objective: str
    coverage: Literal["implemented", "composable", "unreliable", "missing", "too_expensive"]
    existing: tuple[str, ...]
    hypothesis: str
    acceptance: str

    @property
    def allows_candidate(self) -> bool:
        return self.coverage in {"unreliable", "missing", "too_expensive"}


def detect_gap(
    need: CapabilityNeed,
    registry: CapabilityRegistry,
    environment: CapabilityEnvironment,
    *,
    verified: bool | None = None,
    observed_seconds: float | None = None,
    maximum_seconds: float | None = None,
) -> CapabilityGap:
    """Identify coverage before candidate generation. Metrics are controller-owned."""
    eligible: dict[str, list[str]] = {}
    for item in registry.discover(environment):
        if item["ineligible"] is None:
            for objective in item["objectives"]:
                eligible.setdefault(objective, []).append(item["specialist"]["id"])
    direct = eligible.get(need.objective, [])
    components = tuple(
        sorted(
            {identity for objective in need.components for identity in eligible.get(objective, ())}
        )
    )
    composition_exists = bool(need.components) and all(
        objective in eligible for objective in need.components
    )
    coverage: Literal["implemented", "composable", "unreliable", "missing", "too_expensive"]
    if verified is False:
        coverage = "unreliable"
    elif (
        observed_seconds is not None
        and maximum_seconds is not None
        and (observed_seconds > maximum_seconds)
    ):
        coverage = "too_expensive"
    elif direct:
        coverage = "implemented"
    elif composition_exists:
        coverage = "composable"
    else:
        coverage = "missing"
    return CapabilityGap(
        objective=need.objective,
        coverage=coverage,
        existing=tuple(sorted(set(direct))) or components,
        hypothesis=need.hypothesis,
        acceptance=need.acceptance,
    )


class VerifiedComparison(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    family: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    seed: int
    oracle_sha256: Sha256
    receipt_sha256: Sha256
    baseline_passed: bool
    candidate_passed: bool
    collateral_control: bool = False


class LearningStudy(BaseModel, frozen=True):
    """Independent outcome metadata. This receipt cannot activate a release."""

    model_config = ConfigDict(extra="forbid")
    study_sha256: Sha256
    candidate_sha256: Sha256
    mechanism: Literal["procedure", "tool", "harness", "routing", "retrieval", "context"]
    generated_by: Literal["bea", "external"]
    hypothesis: Annotated[str, Field(min_length=1, max_length=300)]
    development_families: tuple[str, ...]
    comparisons: Annotated[tuple[VerifiedComparison, ...], Field(min_length=1, max_length=128)]
    status: Literal["rejected", "repeat_required", "operator_review"]

    @model_validator(mode="after")
    def check_review(self) -> Self:
        identities = {(row.family, row.seed) for row in self.comparisons}
        receipts = {row.receipt_sha256 for row in self.comparisons}
        oracle_families: dict[str, str] = {}
        family_oracles: dict[str, str] = {}
        if (
            len(identities) != len(self.comparisons)
            or len(receipts) != len(self.comparisons)
            or set(self.development_families).intersection(row.family for row in self.comparisons)
        ):
            raise ValueError("Learning review requires distinct holdout family and seed pairs.")
        for row in self.comparisons:
            if (
                oracle_families.setdefault(row.oracle_sha256, row.family) != row.family
                or family_oracles.setdefault(row.family, row.oracle_sha256) != row.oracle_sha256
            ):
                raise ValueError("An independent oracle must identify one stable holdout family.")
        if self.status != comparison_status(self.comparisons):
            raise ValueError("Learning disposition differs from the independent outcomes.")
        return self


def comparison_status(
    comparisons: tuple[VerifiedComparison, ...],
) -> Literal["rejected", "repeat_required", "operator_review"]:
    gains: dict[str, set[int]] = {}
    controls: dict[str, set[int]] = {}
    for row in comparisons:
        if row.baseline_passed and not row.candidate_passed:
            return "rejected"
        if row.collateral_control:
            if not row.baseline_passed or not row.candidate_passed:
                return "rejected"
            controls.setdefault(row.family, set()).add(row.seed)
        elif row.candidate_passed and not row.baseline_passed:
            gains.setdefault(row.family, set()).add(row.seed)
    if not gains:
        return "rejected"
    if sum(len(seeds) >= 2 for seeds in gains.values()) >= 2 and any(
        len(seeds) >= 2 for seeds in controls.values()
    ):
        return "operator_review"
    return "repeat_required"


def review_transfer(
    baseline: dict[str, bool],
    candidate: dict[str, bool],
    *,
    study_sha256: str,
    arm: str,
    seed: int,
    procedure: str = "published-numeric-boundaries-v1",
) -> TransferReview:
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Transfer review requires matched verified outcomes.")
    gains = tuple(sorted(name for name in baseline if candidate[name] and not baseline[name]))
    losses = tuple(sorted(name for name in baseline if baseline[name] and not candidate[name]))
    return TransferReview(
        study_sha256=study_sha256,
        procedure=procedure,
        arm=arm,
        seed=seed,
        cases=len(baseline),
        baseline_passed=sum(baseline.values()),
        candidate_passed=sum(candidate.values()),
        gains=gains,
        regressions=losses,
        status="rejected" if losses or not gains else "repeat_required",
    )


def classify_practice(
    trace: Trajectory,
    review: ProjectReview | None,
    *,
    exercise: str,
    version: int,
    category: str,
    trajectory_sha256: str,
    oracle_sha256: str,
) -> PracticeExperience:
    provenance, execution = trace.model_provenance, trace.environment.execution
    if (
        provenance is None
        or execution is None
        or execution.backend != "docker"
        or not execution.isolated
        or execution.network_enabled
        or not execution.workspace_read_only
        or (
            review is not None
            and (
                review.manifest_sha256 != oracle_sha256
                or review.candidate.docker_image_id != execution.image_id
            )
        )
        or trace.task.benchmark_task_id is not None
        or any(s.failure in (Failure.SANDBOX_ERROR, Failure.SCOPE_DENIED) for s in trace.steps)
    ):
        raise ValueError("Practice experience requires a scoped, attested replay.")
    public = trace.final_outcome == "command_passed"
    private = bool(
        review
        and review.status == "review_required"
        and review.candidate.verification.replay_passed is True
    )
    failures = [str(s.failure) for s in trace.steps if s.failure]
    if review is not None:
        failures.extend(
            f"private_{stage.stage}_{stage.signal}"
            for stage in review.candidate.verification.stages
            if stage.signal == VerificationSignal.MISMATCH
        )
    outcome: Literal["public_private_gap", "public_incomplete", "public_unreplayed", "verified"]
    if not public:
        outcome = "public_incomplete"
    elif private:
        outcome = "verified"
    elif review is None:
        outcome = "public_unreplayed"
    else:
        outcome = "public_private_gap"
    return PracticeExperience(
        task=trace.trajectory_id,
        exercise=exercise,
        version=version,
        category=category,
        model=provenance.model_id,
        artifact_sha256=provenance.inference_artifact.sha256,
        trajectory_sha256=trajectory_sha256,
        oracle_sha256=oracle_sha256,
        candidate_sha256=review.candidate.source_sha256 if review else None,
        transport=trace.configuration.model.action_transport,
        actions=tuple(step.action.tool for step in trace.steps if step.dispatched and step.action),
        failures=tuple(failures),
        public_passed=public,
        private_passed=private,
        category_of_failure=outcome,
    )


def derive_candidate(records: tuple[PracticeExperience, ...]) -> CandidateProcedure:
    if not any(record.category_of_failure == "verified" for record in records) or not any(
        record.category_of_failure == "public_private_gap"
        and any(failure == "private_boundary_mismatch" for failure in record.failures)
        for record in records
    ):
        raise ValueError("A verified example and a replay-confirmed boundary gap are required.")
    return CandidateProcedure(
        experiences=tuple(record.task for record in records),
        applicability="Integer repairs with stated limits or exceptional inputs.",
        evidence="The published requirements, observed source, and the approved test command.",
        steps=(
            "Before editing, identify the stated behavior for exceptional or out-of-range input.",
            "Apply input normalization before formulas that depend on the normalized value.",
            "Trace a normal input and an exceptional input through the complete repair.",
            "Run the approved command after the last edit.",
        ),
        limitations="Practice establishes a boundary gap. Transfer requires held-out replay.",
    )
