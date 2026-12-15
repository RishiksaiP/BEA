"""Derive reusable repair guidance from a verified managed trajectory."""

from typing import Annotated, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from bea.core.observations import Failure, VerificationResult, VerificationVerdict
from bea.trajectories.models import Trajectory

REPAIR_SKILL: Final = "verified-file-repair"
SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


SkillOperation = Literal["inspect", "repair", "verify", "consult_reference"]


class RepairSkillProposal(BaseModel, frozen=True):
    """A bounded, non-executable procedure suggested by the model."""

    model_config = ConfigDict(extra="forbid")
    operations: Annotated[tuple[SkillOperation, ...], Field(min_length=3, max_length=4)]

    def steps_for(self, trace: Trajectory) -> tuple[str, ...]:
        required = ("inspect", "repair", "verify")
        if (
            tuple(op for op in self.operations if op != "consult_reference") != required
            or len(set(self.operations)) != len(self.operations)
            or self.operations[-1] != "verify"
        ):
            raise ValueError("A skill must inspect, repair and verify in order.")
        if "consult_reference" in self.operations and (
            self.operations.index("consult_reference") > self.operations.index("repair")
            or not (reference_observed(trace))
        ):
            raise ValueError(
                "Reference consultation must precede repair and have recorded evidence."
            )
        guidance = {
            "inspect": "Read each target file within the current scope before editing it.",
            "repair": "Make the smallest authorized change that addresses the task.",
            "verify": "Use approved public tests when available and require independent replay.",
            "consult_reference": "Consult the approved reference for the behavior being repaired.",
        }
        return tuple(guidance[op] for op in self.operations)


def reference_observed(trace: Trajectory) -> bool:
    return bool(
        trace.task.research_evidence
        or any(
            step.dispatched
            and step.observation.success
            and step.action is not None
            and step.action.tool in ("research", "browser")
            and bool(step.observation.stdout)
            for step in trace.steps
        )
    )


class VerifiedRepairSkill(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    name: Literal["verified-file-repair"] = REPAIR_SKILL
    version: Literal[1] = 1
    source_task: UUID
    snapshot_sha256: SHA256
    verifier_sha256: SHA256
    steps: tuple[str, ...] = (
        "Read each target file within the current scope before editing it.",
        "Make the smallest authorized change that addresses the task.",
        "Use approved public tests when available and require independent replay for completion.",
    )


class SkillActivation(BaseModel, frozen=True):
    activation: int
    revision: int
    operation: Literal["registered", "rollback"]
    skill: VerifiedRepairSkill


def derive_repair_skill(
    trace: Trajectory,
    *,
    project_verification: VerificationResult | None = None,
    proposal: RepairSkillProposal | None = None,
) -> VerifiedRepairSkill:
    result = project_verification or trace.final_state.verification
    expected_status = "command_passed" if project_verification is not None else "success"
    if (
        trace.final_outcome != expected_status
        or not result
        or result.verdict != VerificationVerdict.VERIFIED_SUCCESS
        or result.verification_method != "isolated_oracle"
        or not result.trusted_verifier
        or not result.passed
        or not result.replay_passed
        or not result.integrity_checks_passed
        or not result.snapshot_sha256
        or not result.verifier_sha256
    ):
        raise ValueError("Skill registration requires successful independent replay.")

    read: set[str] = set()
    written = False
    for step in trace.steps:
        if step.failure in (Failure.SCOPE_DENIED, Failure.SANDBOX_ERROR):
            raise ValueError("A run with a scope or sandbox failure cannot supply a skill.")
        action = step.action
        if not step.dispatched or not action or action.tool != "files":
            continue
        source = step.observation.source
        if action.arguments.get("operation") == "read" and step.observation.success and source:
            read.add(source.path)
        for artifact in step.observation.artifacts:
            if artifact.path not in read:
                raise ValueError("Each edited file must have been read before writing.")
            written = True
    if not written:
        raise ValueError("The verified run contains no observed file repair.")
    skill = VerifiedRepairSkill(
        source_task=trace.trajectory_id,
        snapshot_sha256=result.snapshot_sha256,
        verifier_sha256=result.verifier_sha256,
    )
    return skill.model_copy(update={"steps": proposal.steps_for(trace)}) if proposal else skill
