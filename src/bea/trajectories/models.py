"""Versioned, reloadable trajectory records."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from bea.core.actions import Action
from bea.core.artifact_recovery import ArtifactRecovery
from bea.core.audit import AuditFinding
from bea.core.config import Config
from bea.core.contracts import ArtifactStatus
from bea.core.observations import Artifact, Failure, Observation, VerificationResult
from bea.core.state import ActionScore, AgentState, AttemptCounts, RunStatus, Task
from bea.core.testgen import TestDraftFeedback
from bea.core.world import (
    EvidenceRelationship,
    Fact,
    Facts,
    FailureType,
    Hypotheses,
    Hypothesis,
    HypothesisId,
    Progress,
    Unknown,
)
from bea.execution.policy import ExecutionPolicy
from bea.models.base import InferenceTiming
from bea.models.registry import ModelProvenance


class RunEnvironment(BaseModel):
    platform: str
    python: str
    workspace: Path
    execution: ExecutionPolicy | None = None


class StateSnapshot(BaseModel):
    """The history prefix is reconstructible from earlier trajectory steps."""

    current_goal: str
    step_number: int
    action_count: int
    observation_count: int
    known_facts: Facts
    hypotheses: Hypotheses
    unknowns: list[Unknown] = []
    active_hypothesis: HypothesisId | None = None
    verification_count: int = 0
    progress: Progress = Field(default_factory=Progress)
    recoveries: int = 0
    failures: int
    artifacts: dict[str, Artifact]
    status: RunStatus
    attempts: AttemptCounts | None = None
    artifact_contract: ArtifactStatus | None = None
    artifact_recovery: ArtifactRecovery | None = None
    test_draft: TestDraftFeedback | None = None

    @classmethod
    def capture(cls, state: AgentState) -> "StateSnapshot":
        return cls(
            current_goal=state.current_goal,
            step_number=state.step_number,
            action_count=len(state.attempted_actions),
            observation_count=len(state.observations),
            known_facts=list(state.known_facts),
            hypotheses=[hypothesis.model_copy(deep=True) for hypothesis in state.hypotheses],
            unknowns=list(state.unknowns),
            active_hypothesis=state.active_hypothesis,
            verification_count=len(state.verification_history),
            progress=state.progress,
            recoveries=state.recoveries,
            failures=state.failures,
            artifacts=dict(state.artifacts),
            status=state.status,
            attempts=state.counts(),
            artifact_contract=state.artifact_status,
            artifact_recovery=state.artifact_recovery,
            test_draft=state.test_draft,
        )


class StepTiming(BaseModel, frozen=True):
    inference_ms: float
    tool_ms: float
    preflight_ms: float
    verification_ms: float
    candidate_hash_ms: float = 0
    candidate_state_ms: float = 0
    source_binding_ms: float = 0
    native: InferenceTiming | None = None


class TrajectoryStep(BaseModel):
    number: int
    state_before: StateSnapshot
    raw_model_output: str | None
    action: Action | None
    observation: Observation
    verification: VerificationResult | None
    failure: Failure | None
    state_after: StateSnapshot
    active_hypothesis: HypothesisId | None = None
    expected_evidence: str | None = None
    evidence_relationship: EvidenceRelationship = "neutral"
    failure_type: FailureType | None = None
    facts_added: list[Fact] = []
    hypotheses_added: list[Hypothesis] = []
    hypotheses_changed: list[Hypothesis] = []
    progress: Progress = Field(default_factory=Progress)
    action_scores: tuple[ActionScore, ...] = ()
    repeated_action: bool = False
    dispatched: bool | None = None
    timing: StepTiming | None = None
    audit_finding: AuditFinding | None = None


class Trajectory(BaseModel):
    schema_version: Literal["0.1", "0.2", "0.3", "0.4", "0.5"] = "0.5"
    trajectory_id: UUID
    task: Task
    started_at: datetime
    model: str
    model_provenance: ModelProvenance | None = None
    prompt_sha256: str | None = None
    configuration: Config
    environment: RunEnvironment
    steps: list[TrajectoryStep] = []
    final_state: AgentState
    final_outcome: RunStatus = "running"
    termination_reason: str | None = None
    runtime_seconds: float = 0
    number_of_actions: int = 0
    benchmark_task_id: str | None = None
    trial_seed: int | None = None
    evaluation_strategy: Literal["simple", "structured"] | None = None

    @model_validator(mode="before")
    @classmethod
    def identify_legacy_runs(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("schema_version") == "0.1":
            config = data.get("configuration", {})
            execution = config.get("execution", {}) if isinstance(config, dict) else {}
            if isinstance(execution, dict) and "backend" not in execution:
                data = {
                    **data,
                    "configuration": {
                        **config,
                        "execution": {**execution, "backend": "local"},
                    },
                }
        return data
