"""Explicit task progress and evidence."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bea.core.actions import Action, Argument
from bea.core.artifact_recovery import ArtifactRecovery
from bea.core.contracts import ArtifactStatus, ObservedSource, PublicContract, preserved_json_keys
from bea.core.observations import Artifact, Observation, VerificationResult
from bea.core.testgen import TestDraftFeedback
from bea.core.world import (
    Facts,
    Hypotheses,
    Hypothesis,
    HypothesisId,
    HypothesisProposal,
    Progress,
    StepFailure,
    Unknown,
)

ToolName = Literal["files", "shell", "python", "git", "memory"]
RunStatus = Literal[
    "running",
    "success",
    "command_passed",
    "failure",
    "interrupted",
    "blocked",
    "cancelled",
    "timed_out",
]


class Task(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: Annotated[str, Field(min_length=1, max_length=4000)]
    verify_command: Annotated[tuple[Argument, ...], Field(min_length=1, max_length=32)]
    verify_after: ToolName | None = None
    verify_artifact: Argument | None = None
    public_contract: PublicContract | None = None
    initial_hypotheses: Annotated[tuple[HypothesisProposal, ...], Field(max_length=3)] = ()
    benchmark_task_id: str | None = None
    trial_seed: int | None = None
    evaluation_strategy: Literal["simple", "structured"] | None = None
    benchmark_variant: str | None = None

    @field_validator("initial_hypotheses")
    @classmethod
    def distinct_hypotheses(
        cls, value: tuple[HypothesisProposal, ...]
    ) -> tuple[HypothesisProposal, ...]:
        if len({item.id for item in value}) != len(value):
            raise ValueError("Initial hypotheses must have distinct IDs.")
        if len({item.description.casefold() for item in value}) != len(value):
            raise ValueError("Initial hypotheses must have distinct descriptions.")
        return value


class UsefulObservation(BaseModel, frozen=True):
    tool: str
    operation: str | None = None
    path: str | None = None
    output: str


class ActionScore(BaseModel, frozen=True):
    operation: str
    expected_progress: int
    information_gain: int
    relevance: int
    cost: int
    risk: int

    @property
    def total(self) -> int:
        return (
            self.expected_progress + self.information_gain + self.relevance - self.cost - self.risk
        )


class AttemptCounts(BaseModel, frozen=True):
    total_attempts: int
    retries_after_failure: int
    failed_attempts: int
    budget_failures: int
    remaining_steps: int


class AgentState(BaseModel):
    task: Task
    current_goal: str
    step_number: int = 0
    observations: list[Observation] = []
    attempted_actions: list[Action] = []
    known_facts: Facts = []
    unknowns: list[Unknown] = []
    hypotheses: Hypotheses = []
    active_hypothesis: HypothesisId | None = None
    failures: int = 0
    failure_history: list[StepFailure] = []
    artifacts: dict[str, Artifact] = {}
    status: RunStatus = "running"
    verification: VerificationResult | None = None
    verification_history: list[VerificationResult] = []
    step_limit: int = 20
    progress: Progress = Field(default_factory=Progress)
    recoveries: int = 0
    latest_useful_observation: UsefulObservation | None = None
    file_evidence: UsefulObservation | None = None
    recent_files: dict[str, UsefulObservation] = Field(default_factory=dict)
    failed_reads: list[str] = Field(default_factory=list)
    directory_observations: dict[str, str] = Field(default_factory=dict)
    observed_sources: dict[str, ObservedSource] = Field(default_factory=dict)
    stale_sources: tuple[str, ...] = ()
    artifact_status: ArtifactStatus | None = None
    artifact_recovery: ArtifactRecovery | None = None
    test_draft: TestDraftFeedback | None = None
    original_json_keys: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    failed_attempts: int = 0
    retries_after_failure: int = 0
    previous_attempt_failed: bool = False
    action_scores: tuple[ActionScore, ...] = ()

    @classmethod
    def start(
        cls, task: Task, step_limit: int = 20, *, track_hypotheses: bool = True
    ) -> "AgentState":
        initial = task.initial_hypotheses if track_hypotheses else ()
        active = initial[0].id if initial else None
        return cls(
            task=task,
            current_goal=task.description,
            step_limit=step_limit,
            artifact_status=ArtifactStatus(path=task.verify_artifact)
            if task.verify_artifact and task.public_contract
            else None,
            active_hypothesis=active,
            hypotheses=[
                Hypothesis(**idea.model_dump(), status="active" if idea.id == active else "pending")
                for idea in initial
            ],
            unknowns=[
                Unknown(id="task", question="What evidence will show the task is complete?"),
                *(Unknown(id=idea.id, question=idea.description) for idea in initial),
            ],
        )

    def hypothesis(self, hypothesis_id: HypothesisId) -> Hypothesis | None:
        return next((idea for idea in self.hypotheses if idea.id == hypothesis_id), None)

    def update(
        self, action: Action | None, observation: Observation, *, count_failure: bool = True
    ) -> None:
        if action is not None:
            self.attempted_actions.append(action)
        self.observations.append(observation)
        self.artifacts.update((artifact.path, artifact) for artifact in observation.artifacts)
        for artifact in observation.artifacts:
            self.observed_sources.pop(artifact.path, None)
        contract = self.task.public_contract
        if (
            observation.success
            and observation.source
            and contract
            and (observation.source.path in contract.sources)
        ):
            self.observed_sources[observation.source.path] = observation.source
            self.stale_sources = tuple(
                path for path in self.stale_sources if path != observation.source.path
            )
        source = observation.source
        if (
            observation.success
            and source
            and source.path.casefold().endswith(".json")
            and source.path not in self.artifacts
            and source.path not in self.original_json_keys
        ):
            keys = preserved_json_keys(self.task.description, source.text)
            if keys is not None:
                self.original_json_keys[source.path] = keys
        if not observation.success and count_failure:
            self.failures += 1

    def record_attempt(self, failed: bool) -> None:
        self.retries_after_failure += int(self.previous_attempt_failed)
        self.failed_attempts += int(failed)
        self.previous_attempt_failed = failed

    def counts(self) -> AttemptCounts:
        attempts = len(self.observations)
        return AttemptCounts(
            total_attempts=attempts,
            retries_after_failure=self.retries_after_failure,
            failed_attempts=self.failed_attempts,
            budget_failures=self.failures,
            remaining_steps=max(0, self.step_limit - attempts),
        )
