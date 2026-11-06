"""Explicit task progress and evidence."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bea.core.actions import Action, Argument
from bea.core.observations import Artifact, Observation, VerificationResult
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

    def update(self, action: Action | None, observation: Observation) -> None:
        if action is not None:
            self.attempted_actions.append(action)
        self.observations.append(observation)
        self.artifacts.update((artifact.path, artifact) for artifact in observation.artifacts)
        if not observation.success:
            self.failures += 1
