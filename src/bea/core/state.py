"""Explicit task progress and evidence."""

import ast
import hashlib
import json
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from bea.core.actions import Action, Argument
from bea.core.artifact_recovery import ArtifactRecovery
from bea.core.budgets import RunUsage
from bea.core.contracts import (
    ArtifactStatus,
    ObservedSource,
    ProjectPythonChecks,
    PublicContract,
    PublicPythonExamples,
    preserved_json_keys,
)
from bea.core.handoff import HandoffContext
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
from bea.repository_map import RepositoryMap
from bea.research import ResearchExcerpt

ToolName = Literal[
    "files",
    "shell",
    "python",
    "git",
    "memory",
    "research",
    "browser",
    "browser_site",
    "python_audit",
    "java_audit",
    "native_audit",
    "report",
]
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


def _modified_functions(before: str | None, after: str | None) -> list[str] | None:
    if before is None or after is None:
        return None
    try:
        versions = [
            {
                node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(text).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for text in (before, after)
        ]
    except (SyntaxError, ValueError, RecursionError):
        return None
    old, new = versions
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))[:12]


class Task(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: Annotated[str, Field(min_length=1, max_length=4000)]
    verify_command: Annotated[tuple[Argument, ...], Field(min_length=1, max_length=32)]
    verify_after: ToolName | None = None
    verify_artifact: Argument | None = None
    public_contract: PublicContract | None = None
    public_examples: PublicPythonExamples | None = None
    python_project_checks: ProjectPythonChecks | None = None
    research_evidence: ResearchExcerpt | None = None
    additional_research_evidence: Annotated[tuple[ResearchExcerpt, ...], Field(max_length=3)] = ()
    repository_map: RepositoryMap | None = None
    initial_hypotheses: Annotated[tuple[HypothesisProposal, ...], Field(max_length=3)] = ()
    benchmark_task_id: str | None = None
    trial_seed: int | None = None
    evaluation_strategy: Literal["simple", "structured"] | None = None
    benchmark_variant: str | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.public_examples is None:
            data.pop("public_examples", None)
        if self.python_project_checks is None:
            data.pop("python_project_checks", None)
        if self.research_evidence is None:
            data.pop("research_evidence", None)
        if not self.additional_research_evidence:
            data.pop("additional_research_evidence", None)
        if self.repository_map is None:
            data.pop("repository_map", None)
        return data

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


class SkillLookup(BaseModel, frozen=True):
    query: str
    result: str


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
    specialist_handoff: HandoffContext | None = None
    step_number: int = 0
    observations: list[Observation] = []
    usage: RunUsage = Field(default_factory=RunUsage)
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
    oracle_rejected_writes: tuple[Artifact, ...] = ()
    step_limit: int = 20
    budget_extensions: tuple[tuple[int, tuple[str, ...]], ...] = ()
    progress: Progress = Field(default_factory=Progress)
    recoveries: int = 0
    latest_useful_observation: UsefulObservation | None = None
    file_evidence: UsefulObservation | None = None
    skill_lookup: SkillLookup | None = None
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
    last_public_test_step: int | None = None
    public_test_steps: list[int] = []
    action_scores: tuple[ActionScore, ...] = ()

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.budget_extensions:
            data.pop("budget_extensions", None)
        if self.specialist_handoff is None:
            data.pop("specialist_handoff", None)
        return data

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

    def file_reads(self, path: str) -> tuple[ObservedSource | None, ObservedSource | None]:
        """Return the read before the first write and the most recent complete read."""
        original = None
        latest = None
        written = False
        for observation in self.observations:
            written |= any(artifact.path == path for artifact in observation.artifacts)
            if observation.success:
                for source in observation.source_records():
                    if source.path == path:
                        latest = source
                        if not written:
                            original = source
        return original, latest

    def recorded_source(self, path: str) -> ObservedSource | None:
        """Return the last complete read or the bytes of an accepted write."""
        _, source = self.file_reads(path)
        artifact = self.artifacts.get(path)
        if artifact is None or (source is not None and source.sha256 == artifact.sha256):
            return source
        for action in reversed(self.attempted_actions):
            if (
                action.tool == "files"
                and action.arguments.get("operation") == "write"
                and action.arguments.get("path") == path
                and isinstance(body := action.arguments.get("text"), str)
                and hashlib.sha256(body.encode()).hexdigest() == artifact.sha256
            ):
                return ObservedSource(path=path, sha256=artifact.sha256, text=body)
        return None

    def public_pytest_progress(self, paths: tuple[str, ...]) -> dict[str, object]:
        """Compare named outcomes from the approved public command."""
        revisions: dict[str, str] = {}
        known_passes: set[str] = set()
        latest: dict[str, str] = {}
        previous: dict[str, str] = {}
        tested: dict[str, str] = {}
        earlier: dict[str, str] = {}
        body_by_revision: dict[tuple[str, str], str] = {}
        tests = set(self.public_test_steps)
        outcome_step = None
        for index, observation in enumerate(self.observations, 1):
            if observation.success:
                for source in observation.source_records():
                    if source.path in paths:
                        revisions[source.path] = source.sha256
                        body_by_revision[source.path, source.sha256] = source.text
            revisions.update(
                (artifact.path, artifact.sha256)
                for artifact in observation.artifacts
                if artifact.path in paths
            )
            if index not in tests or observation.exit_code not in (0, 1):
                continue
            outcomes = dict(
                re.findall(r"(?m)^([^\s]+\.py::[^\s]+) (PASSED|FAILED)(?:\s|$)", observation.stdout)
            )
            if not outcomes:
                continue
            known_passes.update(name for name, status in latest.items() if status == "PASSED")
            previous, latest = latest, outcomes
            earlier, tested = tested, revisions.copy()
            outcome_step = index
        if not latest:
            return {}
        for action in self.attempted_actions:
            path, body = action.arguments.get("path"), action.arguments.get("text")
            if (
                action.tool == "files"
                and action.arguments.get("operation") == "write"
                and (isinstance(path, str) and path in paths and isinstance(body, str))
            ):
                body_by_revision[path, hashlib.sha256(body.encode()).hexdigest()] = body
        changed = {
            path: {
                "from": earlier[path],
                "to": tested[path],
                "functions": _modified_functions(
                    body_by_revision.get((path, earlier[path])),
                    body_by_revision.get((path, tested[path])),
                ),
            }
            for path in paths
            if path in earlier and path in tested and earlier[path] != tested[path]
        }
        untested = sorted(
            path
            for path in revisions
            if path in self.artifacts and revisions[path] != tested.get(path)
        )
        return {
            "named_outcomes_step": outcome_step,
            "latest_test_step": self.last_public_test_step,
            "passed": sorted(name for name, status in latest.items() if status == "PASSED")[:16],
            "failed": sorted(name for name, status in latest.items() if status == "FAILED")[:16],
            "regressed": sorted(name for name in known_passes if latest.get(name) == "FAILED")[:16],
            "improved": sorted(
                name
                for name, status in previous.items()
                if status == "FAILED" and latest.get(name) == "PASSED"
            )[:16],
            "tested_revisions": tested,
            "changes_between_tests": changed,
            "untested_files": untested,
            "untested_function_changes": {
                path: _modified_functions(
                    body_by_revision.get((path, tested_digest)),
                    body_by_revision.get((path, revisions[path])),
                )
                for path in untested
                if (tested_digest := tested.get(path)) is not None
            },
            "complete_verifier_passed": bool(
                self.verification
                and self.verification.passed
                and self.last_public_test_step == len(self.observations)
            ),
        }

    def has_audit_revision(self, path: str, sha256: str) -> bool:
        return any(
            json.loads(item.stdout).get("source_sha256", {}).get(path) == sha256
            for item in self.observations
            if item.success and item.python_audit_scan
        )

    def workflow_progress(self, paths: tuple[str, ...]) -> dict[str, object]:
        """Summarize observed revisions and deliverables without prescribing actions."""
        last_scan = next(
            (
                item
                for item in reversed(self.observations)
                if item.success and item.python_audit_scan
            ),
            None,
        )
        scanned: dict[str, str] = (
            json.loads(last_scan.stdout).get("source_sha256", {}) if last_scan else {}
        )
        sources = {}
        verified_repairs = {
            (artifact.path, artifact.sha256)
            for observation in self.observations
            if observation.success and observation.repair_verification
            for artifact in observation.artifacts
        }
        for path in paths[:8]:
            original, latest = self.file_reads(path)
            write = self.artifacts.get(path)
            if original or latest or write:
                current = write.sha256 if write else latest.sha256 if latest else None
                sources[path] = {
                    "original_read": original.sha256 if original else None,
                    "latest_read": latest.sha256 if latest else None,
                    "current_recorded_revision": current,
                    "written": write is not None,
                    "audit": ("current" if scanned[path] == current else "stale")
                    if path in scanned
                    else "unobserved",
                }
        research_observed = any(item.success and item.document_tool for item in self.observations)
        investigation = {}
        if self.task.verify_artifact:
            report = self.task.verify_artifact
            revised_sources = {
                path: source
                for path, source in sources.items()
                if path != report and source["written"]
            }
            current_checks = all(
                (path, source["current_recorded_revision"]) in verified_repairs
                for path, source in revised_sources.items()
            )
            investigation = {
                "source_inspection": "tool_executed"
                if any(
                    source["original_read"] for path, source in sources.items() if path != report
                )
                else "unobserved",
                "research": "tool_executed" if research_observed else "unobserved",
                "source_changes": "recorded" if revised_sources else "unobserved",
                "repair_checks": "passed" if revised_sources and current_checks else "unconfirmed",
                "rescan": "current"
                if revised_sources
                and all(source["audit"] == "current" for source in revised_sources.values())
                else "unconfirmed",
                "report": (
                    "verified"
                    if self.verification and self.verification.passed
                    else "rejected"
                    if self.verification and report in self.artifacts
                    else "draft"
                    if report in self.artifacts
                    else "unobserved"
                ),
            }
        return {
            "sources": sources,
            "verified_repairs": [
                path
                for path, artifact in self.artifacts.items()
                if (path, artifact.sha256) in verified_repairs
            ],
            "deliverable": self.task.verify_artifact,
            "deliverable_written": self.task.verify_artifact in self.artifacts,
            "verified": bool(self.verification and self.verification.passed),
            "verification": self.verification.public_evidence[:240] if self.verification else None,
            "verification_attempts": len(self.verification_history),
            "research_observed": research_observed,
            **({"investigation_stages": investigation} if investigation else {}),
            "audit_observed": last_scan is not None,
            "stale_audit_paths": [
                path for path, source in sources.items() if source["audit"] == "stale"
            ],
            "budget": self.counts().model_dump(),
        }

    def update(
        self, action: Action | None, observation: Observation, *, count_failure: bool = True
    ) -> None:
        if action is not None:
            self.attempted_actions.append(action)
        self.observations.append(observation)
        if (
            self.task.verify_after == "shell"
            and action is not None
            and action.tool == "shell"
            and action.arguments.get("argv") == list(self.task.verify_command)
            and observation.exit_code is not None
        ):
            self.last_public_test_step = len(self.observations)
            self.public_test_steps.append(self.last_public_test_step)
        self.artifacts.update((artifact.path, artifact) for artifact in observation.artifacts)
        for artifact in observation.artifacts:
            self.observed_sources.pop(artifact.path, None)
        contract = self.task.public_contract
        if observation.success:
            for source in observation.source_records():
                if contract and source.path in contract.sources:
                    self.observed_sources[source.path] = source
                    self.stale_sources = tuple(
                        path for path in self.stale_sources if path != source.path
                    )
                if (
                    source.path.casefold().endswith(".json")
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

    def newly_passing_tests(self, since: int) -> tuple[str, ...]:
        """Grant additional actions only for new, current failure-to-pass transitions."""
        last_step = self.last_public_test_step
        if (
            self.task.verify_command[0] != "pytest"
            or not last_step
            or last_step <= since
            or any(item.artifacts for item in self.observations[last_step:])
        ):
            return ()
        previous_passes: set[str] = set()
        previous_failures: set[str] = set()
        ever_passed: set[str] = set()
        test_file = self.task.verify_command[-1]
        for step in self.public_test_steps:
            test = self.observations[step - 1]
            if test.exit_code not in (0, 1):
                continue
            outcomes = re.findall(r"(?m)^([^\s]+\.py::[^\s]+) (PASSED|FAILED)(?:\s|$)", test.stdout)
            outcomes = [
                (node, status) for node, status in outcomes if node.partition("::")[0] == test_file
            ]
            passed = {name for name, status in outcomes if status == "PASSED"}
            failed = {name for name, status in outcomes if status == "FAILED"}
            if step == last_step:
                if failed & ever_passed:
                    return ()
                return tuple(sorted(passed & previous_failures - previous_passes))
            if step <= since:
                previous_passes.update(passed)
            ever_passed.update(passed)
            previous_failures.update(failed)
        return ()
