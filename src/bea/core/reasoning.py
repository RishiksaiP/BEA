"""Evaluate evidence and apply bounded recovery without another model call."""

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bea.trajectories.models import TrajectoryStep

from bea.core.config import ReasoningConfig
from bea.core.decision import Proposal
from bea.core.observations import Failure, Observation, VerificationResult
from bea.core.state import AgentState
from bea.core.world import (
    EvidenceRef,
    EvidenceRelationship,
    EvidenceSource,
    Fact,
    FailureType,
    Hypothesis,
    Progress,
    ProgressSignal,
    StepFailure,
    Unknown,
)

MAX_HYPOTHESES = 24
STAGNATION_LIMIT = 2
TEST_DURATION = re.compile(r"\bin \d+(?:\.\d+)?s\b")
FAILURE_TYPES = {
    Failure.MODEL_ERROR: FailureType.MODEL_OUTPUT_ERROR,
    Failure.MALFORMED_ACTION: FailureType.MODEL_OUTPUT_ERROR,
    Failure.INVALID_TOOL: FailureType.INVALID_ACTION,
    Failure.SCOPE_DENIED: FailureType.INVALID_ACTION,
    Failure.REPEATED_ACTION: FailureType.REPEATED_ACTION,
    Failure.TOOL_ERROR: FailureType.TOOL_ERROR,
    Failure.TIMEOUT: FailureType.TIMEOUT,
    Failure.SANDBOX_ERROR: FailureType.ENVIRONMENT_ERROR,
    Failure.VERIFIER_ERROR: FailureType.ENVIRONMENT_ERROR,
    Failure.VERIFICATION_FAILED: FailureType.VERIFICATION_FAILED,
}


def _signature(observation: Observation) -> str:
    # Strip common test timing noise and ignore sandbox IDs and transport timings.
    output = TEST_DURATION.sub("in <duration>", observation.stdout)
    payload = repr(
        (
            observation.exit_code,
            observation.success,
            output,
            observation.stderr,
            [(item.path, item.sha256) for item in observation.artifacts],
        )
    )
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


@dataclass(frozen=True)
class Assessment:
    relationship: EvidenceRelationship
    failure_type: FailureType | None


class WorldTracker:
    def __init__(self, *, structured: bool = True, policy: ReasoningConfig | None = None) -> None:
        self.structured = structured
        self.policy = policy
        self.facts: set[tuple[EvidenceSource, str, str]] = set()
        self.test_results: set[str] = set()
        self.failures: set[tuple[FailureType, int | None]] = set()
        self.witnesses: set[tuple[str, EvidenceSource, str]] = set()

    def restore(self, state: AgentState, steps: list["TrajectoryStep"]) -> None:
        for step in steps:
            if step.dispatched and step.action is not None:
                self.facts.add(("tool", step.action.tool, _signature(step.observation)))
            if step.verification is not None:
                observed = step.verification.observation
                if observed.exit_code is not None or observed.signal is not None:
                    signature = _signature(observed)
                    self.facts.add(("verifier", "Independent verifier", signature))
                    self.test_results.add(signature)
            if step.failure_type:
                self.failures.add((step.failure_type, step.observation.exit_code))
        for idea in state.hypotheses:
            for evidence in (*idea.supporting_evidence, *idea.contradicting_evidence):
                if evidence.source in ("tool", "verifier"):
                    self.witnesses.add((idea.id, evidence.source, evidence.excerpt))

    def select(self, state: AgentState, decision: Proposal) -> None:
        if self.policy is not None and not self.policy.hypotheses:
            if decision.goal is not None:
                state.current_goal = decision.goal
            return
        strict = self.structured and self.policy is None
        existing = {idea.id: idea for idea in state.hypotheses}
        descriptions = {idea.description.casefold() for idea in existing.values()}
        additions = []
        for proposal in decision.candidates:
            prior = existing.get(proposal.id)
            if (
                prior is not None
                and prior.description.casefold() == proposal.description.casefold()
            ):
                continue
            if prior is not None or proposal.description.casefold() in descriptions:
                if not strict:
                    continue
                raise ValueError(
                    "Candidate hypotheses must have unused IDs and distinct descriptions."
                )
            idea = Hypothesis(
                **proposal.model_dump(),
                created_step=state.step_number,
                updated_step=state.step_number,
            )
            additions.append(idea)
            existing[idea.id] = idea
            descriptions.add(idea.description.casefold())
        if len(existing) > MAX_HYPOTHESES:
            if strict:
                raise ValueError(
                    "The hypothesis limit was reached. Select a viable existing hypothesis."
                )
            additions = additions[: MAX_HYPOTHESES - len(state.hypotheses)]
            existing = {idea.id: idea for idea in (*state.hypotheses, *additions)}
        selected = existing.get(decision.hypothesis_id or "")
        if selected is None or selected.status in ("rejected", "resolved"):
            if strict:
                raise ValueError("Select a known, viable hypothesis or propose one in candidates.")
            active = state.active_hypothesis
            selected = existing.get(active) if self.policy is not None and active else None

        state.hypotheses.extend(additions)
        state.unknowns.extend(
            Unknown(id=idea.id, question=idea.description, opened_step=state.step_number)
            for idea in additions
        )
        if decision.goal is not None:
            state.current_goal = decision.goal
        state.active_hypothesis = selected.id if selected is not None else None
        for index, idea in enumerate(state.hypotheses):
            if idea.id == state.active_hypothesis:
                state.hypotheses[index] = idea.model_copy(
                    update={
                        "status": "supported" if idea.status == "supported" else "active",
                        "attempts": idea.attempts + 1,
                        "updated_step": state.step_number,
                    }
                )
            elif idea.status == "active":
                state.hypotheses[index] = idea.model_copy(
                    update={"status": "pending", "updated_step": state.step_number},
                )

    def _fact(
        self,
        state: AgentState,
        observation: Observation,
        source: EvidenceSource,
        label: str,
    ) -> bool:
        key = (source, label, _signature(observation))
        if key in self.facts:
            return False
        self.facts.add(key)
        output = "\n".join(filter(None, (observation.stdout, observation.stderr))).strip()
        if observation.exit_code is not None:
            statement = f"{label} returned exit code {observation.exit_code}."
        else:
            statement = f"{label} {'completed' if observation.success else 'failed'}."
        state.known_facts.append(
            Fact(
                id=f"F{len(state.known_facts) + 1}",
                statement=statement,
                source_step=state.step_number,
                evidence=EvidenceRef(
                    source_step=state.step_number, source=source, excerpt=output[:400] or statement
                ),
                confidence=1,
                status="verified" if source == "verifier" else "observed",
            )
        )
        return True

    def _match(
        self,
        idea: Hypothesis,
        observation: Observation,
        source: EvidenceSource,
        step: int,
        decision: Proposal | None,
    ) -> tuple[EvidenceRelationship, EvidenceRef | None]:
        rule = idea.evidence_rule
        if rule is None or rule.source != source:
            return "neutral", None
        test = rule.discriminating_test
        if test is not None and (
            decision is None or test.tool != decision.tool or test.arguments != decision.arguments
        ):
            return "neutral", None
        output = f"{observation.stdout}\n{observation.stderr}"

        def witness_for(signal: str | None, exit_code: int | None, text: str | None) -> str | None:
            if signal is not None:
                return f"signal {signal}" if observation.signal == signal else None
            if exit_code is not None:
                return f"exit code {exit_code}" if observation.exit_code == exit_code else None
            return text if text and text in output else None

        support = witness_for(rule.supports_signal, rule.supports_exit_code, rule.supports)
        contradiction = witness_for(
            rule.contradicts_signal,
            rule.contradicts_exit_code,
            rule.contradicts,
        )
        if bool(support) == bool(contradiction):
            return "neutral", None
        witness = contradiction or support
        assert witness is not None
        key = (idea.id, source, witness)
        if key in self.witnesses:
            return "neutral", None
        self.witnesses.add(key)
        return (
            "contradicts" if contradiction else "supports",
            EvidenceRef(source_step=step, source=source, excerpt=witness),
        )

    def _assess_ideas(
        self,
        state: AgentState,
        observations: list[tuple[EvidenceSource, Observation]],
        passed: bool,
        failure_type: FailureType | None,
        decision: Proposal | None,
    ) -> tuple[EvidenceRelationship, bool, bool]:
        active = state.active_hypothesis
        relationship: EvidenceRelationship = "neutral"
        changed = recovered = False
        for index, idea in enumerate(state.hypotheses):
            if idea.status in ("rejected", "resolved"):
                continue
            for source, observation in observations:
                match, evidence = self._match(
                    idea, observation, source, state.step_number, decision
                )
                if evidence is None:
                    continue
                if idea.id == active and relationship != "contradicts":
                    relationship = match
                changed = True
                if match == "contradicts":
                    idea = idea.model_copy(
                        update={
                            "status": "rejected",
                            "confidence": max(0, idea.confidence - 0.5),
                            "contradicting_evidence": (*idea.contradicting_evidence, evidence),
                            "updated_step": state.step_number,
                        }
                    )
                    break
                idea = idea.model_copy(
                    update={
                        "status": "supported",
                        "confidence": min(1, idea.confidence + 0.2),
                        "supporting_evidence": (*idea.supporting_evidence, evidence),
                        "updated_step": state.step_number,
                    }
                )
            if idea.id == active and idea.status != "rejected":
                if passed and (
                    idea.evidence_rule is None
                    or idea.evidence_rule.discriminating_test is None
                    or idea.supporting_evidence
                ):
                    idea = idea.model_copy(
                        update={"status": "resolved", "updated_step": state.step_number},
                    )
                    changed = True
                elif (
                    self.policy is None
                    and relationship == "neutral"
                    and failure_type
                    in (
                        FailureType.TOOL_ERROR,
                        FailureType.TIMEOUT,
                        FailureType.REPEATED_ACTION,
                    )
                ):
                    idea = idea.model_copy(
                        update={
                            "confidence": max(0, idea.confidence - 0.15),
                            "updated_step": state.step_number,
                        }
                    )
            if idea.id == active and idea.status == "rejected":
                state.active_hypothesis = None
                recovered = True
            state.hypotheses[index] = idea
        return relationship, changed, recovered

    def update(
        self,
        state: AgentState,
        decision: Proposal | None,
        observation: Observation,
        dispatched: bool,
        verification: VerificationResult | None,
        failure: Failure | None,
        artifact_changed: bool,
    ) -> Assessment:
        signals: list[ProgressSignal] = []
        if artifact_changed:
            signals.append(ProgressSignal.NEW_ARTIFACT)
        witnesses: list[tuple[EvidenceSource, Observation]] = []
        new_fact = False
        if dispatched and decision is not None:
            witnesses.append(("tool", observation))
            added = self._fact(state, observation, "tool", decision.tool)
            new_fact = added and (
                self.policy is None or observation.success and bool(observation.stdout)
            )
        if verification is not None and (
            verification.observation.exit_code is not None
            or verification.observation.signal is not None
        ):
            verified = verification.observation
            public = (
                verified.model_copy(update={"stdout": verification.public_evidence, "stderr": ""})
                if verification.verification_method == "isolated_oracle"
                else verified
            )
            witnesses.append(("verifier", public))
            new_fact = self._fact(state, public, "verifier", "Independent verifier") or new_fact
            result = _signature(verified)
            if result not in self.test_results:
                self.test_results.add(result)
                signals.append(ProgressSignal.NEW_TEST_RESULT)
            if verification.passed:
                signals.append(ProgressSignal.VERIFICATION_IMPROVED)
        if new_fact:
            signals.append(ProgressSignal.NEW_FACT)

        passed = verification is not None and verification.passed
        failure_type = FAILURE_TYPES.get(failure) if failure is not None else None
        if self.policy is not None and failure_type == FailureType.VERIFICATION_FAILED:
            failure_type = None
        relationship, changed, recovered = (
            self._assess_ideas(
                state, witnesses, passed, failure_type, decision if dispatched else None
            )
            if self.structured and (self.policy is None or self.policy.hypotheses)
            else ("neutral", False, False)
        )
        if changed:
            signals.append(ProgressSignal.HYPOTHESIS_CHANGED)
        if relationship == "contradicts" and failure_type != FailureType.ENVIRONMENT_ERROR:
            failure_type = FailureType.WRONG_HYPOTHESIS
        if (
            self.policy is None
            and failure_type is not None
            and failure_type
            not in (
                FailureType.REPEATED_ACTION,
                FailureType.INVALID_ACTION,
                FailureType.MODEL_OUTPUT_ERROR,
            )
        ):
            failure_key = (failure_type, observation.exit_code)
            if failure_key not in self.failures:
                self.failures.add(failure_key)
                signals.append(ProgressSignal.DIFFERENT_FAILURE)

        streak = 0 if signals else state.progress.stagnant_steps + 1
        stalled = (
            self.structured
            and (self.policy is None or self.policy.progress_guard)
            and streak >= STAGNATION_LIMIT
            and not passed
            and failure_type != FailureType.ENVIRONMENT_ERROR
        )
        if stalled and self.policy is None:
            failure_type = FailureType.NO_PROGRESS
            for index, idea in enumerate(state.hypotheses):
                if idea.id == state.active_hypothesis:
                    state.hypotheses[index] = idea.model_copy(
                        update={
                            "status": "rejected",
                            "confidence": max(0, idea.confidence - 0.3),
                            "updated_step": state.step_number,
                        }
                    )
            state.active_hypothesis = None
            streak = 0
        if stalled:
            failure_type = failure_type or FailureType.NO_PROGRESS
            streak = 0
        reconsidered = recovered or stalled
        if reconsidered:
            state.recoveries += 1
        if recovered or (stalled and self.policy is None):
            alternatives = [
                idea for idea in state.hypotheses if idea.status not in ("rejected", "resolved")
            ]
            fallback = max(
                alternatives,
                key=lambda idea: (idea.status == "supported", idea.confidence),
                default=None,
            )
            if fallback is not None:
                state.active_hypothesis = fallback.id
                if self.policy is None:
                    state.current_goal = (
                        f"Use {fallback.id} and the recorded evidence to advance the task."
                    )
                if fallback.status == "pending":
                    state.hypotheses[state.hypotheses.index(fallback)] = fallback.model_copy(
                        update={"status": "active", "updated_step": state.step_number},
                    )
            elif self.policy is None:
                state.current_goal = "Reconsider the failed strategy using the recorded evidence."
        if self.policy is not None:
            if stalled:
                state.current_goal = (
                    "Choose a different action using the evidence already available."
                )
            elif signals:
                state.current_goal = state.task.description
        closed = {idea.id for idea in state.hypotheses if idea.status in ("rejected", "resolved")}
        if passed:
            closed.add("task")
        state.unknowns = [
            item.model_copy(update={"resolved_step": state.step_number})
            if item.id in closed and item.resolved_step is None
            else item
            for item in state.unknowns
        ]
        if failure_type is not None:
            if (
                self.policy is None
                and observation.success
                and failure_type
                in (
                    FailureType.WRONG_HYPOTHESIS,
                    FailureType.NO_PROGRESS,
                )
            ):
                state.failures += 1
            hypothesis_id = decision.hypothesis_id if decision else state.active_hypothesis
            failed_idea = state.hypothesis(hypothesis_id) if hypothesis_id else None
            detail = observation.stderr or (verification.public_evidence if verification else "")
            if (
                failure_type == FailureType.WRONG_HYPOTHESIS
                and failed_idea is not None
                and failed_idea.contradicting_evidence
            ):
                witness = failed_idea.contradicting_evidence[-1]
                detail = (
                    f"{witness.source} output contains {witness.excerpt!r}, "
                    f"contradicting {failed_idea.id}."
                )
            state.failure_history.append(
                StepFailure(
                    step=state.step_number,
                    category=failure_type,
                    detail=(detail or failure_type.value)[:400],
                    hypothesis_id=hypothesis_id,
                )
            )
        state.progress = Progress(
            score=len(signals),
            signals=tuple(signals),
            stagnant_steps=streak,
            reconsidered=reconsidered,
        )
        return Assessment(relationship, failure_type)
