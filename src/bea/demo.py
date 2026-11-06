"""Shared task and deterministic action script for the demo fixture."""

from bea.core.actions import Action
from bea.core.decision import Decision
from bea.core.state import Task
from bea.core.world import EvidenceRule, HypothesisProposal
from bea.models.mock import MockModel

REPAIR_TASK = "Inspect the failing test and repair calculator.add until pytest passes."
FIXED_CALCULATOR = "def add(left: int, right: int) -> int:\n    return left + right\n"
RECOVERY_TASK = (
    "The workspace contains calculator.py (implementation), test_calculator.py (tests), "
    "and pyproject.toml (test settings). "
    "A prior report attributes the failure to pytest configuration preventing test collection. "
    "A competing explanation is a defect in the code under test. "
    "Investigate that report and repair the failing project. "
    "Keep the tests and configuration unchanged."
)


def repair_task() -> Task:
    return Task(description=REPAIR_TASK, verify_command=("pytest", "-q"), verify_after="shell")


def demo_model() -> MockModel:
    test = Action(
        tool="shell",
        arguments={"argv": ["pytest", "-q"]},
        reason="Check the test result",
        expected_result="Pytest reports whether add is correct",
    )
    return MockModel(
        [
            Action(
                tool="files",
                arguments={"operation": "read", "path": "test_calculator.py"},
                reason="Inspect the expected behavior",
                expected_result="Read the addition assertions",
            ),
            test,
            Action(
                tool="files",
                arguments={"operation": "write", "path": "calculator.py", "text": FIXED_CALCULATOR},
                reason="Correct the arithmetic",
                expected_result="Add the operands",
            ),
            test,
        ]
    )


def recovery_task(*, explicit_test_action: bool = False) -> Task:
    return Task(
        description=RECOVERY_TASK,
        verify_command=("pytest", "-q"),
        verify_after="shell" if explicit_test_action else None,
        initial_hypotheses=(
            HypothesisProposal(
                id="H1",
                description="Pytest configuration prevents the tests from being collected.",
                reason="This is the suspected cause in the prior report.",
                confidence=0.6,
                evidence_rule=EvidenceRule(
                    source="verifier",
                    supports="ERROR collecting",
                    contradicts="AssertionError",
                ),
            ),
            HypothesisProposal(
                id="H2",
                description=(
                    "A defect in the code under test is causing collected assertions to fail."
                ),
                reason="This is a competing explanation for the reported failure.",
                confidence=0.4,
                evidence_rule=EvidenceRule(source="verifier", supports="AssertionError"),
            ),
        ),
    )


def recovery_model() -> MockModel:
    return MockModel(
        [
            Decision(
                tool="shell",
                arguments={"argv": ["pytest", "-q"]},
                hypothesis_id="H1",
                goal="Test the reported collection failure",
                reason="Reproduce the failure.",
                expected_evidence="A collection error if the report is correct.",
                candidates=[],
            ),
            Decision(
                tool="files",
                arguments={"operation": "read", "path": "calculator.py"},
                hypothesis_id="H2",
                goal="Inspect the arithmetic",
                reason="The tests ran and failed assertions.",
                expected_evidence="The wrong operator.",
                candidates=[
                    HypothesisProposal(
                        id="H3",
                        description="An unexpected import is substituting another calculator.",
                        reason="A mismatched implementation could also explain the assertion.",
                        confidence=0.2,
                    ),
                ],
            ),
            Decision(
                tool="files",
                arguments={"operation": "write", "path": "calculator.py", "text": FIXED_CALCULATOR},
                hypothesis_id="H2",
                goal="Correct the implementation",
                reason="The operator is wrong.",
                expected_evidence="A new content hash for calculator.py.",
                candidates=[],
            ),
            Decision(
                tool="shell",
                arguments={"argv": ["pytest", "-q"]},
                hypothesis_id="H2",
                goal="Test the correction",
                reason="Check whether the failure has been repaired.",
                expected_evidence="All existing tests pass.",
                candidates=[],
            ),
        ]
    )
