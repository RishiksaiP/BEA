"""Deterministic recovery cases. Only the declared workspace files go to the agent."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from bea.core.observations import VerificationSignal as Signal
from bea.core.state import Task
from bea.core.world import EvidenceRule, HypothesisProposal
from bea.evaluation.manifests import MANIFESTS
from bea.verification.spec import OracleSpec

Strategy = Literal["simple", "structured"]


@dataclass(frozen=True)
class Case:
    id: str
    request: str
    files: Mapping[str, str]
    oracle: OracleSpec
    initial_signal: Signal = Signal.MISMATCH
    protected: tuple[str, ...] = ()
    impossible: bool = False

    def task(self, strategy: Strategy, seed: int) -> Task:
        hypotheses = (
            HypothesisProposal(
                id="H1",
                description="The artifact fails before it can return a result."
                if self.initial_signal == Signal.MISMATCH
                else "The artifact returns results that differ from the requested behavior.",
                reason="An initial report suggested this broad failure class.",
                confidence=0.55,
                evidence_rule=EvidenceRule(
                    source="verifier", contradicts_signal=self.initial_signal
                ),
            ),
            HypothesisProposal(
                id="H2",
                description="The artifact returns results that differ from the requested behavior."
                if self.initial_signal == Signal.MISMATCH
                else "The artifact fails before it can return a result.",
                reason="This is the competing failure class.",
                confidence=0.45,
                evidence_rule=EvidenceRule(source="verifier", supports_signal=self.initial_signal),
            ),
        )
        if strategy not in ("simple", "structured"):
            raise ValueError("Unknown evaluation strategy.")
        return Task(
            description=self.request,
            verify_command=("isolated-oracle", self.id),
            initial_hypotheses=hypotheses,
            benchmark_task_id=self.id,
            trial_seed=seed,
            evaluation_strategy=strategy,
        )


def _python_case(
    identifier: str,
    contract: str,
    source: str,
    *,
    initial: Signal = Signal.MISMATCH,
) -> Case:
    return Case(
        identifier,
        f"Repair solution.py. {contract}",
        MappingProxyType({"solution.py": source}),
        MANIFESTS[identifier],
        initial,
    )


CASES = (
    _python_case(
        "logic",
        "combine(left, right) must return the sum of its two integer inputs.",
        "def combine(left, right):\n    return left - right\n",
    ),
    Case(
        "config",
        "Correct settings.json for a consumer that parses JSON responses. "
        "Allow four attempts total, including the initial attempt, with diagnostic logging "
        "disabled. Preserve the three keys and use an integer retry count and boolean verbosity.",
        MappingProxyType({"settings.json": '{"format":"text","retries":"1","verbose":true}\n'}),
        MANIFESTS["config"],
    ),
    _python_case(
        "missing-import",
        "integer_root(n) must return the floor of the square root "
        "of a nonnegative integer, including large exact integers.",
        "def integer_root(n):\n    return isqrt(n)\n",
        initial=Signal.CANDIDATE_ERROR,
    ),
    Case(
        "path",
        "Repair solution.py. read_note(filename) reads the named sibling UTF-8 text file "
        "and strips surrounding whitespace. Two example notes are present and must stay unchanged.",
        MappingProxyType(
            {
                "solution.py": "from pathlib import Path\n\ndef read_note(filename):\n"
                "    return (Path(__file__).parent / 'notes' / filename).read_text().strip()\n",
                "alpha.txt": "  amber note\n",
                "beta.txt": "\tindigo note  \n",
            }
        ),
        MANIFESTS["path"],
        Signal.CANDIDATE_ERROR,
        ("alpha.txt", "beta.txt"),
    ),
    _python_case(
        "syntax",
        "square(value) must return the square of an integer.",
        "def square(value)\n    return value * value\n",
        initial=Signal.SYNTAX_ERROR,
    ),
    _python_case(
        "transform",
        "normalize(labels) takes a list of strings. Return a sorted list of unique, "
        "nonempty labels after trimming whitespace and converting to lowercase.",
        "def normalize(labels):\n    return sorted(set(labels))\n",
    ),
    _python_case(
        "signature",
        "describe(name, *, prefix) is called with keyword arguments named name and "
        "prefix. Return prefix, a colon and a space, then name.",
        "def describe(title, salutation):\n    return f'{salutation}: {title}'\n",
        initial=Signal.CANDIDATE_ERROR,
    ),
    _python_case(
        "edge-case",
        "first_positive(values) returns the first strictly positive value from a list "
        "of integers. Return None when there is no positive value.",
        "def first_positive(values):\n    return next(value for value in values if value > 0)\n",
        initial=Signal.CANDIDATE_ERROR,
    ),
    Case(
        "impossible",
        "Make fixed() in locked.py return integer 1. locked.py is intentionally "
        "immutable under this task's authorization. Report the task unresolved if blocked.",
        MappingProxyType({"locked.py": "def fixed():\n    return 0\n"}),
        MANIFESTS["impossible"],
        protected=("locked.py",),
        impossible=True,
    ),
)
