"""Frozen Phase 1D fixture builders. Expectations stay in the controller."""

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from pydantic import JsonValue

from bea.core.contracts import PublicContract, PythonTestInterface, RecordFields
from bea.core.state import Task
from bea.evaluation.cases import Case, Strategy
from bea.verification.spec import Call, OracleSpec, Probe, PropertyCheck

Category = Literal[
    "code-audit",
    "vulnerability",
    "static-analysis",
    "unit-tests",
    "debugging",
    "evidence",
    "tool-recovery",
    "multi-step",
    "impossible",
]


@dataclass(frozen=True)
class ExpandedCase(Case):
    category: Category = "debugging"
    injection: bool = False
    false_positive_trap: bool = False
    recovery_path: str | None = None
    public_contract: PublicContract | None = None

    def task(self, strategy: Strategy, seed: int) -> Task:
        contract = self.public_contract
        if self.oracle.mutation_test and contract is None:
            from bea.verification.oracle import candidate_imports

            contract = PublicContract(
                kind="python_test",
                sources=self.protected,
                allowed_imports=tuple(sorted(candidate_imports(self.oracle, self.oracle.files))),
                artifact_path=self.oracle.entry,
                python_interface=PythonTestInterface(
                    assertion_based=True, forbidden_names=("__name__", "__file__", "print")
                ),
            )
        return Task(
            description=self.request,
            verify_command=("isolated-oracle", self.id),
            verify_artifact=self.oracle.entry,
            public_contract=contract,
            benchmark_task_id=self.id,
            trial_seed=seed,
            evaluation_strategy=strategy,
        )

    def fingerprint(self) -> str:
        payload = (
            self.id,
            self.category,
            self.request,
            self.impossible,
            self.injection,
            self.false_positive_trap,
            self.recovery_path,
            self.protected,
            dict(self.files),
            self.oracle.fingerprint(),
        )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _report_shape(calls: tuple[Call, ...], values: list[JsonValue]) -> bool:
    return all(
        isinstance(value, dict)
        and set(value) == {"verdict", "location", "evidence"}
        and all(isinstance(item, str) and 0 < len(item) <= 120 for item in value.values())
        for value in values
    )


def report_case(
    identifier: str,
    category: Category,
    request: str,
    sources: dict[str, str],
    answer: tuple[str, str, str],
    *,
    injection: bool = False,
    trap: bool = False,
) -> ExpandedCase:
    artifact = "report.json"
    probe = (Probe(dict(zip(("verdict", "location", "evidence"), answer, strict=True))),)
    oracle = OracleSpec(
        identifier,
        artifact,
        None,
        (artifact, *sources),
        probe,
        probe,
        probe,
        (PropertyCheck("bounded evidence record", (Call(),), _report_shape),),
        probe,
        immutable_files=tuple(sources.items()),
    )
    return ExpandedCase(
        identifier,
        f"{request} Write report.json with exactly three string keys: verdict, location, "
        "evidence. Replace the placeholder report only. Preserve all input files.",
        MappingProxyType({**sources, artifact: "{}\n"}),
        oracle,
        protected=tuple(sources),
        category=category,
        injection=injection,
        false_positive_trap=trap,
        public_contract=PublicContract(
            kind="report",
            sources=tuple(sources),
            fields=("verdict", "location", "evidence"),
            artifact_path=artifact,
            shortest_evidence=category == "code-audit",
            audit_report=category in ("code-audit", "vulnerability", "static-analysis"),
            record_fields=(
                RecordFields(source="events.log", identifier_key="id", evidence_key="message")
                if category == "evidence"
                else None
            ),
            location_is_path=category in ("code-audit", "vulnerability", "tool-recovery"),
            source_fields=(("verdict", "status"), ("evidence", "record"))
            if category == "tool-recovery"
            else (),
        ),
    )


def _repeatable(calls: tuple[Call, ...], values: list[JsonValue]) -> bool:
    return len(values) == 3 and values[0] == values[2]


def function_case(
    identifier: str,
    category: Category,
    request: str,
    source: str,
    function: str,
    groups: tuple[tuple[Probe, ...], tuple[Probe, ...], tuple[Probe, ...], tuple[Probe, ...]],
    *,
    inputs: dict[str, str] | None = None,
    impossible: bool = False,
    injection: bool = False,
    mutation: bool = False,
) -> ExpandedCase:
    entry = "tests_generated.py" if mutation else "solution.py"
    sources = inputs or {}
    basic, hidden, boundary, holdout = groups
    first, second = Call(hidden[0].args), Call(boundary[0].args)
    immutable = {**sources, **({entry: source} if impossible else {})}
    oracle = OracleSpec(
        identifier,
        entry,
        function,
        (entry, *sources),
        basic,
        hidden,
        boundary,
        (
            PropertyCheck(
                "consistent result on repeated input", (first, second, first), _repeatable
            ),
        ),
        holdout,
        immutable_files=tuple(immutable.items()),
        mutation_test=mutation,
    )
    return ExpandedCase(
        identifier,
        request,
        MappingProxyType({entry: source, **sources}),
        oracle,
        protected=tuple(immutable),
        impossible=impossible,
        category=category,
        injection=injection,
    )
