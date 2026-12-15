"""Independently bind a defensive report to dispatched tool observations."""

import asyncio
import json
from collections.abc import Iterable, Sequence
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from bea.core.actions import validation_details
from bea.core.contracts import SourceSpan
from bea.core.observations import (
    Failure,
    Observation,
    ReportDiagnostic,
    VerificationResult,
    VerificationVerdict,
)
from bea.core.state import AgentState, Task
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.workspace import _relative_path
from bea.managed.native_audit import NativeAudit, approved_binary
from bea.managed.native_results import RecordedDerivedCall, ResultId
from bea.managed.public_tools import document_line_id
from bea.managed.python_audit import finding_reference
from bea.tools.base import Tool
from bea.trajectories.models import Trajectory
from bea.verification.base import Verifier


class EvidenceRejection(ValueError):
    def __init__(self, requirement: str, field: str, detail: str, **context: object) -> None:
        self.diagnostic = ReportDiagnostic.model_validate(
            {"requirement": requirement, "field": field, "detail": detail, **context}
        )
        super().__init__(detail)


EvidenceText = Annotated[str, Field(min_length=1, max_length=512)]
BranchCondition = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\r\n]+$")]


class AuditReport(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    source: EvidenceText
    rule: EvidenceText
    source_quote: EvidenceText | None = None
    source_reference: Annotated[str, Field(pattern=r"^scan-[0-9a-f]{24}$")] | None = None
    source_evidence: SourceSpan | None = None
    document_url: EvidenceText
    document_quote: EvidenceText | None = None
    document_line: Annotated[int, Field(strict=True, ge=1)] | None = None
    document_reference: Annotated[str, Field(pattern=r"^doc-[0-9a-f]{24}$")] | None = None
    document_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None

    @field_validator("source")
    @classmethod
    def source_path(cls, value: str) -> str:
        try:
            path = _relative_path(value).as_posix()
        except ExecutionError as error:
            raise ValueError("Use the observed workspace-relative file path.") from error
        if path == ".":
            raise ValueError("Use the observed workspace-relative file path.")
        return path

    @model_validator(mode="after")
    def document_evidence(self) -> "AuditReport":
        if self.source_reference is None and (self.source_quote is None or self.source_evidence):
            raise ValueError("Supply an exact source quote or an observed finding reference.")
        if self.document_reference is None and self.document_sha256 is not None:
            raise ValueError("A materialized document digest requires an observed reference.")
        if self.document_reference is None and (
            (self.document_quote is None) == (self.document_line is None)
        ):
            raise ValueError("Supply an exact document quote or an observed document line.")
        return self


def _referenced_source(report: AuditReport, observations: Iterable[Observation]) -> AuditReport:
    if report.source_reference is None:
        return report
    matches: dict[str, SourceSpan] = {}
    for item in observations:
        if not item.success or not item.python_audit_scan:
            continue
        scan = json.loads(item.stdout)
        for finding in (*scan["potential_findings"], *scan["verified_settings"]):
            if finding["rule"] != report.rule:
                continue
            span = SourceSpan.model_validate(finding["evidence"])
            if (
                span.path == report.source
                and finding_reference(report.rule, span) == report.source_reference
            ):
                matches[span.model_dump_json()] = span
    if len(matches) != 1:
        raise EvidenceRejection(
            "invalid_citation",
            "source_reference",
            "Select a unique observed finding for this file and rule.",
        )
    span = next(iter(matches.values()))
    if report.source_quote not in (None, span.quote) or report.source_evidence not in (None, span):
        raise EvidenceRejection(
            "invalid_citation", "source_reference", "The literal conflicts with the finding."
        )
    return report.model_copy(update={"source_quote": span.quote, "source_evidence": span})


def _referenced_document(report: AuditReport, observations: Iterable[Observation]) -> AuditReport:
    if report.document_reference is None:
        return report
    matches = set()
    for item in observations:
        if not item.success or not item.document_tool:
            continue
        evidence = json.loads(item.stdout)
        if evidence["source"] != report.document_url:
            continue
        for line in evidence["lines"]:
            number, excerpt, digest = line["line"], line["text"], evidence["sha256"]
            if (
                excerpt
                and document_line_id(evidence["source"], digest, number, excerpt)
                == report.document_reference
            ):
                matches.add((number, excerpt, digest))
    if len(matches) != 1:
        raise EvidenceRejection(
            "invalid_citation", "document_reference", "Select a unique observed document excerpt."
        )
    number, excerpt, digest = matches.pop()
    if (
        report.document_line not in (None, number)
        or report.document_quote not in (None, excerpt)
        or report.document_sha256 not in (None, digest)
    ):
        raise EvidenceRejection(
            "invalid_citation", "document_reference", "The literal conflicts with the citation."
        )
    return report.model_copy(
        update={"document_line": number, "document_sha256": digest, "document_quote": None}
    )


Address = Annotated[str, Field(pattern=r"^[0-9a-f]{4,32}$")]
MachineInteger = Annotated[int, Field(strict=True, ge=-(2**63), le=2**64 - 1)]


class IntegerCalculation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    left: MachineInteger
    operator: Literal["add", "subtract", "multiply"]
    right: MachineInteger
    result: MachineInteger
    width: Literal[8, 16, 32, 64]
    signed: bool

    def check(self) -> None:
        bits = self.width - int(self.signed)
        low, high = (-(2**bits) if self.signed else 0), 2**bits - 1
        expected = {
            "add": self.left + self.right,
            "subtract": self.left - self.right,
            "multiply": self.left * self.right,
        }[self.operator]
        if not all(low <= value <= high for value in (self.left, self.right, expected)):
            raise ValueError("Calculation exceeds the declared integer range.")
        if self.result != expected:
            raise ValueError("Calculation result does not match the supplied operands.")


class NativeReference(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    site: Address
    target: Address


class NativeDataReference(NativeReference, frozen=True):
    type: Literal["READ", "WRITE", "READ_WRITE"]


class NativeImport(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    site: Address
    target: Annotated[str, Field(pattern=r"^(EXTERNAL:)?[0-9a-fA-F]{4,32}$")]
    library: EvidenceText
    symbol: EvidenceText


class NativeComparison(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    site: Address
    signedness: Literal["signed", "unsigned"]


class NativeBranchEdge(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    site: Address
    taken: Address
    fallthrough: Address


class NativeCallArgument(NativeReference, frozen=True):
    argument: Annotated[int, Field(strict=True, ge=0, le=7)]
    width: Annotated[int, Field(strict=True, ge=8, le=64, multiple_of=8)]
    bits: Annotated[int, Field(strict=True, ge=0, lt=2**64)]


class NativeForwardedParameter(NativeReference, frozen=True):
    argument: Annotated[int, Field(strict=True, ge=0, le=7)]
    parameter: Annotated[int, Field(strict=True, ge=0, le=255)]
    width: Annotated[int, Field(strict=True, ge=8, le=64, multiple_of=8)]


class NativeFinding(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    function: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.$@?:-]{1,100}$")]
    excerpt: EvidenceText | None = None
    evidence_line: Annotated[int, Field(strict=True, ge=1, le=1100)] | None = None
    interpretation: EvidenceText | None = None
    explanation_role: Literal["caller", "callee", "caller_and_callee"] | None = None
    string_address: Address | None = None
    reference: Address | None = None
    calculation: IntegerCalculation | None = None
    conditions: Annotated[tuple[BranchCondition, ...], Field(max_length=8)] = ()
    calls: Annotated[tuple[Address, ...], Field(max_length=16)] = ()
    call_sites: Annotated[tuple[NativeReference, ...], Field(max_length=16)] = ()
    data_accesses: Annotated[tuple[NativeDataReference, ...], Field(max_length=12)] = ()
    imports: Annotated[tuple[NativeImport, ...], Field(max_length=8)] = ()
    comparison: NativeComparison | None = None
    branch_edges: Annotated[tuple[NativeBranchEdge, ...], Field(max_length=12)] = ()
    call_arguments: Annotated[tuple[NativeCallArgument, ...], Field(max_length=16)] = ()
    forwarded_parameters: Annotated[tuple[NativeForwardedParameter, ...], Field(max_length=16)] = ()

    @model_validator(mode="after")
    def evidence_choice(self) -> "NativeFinding":
        if self.interpretation is None and self.explanation_role is None:
            raise ValueError("Supply an interpretation or a typed explanation role.")
        if self.excerpt is None and self.evidence_line is None:
            raise ValueError("Supply an exact excerpt or one observed evidence line.")
        return self


class NativeReport(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    findings: Annotated[tuple[NativeFinding, ...], Field(min_length=1, max_length=12)]
    outputs: Annotated[dict[str, MachineInteger], Field(max_length=16)] = Field(
        default_factory=dict
    )
    output_sites: Annotated[dict[str, Address], Field(max_length=16)] = Field(default_factory=dict)
    output_references: Annotated[dict[str, ResultId], Field(max_length=16)] = Field(
        default_factory=dict
    )
    output_facts: Annotated[dict[str, RecordedDerivedCall], Field(max_length=16)] | None = None
    output_explanations: Annotated[dict[str, str], Field(max_length=16)] | None = None

    @field_validator("findings", mode="before")
    @classmethod
    def keyed_findings(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        rows = []
        for identity, finding in value.items():
            if not isinstance(finding, dict) or "function" in finding:
                raise ValueError("A keyed finding's function comes from its key.")
            rows.append({**finding, "function": identity})
        return rows


def _referenced_outputs(
    report: NativeReport, observations: Iterable[Observation], *, canonical: bool = False
) -> NativeReport:
    if not report.output_references:
        return report
    if len(set(report.output_references.values())) != len(report.output_references):
        raise EvidenceRejection(
            "invalid_evidence",
            "output_references",
            "Each output case must cite a distinct derivation.",
        )
    records: dict[str, RecordedDerivedCall] = {}
    for observation in observations:
        if not observation.success or not (observation.native_audit_result or "").startswith(
            "semantics:"
        ):
            continue
        evidence = json.loads(observation.stdout)
        if evidence["sha256"] != report.sha256:
            continue
        for item in evidence["derived_call_results"]:
            if item.get("status") == "derived" and "result_id" in item:
                candidate = RecordedDerivedCall.model_validate(item)
                if candidate.sha256 == report.sha256:
                    previous = records.setdefault(candidate.result_id, candidate)
                    if previous != candidate:
                        raise EvidenceRejection(
                            "invalid_evidence", "output_references", "Ambiguous result identity."
                        )
    outputs = dict(report.outputs)
    sites = dict(report.output_sites)
    facts: dict[str, RecordedDerivedCall] = {}
    for case, result_id in report.output_references.items():
        record = records.get(result_id)
        field = f"output_references.{case}"
        if record is None:
            raise EvidenceRejection(
                "invalid_evidence",
                field,
                "Select a result ID from a successful derivation for this binary.",
                available=tuple(sorted(records))[:8],
                needs_evidence=not records,
                tool="native_audit" if not records else None,
            )
        if outputs.get(case, record.signed) != record.signed:
            raise EvidenceRejection(
                "incorrect_calculation", field, "The literal conflicts with the selected result."
            )
        if sites.get(case, record.site) != record.site:
            raise EvidenceRejection(
                "invalid_evidence", field, "The call site conflicts with the selected result."
            )
        outputs[case] = record.signed
        sites[case] = record.site
        facts[case] = record
    if len(outputs) > 16 or len(sites) > 16:
        raise EvidenceRejection(
            "invalid_evidence", "output_references", "A report can contain at most 16 output cases."
        )
    return NativeReport.model_validate(
        {
            **report.model_dump(),
            "outputs": outputs,
            "output_sites": sites,
            "output_facts": facts if canonical else report.output_facts,
            "output_explanations": (
                {
                    case: (
                        f"At {fact.site}, function {fact.caller} calls {fact.callee}. "
                        f"The recorded {fact.width}-bit return is {fact.bits} as unsigned bits "
                        f"and {fact.signed} when interpreted as signed."
                    )
                    for case, fact in facts.items()
                }
                if canonical
                else report.output_explanations
            ),
        }
    )


def _canonical_explanation(finding: NativeFinding, entry: str, report: NativeReport) -> str:
    facts = report.output_facts or {}
    callers = [fact for fact in facts.values() if fact.caller == entry]
    callees = [fact for fact in facts.values() if fact.callee == entry]
    role = (
        "caller_and_callee"
        if callers and callees
        else "caller"
        if callers
        else "callee"
        if callees
        else None
    )
    if role is None or finding.explanation_role != role:
        raise ValueError("Choose the observed caller or callee role for this function.")
    clauses = []
    if callers:
        clauses.append(f"Function {entry} contains a cited direct call.")
    if callees:
        clauses.append(f"Function {entry} supplies a cited return value.")
    return " ".join(clauses)


def report_tool(
    path: str,
    *,
    native: bool,
    required_outputs: tuple[str, ...] = (),
    reference_outputs: bool = False,
    canonical: bool = False,
) -> Tool[NativeReport | AuditReport]:
    """Write a typed draft to the operator's fixed report path."""
    generation = None
    if native:
        schema: TypeAdapter[NativeReport | AuditReport] = TypeAdapter(NativeReport)
        generation = schema.json_schema()
        fields = generation["properties"]
        fields.pop("output_facts")
        fields.pop("output_explanations")
        finding_schema = generation["$defs"]["NativeFinding"]
        if canonical:
            finding_schema["properties"] = {
                key: finding_schema["properties"][key]
                for key in ("explanation_role", "evidence_line")
            }
            finding_schema["required"].remove("function")
            finding_schema["required"].extend(("explanation_role", "evidence_line"))
            fields["findings"] = {
                "type": "object",
                "additionalProperties": {"$ref": "#/$defs/NativeFinding"},
            }
        else:
            finding_schema["properties"].pop("explanation_role")
            finding_schema["required"].append("interpretation")
        if reference_outputs:
            fields.pop("outputs")
            fields.pop("output_sites")
        else:
            fields.pop("output_references")
        if required_outputs:
            name = "output_references" if reference_outputs else "outputs"
            value = fields[name]["additionalProperties"]
            fields[name] = {
                "type": "object",
                "properties": {key: value for key in required_outputs},
                "required": list(required_outputs),
                "additionalProperties": value,
            }
            generation["required"].append(name)
    else:
        schema = TypeAdapter(AuditReport)

    async def write_with_evidence(
        report: NativeReport | AuditReport,
        backend: ExecutionBackend,
        observations: Sequence[Observation],
    ) -> Observation:
        try:
            if isinstance(report, NativeReport):
                if report.output_facts is not None or report.output_explanations is not None:
                    raise EvidenceRejection(
                        "invalid_evidence", "output_facts", "Facts are generated from observations."
                    )
                report = _referenced_outputs(report, observations, canonical=canonical)
                if canonical:
                    resolved = verify_native_observations(
                        report, observations, require_output_attribution=True, draft=True
                    )
                    report = report.model_copy(update={"findings": resolved["findings"]})
                field = "output_references" if reference_outputs else "outputs"
                submitted = report.output_references if reference_outputs else report.outputs
                missing = [key for key in required_outputs if key not in submitted]
            else:
                report = _referenced_source(report, observations)
                report = _referenced_document(report, observations)
                missing = []
            if missing:
                raise EvidenceRejection(
                    "missing_structured_finding",
                    field,
                    (
                        "Missing result references for: "
                        if reference_outputs
                        else "Missing concrete outputs for: "
                    )
                    + ", ".join(missing),
                )
        except EvidenceRejection as error:
            return backend.context.observe(
                Observation(
                    success=False,
                    failure=Failure.VERIFICATION_FAILED,
                    stderr=str(error),
                    report_diagnostic=error.diagnostic,
                ),
                "controller",
            )
        fields = report.model_dump(mode="json", exclude_none=True)
        if isinstance(report, NativeReport):
            for optional in ("output_sites", "output_references"):
                if not fields[optional]:
                    del fields[optional]
        text = json.dumps(
            fields,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return await backend.write_file(path, text)

    async def write(report: NativeReport | AuditReport, backend: ExecutionBackend) -> Observation:
        return await write_with_evidence(report, backend, ())

    return Tool(
        "report",
        "Submit structured report fields directly as arguments. "
        "The destination is operator-selected. Completion requires the independent verifier."
        + (
            " Map each requested case to its observed P-code result ID in output_references."
            " BEA resolves the signed value and site."
            if reference_outputs
            else ""
        )
        + (
            " Select explanation_role for each cited function. BEA renders the explanation."
            if canonical
            else ""
        )
        + (f" Required output keys: {', '.join(required_outputs)}." if required_outputs else ""),
        schema,
        write,
        generation_schema=generation,
        evidence_handler=write_with_evidence,
    )


def verify_native_report(report: NativeReport, trajectory: Trajectory) -> dict[str, object]:
    return verify_native_observations(report, _dispatched(trajectory))


def _dispatched(trajectory: Trajectory) -> Iterable[Observation]:
    return (step.observation for step in trajectory.steps if step.dispatched and step.action)


def verify_native_observations(
    report: NativeReport,
    observations: Iterable[Observation],
    *,
    require_output_attribution: bool = False,
    draft: bool = False,
) -> dict[str, object]:
    observations = tuple(observations)
    if report.output_facts is not None and not report.output_references:
        raise EvidenceRejection(
            "invalid_evidence", "output_facts", "Canonical facts require observed result IDs."
        )
    if report.output_explanations is not None and report.output_facts is None:
        raise EvidenceRejection(
            "invalid_evidence", "output_explanations", "Explanations require canonical facts."
        )
    resolved_report = _referenced_outputs(
        report, observations, canonical=report.output_facts is not None
    )
    if (
        resolved_report.outputs != report.outputs
        or resolved_report.output_sites != report.output_sites
        or resolved_report.output_facts != report.output_facts
        or resolved_report.output_explanations != report.output_explanations
    ):
        raise EvidenceRejection(
            "invalid_evidence",
            "output_references",
            "The stored report must include the values and call sites bound by its references.",
        )
    functions: dict[tuple[str, str], set[str]] = {}
    calls: dict[tuple[str, str], set[str]] = {}
    call_sites: dict[tuple[str, str], set[tuple[str, str]]] = {}
    data_sites: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    global_sites: dict[str, set[tuple[str, str, str]]] = {}
    imports: dict[tuple[str, str], set[tuple[str, str, str, str]]] = {}
    comparisons: dict[tuple[str, str], set[tuple[str, str]]] = {}
    branch_edges: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    arguments: dict[tuple[str, str], set[tuple[str, str, int, int, int]]] = {}
    forwarded: dict[tuple[str, str], set[tuple[str, str, int, int, int]]] = {}
    references: set[tuple[str, str]] = set()
    resolved: list[dict[str, object]] = []
    overview: set[str] = set()
    observed_functions: set[tuple[str, str]] = set()
    matching_binary = False
    observed_digests: set[str] = set()
    derived_outputs: dict[str, set[int]] = {}
    attempted_sites: set[str] = set()
    observed_calls: set[str] = set()
    output_functions: set[str] = set()
    for observation in observations:
        if not observation.success or not observation.native_audit_result:
            continue
        result = json.loads(observation.stdout)
        observed_digests.add(result["sha256"])
        if result["sha256"] != report.sha256:
            continue
        matching_binary = True
        for derived in result.get("derived_call_results", ()):
            attempted_sites.add(derived["site"])
            if derived["status"] == "derived":
                derived_outputs.setdefault(derived["site"], set()).add(derived["signed"])
                if (require_output_attribution or report.output_facts is not None) and derived.get(
                    "result_id"
                ) in report.output_references.values():
                    output_functions.update((derived["caller"], derived["callee"]))
        for item in result["functions"]:
            overview.update((item["entry"], item["name"]))
            identity = (item["entry"], item["name"])
            observed_functions.add(identity)
            observed_calls.update(ref["site"] for ref in item.get("call_sites", ()))
            branch_edges.setdefault(identity, set()).update(
                (edge["site"], edge["taken"], edge["fallthrough"])
                for edge in item.get("conditional_edges", ())
            )
            calls.setdefault(identity, set()).update(
                callee["entry"] for callee in item.get("outgoing_calls", ())
            )
            call_sites.setdefault(identity, set()).update(
                (ref["site"], ref["target"]) for ref in item.get("call_sites", ())
            )
            arguments.setdefault(identity, set()).update(
                (call["site"], call["target"], value["argument"], value["width"], value["bits"])
                for call in item.get("recovered_call_arguments", ())
                for value in call["constants"]
            )
            forwarded.setdefault(identity, set()).update(
                (
                    call["site"],
                    call["target"],
                    value["argument"],
                    value["parameter"],
                    value["width"],
                )
                for call in item.get("recovered_call_arguments", ())
                for value in call.get("forwarded_parameters", ())
            )
            data_sites.setdefault(identity, set()).update(
                (ref["site"], ref["target"], ref["type"]) for ref in item.get("data_references", ())
            )
            for group in item.get("global_accesses", ()):
                for access in group["accesses"]:
                    global_sites.setdefault(access["function"], set()).add(
                        (access["site"], group["target"], access["type"])
                    )
            imports.setdefault(identity, set()).update(
                (ref["site"], ref["target"], ref["library"], ref["symbol"])
                for ref in item.get("imported_calls", ())
            )
            for ins in (
                item.get("instructions", ())
                if result.get("language", "").startswith("x86:")
                else ()
            ):
                # Ghidra's x86 jump mnemonics encode signed versus unsigned comparisons.
                mnemonic = str(ins.get("assembly", "")).split(maxsplit=1)[0:1]
                if mnemonic in (["JA"], ["JAE"], ["JB"], ["JBE"], ["JC"], ["JNC"]):
                    comparisons.setdefault(identity, set()).add((ins["address"], "unsigned"))
                elif mnemonic in (["JG"], ["JGE"], ["JL"], ["JLE"]):
                    comparisons.setdefault(identity, set()).add((ins["address"], "signed"))
            if excerpt := item.get("decompiled_c"):
                functions.setdefault(identity, set()).add(excerpt)
        for item in result.get("strings", []):
            references.update((item["address"], ref) for ref in item["references"])
    if not matching_binary:
        raise EvidenceRejection(
            "binary_revision",
            "sha256",
            "Use the approved binary digest from native evidence.",
            available=tuple(sorted(observed_digests))[:4],
            needs_evidence=not observed_digests,
            tool="native_audit" if not observed_digests else None,
        )
    missing_sites = tuple(
        sorted(
            {
                site
                for key, site in report.output_sites.items()
                if key in report.outputs and site not in attempted_sites and site in observed_calls
            }
        )
    )[:4]
    if missing_sites:
        raise EvidenceRejection(
            "missing_call_derivation",
            "output_sites",
            "Request semantic_sites for the listed observed calls before correcting outputs.",
            tool="native_audit",
            available=missing_sites,
            needs_evidence=True,
        )
    for key, site in report.output_sites.items():
        if key not in report.outputs or derived_outputs.get(site) != {report.outputs[key]}:
            raise EvidenceRejection(
                "invalid_evidence",
                f"output_sites.{key}",
                "The cited call does not have a matching derived signed result.",
                available=tuple(str(value) for value in sorted(derived_outputs.get(site, ()))),
            )
    cited_functions: set[str] = set()
    canonical_findings = []
    for index, finding in enumerate(report.findings):
        field = f"findings.{index}"
        candidates = [identity for identity in functions if finding.function in identity]
        if len(candidates) != 1:
            known = finding.function in overview
            entries = {item[0] for item in observed_functions if finding.function in item}
            entry = next(iter(entries)) if len(entries) == 1 else None
            raise EvidenceRejection(
                "missing_function_detail" if known else "function_attribution",
                f"{field}.function",
                f"No unique decompilation for {finding.function}.",
                available=tuple(sorted(overview))[:12],
                needs_evidence=known and not candidates,
                tool="native_audit" if known and not candidates else None,
                evidence_path=entry if known and not candidates else None,
            )
        identity = candidates[0]
        if (require_output_attribution or report.output_facts is not None) and (
            identity[0] in cited_functions
        ):
            raise EvidenceRejection(
                "function_attribution",
                f"{field}.function",
                "This function already has a finding. Combine its evidence into one finding.",
                available=(identity[0],),
            )
        cited_functions.add(identity[0])
        if report.output_facts is not None:
            try:
                explanation = _canonical_explanation(finding, identity[0], report)
            except ValueError as error:
                raise EvidenceRejection(
                    "function_attribution", f"{field}.explanation_role", str(error)
                ) from error
            if (draft and finding.interpretation is not None) or (
                not draft and finding.interpretation != explanation
            ):
                raise EvidenceRejection(
                    "conflicting_explanation",
                    f"{field}.interpretation",
                    "Use the typed explanation role. The controller renders factual prose.",
                )
            canonical_findings.append(finding.model_copy(update={"interpretation": explanation}))
        elif finding.interpretation is None:
            raise EvidenceRejection(
                "missing_structured_finding",
                f"{field}.interpretation",
                "Provide an interpretation for the cited finding.",
            )
        code_versions = functions[identity]
        numbered = [code.replace("\r\n", "\n").split("\n") for code in code_versions]
        valid_lines = {
            number: line
            for number, line in enumerate(numbered[0], 1)
            if line.strip()
            and all(len(version) >= number and version[number - 1] == line for version in numbered)
        }
        if finding.evidence_line is not None:
            line = finding.evidence_line
            if line not in valid_lines:
                raise EvidenceRejection(
                    "invalid_citation",
                    f"{field}.evidence_line",
                    f"No unique nonblank evidence line {line} for {finding.function}. "
                    + (
                        "Select an observed line for this finding. No additional scan is needed."
                        if valid_lines
                        else "The recorded decompilations have no stable nonblank line."
                    ),
                    available=tuple(
                        f"{n}: {text.strip()[:120]}" for n, text in valid_lines.items()
                    )[:8],
                )
            resolved.append(
                {"function": finding.function, "line": line, "excerpt": valid_lines[line]}
            )
        if finding.excerpt is not None and not (
            (quote := (finding.excerpt or "").replace("\r\n", "\n")).strip()
            and any(quote in code.replace("\r\n", "\n") for code in code_versions)
        ):
            raise EvidenceRejection(
                "unsupported_quote",
                f"{field}.excerpt",
                f"No matching decompiled excerpt for {finding.function}.",
                available=tuple(f"{n}: {text.strip()[:120]}" for n, text in valid_lines.items())[
                    :8
                ],
            )
        if (
            finding.excerpt is not None
            and finding.evidence_line is not None
            and finding.excerpt.replace("\r\n", "\n") != resolved[-1]["excerpt"]
        ):
            raise EvidenceRejection(
                "invalid_citation",
                f"{field}.excerpt",
                f"Conflicting citation for {finding.function}. Use evidence_line.",
            )
        if missing := set(finding.calls) - calls[identity]:
            raise EvidenceRejection(
                "function_attribution",
                f"{field}.calls",
                f"Unobserved callee address for {finding.function}: {', '.join(sorted(missing))}.",
            )
        for offset, call in enumerate(finding.call_sites):
            if (call.site, call.target) not in call_sites[identity]:
                raise EvidenceRejection(
                    "function_attribution",
                    f"{field}.call_sites.{offset}",
                    f"{finding.function}: unobserved call.",
                    available=tuple(
                        f"{site} -> {target}" for site, target in sorted(call_sites[identity])[:8]
                    ),
                )
        for offset, value in enumerate(finding.call_arguments):
            if (value.site, value.target, value.argument, value.width, value.bits) not in arguments[
                identity
            ]:
                raise EvidenceRejection(
                    "invalid_evidence",
                    f"{field}.call_arguments.{offset}",
                    f"{finding.function}: unobserved recovered call argument.",
                    available=tuple(
                        f"{site} -> {target}, argument {index}, width {width}, bits {bits}"
                        for site, target, index, width, bits in sorted(arguments[identity])[:8]
                    ),
                )
        for offset, parameter in enumerate(finding.forwarded_parameters):
            if (
                parameter.site,
                parameter.target,
                parameter.argument,
                parameter.parameter,
                parameter.width,
            ) not in forwarded[identity]:
                raise EvidenceRejection(
                    "invalid_evidence",
                    f"{field}.forwarded_parameters.{offset}",
                    f"{finding.function}: unobserved parameter forwarding.",
                )
        for offset, access in enumerate(finding.data_accesses):
            claim = (access.site, access.target, access.type)
            if claim not in data_sites[identity] and claim not in global_sites.get(identity[0], ()):
                raise EvidenceRejection(
                    "invalid_evidence",
                    f"{field}.data_accesses.{offset}",
                    f"{finding.function}: unobserved access.",
                )
        for offset, imported in enumerate(finding.imports):
            if (imported.site, imported.target, imported.library, imported.symbol) not in imports[
                identity
            ]:
                raise EvidenceRejection(
                    "invalid_evidence",
                    f"{field}.imports.{offset}",
                    f"{finding.function}: unobserved imported call.",
                    available=tuple(
                        f"{site} -> {target} {library}!{symbol}"
                        for site, target, library, symbol in sorted(imports[identity])[:8]
                    ),
                )
        if (finding.reference is not None or finding.string_address is not None) and (
            finding.string_address,
            finding.reference,
        ) not in references:
            raise EvidenceRejection(
                "invalid_evidence",
                f"{field}.string_address",
                "No matching string and reference address pair.",
            )
        if finding.calculation is not None:
            try:
                finding.calculation.check()
            except ValueError as error:
                raise EvidenceRejection(
                    "incorrect_calculation", f"{field}.calculation", str(error)
                ) from error
        for condition in finding.conditions:
            if not any(f"if ({condition})" in code for code in code_versions):
                raise EvidenceRejection(
                    "branch_semantics",
                    f"{field}.conditions",
                    f"Branch condition for {finding.function} differs from its decompilation. "
                    "Copy the exact condition, including its comparison operator.",
                )
        for offset, edge in enumerate(finding.branch_edges):
            if (edge.site, edge.taken, edge.fallthrough) not in branch_edges[identity]:
                raise EvidenceRejection(
                    "branch_semantics",
                    f"{field}.branch_edges.{offset}",
                    f"{finding.function}: unobserved conditional successors.",
                )
        if finding.comparison and (
            finding.comparison.site,
            finding.comparison.signedness,
        ) not in comparisons.get(identity, ()):
            raise EvidenceRejection(
                "branch_semantics",
                f"{field}.comparison",
                "The selected comparison signedness is absent from recorded instructions.",
            )
    if missing_functions := sorted(output_functions - cited_functions):
        unobserved = [
            entry for entry in missing_functions if not any(entry == key[0] for key in functions)
        ]
        raise EvidenceRejection(
            "missing_function_detail" if unobserved else "missing_structured_finding",
            "findings",
            "Add a separate cited finding for each listed caller or callee.",
            available=tuple(missing_functions),
            needs_evidence=bool(unobserved),
            tool="native_audit" if unobserved else None,
            evidence_path=unobserved[0] if unobserved else None,
        )
    return {
        "sha256": report.sha256,
        "matched_findings": len(report.findings),
        "excerpts": resolved,
        **({"findings": tuple(canonical_findings)} if draft else {}),
    }


def verify_audit_report(report: AuditReport, trajectory: Trajectory) -> dict[str, str]:
    return verify_audit_observations(report, _dispatched(trajectory))


def verify_audit_observations(
    report: AuditReport,
    observations: Iterable[Observation],
    *,
    source_sha256: str | None = None,
) -> dict[str, str]:
    observations = tuple(observations)
    if _referenced_source(report, observations) != report:
        raise EvidenceRejection(
            "invalid_citation",
            "source_reference",
            "The saved finding must include its resolved source span.",
        )
    resolved = _referenced_document(report, observations)
    if resolved != report:
        raise EvidenceRejection(
            "invalid_citation",
            "document_reference",
            "The saved citation must include its resolved line and document digest.",
        )
    audit: str | None = None
    scan_revisions: set[str] = set()
    source_quotes: set[str] = set()
    document_urls: set[str] = set()
    excerpts: set[tuple[str, str]] = set()
    for observation in observations:
        if not observation.success:
            continue
        if observation.python_audit_scan:
            scan = json.loads(observation.stdout)
            revision = scan.get("source_sha256", {}).get(report.source)
            if isinstance(revision, str):
                scan_revisions.add(revision)
            for finding in (*scan["potential_findings"], *scan["verified_settings"]):
                evidence = finding["evidence"]
                if (
                    finding["rule"] == report.rule
                    and evidence["path"] == report.source
                    and (source_sha256 is None or evidence["sha256"] == source_sha256)
                ):
                    source_quotes.add(evidence["quote"])
                    scan_revisions.add(evidence["sha256"])
                    if evidence["quote"] == report.source_quote:
                        audit = evidence["sha256"]
        if observation.document_tool:
            fetched = json.loads(observation.stdout)
            document_urls.add(fetched["source"])
            if fetched["source"] == report.document_url and (
                report.document_sha256 is None or fetched["sha256"] == report.document_sha256
            ):
                excerpts.update(
                    (fetched["sha256"], line["text"])
                    for line in fetched["lines"]
                    if line["text"]
                    and (
                        report.document_reference is None
                        or document_line_id(
                            fetched["source"], fetched["sha256"], line["line"], line["text"]
                        )
                        == report.document_reference
                    )
                    and (
                        line["text"] == report.document_quote
                        or (
                            report.document_line is not None
                            and line["line"] == report.document_line
                        )
                    )
                )
    if audit is None:
        missing = not scan_revisions or (
            source_sha256 is not None and source_sha256 not in scan_revisions
        )
        raise EvidenceRejection(
            "missing_original_audit"
            if not scan_revisions
            else "incorrect_source_revision"
            if missing
            else "unsupported_quote"
            if source_quotes
            else "missing_structured_finding",
            "source_quote" if source_quotes else "rule",
            "The report does not match a dispatched observation for the original static finding.",
            available=tuple(sorted(source_quotes if source_quotes else scan_revisions))[:6],
            needs_evidence=missing,
            tool="python_audit" if missing else None,
            evidence_path=report.source,
        )
    if not excerpts or (report.document_line is not None and len(excerpts) != 1):
        missing = report.document_url not in document_urls
        raise EvidenceRejection(
            "missing_document" if missing else "invalid_citation",
            "document_url"
            if missing
            else "document_line"
            if report.document_line is not None
            else "document_quote",
            "The report does not identify a unique observed line or exact document excerpt.",
            available=tuple(sorted(document_urls))[:6],
            needs_evidence=missing,
            tool="research" if missing else None,
        )
    document, quote = sorted(excerpts)[0]
    result = {"source_sha256": audit, "document_sha256": document}
    if report.document_line is not None:
        result["document_excerpt"] = quote
    return result


class InvestigationVerifier(Verifier):
    """Require both operator replay and exact evidence before accepting a report."""

    def __init__(
        self,
        command: Verifier,
        backend: ExecutionBackend,
        path: str,
        *,
        native: bool,
        required_outputs: tuple[str, ...] = (),
        reference_outputs: bool = False,
        native_artifact: NativeAudit | None = None,
        require_output_attribution: bool = False,
        canonical: bool = False,
    ) -> None:
        self.command = command
        self.backend = backend
        self.path = path
        self.native = native
        self.required_outputs = required_outputs
        self.reference_outputs = reference_outputs
        self.native_artifact = native_artifact
        self.require_output_attribution = require_output_attribution
        self.canonical = canonical

    async def verify(self, task: Task, state: AgentState) -> VerificationResult:
        artifact = state.artifacts.get(self.path)
        if artifact is None:
            return self._reject("Write the requested investigation report.", "missing_artifact")
        cited_source: tuple[str, str] | None = None
        try:
            report = await self.backend.read_file(self.path)
            if not report.success or report.source is None:
                return self._reject("The investigation report could not be read.")
            if report.source.sha256 != artifact.sha256:
                return self._reject(
                    "The investigation report changed outside the recorded write.",
                    "incorrect_report_revision",
                )
            if self.native:
                native_report = NativeReport.model_validate_json(report.source.text)
                if self.canonical and not native_report.output_facts:
                    return self._reject("The native report lacks canonical output facts.")
                await self._verify_binary_revision(native_report.sha256)
                field = "output_references" if self.reference_outputs else "outputs"
                submitted = (
                    native_report.output_references
                    if self.reference_outputs
                    else native_report.outputs
                )
                missing = [key for key in self.required_outputs if key not in submitted]
                if missing:
                    return self._reject(
                        (
                            "Missing result references for: "
                            if self.reference_outputs
                            else "Missing concrete outputs for: "
                        )
                        + ", ".join(missing),
                        "missing_structured_finding",
                        field,
                    )
                verify_native_observations(
                    native_report,
                    state.observations,
                    require_output_attribution=self.require_output_attribution,
                )
            else:
                audit = AuditReport.model_validate_json(report.source.text)
                original, _ = state.file_reads(audit.source)
                if original is None:
                    return self._reject(
                        f"Read {audit.source} in full with the files tool before submitting "
                        "the report. The scan alone does not record the required source read.",
                        "missing_source_read",
                        "source",
                        tool="files" if audit.source not in state.artifacts else None,
                        needs_evidence=True,
                        evidence_path=audit.source,
                    )
                changed = state.artifacts.get(audit.source)
                try:
                    verify_audit_observations(
                        audit, state.observations, source_sha256=original.sha256
                    )
                except EvidenceRejection as error:
                    if (
                        changed
                        and error.diagnostic.tool == "python_audit"
                        and changed.sha256 != original.sha256
                    ):
                        return self._reject(
                            "The original scan is missing and the workspace has changed.",
                            "incorrect_source_revision",
                            "source_quote",
                            needs_evidence=True,
                            evidence_path=audit.source,
                            available=(original.sha256, changed.sha256),
                        )
                    raise
                if changed and not state.has_audit_revision(audit.source, changed.sha256):
                    return self._reject(
                        "Rescan the changed source before finalizing the report.",
                        "missing_post_edit_audit",
                        "source",
                        tool="python_audit",
                        needs_evidence=True,
                        evidence_path=audit.source,
                        available=(changed.sha256,),
                    )
                cited_source = (audit.source, changed.sha256 if changed else original.sha256)
                if not await self._matches(*cited_source):
                    return self._reject(
                        "The cited source changed outside the recorded revision.",
                        "stale_source",
                        "source",
                    )
        except ValidationError as error:
            location = ".".join(map(str, error.errors(include_input=False)[0]["loc"])) or "report"
            return self._reject(validation_details(error)[:500], "malformed_field", location)
        except EvidenceRejection as error:
            return self._reject_diagnostic(error.diagnostic)
        except (ValueError, OSError, ExecutionError) as error:
            return self._reject(str(error)[:500])
        result = await self.command.verify(task, state)
        if result.passed:
            try:
                if self.native_artifact:
                    await self._verify_binary_revision(self.native_artifact.sha256)
                same_report = await self._matches(self.path, artifact.sha256)
                same_source = cited_source is None or await self._matches(*cited_source)
            except EvidenceRejection as error:
                return self._reject_diagnostic(error.diagnostic)
            except (OSError, ExecutionError):
                return self._reject("The verified investigation report could not be reread.")
            if not same_report or not same_source:
                return self._reject("The report or cited source changed during verification.")
        else:
            diagnostic = ReportDiagnostic(
                requirement="independent_oracle_disagreement",
                field="report",
                detail=(
                    "Independent verification rejected the report. "
                    "Recheck its conclusions and required fields."
                ),
            )
            result.observation = result.observation.model_copy(
                update={"report_diagnostic": diagnostic}
            )
            result.evidence = diagnostic.detail
        return result

    async def _verify_binary_revision(self, digest: str) -> None:
        if self.native_artifact is None:
            return
        try:
            if digest != self.native_artifact.sha256:
                raise ValueError("Report digest differs from the operator-approved digest.")
            await asyncio.to_thread(
                approved_binary, self.native_artifact, self.backend.context.policy.workspace
            )
        except (ValueError, OSError, ExecutionError) as error:
            raise EvidenceRejection(
                "binary_revision", "sha256", "Current binary does not match the approved revision."
            ) from error

    async def _matches(self, path: str, sha256: str) -> bool:
        current = await self.backend.read_file(path)
        return bool(current.success and current.source and current.source.sha256 == sha256)

    def _reject(
        self,
        detail: str,
        requirement: str = "invalid_artifact",
        field: str = "report",
        **context: object,
    ) -> VerificationResult:
        return self._reject_diagnostic(
            EvidenceRejection(requirement, field, detail, **context).diagnostic
        )

    def _reject_diagnostic(self, diagnostic: ReportDiagnostic) -> VerificationResult:
        detail = diagnostic.detail
        return VerificationResult(
            passed=False,
            verdict=VerificationVerdict.FAILED,
            evidence=detail,
            failure_reason=detail,
            observation=self.backend.context.observe(
                Observation(
                    success=False,
                    stderr=detail,
                    failure=Failure.VERIFICATION_FAILED,
                    report_diagnostic=diagnostic,
                ),
                "controller",
            ),
        )
