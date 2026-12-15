"""Public artifact contracts and deterministic preflight. No hidden expectations."""

import ast
import hashlib
import json
import re
import warnings
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from bea.core.public_configuration import RequirementCheck, json_object, unique_fields
from bea.core.test_quality import PublicTestResult, TestQuality, analyze_test
from bea.core.testgen import syntax_feedback


class RecordFields(BaseModel, frozen=True):
    """Bind public report fields to exact values on a single key=value row."""

    model_config = ConfigDict(extra="forbid")
    source: str
    identifier_key: str
    evidence_key: str


class PythonTestInterface(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    name: str = "check"
    parameter: str = "implementation"
    forbidden_names: tuple[str, ...] = ()
    assertion_based: bool = False


class PublicExample(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = Field(default_factory=dict)
    expected: JsonValue


class PublicPythonExamples(BaseModel, frozen=True):
    """Operator-declared examples for a standalone Python file."""

    model_config = ConfigDict(extra="forbid")

    path: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*\.py$", max_length=128)]
    function: Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$", max_length=128)]
    examples: Annotated[tuple[PublicExample, ...], Field(min_length=1, max_length=8)]

    @model_validator(mode="after")
    def bound_payload(self) -> "PublicPythonExamples":
        if len(json.dumps(self.model_dump(mode="json"), allow_nan=False)) > 4096:
            raise ValueError("Public examples are limited to 4096 encoded characters.")
        return self


ProjectPythonPath = Annotated[
    str,
    Field(
        pattern=r"^([a-zA-Z0-9_][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.py$", max_length=180
    ),
]


class PythonExportCheck(BaseModel, frozen=True):
    """An operator-declared public contract for one existing Python export."""

    model_config = ConfigDict(extra="forbid")
    path: ProjectPythonPath
    function: Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$", max_length=128)]
    examples: Annotated[tuple[PublicExample, ...], Field(max_length=6)] = ()


class ProjectPythonChecks(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    exports: Annotated[tuple[PythonExportCheck, ...], Field(min_length=1, max_length=6)]

    @model_validator(mode="after")
    def check_exports(self) -> "ProjectPythonChecks":
        keys = {(item.path.casefold(), item.function) for item in self.exports}
        if len(keys) != len(self.exports):
            raise ValueError("Public project exports must be unique.")
        if len(json.dumps(self.model_dump(mode="json"), allow_nan=False)) > 6144:
            raise ValueError("Public project checks are limited to 6144 encoded characters.")
        return self


class PublicContract(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["report", "python_test"]
    sources: tuple[str, ...]
    fields: tuple[str, ...] = ()
    location_is_path: bool = False
    # Pairs of report field and source key in a path-addressed key=value record.
    source_fields: tuple[tuple[str, str], ...] = ()
    allowed_imports: tuple[str, ...] = ()
    artifact_path: str | None = None
    record_fields: RecordFields | None = None
    shortest_evidence: bool = False
    audit_report: bool = False
    report_field_limit: int | None = 120
    python_interface: PythonTestInterface | None = None
    public_reference: str | None = None
    public_reference_sha256: str | None = None

    @model_validator(mode="after")
    def check_fields(self) -> "PublicContract":
        if self.kind == "report" and (
            not self.sources
            or not {"location", "evidence"} <= set(self.fields)
            or any(field not in self.fields for field, _ in self.source_fields)
            or (self.source_fields and not self.location_is_path)
        ):
            raise ValueError("Report contracts require observed sources, location and evidence.")
        if self.record_fields and (
            self.kind != "report"
            or self.location_is_path
            or self.record_fields.source not in self.sources
        ):
            raise ValueError(
                "Record fields require an identifier-based report and declared source."
            )
        if self.python_interface and self.kind != "python_test":
            raise ValueError("Python interfaces require a Python test contract.")
        if (self.public_reference is not None or self.public_reference_sha256 is not None) and (
            self.kind != "python_test"
            or self.public_reference not in self.sources
            or not re.fullmatch("[0-9a-f]{64}", self.public_reference_sha256 or "")
        ):
            raise ValueError("A public reference requires a declared Python-test input and digest.")
        return self


class ObservedSource(BaseModel, frozen=True):
    path: str
    sha256: str
    text: str


class SourceSpan(BaseModel, frozen=True):
    path: str
    sha256: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    # Offsets refer to the original UTF-8 bytes, without newline normalization.
    quote: str | None = None


class ArtifactStatus(BaseModel, frozen=True):
    path: str
    stage: Literal["pending", "partial", "contract_error", "ready", "rejected", "verified"] = (
        "pending"
    )
    errors: tuple[str, ...] = ()
    evidence: tuple[SourceSpan, ...] = ()
    artifact_sha256: str | None = None
    test_quality: TestQuality | None = None
    public_check: PublicTestResult | None = None
    requirement_checks: tuple[RequirementCheck, ...] = ()
    configuration_schema_sha256: str | None = None


class RetryLimit(BaseModel, frozen=True):
    total_attempts_allowed: int
    initial_attempts: Literal[1] = 1
    retries_allowed: int

    @classmethod
    def declared(cls, text: str) -> "RetryLimit | None":
        matches = re.findall(
            r"(?:^|[.!?]\s+)(?:allow|use|permit|limit to)\s+"
            r"(\d{1,6}|one|two|three|four|five|six|seven|eight|nine|ten)"
            r"\s+(?:attempts total|total attempts),?\s+including the initial attempt\b",
            text,
            re.IGNORECASE,
        )
        if len(matches) != 1:
            return None
        word = matches[0].casefold()
        words = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
        total = int(word) if word.isdecimal() else words.index(word) + 1
        if total < 1:
            return None
        return cls(total_attempts_allowed=total, retries_allowed=total - 1)


def preserved_json_keys(request: str, text: str) -> tuple[str, ...] | None:
    """Capture the original key set for an explicit, affirmative preservation request."""
    if (
        re.search(
            r"(?:^|[.!?]\s+)preserve\s+(?:all(?: the)?|the(?: [a-z0-9]+)?)\s+keys\b",
            request,
            re.IGNORECASE,
        )
        is None
    ):
        return None
    value = json_object(text)
    if value is None or len(value) > 64:
        return None
    return tuple(sorted(value))


def configuration_preflight(
    path: str, text: str, original_keys: tuple[str, ...], limit: RetryLimit | None
) -> ArtifactStatus:
    errors: list[str] = []
    value = json_object(text)
    if value is None:
        errors.append("Write one valid JSON object with unique keys.")
    else:
        missing = sorted(set(original_keys) - value.keys())
        extra = sorted(value.keys() - set(original_keys))
        if missing:
            errors.append(f"Restore omitted original keys: {', '.join(missing)}.")
        if extra:
            errors.append(f"Remove keys absent from the original: {', '.join(extra)}.")
        if (
            limit
            and "retries" in original_keys
            and "retries" in value
            and (type(value["retries"]) is not int or value["retries"] != limit.retries_allowed)
        ):
            errors.append(
                "Set retries to the typed retry allowance. The initial attempt is separate."
            )
    return ArtifactStatus(
        path=path, stage="contract_error" if errors else "ready", errors=tuple(errors)
    )


def _span(source: ObservedSource, text: str, start: int) -> SourceSpan:
    end = start + len(text)
    start_byte = len(source.text[:start].encode("utf-8"))
    return SourceSpan(
        path=source.path,
        sha256=source.sha256,
        start_line=source.text.count("\n", 0, start) + 1,
        end_line=source.text.count("\n", 0, end - 1) + 1,
        start_byte=start_byte,
        end_byte=start_byte + len(text.encode("utf-8")),
        quote=text,
    )


def _quote(source: ObservedSource, text: str) -> SourceSpan | None:
    start = source.text.find(text)
    return None if start == -1 else _span(source, text, start)


def validate_evidence_refs(
    spans: tuple[SourceSpan, ...], sources: dict[str, ObservedSource]
) -> tuple[str, ...]:
    """Check revision, byte bounds, line bounds and uniqueness against observed UTF-8."""
    seen: set[tuple[str, int, int]] = set()
    for span in spans:
        source = sources.get(span.path)
        if source is None or source.path != span.path:
            return ("Evidence refers to a source that has not been observed.",)
        data = source.text.encode("utf-8")
        if span.sha256 != source.sha256 or hashlib.sha256(data).hexdigest() != span.sha256:
            return ("Evidence refers to a different source revision. Read the current source.",)
        start, end = span.start_byte, span.end_byte
        key = (span.path, start, end)
        if key in seen:
            return ("Remove the duplicate or contradictory evidence reference.",)
        seen.add(key)
        if not 0 <= start < end <= len(data):
            return ("Evidence byte range is outside the source.",)
        try:
            prefix = data[:start].decode("utf-8")
            quote = data[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return ("Evidence byte range must use UTF-8 character boundaries.",)
        if _span(source, quote, len(prefix)) != span:
            return ("Evidence quote or line range differs from the referenced source bytes.",)
    return ()


def _record_quote(
    rule: RecordFields, source: ObservedSource, identifier: str, evidence: str
) -> tuple[tuple[str, ...], tuple[SourceSpan, ...]]:
    matches: list[SourceSpan] = []
    found_identifier = False
    offset = 0
    for line in source.text.splitlines(keepends=True):
        fields: dict[str, list[re.Match[str]]] = {}
        for token in re.finditer(r"(?:^|\s)([^=\s]+)=([^\s]+)", line):
            fields.setdefault(token[1], []).append(token)
        identifiers = fields.get(rule.identifier_key, [])
        messages = fields.get(rule.evidence_key, [])
        if len(identifiers) == 1 and identifiers[0][2] == identifier:
            found_identifier = True
            if len(messages) == 1 and messages[0][2] == evidence:
                matches.append(_span(source, evidence, offset + messages[0].start(2)))
        offset += len(line)
    if not found_identifier:
        return (
            f"Set location to the exact value after {rule.identifier_key}= in {rule.source}, "
            "without the key, equals sign, or other fields.",
        ), ()
    if not matches:
        return (
            f"Set evidence to the exact value after {rule.evidence_key}= "
            "on the same row as location.",
        ), ()
    return (), tuple(matches)


def _report(
    contract: PublicContract,
    text: str,
    sources: dict[str, ObservedSource],
    *,
    strict: bool,
    reporting_feedback: bool,
) -> tuple[tuple[str, ...], tuple[SourceSpan, ...]]:
    try:
        value = json.loads(text, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        if reporting_feedback and r"\"" in text:
            return ("Use typed JSON report fields. The file contains literal escapes.",), ()
        return ("Write one valid JSON object with unique keys.",), ()
    if reporting_feedback and isinstance(value, str):
        return ("Use typed JSON report fields. The file currently contains a JSON string.",), ()
    if not isinstance(value, dict) or set(value) != set(contract.fields):
        return (f"Use exactly these JSON fields: {', '.join(contract.fields)}.",), ()
    for key, item in value.items():
        limit = contract.report_field_limit
        if (
            not isinstance(item, str)
            or not item.strip()
            or (limit is not None and len(item) > limit)
        ):
            constraint = f" of at most {limit} characters" if limit is not None else ""
            return (f"Field {key} must be a nonempty string{constraint}.",), ()
    missing = tuple(path for path in contract.sources if path not in sources)
    if missing:
        return (f"Read the required sources before quoting: {', '.join(missing)}.",), ()
    location, evidence = value["location"], value["evidence"]
    if strict and contract.record_fields:
        rule = contract.record_fields
        return _record_quote(rule, sources[rule.source], location, evidence)
    pool = [sources[path] for path in contract.sources if path in sources]
    if contract.location_is_path:
        pool = [source for source in pool if source.path == location]
        if not pool:
            return ("Set location to the exact path of the observed source.",), ()
    else:
        pool = [source for source in pool if location in source.text]
        if not pool:
            return ("Copy the location identifier from the observed records exactly.",), ()
    spans = tuple(span for source in pool if (span := _quote(source, evidence)) is not None)
    if not spans:
        return (
            "Evidence must be an exact quote from the observed source. Read the source if needed.",
        ), ()
    for field, key in contract.source_fields:
        if not any(f"{key}={value[field]}" in source.text.splitlines() for source in pool):
            return (
                f"Copy the value after {key}= into {field}; omit the key and equals sign.",
            ), spans
    return (), spans


def _python_test(
    contract: PublicContract, text: str, *, strict: bool, parser_feedback: bool
) -> tuple[str, ...]:
    interface = (contract.python_interface if strict else None) or PythonTestInterface()
    name, parameter = interface.name, interface.parameter
    if strict and not text.strip():
        return ("Write a nonempty Python test module.",)
    try:
        tree = ast.parse(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(tree, "<candidate>", "exec")
    except (SyntaxError, ValueError, RecursionError) as error:
        if parser_feedback and isinstance(error, SyntaxError):
            return (syntax_feedback(error),)
        line = error.lineno if isinstance(error, SyntaxError) else None
        return (f"Correct invalid Python syntax{f' at line {line}' if line else ''}.",)
    functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    if len(functions) != 1 or not isinstance(functions[0], ast.FunctionDef):
        if strict:
            found = ", ".join(
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            return (
                f"Define exactly one top-level def {name}({parameter}):. "
                f"Top-level functions found: {found[:120] or 'none'}.",
            )
        return (
            "Define exactly one top-level def check(implementation): using the supplied callable.",
        )
    args = functions[0].args
    if (
        [arg.arg for arg in (*args.posonlyargs, *args.args)] != [parameter]
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
    ):
        return (f"{name} must take one positional parameter named {parameter}.",)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "relative import"]
            if strict and any(alias.name == "*" for alias in node.names):
                return (f"Replace the wildcard import at line {node.lineno} with explicit names.",)
        else:
            if isinstance(node, ast.Name) and node.id in interface.forbidden_names:
                return (
                    f"Remove {node.id!r} at line {node.lineno}. The harness invokes {name}; "
                    "omit standalone runners and output.",
                )
            continue
        for name in names:
            if name.split(".", 1)[0] not in contract.allowed_imports or (
                isinstance(node, ast.ImportFrom) and node.level
            ):
                return (
                    f"Import {name!r} at line {node.lineno} is not permitted. "
                    "Use built-in assert and call implementation directly.",
                )
    if interface.assertion_based and not any(
        isinstance(node, ast.Assert) for node in ast.walk(tree)
    ):
        return (f"Add assertions that check results from the supplied {parameter} callable.",)
    return ()


def preflight(
    contract: PublicContract,
    path: str,
    text: str,
    sources: dict[str, ObservedSource],
    *,
    strict: bool = True,
    parser_feedback: bool = False,
    reporting_feedback: bool = False,
    test_adequacy: bool = False,
) -> ArtifactStatus:
    errors: tuple[str, ...]
    spans: tuple[SourceSpan, ...]
    if strict and contract.artifact_path is not None and path != contract.artifact_path:
        errors, spans = (f"Write the artifact at {contract.artifact_path}.",), ()
    elif contract.kind == "report":
        errors, spans = _report(
            contract, text, sources, strict=strict, reporting_feedback=reporting_feedback
        )
    else:
        errors, spans = (
            _python_test(contract, text, strict=strict, parser_feedback=parser_feedback),
            (),
        )
    interface = contract.python_interface or PythonTestInterface()
    quality = (
        analyze_test(text, interface.name, interface.parameter)
        if test_adequacy and contract.kind == "python_test"
        else None
    )
    return ArtifactStatus(
        path=path,
        stage="contract_error" if errors else "ready",
        errors=errors,
        evidence=spans,
        test_quality=quality,
    )
