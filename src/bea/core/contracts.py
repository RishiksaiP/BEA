"""Public artifact contracts and deterministic preflight. No hidden expectations."""

import ast
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator


class PublicContract(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["report", "python_test"]
    sources: tuple[str, ...]
    fields: tuple[str, ...] = ()
    location_is_path: bool = False
    # Pairs of report field and source key in a path-addressed key=value record.
    source_fields: tuple[tuple[str, str], ...] = ()
    allowed_imports: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_fields(self) -> "PublicContract":
        if self.kind == "report" and (
            not self.sources
            or not {"location", "evidence"} <= set(self.fields)
            or any(field not in self.fields for field, _ in self.source_fields)
            or (self.source_fields and not self.location_is_path)
        ):
            raise ValueError("Report contracts require observed sources, location and evidence.")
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


class ArtifactStatus(BaseModel, frozen=True):
    path: str
    stage: Literal["pending", "contract_error", "ready", "rejected", "verified"] = "pending"
    errors: tuple[str, ...] = ()
    evidence: tuple[SourceSpan, ...] = ()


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


def _unique_fields(items: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("JSON keys must be unique.")
    return result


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
    try:
        value = json.loads(text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or len(value) > 64:
        return None
    return tuple(sorted(value))


def configuration_preflight(
    path: str, text: str, original_keys: tuple[str, ...], limit: RetryLimit | None
) -> ArtifactStatus:
    errors: list[str] = []
    try:
        value = json.loads(text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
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


def _quote(source: ObservedSource, text: str) -> SourceSpan | None:
    start = source.text.find(text)
    if start == -1:
        return None
    end = start + len(text)
    start_byte = len(source.text[:start].encode("utf-8"))
    return SourceSpan(
        path=source.path,
        sha256=source.sha256,
        start_line=source.text.count("\n", 0, start) + 1,
        end_line=source.text.count("\n", 0, end - 1) + 1,
        start_byte=start_byte,
        end_byte=start_byte + len(text.encode("utf-8")),
    )


def _report(
    contract: PublicContract, text: str, sources: dict[str, ObservedSource]
) -> tuple[tuple[str, ...], tuple[SourceSpan, ...]]:
    try:
        value = json.loads(text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return ("Write one valid JSON object with unique keys.",), ()
    if not isinstance(value, dict) or set(value) != set(contract.fields):
        return (f"Use exactly these JSON fields: {', '.join(contract.fields)}.",), ()
    for key, item in value.items():
        if not isinstance(item, str) or not item.strip() or len(item) > 120:
            return (f"Field {key} must be a nonempty string of at most 120 characters.",), ()
    missing = tuple(path for path in contract.sources if path not in sources)
    if missing:
        return (f"Read the required sources before quoting: {', '.join(missing)}.",), ()
    location, evidence = value["location"], value["evidence"]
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


def _python_test(contract: PublicContract, text: str) -> tuple[str, ...]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as error:
        line = error.lineno if isinstance(error, SyntaxError) else None
        return (f"Correct invalid Python syntax{f' at line {line}' if line else ''}.",)
    functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check"
    ]
    if len(functions) != 1 or not isinstance(functions[0], ast.FunctionDef):
        return (
            "Define exactly one top-level def check(implementation): using the supplied callable.",
        )
    args = functions[0].args
    if (
        [arg.arg for arg in (*args.posonlyargs, *args.args)] != ["implementation"]
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
    ):
        return ("check must take one positional parameter named implementation.",)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "relative import"]
        else:
            continue
        for name in names:
            if name.split(".", 1)[0] not in contract.allowed_imports or (
                isinstance(node, ast.ImportFrom) and node.level
            ):
                return (
                    f"Import {name!r} at line {node.lineno} is not permitted. "
                    "Use built-in assert and call implementation directly.",
                )
    return ()


def preflight(
    contract: PublicContract, path: str, text: str, sources: dict[str, ObservedSource]
) -> ArtifactStatus:
    if contract.kind == "report":
        errors, spans = _report(contract, text, sources)
    else:
        errors, spans = _python_test(contract, text), ()
    return ArtifactStatus(
        path=path,
        stage="contract_error" if errors else "ready",
        errors=errors,
        evidence=spans,
    )
