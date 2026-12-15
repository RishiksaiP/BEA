"""Explicit JSON requirements declared in the authorized task text."""

import json
import math
import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    ValidationError,
    model_validator,
)

_BLOCK = re.compile(r"(?m)^\s*```bea-config[ \t]*\r?\n([\s\S]*?)\r?\n```[ \t]*$")
_FILE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.json", re.IGNORECASE)
Key = Annotated[str, Field(min_length=1, max_length=128)]
RequirementState = Literal[
    "unchecked", "satisfied", "missing", "wrong_value", "wrong_type", "optional_absent"
]


class SettingRequirement(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    path: Annotated[tuple[Key, ...], Field(min_length=1, max_length=8)]
    value: JsonValue = None
    required: StrictBool = True
    operation: Literal["set", "remove"] = "set"

    @model_validator(mode="after")
    def check_operation(self) -> "SettingRequirement":
        if (self.operation == "set" and "value" not in self.model_fields_set) or (
            self.operation == "remove" and self.value is not None
        ):
            raise ValueError("Set requires a value. Remove accepts only the path.")
        return self


class PublicConfiguration(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    file: str
    changes: Annotated[tuple[SettingRequirement, ...], Field(min_length=1, max_length=24)]
    preserve_unlisted: StrictBool = False
    schema_file: str | None = None
    allow_partial: StrictBool = False

    @model_validator(mode="after")
    def validate_targets(self) -> "PublicConfiguration":
        for path in (self.file, self.schema_file):
            if path is not None and (
                not _FILE.fullmatch(path)
                or any(part.casefold() in {".", "..", ".git"} for part in path.split("/"))
            ):
                raise ValueError("The declaration must use workspace-relative JSON paths.")
        if self.schema_file is not None and self.schema_file.casefold() == self.file.casefold():
            raise ValueError("The repository schema must be separate from the configuration.")
        if self.allow_partial and not self.preserve_unlisted:
            raise ValueError("Partial configuration edits must preserve unlisted values.")
        paths = sorted(rule.path for rule in self.changes)
        if any(right[: len(left)] == left for left, right in zip(paths, paths[1:], strict=False)):
            raise ValueError("Configuration paths must be unique and nonoverlapping.")
        return self


class RequirementCheck(BaseModel, frozen=True):
    path: tuple[str, ...]
    expected_type: str
    required: bool
    status: RequirementState
    source: Literal["authorized_task"] = "authorized_task"


class ConfigurationSchema(BaseModel, frozen=True):
    """Supported local JSON Schema keywords. Unknown constraints require clarification."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["object", "array", "string", "integer", "number", "boolean", "null"]
    properties: dict[str, "ConfigurationSchema"] = Field(default_factory=dict)
    required: tuple[str, ...] = ()
    additional_properties: StrictBool = Field(True, alias="additionalProperties")
    enum: tuple[JsonValue, ...] | None = None
    items: "ConfigurationSchema | None" = None

    def conflicts(self, setting: SettingRequirement) -> bool:
        rule = self
        for index, key in enumerate(setting.path):
            if rule.type != "object":
                return setting.operation == "set"
            if setting.operation == "remove" and index == len(setting.path) - 1:
                return key in rule.required
            child = rule.properties.get(key)
            if child is None:
                return setting.operation == "set" and not rule.additional_properties
            rule = child
        return rule.error(setting.value) is not None

    def error(self, value: JsonValue, path: str = "$") -> str | None:
        kinds = {
            "object": (dict,),
            "array": (list,),
            "string": (str,),
            "integer": (int,),
            "number": (int, float),
            "boolean": (bool,),
            "null": (type(None),),
        }
        if type(value) not in kinds[self.type]:
            return f"Repository schema requires {self.type} at {path}."
        if self.enum is not None and not any(_same_value(value, item) for item in self.enum):
            return f"Use a value allowed by the repository schema at {path}."
        if isinstance(value, dict):
            missing = sorted(set(self.required) - value.keys())
            if missing:
                return f"Repository schema requires {missing[0]!r} at {path}."
            for key, item in value.items():
                rule = self.properties.get(key)
                if rule and (error := rule.error(item, f"{path}[{key!r}]")):
                    return error
                if rule is None and not self.additional_properties:
                    return f"Repository schema does not allow {key!r} at {path}."
        if self.items is not None and isinstance(value, list):
            for index, item in enumerate(value):
                if error := self.items.error(item, f"{path}[{index}]"):
                    return error
        return None


def unique_fields(items: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("JSON keys must be unique.")
    return fields


def _reject_nonfinite(value: str) -> JsonValue:
    raise ValueError(f"Non-finite JSON literal: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        _reject_nonfinite(value)
    return result


def json_object(text: str) -> dict[str, JsonValue] | None:
    try:
        value = json.loads(
            text,
            object_pairs_hook=unique_fields,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def explicit_configuration(task: str) -> tuple[PublicConfiguration | None, str | None]:
    """Use one unambiguous declaration from the authorized request."""
    if "```bea-config" not in task:
        return None, None
    blocks = _BLOCK.findall(task)
    if len(blocks) == 1 and task.count("```bea-config") == 1:
        value = json_object(blocks[0])
        if value is not None:
            try:
                return PublicConfiguration.model_validate(value), None
            except ValidationError:
                pass
    return None, "Clarify the malformed or conflicting public configuration declaration."


def _same_type(actual: JsonValue, expected: JsonValue) -> bool:
    return type(actual) is type(expected) or (type(expected) is float and type(actual) is int)


def _same_value(actual: JsonValue, expected: JsonValue) -> bool:
    if not _same_type(actual, expected):
        return False
    if isinstance(expected, dict) and isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _same_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _same_value(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def _unchanged(before: JsonValue, after: JsonValue) -> bool:
    return json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True)


def _setting(document: dict[str, JsonValue], path: tuple[str, ...]) -> tuple[bool, JsonValue]:
    value: JsonValue = document
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return False, None
        value = value[key]
    return True, value


def _status(document: dict[str, JsonValue] | None, rule: SettingRequirement) -> RequirementState:
    if document is None:
        return "unchecked"
    present, value = _setting(document, rule.path)
    if rule.operation == "remove":
        return "wrong_value" if present else "satisfied"
    if not present:
        return "missing" if rule.required else "optional_absent"
    if not _same_type(value, rule.value):
        return "wrong_type"
    return "satisfied" if _same_value(value, rule.value) else "wrong_value"


def _unlisted_change(
    original: dict[str, JsonValue],
    candidate: dict[str, JsonValue],
    listed: set[tuple[str, ...]],
    section: tuple[str, ...] = (),
) -> tuple[str, ...] | None:
    for key in sorted(original.keys() | candidate.keys()):
        path = (*section, key)
        if path in listed:
            continue
        before, after = original.get(key), candidate.get(key)
        if (
            isinstance(after, dict)
            and (isinstance(before, dict) or key not in original)
            and any(item[: len(path)] == path for item in listed)
        ):
            old = before if isinstance(before, dict) else {}
            if change := _unlisted_change(old, after, listed, path):
                return change
        elif key not in original or key not in candidate or not _unchanged(before, after):
            return path
    return None


def check_configuration(
    contract: PublicConfiguration,
    text: str,
    original: str | None,
    schema_text: str | None = None,
    *,
    current: str | None = None,
) -> tuple[tuple[RequirementCheck, ...], tuple[str, ...]]:
    candidate = json_object(text)
    checks = tuple(
        RequirementCheck(
            path=rule.path,
            expected_type="absent"
            if rule.operation == "remove"
            else "null"
            if rule.value is None
            else type(rule.value).__name__,
            required=rule.required,
            status=_status(candidate, rule),
        )
        for rule in contract.changes
    )
    if candidate is None:
        return checks, ("Write one valid JSON object with unique keys.",)
    errors = []
    failed = [check for check in checks if check.status not in {"satisfied", "optional_absent"}]
    prior = json_object(current) if current is not None and contract.allow_partial else None
    if failed and not _advances_partial(contract, candidate, prior, checks):
        satisfied = sum(check.status == "satisfied" for check in checks if check.required)
        total = sum(check.required for check in checks)
        details = ", ".join(
            f"{'.'.join(check.path)} ({check.status.replace('_', ' ')})" for check in failed
        )
        errors.append(f"Satisfied {satisfied}/{total} required settings. Correct {details[:240]}.")
    if contract.preserve_unlisted:
        baseline = json_object(original) if original is not None else None
        if baseline is None:
            errors.append(
                "Read the existing valid configuration before preserving its unlisted settings."
            )
        else:
            paths = {rule.path for rule in contract.changes}
            if change := _unlisted_change(baseline, candidate, paths):
                errors.append(f"Preserve unrelated settings. Restore {'.'.join(change)!r}.")
    if contract.schema_file:
        try:
            schema = ConfigurationSchema.model_validate(
                json_object(schema_text) if schema_text is not None else None
            )
        except ValidationError:
            errors.append("Clarify the missing, invalid, or unsupported repository schema.")
        else:
            conflict = next(
                (rule for rule in contract.changes if rule.required and schema.conflicts(rule)),
                None,
            )
            if conflict:
                errors.append(
                    f"Public requirement for {'.'.join(conflict.path)!r} "
                    "conflicts with the repository schema."
                )
            elif error := schema.error(candidate):
                errors.append(error[:240])
    return checks, tuple(errors)


def _advances_partial(
    contract: PublicConfiguration,
    candidate: dict[str, JsonValue],
    prior: dict[str, JsonValue] | None,
    checks: tuple[RequirementCheck, ...],
) -> bool:
    if prior is None:
        return False
    progress = False
    for rule, check in zip(contract.changes, checks, strict=True):
        old_status = _status(prior, rule)
        if check.status == "satisfied":
            progress |= old_status != "satisfied"
            continue
        if old_status == "satisfied":
            return False
        old_present, old = _setting(prior, rule.path)
        present, value = _setting(candidate, rule.path)
        if old_present != present or not _unchanged(old, value):
            return False
    return progress
