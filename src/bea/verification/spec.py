"""Controller-owned verification manifest and invariant interface."""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from inspect import getsource

from pydantic import JsonValue

FILENAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


@dataclass(frozen=True)
class Call:
    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class Probe:
    expected: JsonValue
    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class PropertyCheck:
    name: str
    calls: tuple[Call, ...]
    predicate: Callable[[tuple[Call, ...], list[JsonValue]], bool]


@dataclass(frozen=True)
class OracleSpec:
    task_id: str
    entry: str
    function: str | None
    files: tuple[str, ...]
    basic: tuple[Probe, ...]
    hidden: tuple[Probe, ...]
    boundary: tuple[Probe, ...]
    properties: tuple[PropertyCheck, ...]
    holdout: tuple[Probe, ...]
    fixtures: tuple[tuple[str, str], ...] = ()
    sensitive_holdout: tuple[Probe, ...] = ()
    immutable_files: tuple[tuple[str, str], ...] = ()
    workspace_reads: bool = False
    mutation_test: bool = False

    def __post_init__(self) -> None:
        names = (*self.files, *(name for name, _ in self.fixtures))
        if (
            self.entry not in self.files
            or (self.mutation_test and self.function is None)
            or not all((self.basic, self.hidden, self.boundary, self.properties, self.holdout))
            or any(not check.calls for check in self.properties)
            or any(not FILENAME.fullmatch(name) or name.endswith(".") for name in names)
            or len({name.casefold() for name in names}) != len(names)
            or any(name not in self.files for name, _ in self.immutable_files)
        ):
            raise ValueError("A verifier needs distinct flat filenames and all required suites.")

    def fingerprint(self) -> str:
        def probes(group: tuple[Probe, ...]) -> list[object]:
            return [(p.args, p.kwargs, p.expected) for p in group]

        data = (
            self.task_id,
            self.entry,
            self.function,
            self.files,
            self.fixtures,
            self.immutable_files,
            self.workspace_reads,
            *(("mutation-test-v1",) if self.mutation_test else ()),
            *(
                probes(group)
                for group in (
                    self.basic,
                    self.hidden,
                    self.boundary,
                    self.holdout,
                    self.sensitive_holdout,
                )
            ),
            [
                (check.name, [(c.args, c.kwargs) for c in check.calls], getsource(check.predicate))
                for check in self.properties
            ],
        )
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
