"""The four tool contracts supported by BEA 0.1."""

import json
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from bea.core.actions import Argument
from bea.core.contracts import ObservedSource
from bea.core.observations import Failure, Observation
from bea.execution.base import ExecutionBackend, ExecutionError, GitOperation
from bea.tools.base import Tool


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ShellArguments(Arguments):
    argv: Annotated[list[Argument], Field(min_length=1, max_length=32)]
    cwd: Argument = "."


class PythonArguments(Arguments):
    script: Argument


class GitArguments(Arguments):
    operation: GitOperation
    cwd: Argument = "."


class ListFiles(Arguments):
    operation: Literal["list"]
    path: Argument = "."


class ReadFile(Arguments):
    operation: Literal["read"]
    path: Argument


class ReadFiles(Arguments):
    operation: Literal["read_many"]
    paths: Annotated[list[Argument], Field(min_length=2, max_length=4)]

    @model_validator(mode="after")
    def distinct(self) -> "ReadFiles":
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Provide distinct paths.")
        self.paths.sort()
        return self


class WriteFile(Arguments):
    operation: Literal["write"]
    path: Argument
    text: Annotated[str, Field(max_length=65536)]


class TextReplacement(Arguments):
    old: Annotated[str, Field(min_length=1, max_length=8192)]
    new: Annotated[str, Field(max_length=8192)]
    line: Annotated[int, Field(ge=1)] | None = None


class PatchValidationError(ValueError):
    def __init__(self, path: str, detail: str, *, unchanged: bool = False) -> None:
        super().__init__(detail)
        self.path = path
        self.unchanged = unchanged


class PatchFile(Arguments):
    operation: Literal["patch"]
    path: Argument
    edits: Annotated[list[TextReplacement], Field(min_length=1, max_length=8)]

    def apply(self, original: str) -> str:
        spans: list[tuple[int, int, str]] = []
        lines = original.splitlines(keepends=True)
        for index, edit in enumerate(self.edits, 1):
            if edit.line is not None and edit.line > len(lines):
                raise PatchValidationError(self.path, f"Patch edit {index} line is out of range.")
            line_start = sum(map(len, lines[: edit.line - 1])) if edit.line else 0
            start = original.find(edit.old, line_start)
            next_match = original.find(edit.old, start + 1)
            bound = (
                line_start + len(lines[edit.line - 1]) if edit.line is not None else len(original)
            )
            if start < 0 or start >= bound or 0 <= next_match < bound:
                matches = (
                    [
                        number
                        for number, line in enumerate(lines, 1)
                        if (edit.old.splitlines() or [edit.old])[0] in line
                    ][:6]
                    if start >= 0
                    else []
                )
                detail = (
                    f"Matching lines: {matches}. Include surrounding text."
                    if matches
                    else "Read the current source and copy a complete, unique line."
                )
                raise PatchValidationError(
                    self.path,
                    f"Patch edit {index} needs an exact anchor that occurs once. {detail}",
                )
            if edit.old == edit.new:
                raise PatchValidationError(
                    self.path, f"Patch edit {index} has no change.", unchanged=len(self.edits) == 1
                )
            spans.append((start, start + len(edit.old), edit.new))
        spans.sort()
        cursor = 0
        parts: list[str] = []
        for start, end, replacement in spans:
            if start < cursor:
                raise PatchValidationError(self.path, "Patch edits overlap in the observed source.")
            parts.extend((original[cursor:start], replacement))
            cursor = end
        parts.append(original[cursor:])
        return "".join(parts)


class JsonField(Arguments):
    key: Annotated[str, Field(min_length=1, max_length=128)]
    value: (
        Annotated[str, Field(max_length=4096)]
        | bool
        | int
        | Annotated[float, Field(allow_inf_nan=False)]
        | None
    )


class WriteJson(Arguments):
    operation: Literal["write_json"]
    path: Argument
    fields: Annotated[list[JsonField], Field(max_length=64)]

    @model_validator(mode="after")
    def check_document(self) -> "WriteJson":
        if PurePosixPath(self.path.replace("\\", "/")).suffix.lower() != ".json":
            raise ValueError("write_json requires a .json artifact path.")
        if len({field.key for field in self.fields}) != len(self.fields):
            raise ValueError("JSON object keys must be unique.")
        self.fields.sort(key=lambda field: field.key)
        if len(self.render()) > 65536:
            raise ValueError("Serialized JSON exceeds the file write limit.")
        return self

    def render(self) -> str:
        return (
            json.dumps(
                {field.key: field.value for field in self.fields},
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )


class SearchText(Arguments):
    operation: Literal["search"]
    path: Argument
    query: Argument


type FileArguments = Annotated[
    ListFiles | ReadFile | WriteFile | WriteJson | SearchText | PatchFile,
    Field(discriminator="operation"),
]
type BatchFileArguments = Annotated[
    ListFiles | ReadFile | WriteFile | WriteJson | SearchText | PatchFile | ReadFiles,
    Field(discriminator="operation"),
]


async def files(args: BatchFileArguments, backend: ExecutionBackend) -> Observation:
    match args:
        case ListFiles(path=path):
            return await backend.list_directory(path)
        case ReadFile(path=path):
            return await backend.read_file(path)
        case ReadFiles(paths=paths):
            records: list[ObservedSource] = []
            size = 0
            for path in paths:
                result = await backend.read_file(path)
                if not result.success or result.source is None:
                    raise ExecutionError("Batch requires complete UTF-8 files. Read separately.")
                source = result.source
                size += len(source.text.encode()) + len(source.path.encode())
                if size > 12000 or any(item.path == source.path for item in records):
                    raise ExecutionError(
                        "Batch needs distinct files totaling at most 12,000 bytes."
                    )
                records.append(source)
            return backend.context.observe(
                Observation(
                    success=True,
                    stdout="\n".join(item.path for item in records),
                    sources=tuple(records),
                ),
                "controller",
            )
        case WriteFile(path=path, text=text):
            return await backend.write_file(path, text)
        case WriteJson(path=path):
            content = args.render()
            result = await backend.write_file(path, content)
            return result.model_copy(update={"stdout": content})
        case SearchText(path=path, query=query):
            return await backend.search_text(path, query)
        case PatchFile():
            raise ExecutionError(
                "A patch requires a controller-observed read.", Failure.INVALID_TOOL
            )


async def shell(args: ShellArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_command(tuple(args.argv), args.cwd)


async def python(args: PythonArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_python(args.script)


async def git(args: GitArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_git(args.operation, args.cwd)


def builtin_tools(*, batch_source_reads: bool = False) -> tuple[Tool[Any], ...]:
    return (
        Tool(
            "files",
            "List, read, search, or write UTF-8 files. Use write_json for a flat JSON object.",
            TypeAdapter(BatchFileArguments if batch_source_reads else FileArguments),
            files,
        ),
        Tool(
            "shell",
            "Run one exact allowlisted argv in the workspace without a shell.",
            TypeAdapter(ShellArguments),
            shell,
        ),
        Tool(
            "python",
            "Run one approved Python script from the workspace.",
            TypeAdapter(PythonArguments),
            python,
        ),
        Tool(
            "git",
            "Read status, diff, log, or HEAD in a workspace repository.",
            TypeAdapter(GitArguments),
            git,
        ),
    )
