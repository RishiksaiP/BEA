"""The four tool contracts supported by BEA 0.1."""

import json
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from bea.core.actions import Argument
from bea.core.observations import Observation
from bea.execution.base import ExecutionBackend, GitOperation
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


class WriteFile(Arguments):
    operation: Literal["write"]
    path: Argument
    text: Annotated[str, Field(max_length=65536)]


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
    ListFiles | ReadFile | WriteFile | WriteJson | SearchText, Field(discriminator="operation")
]


async def files(args: FileArguments, backend: ExecutionBackend) -> Observation:
    match args:
        case ListFiles(path=path):
            return await backend.list_directory(path)
        case ReadFile(path=path):
            return await backend.read_file(path)
        case WriteFile(path=path, text=text):
            return await backend.write_file(path, text)
        case WriteJson(path=path):
            content = args.render()
            result = await backend.write_file(path, content)
            return result.model_copy(update={"stdout": content})
        case SearchText(path=path, query=query):
            return await backend.search_text(path, query)


async def shell(args: ShellArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_command(tuple(args.argv), args.cwd)


async def python(args: PythonArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_python(args.script)


async def git(args: GitArguments, backend: ExecutionBackend) -> Observation:
    return await backend.run_git(args.operation, args.cwd)


def builtin_tools() -> tuple[
    Tool[FileArguments], Tool[ShellArguments], Tool[PythonArguments], Tool[GitArguments]
]:
    return (
        Tool(
            "files",
            "List, read, search, or write UTF-8 files. Use write_json for a flat JSON object.",
            TypeAdapter(FileArguments),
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
