"""The four tool contracts supported by BEA 0.1."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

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


class SearchText(Arguments):
    operation: Literal["search"]
    path: Argument
    query: Argument


type FileArguments = Annotated[
    ListFiles | ReadFile | WriteFile | SearchText, Field(discriminator="operation")
]


async def files(args: FileArguments, backend: ExecutionBackend) -> Observation:
    match args:
        case ListFiles(path=path):
            return await backend.list_directory(path)
        case ReadFile(path=path):
            return await backend.read_file(path)
        case WriteFile(path=path, text=text):
            return await backend.write_file(path, text)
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
            "List a directory, read or write a UTF-8 file, or search one file.",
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
