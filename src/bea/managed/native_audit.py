"""Read-only Ghidra analysis of one explicitly approved benign binary."""

import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from bea.core.observations import Failure, Observation
from bea.evaluation.source_candidate import _read_artifact
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.windows_job import limited_job
from bea.execution.workspace import _relative_path, check_entry
from bea.ghidra_inspection import MAX_BINARY_BYTES
from bea.ghidra_inspection import __file__ as worker_file
from bea.managed.native_results import DerivedCall, RecordedDerivedCall
from bea.tools.base import Tool


class NativeAudit(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    source: str
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    python: Path
    ghidra: Path
    java_home: Path

    def validate_scope(self, workspace: Path) -> None:
        if _relative_path(self.source).as_posix() == ".":
            raise ValueError("Select a workspace-relative native binary file.")
        for path in (self.python, self.ghidra, self.java_home):
            if not path.is_absolute() or path.resolve().is_relative_to(workspace.resolve()):
                raise ValueError("Native audit runtimes must be absolute and outside the target.")


class NativeCalculation(BaseModel, frozen=True):
    """Evaluate one explicitly selected integer operation, not a machine instruction."""

    model_config = ConfigDict(extra="forbid", strict=True)
    entry: Annotated[str, Field(pattern=r"^[0-9a-f]{4,32}$")]
    site: Annotated[str, Field(pattern=r"^[0-9a-f]{4,32}$")]
    operand: Annotated[int, Field(ge=0, le=15)]
    operator: Literal["add", "subtract", "multiply", "and", "or", "xor", "less_than", "equal"]
    input_value: Annotated[int, Field(ge=-(2**63), le=2**64 - 1)]
    width: Literal[8, 16, 32, 64]
    signed: bool
    extension: Literal["sign", "zero"]
    scalar_side: Literal["left", "right"]

    def evaluate(self, bits: int, operand_width: int) -> int | bool:
        def as_signed(value: int, width: int) -> int:
            return value - (1 << width) if value & (1 << (width - 1)) else value

        scalar = as_signed(bits, operand_width) if self.extension == "sign" else bits
        mask = (1 << self.width) - 1
        value, scalar = self.input_value & mask, scalar & mask
        left, right = (scalar, value) if self.scalar_side == "left" else (value, scalar)
        if self.operator == "equal":
            return left == right
        if self.operator == "less_than":
            if self.signed:
                left, right = as_signed(left, self.width), as_signed(right, self.width)
            return left < right
        result = {
            "add": left + right,
            "subtract": left - right,
            "multiply": left * right,
            "and": left & right,
            "or": left | right,
            "xor": left ^ right,
        }[self.operator] & mask
        return as_signed(result, self.width) if self.signed else result


class NativeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    function: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.$@?:-]{1,100}$")] | None = None
    entries: Annotated[
        list[Annotated[str, Field(pattern=r"^[0-9A-Fa-f]{4,32}$")]], Field(max_length=4)
    ] = Field(default_factory=list)
    calculation: NativeCalculation | None = None
    calculations: Annotated[list[NativeCalculation], Field(max_length=4)] = Field(
        default_factory=list
    )
    semantic_sites: Annotated[
        list[Annotated[str, Field(pattern=r"^[0-9a-f]{4,32}$")]], Field(max_length=4)
    ] = Field(default_factory=list)


def _calculate(report: dict[str, object], calculation: NativeCalculation) -> dict[str, object]:
    functions = report["functions"]
    assert isinstance(functions, list)
    candidates = [
        item
        for function in functions
        if function["entry"] == calculation.entry
        for item in function["scalar_operand_views"]
        if item["site"] == calculation.site and item["operand"] == calculation.operand
    ]
    if len(candidates) != 1:
        raise ValueError("Choose a unique observed scalar site and operand from that entry.")
    scalar = candidates[0]
    if scalar.get("immediate") is False:
        raise ValueError("Choose an immediate operand. An address displacement is not a value.")
    return {
        "request": calculation.model_dump(),
        "scalar": scalar,
        "result": calculation.evaluate(scalar["unsigned"], scalar["width"]),
    }


def approved_binary(settings: NativeAudit, workspace: Path) -> bytes:
    path = workspace
    for component in _relative_path(settings.source).parts:
        path /= component
        check_entry(path)
    payload = _read_artifact(path, MAX_BINARY_BYTES)
    if hashlib.sha256(payload).hexdigest() != settings.sha256:
        raise ValueError("Binary bytes differ from the operator-approved digest.")
    return payload


def _inspect(settings: NativeAudit, workspace: Path, request: NativeRequest) -> str:
    if request.semantic_sites and (
        request.function or request.entries or request.calculation or request.calculations
    ):
        raise ValueError("Send semantic_sites as the only request field.")
    if request.function and request.entries:
        raise ValueError(
            'Remove the function field to use entries, for example {"entries":["140001000"]}. '
            'To select by name, omit entries and send {"function":"entry"}.'
        )
    queries = (
        [request.function]
        if request.function
        else list(dict.fromkeys(address.lower() for address in request.entries))
    )
    payload = approved_binary(settings, workspace)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "SYSTEMDRIVE", "COMSPEC", "PATHEXT"}
    }
    with TemporaryDirectory(prefix="bea-native-audit-") as folder:
        snapshot = Path(folder) / "sample.bin"
        snapshot.write_bytes(payload)
        environment.update(
            JAVA_HOME=str(settings.java_home),
            USERPROFILE=folder,
            HOME=folder,
            LOCALAPPDATA=folder,
            APPDATA=folder,
            TEMP=folder,
            TMP=folder,
        )
        argv = [
            str(settings.python),
            "-I",
            str(Path(worker_file).resolve()),
            str(snapshot),
            str(settings.ghidra),
            "--java-home",
            str(settings.java_home),
        ]
        for query in queries:
            argv.append(f"--query={query}")
        for site in dict.fromkeys(request.semantic_sites):
            argv.append(f"--semantic-site={site}")
        if queries:
            argv.extend(("--limit", str(len(queries))))
        if os.name == "nt":
            with (
                limited_job(processes=4) as job,
                subprocess.Popen(
                    [*argv, "--wait-for-job"],
                    cwd=folder,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                ) as process,
            ):
                try:
                    job.attach(process.pid)
                    stdout, stderr = process.communicate(b"analyze\n", timeout=75)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    raise
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, argv, stdout, stderr)
        else:
            stdout = subprocess.run(
                argv, cwd=folder, env=environment, check=True, capture_output=True, timeout=75
            ).stdout
    marker = b"BEA_GHIDRA_RESULT="
    lines = [line for line in stdout.splitlines() if line.startswith(marker)]
    if len(lines) != 1 or len(lines[0]) > 128 * 1024:
        raise ValueError("Native analyzer did not return a bounded result.")
    report = json.loads(lines[0][len(marker) :])
    if report["sha256"] != settings.sha256:
        raise ValueError("Native report does not identify the approved artifact.")
    if queries:
        if len(report["functions"]) != len(queries):
            raise ValueError("Select an exact function name or address from the overview.")
        for item in report["functions"]:
            if item["decompiled_c"]:
                item["decompiled_c"] = item["decompiled_c"][:1100]
            item["instructions"] = item.pop("instructions")[:6]
        report.pop("strings")
        report.pop("symbols")
    if request.semantic_sites:
        report = {
            "sha256": report["sha256"],
            "functions": [],
            "derived_call_results": [
                RecordedDerivedCall.record(
                    settings.sha256, DerivedCall.model_validate(result)
                ).model_dump(mode="json", exclude_none=True)
                if result["status"] == "derived"
                else result
                for result in report["derived_call_results"]
            ],
        }
    return json.dumps(report, ensure_ascii=True, separators=(",", ":"))


def native_audit_tool(settings: NativeAudit) -> Tool[NativeRequest]:
    async def run(request: NativeRequest, backend: ExecutionBackend) -> Observation:
        started = monotonic()
        try:
            query = request
            calculations = [request.calculation] if request.calculation else request.calculations
            if calculations:
                if (
                    request.function
                    or request.entries
                    or request.semantic_sites
                    or request.calculation
                    and request.calculations
                ):
                    raise ValueError("Send calculation or calculations as the only request field.")
                query = NativeRequest(
                    entries=list(dict.fromkeys(item.entry for item in calculations))
                )
            output = await asyncio.to_thread(
                _inspect, settings, backend.context.policy.workspace, query
            )
            if calculations:
                report = json.loads(output)
                results = [_calculate(report, item) for item in calculations]
                report["calculation" if request.calculation else "calculations"] = (
                    results[0] if request.calculation else results
                )
                output = json.dumps(report, ensure_ascii=True, separators=(",", ":"))
            observation = Observation(
                success=True,
                stdout=output,
                native_audit_result=(
                    "semantics:" + ",".join(query.semantic_sites)
                    if query.semantic_sites
                    else query.function or ",".join(query.entries) or "overview"
                ),
            )
        except (OSError, ValueError, ExecutionError, subprocess.SubprocessError) as error:
            detail = str(error) if isinstance(error, ValueError) else "Native analysis failed."
            observation = Observation(success=False, failure=Failure.TOOL_ERROR, stderr=detail)
        return backend.context.observe(observation, "controller", started=started)

    return Tool(
        "native_audit",
        "Import the approved benign binary with Ghidra. Start with {} to list functions, "
        "symbols and string references. For decompilation, instructions, references and calls, "
        'send only {"entries":["observed hexadecimal address"]} for up to four entries, '
        'or only {"function":"exact observed name"} for one named function. '
        "Use calculation for one operation or calculations for up to four operations. "
        "Use semantic_sites for up to four observed direct call sites with constant inputs.",
        TypeAdapter(NativeRequest),
        run,
    )
