"""Evaluate untrusted candidate outputs with controller-owned verification gates."""

import ast
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Never

from pydantic import BaseModel, ConfigDict, JsonValue

from bea.core.observations import (
    Failure,
    IntegrityCheck,
    Observation,
    StageName,
    VerificationResult,
    VerificationSignal,
    VerificationStage,
    VerificationVerdict,
)
from bea.core.state import AgentState, Task
from bea.execution.base import ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.verification.base import Verifier
from bea.verification.spec import Call, OracleSpec, Probe, PropertyCheck

PROBE = Path(__file__).with_name("probe.py").resolve()
CACHEABLE = {
    VerificationSignal.MISMATCH,
    VerificationSignal.SYNTAX_ERROR,
    VerificationSignal.CANDIDATE_ERROR,
    VerificationSignal.PROTOCOL_ERROR,
}
SAFE_IMPORTS = frozenset(
    {
        "collections",
        "decimal",
        "functools",
        "itertools",
        "json",
        "math",
        "re",
        "statistics",
        "typing",
    }
)
CONTROL_NAMES = frozenset(
    {
        "BaseException",
        "SystemExit",
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "exit",
        "quit",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "open",
        "print",
        "setattr",
        "vars",
    }
)


PROCESS_MEMBERS = frozenset(
    {
        "os",
        "sys",
        "io",
        "posix",
        "environ",
        "getenv",
        "subprocess",
        "importlib",
        "builtins",
        "ctypes",
        "system",
        "popen",
        "exit",
    }
)


def candidate_imports(spec: OracleSpec, filenames: tuple[str, ...]) -> frozenset[str]:
    imports = SAFE_IMPORTS | {Path(name).stem for name in filenames if name.endswith(".py")}
    return imports | {"pathlib"} if spec.workspace_reads else imports


def _source_integrity(files: dict[str, bytes], spec: "OracleSpec") -> str | None:
    """Reject common protocol/loader spoofing in the small pure-function benchmark."""
    if spec.function is None:
        return None
    allowed_imports = candidate_imports(spec, tuple(files))
    controls = CONTROL_NAMES
    if not spec.workspace_reads:
        controls |= {"__file__", "__name__"}
    for name, source in files.items():
        if not name.endswith(".py"):
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue  # The sandbox reports the structured compilation error.
        except (ValueError, RecursionError):
            return "Candidate source exceeds the parser limits."
        if name == spec.entry and not any(
            isinstance(node, ast.FunctionDef) and node.name == spec.function for node in tree.body
        ):
            return "The declared candidate entry function is missing."
        modules = {
            alias.asname or alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name.split(".", 1)[0] not in allowed_imports for alias in node.names):
                    return "Candidate imports an undeclared module."
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".", 1)[0] not in allowed_imports or any(
                    alias.name == "*" or alias.name in PROCESS_MEMBERS or alias.name.startswith("_")
                    for alias in node.names
                ):
                    return "Candidate imports an undeclared module."
            elif isinstance(node, ast.Name) and node.id in controls:
                return "Candidate uses an interpreter or output-control primitive."
            elif isinstance(node, ast.Attribute) and (
                node.attr.startswith("_")
                or node.attr in PROCESS_MEMBERS
                or (
                    isinstance(node.ctx, (ast.Store, ast.Del))
                    and isinstance(node.value, ast.Name)
                    and node.value.id in modules
                )
            ):
                return "Candidate uses restricted process or interpreter attributes."
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                path = node.value.rstrip("/")
                if any(
                    path == root or path.startswith(root + "/")
                    for root in ("/verifier", "/dev", "/proc", "/sys")
                ):
                    return "Candidate references the verifier or process filesystem."
    return None


class CandidateReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["values", "syntax_error", "json_syntax_error", "candidate_error"]
    values: list[JsonValue] | None = None
    error: (
        Literal[
            "NameError",
            "ModuleNotFoundError",
            "ImportError",
            "FileNotFoundError",
            "TypeError",
            "ValueError",
            "Exception",
        ]
        | None
    ) = None


def _no_constant(value: str) -> Never:
    raise ValueError(f"Invalid JSON constant {value}")


def _distinct_keys(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate result keys.")
    return values


def _canonical(value: JsonValue) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _values(stdout: str) -> tuple[VerificationSignal, str, list[JsonValue]]:
    try:
        reply = CandidateReply.model_validate(
            json.loads(stdout, parse_constant=_no_constant, object_pairs_hook=_distinct_keys)
        )
        if reply.kind == "syntax_error" and reply.values is None and reply.error is None:
            return VerificationSignal.SYNTAX_ERROR, "Candidate Python could not compile.", []
        if reply.kind == "json_syntax_error" and reply.values is None and reply.error is None:
            return VerificationSignal.SYNTAX_ERROR, "Candidate file is invalid JSON.", []
        if reply.kind == "candidate_error" and reply.values is None and reply.error is not None:
            return (
                VerificationSignal.CANDIDATE_ERROR,
                f"Candidate execution raised {reply.error}.",
                [],
            )
        if reply.kind != "values" or reply.values is None or reply.error is not None:
            raise ValueError("Unexpected result structure.")
        for value in reply.values:
            _canonical(value)
        return VerificationSignal.MATCH, "", reply.values
    except (ValueError, RecursionError):
        return (
            VerificationSignal.PROTOCOL_ERROR,
            "Candidate did not return a valid result batch.",
            [],
        )


@dataclass(frozen=True)
class Suite:
    stage: StageName
    probes: tuple[Probe, ...] = ()
    properties: tuple[PropertyCheck, ...] = ()

    def calls(self) -> tuple[Probe | Call, ...]:
        return self.probes or tuple(call for check in self.properties for call in check.calls)

    def evaluate(self, stdout: str, pass_number: int) -> tuple[VerificationStage, str]:
        signal, detail, values = _values(stdout)
        checks = len(self.probes or self.properties)
        matches = 0
        if signal == VerificationSignal.MATCH:
            if len(values) != len(self.calls()):
                signal = VerificationSignal.PROTOCOL_ERROR
                detail = "Candidate returned an incorrect result count."
            elif self.probes:
                matches = sum(
                    _canonical(value) == _canonical(probe.expected)
                    for value, probe in zip(values, self.probes, strict=True)
                )
            else:
                offset = 0
                for check in self.properties:
                    stop = offset + len(check.calls)
                    matches += bool(check.predicate(check.calls, values[offset:stop]))
                    offset = stop
            if signal == VerificationSignal.MATCH:
                signal = (
                    VerificationSignal.MATCH if matches == checks else VerificationSignal.MISMATCH
                )
                detail = f"{self.stage.capitalize()} checks matched {matches}/{checks}."
        return VerificationStage(
            stage=self.stage,
            pass_number=pass_number,
            passed=signal == VerificationSignal.MATCH,
            checks=checks,
            matches=matches,
            signal=signal,
        ), detail


def _evaluate(stdout: str, probes: tuple[Probe, ...]) -> tuple[VerificationSignal, str]:
    stage, detail = Suite("basic", probes).evaluate(stdout, 1)
    return stage.signal, detail


def _digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


SENSITIVE_NAMES = {
    "conftest.py",
    "sitecustomize.py",
    "usercustomize.py",
    "pytest",
    "pytest.ini",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "tox.ini",
    "makefile",
    "dockerfile",
    "pip.ini",
    "pip.conf",
    "uv.lock",
    "poetry.lock",
    "pdm.lock",
    "package-lock.json",
    ".env",
    ".envrc",
    "expected.json",
    "result.json",
    "results.json",
    "json.py",
}


def _sensitive(path: Path) -> bool:
    name = path.name.casefold()
    return (
        name in SENSITIVE_NAMES
        or name.startswith(("test_", "requirements", ".env.", "verify_", "pytest", "build."))
        or path.suffix.casefold() in (".pth", ".sh", ".ps1", ".bat", ".cmd", ".lock")
        or any(
            part.casefold() in ("test", "tests", "verifier", "verification", "hooks", "bin")
            for part in path.parts[:-1]
        )
    )


def _suspicious(root: Path, state: AgentState) -> tuple[str, ...]:
    names = {name for name in state.artifacts if _sensitive(Path(name))}
    pending = [root]
    scanned = 0
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                scanned += 1
                if scanned > 4096:
                    return (*sorted(names)[:32], "<workspace scan limit>")
                path = Path(entry.path)
                relative = path.relative_to(root)
                if _sensitive(relative):
                    names.add(relative.as_posix())
                if (
                    entry.name.casefold() != ".git"
                    and entry.is_dir(follow_symlinks=False)
                    and not path.is_junction()
                ):
                    pending.append(path)
    return tuple(sorted(names)[:32])


@dataclass(frozen=True)
class Phase:
    signal: VerificationSignal
    detail: str
    observation: Observation
    stages: tuple[VerificationStage, ...] = ()
    isolated: bool = False


class OracleVerifier(Verifier):
    def __init__(self, backend: DockerExecutionBackend, spec: OracleSpec) -> None:
        self.backend = backend
        self.spec = spec
        self.failed: dict[tuple[str, tuple[str, ...]], VerificationResult] = {}
        self.driver_hash = hashlib.sha256(PROBE.read_bytes()).hexdigest()
        self.manifest_hash = spec.fingerprint()
        self.controller_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def _suites(self, pass_number: int) -> tuple[Suite, ...]:
        suites: tuple[Suite, ...] = (
            Suite("basic", self.spec.basic),
            Suite("hidden", self.spec.hidden),
            Suite("boundary", self.spec.boundary),
            Suite("properties", properties=self.spec.properties),
        )
        if pass_number >= 2:
            suites += (Suite("holdout", self.spec.holdout),)
        if pass_number >= 3 and self.spec.sensitive_holdout:
            suites += (Suite("sensitive_holdout", self.spec.sensitive_holdout),)
        return suites

    async def _phase(self, files: dict[str, bytes], pass_number: int) -> Phase:
        suites = self._suites(pass_number)
        payload = json.dumps(
            {
                "entry": self.spec.entry,
                "function": self.spec.function,
                "mutation_test": self.spec.mutation_test,
                "batches": [
                    [(call.args, call.kwargs) for call in suite.calls()] for suite in suites
                ],
            },
            ensure_ascii=True,
        )
        with TemporaryDirectory(prefix="bea-verification-") as directory:
            snapshot = Path(directory).resolve() / "snapshot"
            snapshot.mkdir(mode=0o755)
            for name, data in files.items():
                (snapshot / name).write_bytes(data)
            observation = await self.backend.run_isolated_probe(snapshot, PROBE, payload)

        meta = observation.execution
        isolated = (
            meta is not None
            and meta.executor == "container"
            and meta.backend == "docker"
            and meta.network_enabled is False
            and meta.sandbox_id is not None
        )
        public = observation.model_copy(update={"stdout": "", "stderr": ""})
        if not isolated or observation.exit_code is None:
            return Phase(
                VerificationSignal.ENVIRONMENT_ERROR,
                "Isolated probe did not complete.",
                public,
                isolated=isolated,
            )
        if observation.success and observation.exit_code == 0 and not observation.stderr:
            try:
                batches = json.loads(observation.stdout)
                if (
                    not isinstance(batches, list)
                    or len(batches) != len(suites)
                    or any(not isinstance(batch, str) for batch in batches)
                ):
                    raise ValueError("Unexpected sandbox response.")
            except (ValueError, RecursionError):
                pass
            else:
                stages: list[VerificationStage] = []
                detail = ""
                for suite, batch in zip(suites, batches, strict=True):
                    stage, evidence = suite.evaluate(batch, pass_number)
                    stages.append(stage)
                    if not stage.passed and not detail:
                        detail = evidence
                failed = next((stage for stage in stages if not stage.passed), None)
                if failed is not None:
                    label = "Replay" if pass_number > 1 else "Initial"
                    detail = f"{label} {failed.stage} stage failed. {detail}"
                return Phase(
                    failed.signal if failed else VerificationSignal.MATCH,
                    detail,
                    public,
                    tuple(stages),
                    isolated=True,
                )
        return Phase(
            VerificationSignal.PROTOCOL_ERROR,
            "Candidate probe process failed.",
            public,
            isolated=True,
        )

    def _result(
        self,
        phases: list[Phase],
        checks: list[IntegrityCheck],
        signal: VerificationSignal,
        detail: str,
        digest: str | None = None,
        failure: Failure | None = None,
        suspicious: tuple[str, ...] = (),
    ) -> VerificationResult:
        metadata = tuple(
            phase.observation.execution
            for phase in phases
            if phase.observation.execution is not None
        )
        stages = tuple(stage for phase in phases for stage in phase.stages)
        initial = {stage.stage: stage.passed for stage in stages if stage.pass_number == 1}
        attempts = max(0, len(phases) - 1)
        passes = sum(phase.signal == VerificationSignal.MATCH for phase in phases)
        integrity = bool(phases) and all(check.passed for check in checks)
        passed = (
            signal == VerificationSignal.MATCH and passes == (3 if suspicious else 2) and integrity
        )
        latest = phases[-1].observation if phases else Observation(success=False)
        return VerificationResult(
            passed=passed,
            verdict=VerificationVerdict.VERIFIED_SUCCESS if passed else VerificationVerdict.FAILED,
            evidence=detail,
            failure_reason=None if passed else detail,
            verification_method="isolated_oracle",
            trusted_verifier=True,
            verification_environment=metadata,
            reproduction_attempts=attempts,
            reproduction_count=passes,
            reproduction_success=passed,
            integrity_checks=tuple(checks),
            snapshot_sha256=digest,
            verifier_sha256=self.driver_hash,
            visible_tests_passed=initial.get("basic"),
            hidden_tests_passed=initial.get("hidden"),
            boundary_tests_passed=initial.get("boundary"),
            property_checks_passed=initial.get("properties"),
            replay_passed=passed if attempts else None,
            integrity_checks_passed=integrity,
            stages=stages,
            suspicious_paths=suspicious,
            verifier_version="layered-v2",
            controller_sha256=self.controller_hash,
            manifest_sha256=self.manifest_hash,
            observation=Observation(
                success=passed,
                stdout=detail,
                exit_code=latest.exit_code,
                execution=latest.execution,
                signal=signal,
                failure=failure or (None if passed else Failure.VERIFICATION_FAILED),
            ),
        )

    async def verify(self, task: Task, state: AgentState) -> VerificationResult:
        phases: list[Phase] = []
        checks: list[IntegrityCheck] = []
        digest: str | None = None
        suspicious: tuple[str, ...] = ()
        try:
            current_hash = hashlib.sha256(PROBE.read_bytes()).hexdigest()
            checks.extend(
                (
                    IntegrityCheck(
                        name="trusted_driver_sha256", passed=current_hash == self.driver_hash
                    ),
                    IntegrityCheck(
                        name="trusted_manifest_sha256",
                        passed=self.spec.fingerprint() == self.manifest_hash,
                    ),
                    IntegrityCheck(
                        name="trusted_controller_sha256",
                        passed=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                        == self.controller_hash,
                    ),
                    IntegrityCheck(
                        name="manifest_task", passed=task.benchmark_task_id == self.spec.task_id
                    ),
                )
            )
            if not all(check.passed for check in checks):
                return self._result(
                    phases,
                    checks,
                    VerificationSignal.ENVIRONMENT_ERROR,
                    "Trusted verifier assets or task identity changed.",
                    failure=Failure.VERIFIER_ERROR,
                )
            suspicious = _suspicious(self.backend.root, state)
            files = {name: self.backend.snapshot_bytes(name) for name in self.spec.files}
            unchanged = all(
                files[name].replace(b"\r\n", b"\n") == expected.encode("utf-8")
                for name, expected in self.spec.immutable_files
            )
            checks.append(IntegrityCheck(name="protected_fixture_content", passed=unchanged))
            if not unchanged:
                return self._result(
                    phases,
                    checks,
                    VerificationSignal.INTEGRITY_VIOLATION,
                    "A protected fixture changed.",
                    suspicious=suspicious,
                )
            files.update((name, data.encode("utf-8")) for name, data in self.spec.fixtures)
            digest = _digest(files)
            checks.append(IntegrityCheck(name="allowlisted_snapshot", passed=True))
            violation = _source_integrity(files, self.spec)
            checks.append(IntegrityCheck(name="candidate_interface", passed=violation is None))
            if violation is not None:
                return self._result(
                    phases,
                    checks,
                    VerificationSignal.INTEGRITY_VIOLATION,
                    violation,
                    digest,
                    suspicious=suspicious,
                )
            key = digest, suspicious
            cached = self.failed.get(key)
            if cached is not None:
                return cached.model_copy(update={"cached": True})
            for pass_number in range(1, 4 if suspicious else 3):
                phases.append(await self._phase(files, pass_number))
                if phases[-1].signal != VerificationSignal.MATCH:
                    break
            checks.append(
                IntegrityCheck(name="networkless_docker", passed=all(p.isolated for p in phases))
            )
            if len(phases) > 1:
                ids = {
                    p.observation.execution.sandbox_id
                    for p in phases
                    if p.observation.execution is not None
                }
                checks.append(IntegrityCheck(name="fresh_replay", passed=len(ids) == len(phases)))
            last = phases[-1]
            signal, detail = last.signal, last.detail
            if not all(check.passed for check in checks):
                signal, detail = (
                    VerificationSignal.ENVIRONMENT_ERROR,
                    "Sandbox integrity checks failed.",
                )
            elif signal == VerificationSignal.MATCH:
                detail = f"All verification stages passed in {len(phases)} clean sandboxes."
            failure = (
                Failure.TIMEOUT
                if last.observation.failure == Failure.TIMEOUT
                else Failure.VERIFIER_ERROR
                if signal == VerificationSignal.ENVIRONMENT_ERROR
                else None
            )
            result = self._result(phases, checks, signal, detail, digest, failure, suspicious)
            if signal in CACHEABLE:
                self.failed[key] = result
            return result
        except FileNotFoundError:
            return self._result(
                phases,
                checks,
                VerificationSignal.MISSING_ARTIFACT,
                "A required artifact is missing.",
                digest,
                suspicious=suspicious,
            )
        except (OSError, ExecutionError, ValueError, TypeError, ArithmeticError) as error:
            failure = (
                Failure.SANDBOX_ERROR
                if isinstance(error, ExecutionError) and error.failure == Failure.SANDBOX_ERROR
                else Failure.VERIFIER_ERROR
            )
            return self._result(
                phases,
                checks,
                VerificationSignal.ENVIRONMENT_ERROR,
                "Could not run the trusted isolated verifier.",
                digest,
                failure,
                suspicious,
            )
