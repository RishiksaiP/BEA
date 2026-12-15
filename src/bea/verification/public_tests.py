"""Optional public reference check using the existing isolated candidate probe."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID

from bea.core.contracts import (
    ObservedSource,
    ProjectPythonChecks,
    PublicContract,
    PublicPythonExamples,
    PythonTestInterface,
)
from bea.core.observations import (
    Failure,
    Observation,
    ProjectVerificationReceipt,
    VerificationResult,
    VerificationSignal,
    VerificationVerdict,
)
from bea.core.state import Task
from bea.core.test_quality import PublicExampleResult, PublicTestResult
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.managed.handoff import capture
from bea.verification.oracle import PROBE, _canonical, _values
from bea.verification.public_mismatch import describe_public_mismatch
from bea.verification.spec import FILENAME


async def check_project_examples(
    backend: DockerExecutionBackend,
    task: Task,
    task_id: UUID,
    scope: ProjectPythonChecks,
) -> VerificationResult:
    """Run public, operator-declared boundary examples on one detached project revision."""
    pending = tuple(rule for rule in scope.exports if rule.examples)
    detail = "Public project verification requires complete source and an isolated result."
    original = None
    evaluator = None
    observation = Observation(success=False, failure=Failure.VERIFIER_ERROR, stderr=detail)
    if pending:
        try:
            original = capture(backend.root)
            if any(rule.path not in original.files for rule in pending):
                raise ValueError("Public project export file is missing.")
            evaluator = PROBE.read_bytes()
            with TemporaryDirectory(prefix="bea-project-examples-") as directory:
                root = Path(directory).resolve()
                snapshot = root / "project"
                probe = root / "probe.py"
                probe.write_bytes(evaluator)
                for name, content in original.files.items():
                    target = snapshot / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content.encode())
                payload = json.dumps(
                    {
                        "projects": [
                            {
                                "entry": rule.path,
                                "function": rule.function,
                                "batches": [
                                    [(example.args, example.kwargs) for example in rule.examples]
                                ],
                            }
                            for rule in pending
                        ]
                    },
                    allow_nan=False,
                )
                observation = await backend.run_isolated_probe(snapshot, probe, payload)
                if capture(backend.root).sha256 != original.sha256:
                    raise ValueError("Project source changed while the boundary checks ran.")
                if PROBE.read_bytes() != evaluator:
                    raise ValueError("The boundary evaluator changed during verification.")
        except (ExecutionError, OSError, ValueError) as error:
            observation = Observation(
                success=False,
                stderr=str(error),
                failure=error.failure
                if isinstance(error, ExecutionError) and error.failure == Failure.SANDBOX_ERROR
                else Failure.VERIFIER_ERROR,
            )
    policy = backend.context.policy
    execution = observation.execution
    failed: list[str] = []
    labels = tuple(f"{rule.path}::{rule.function}" for rule in pending)
    receipt = None
    if (
        original is not None
        and evaluator is not None
        and policy.image_id
        and observation.success
        and execution is not None
        and execution.executor == "container"
        and execution.network_enabled is False
        and observation.exit_code == 0
        and not observation.stderr
    ):
        try:
            batches = json.loads(observation.stdout)
        except ValueError:
            batches = None
        if not isinstance(batches, list) or len(batches) != len(pending):
            failed.extend(labels)
        else:
            for rule, label, batch in zip(pending, labels, batches, strict=True):
                if not isinstance(batch, list) or len(batch) != 1 or not isinstance(batch[0], str):
                    failed.append(label)
                    continue
                signal, _, values = _values(batch[0])
                if signal != VerificationSignal.MATCH or len(values) != len(rule.examples):
                    failed.append(label)
                    continue
                mismatched = [
                    str(index)
                    for index, (value, example) in enumerate(
                        zip(values, rule.examples, strict=True), 1
                    )
                    if _canonical(value) != _canonical(example.expected)
                ]
                if mismatched:
                    failed.append(label + " public examples " + ", ".join(mismatched))
        receipt = ProjectVerificationReceipt(
            task_id=task_id,
            specification_sha256=hashlib.sha256(task.model_dump_json().encode()).hexdigest(),
            workspace_sha256=original.sha256,
            artifacts=original.hashes,
            evaluator_sha256=hashlib.sha256(evaluator).hexdigest(),
            policy_sha256=hashlib.sha256(policy.model_dump_json().encode()).hexdigest(),
            image_id=policy.image_id,
            stdout_sha256=hashlib.sha256(observation.stdout.encode()).hexdigest(),
            stderr_sha256=hashlib.sha256(observation.stderr.encode()).hexdigest(),
            checks=labels,
            failed=tuple(failed),
        )
        detail = (
            "Public project boundary checks passed."
            if not failed
            else ("Public boundary checks failed: " + "; ".join(failed))
        )
    passed = receipt is not None and not failed
    # The public probe is reusable evidence. Private acceptance remains separate.
    return VerificationResult(
        passed=passed,
        evidence=detail,
        observation=observation,
        project_receipt=receipt,
        verdict=VerificationVerdict.COMMAND_PASSED if passed else VerificationVerdict.FAILED,
        failure_reason=None if passed else detail,
    )


def public_example_cache_key(
    backend: ExecutionBackend, examples: PublicPythonExamples, content: str
) -> str | None:
    if not isinstance(backend, DockerExecutionBackend):
        return None
    try:
        source = hashlib.sha256(content.encode()).digest()
        driver = hashlib.sha256(PROBE.read_bytes()).digest()
    except (OSError, UnicodeError):
        return None
    policy = backend.context.policy.model_dump_json(exclude={"workspace"}).encode()
    return hashlib.sha256(
        b"\0".join(
            (b"public-mismatch-v1", source, driver, policy, examples.model_dump_json().encode())
        )
    ).hexdigest()


async def check_public_examples(
    backend: ExecutionBackend, examples: PublicPythonExamples, content: str
) -> PublicExampleResult:
    """Check proposed bytes in a separate, single-file Docker snapshot."""
    unavailable = PublicExampleResult(
        status="unavailable", detail="Public examples require an available isolated Docker probe."
    )
    if not isinstance(backend, DockerExecutionBackend):
        return unavailable
    try:
        data = content.encode("utf-8")
    except UnicodeError:
        return PublicExampleResult(
            status="rejected", detail="The proposed source is not valid UTF-8."
        )
    if len(data) > 65536:
        return PublicExampleResult(
            status="rejected", detail="Public examples limit source to 64 KiB."
        )
    payload = json.dumps(
        {
            "entry": examples.path,
            "function": examples.function,
            "batches": [[(example.args, example.kwargs) for example in examples.examples]],
        },
        allow_nan=False,
    )
    started = perf_counter()
    cleanup = PublicExampleResult(
        status="sandbox_error", detail="Public example sandbox cleanup failed."
    )
    try:
        with TemporaryDirectory(prefix="bea-public-examples-") as directory:
            snapshot = Path(directory).resolve()
            (snapshot / examples.path).write_bytes(data)
            observation = await backend.run_isolated_probe(snapshot, PROBE, payload)
    except (ExecutionError, OSError) as error:
        result = (
            cleanup
            if isinstance(error, ExecutionError) and error.failure == Failure.SANDBOX_ERROR
            else unavailable
        )
        return result.model_copy(update={"elapsed_ms": (perf_counter() - started) * 1000})
    elapsed = (perf_counter() - started) * 1000
    if observation.failure == Failure.SANDBOX_ERROR:
        return cleanup.model_copy(update={"elapsed_ms": elapsed})
    execution = observation.execution
    if (
        not observation.success
        or observation.exit_code != 0
        or observation.stderr
        or execution is None
        or execution.backend != "docker"
        or execution.executor != "container"
        or execution.network_enabled
        or not execution.sandbox_id
    ):
        return unavailable.model_copy(update={"elapsed_ms": elapsed})
    try:
        batches = json.loads(observation.stdout)
    except (ValueError, RecursionError):
        batches = None
    if not isinstance(batches, list) or len(batches) != 1 or not isinstance(batches[0], str):
        return unavailable.model_copy(update={"elapsed_ms": elapsed})
    signal, detail, values = _values(batches[0])
    if signal != VerificationSignal.MATCH:
        return PublicExampleResult(
            status="rejected", detail=f"Public examples: {detail}", elapsed_ms=elapsed
        )
    if len(values) != len(examples.examples):
        return PublicExampleResult(
            status="rejected",
            detail="Public examples returned an incorrect result count.",
            elapsed_ms=elapsed,
        )
    for index, (value, example) in enumerate(zip(values, examples.examples, strict=True), start=1):
        if _canonical(value) != _canonical(example.expected):
            return PublicExampleResult(
                status="rejected",
                detail=f"Public example {index} did not return its declared expected result.",
                elapsed_ms=elapsed,
                mismatch=describe_public_mismatch(index, example, value),
            )
    return PublicExampleResult(
        status="passed", detail="All declared public examples passed.", elapsed_ms=elapsed
    )


async def check_public_test(
    backend: ExecutionBackend,
    contract: PublicContract,
    sources: dict[str, ObservedSource],
    path: str,
    content: str,
) -> PublicTestResult | None:
    if not contract.public_reference:
        return None
    unavailable = PublicTestResult(status="unavailable", detail="Public reference unavailable.")
    source = sources.get(contract.public_reference)
    if (
        not isinstance(backend, DockerExecutionBackend)
        or not FILENAME.fullmatch(path)
        or source is None
        or source.path != contract.public_reference
        or source.path not in backend.scope.protected_paths
    ):
        return unavailable
    expression = source.text.strip()
    if (
        len(expression) > 4096
        or hashlib.sha256(expression.encode()).hexdigest() != contract.public_reference_sha256
    ):
        return unavailable
    try:
        if not isinstance(ast.parse(expression, mode="eval").body, ast.Lambda):
            return unavailable
    except (SyntaxError, ValueError, RecursionError):
        return unavailable
    interface = contract.python_interface or PythonTestInterface()
    payload = json.dumps(
        {
            "entry": path,
            "function": interface.name,
            "mutation_test": True,
            "batches": [[[[expression], {}]]],
        }
    )
    started = perf_counter()
    try:
        with TemporaryDirectory(prefix="bea-public-reference-") as directory:
            snapshot = Path(directory).resolve()
            (snapshot / path).write_bytes(content.encode())
            observation = await backend.run_isolated_probe(snapshot, PROBE, payload)
    except (ExecutionError, OSError) as error:
        if isinstance(error, ExecutionError) and error.failure == Failure.SANDBOX_ERROR:
            return PublicTestResult(
                status="sandbox_error", detail="Public reference sandbox cleanup failed."
            )
        return unavailable
    elapsed = (perf_counter() - started) * 1000
    if observation.failure == Failure.SANDBOX_ERROR:
        return PublicTestResult(
            status="sandbox_error",
            detail="Public reference sandbox cleanup failed.",
            elapsed_ms=elapsed,
        )
    execution = observation.execution
    if (
        not observation.success
        or observation.exit_code != 0
        or observation.stderr
        or execution is None
        or execution.backend != "docker"
        or execution.executor != "container"
        or execution.network_enabled
        or execution.sandbox_id is None
    ):
        return unavailable.model_copy(update={"elapsed_ms": elapsed})
    try:
        batch = json.loads(observation.stdout)
    except (ValueError, RecursionError):
        return unavailable.model_copy(update={"elapsed_ms": elapsed})
    if not isinstance(batch, list) or len(batch) != 1 or not isinstance(batch[0], str):
        return unavailable.model_copy(update={"elapsed_ms": elapsed})
    signal, _, values = _values(batch[0])
    if signal == VerificationSignal.MATCH and len(values) == 1 and values[0] is True:
        return PublicTestResult(
            status="passed",
            detail="The test accepted the declared public reference.",
            elapsed_ms=elapsed,
        )
    return PublicTestResult(
        status="rejected",
        detail="The test did not accept the declared public reference.",
        elapsed_ms=elapsed,
    )
