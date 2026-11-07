"""Optional public reference check using the existing isolated candidate probe."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bea.core.contracts import ObservedSource, PublicContract, PythonTestInterface
from bea.core.observations import Failure, VerificationSignal
from bea.core.test_quality import PublicTestResult
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.verification.oracle import PROBE, _values
from bea.verification.spec import FILENAME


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
