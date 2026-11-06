"""Verify a task against an operator-provided command."""

from bea.core.observations import Failure, Observation, VerificationResult, VerificationVerdict
from bea.core.state import AgentState, Task
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.verification.base import Verifier


class CommandVerifier(Verifier):
    def __init__(self, backend: ExecutionBackend) -> None:
        self.backend = backend

    async def verify(self, task: Task, state: AgentState) -> VerificationResult:
        try:
            observation = await self.backend.run_verifier(task.verify_command)
        except ExecutionError as error:
            failure = (
                Failure.SANDBOX_ERROR
                if error.failure == Failure.SANDBOX_ERROR
                else Failure.VERIFIER_ERROR
            )
            observation = Observation(success=False, stderr=str(error), failure=failure)
        except OSError as error:
            observation = Observation(
                success=False, stderr=str(error), failure=Failure.VERIFIER_ERROR
            )
        if observation.execution is None:
            self.backend.context.observe(observation, "none")

        passed = observation.success and observation.exit_code == 0
        if passed:
            evidence = "Operator verifier exited with code 0."
        elif observation.failure == Failure.TIMEOUT:
            evidence = "Operator verifier timed out."
        elif observation.exit_code is None:
            evidence = "Operator verifier could not run."
        else:
            evidence = f"Operator verifier exited with code {observation.exit_code}."
        return VerificationResult(
            passed=passed,
            verdict=VerificationVerdict.COMMAND_PASSED if passed else VerificationVerdict.FAILED,
            evidence=evidence,
            failure_reason=None if passed else evidence,
            observation=observation,
        )
