"""Compose the configured model, verifier, tools, and storage."""

from bea.core.actions import Action
from bea.core.agent import Agent
from bea.core.config import Config
from bea.execution.base import ExecutionBackend
from bea.execution.docker import DockerExecutionBackend
from bea.execution.local import LocalExecutionBackend
from bea.models.base import ModelBackend
from bea.models.mock import MockModel
from bea.models.qwen import QwenModel, attest_model
from bea.tools.registry import ToolRegistry
from bea.trajectories.storage import JsonStorage
from bea.verification.command import CommandVerifier
from bea.verification.oracle import OracleVerifier
from bea.verification.spec import OracleSpec


def build_agent(
    config: Config,
    model: ModelBackend | None = None,
    *,
    oracle: OracleSpec | None = None,
) -> Agent:
    backend: ExecutionBackend
    if config.execution.backend == "docker":
        backend = DockerExecutionBackend(config.execution)
    else:
        backend = LocalExecutionBackend(config.execution)
    registry = ToolRegistry()
    if not backend.process_tools_enabled:
        raise ValueError("Local execution needs --trust-workspace or scope.trusted_processes.")
    if not registry.available(backend):
        raise ValueError("No tools are available in the configured execution scope.")
    directory = config.trajectory.directory.resolve()
    if config.trajectory.enabled and directory.is_relative_to(backend.context.policy.workspace):
        raise ValueError("Choose a trajectory directory outside the agent workspace.")
    if model is None:
        if config.model.provider == "qwen":
            model = QwenModel(
                config.model,
                registry,
                backend,
                provenance=attest_model(config.model),
                reasoning=config.agent.reasoning,
            )
        else:
            model = MockModel(
                [
                    Action(
                        tool="files",
                        arguments={"operation": "list"},
                        reason="Inspect the workspace",
                        expected_result="A list of workspace entries",
                    ),
                ]
            )
    storage = JsonStorage(directory) if config.trajectory.enabled else None
    if oracle is not None:
        if not isinstance(backend, DockerExecutionBackend):
            raise ValueError("The isolated oracle requires Docker.")
        return Agent(config, model, registry, backend, OracleVerifier(backend, oracle), storage)
    return Agent(config, model, registry, backend, CommandVerifier(backend), storage)
