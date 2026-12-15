"""Compose the configured model, verifier, tools, and storage."""

from bea.core.actions import Action
from bea.core.agent import Agent
from bea.core.config import Config, ModelConfig
from bea.execution.base import ExecutionBackend
from bea.execution.docker import DockerExecutionBackend
from bea.execution.local import LocalExecutionBackend
from bea.models.base import ModelBackend, ModelError
from bea.models.llama import LlamaModel, attest_llama
from bea.models.mock import MockModel
from bea.models.qwen import QwenModel, attest_model
from bea.models.registry import ModelProvenance
from bea.tools.registry import ToolRegistry
from bea.trajectories.storage import JsonStorage
from bea.verification.command import CommandVerifier
from bea.verification.oracle import OracleVerifier
from bea.verification.spec import OracleSpec


def model_provenance(config: ModelConfig) -> ModelProvenance:
    if config.provider == "llama":
        return attest_llama(config)
    if config.provider == "qwen":
        return attest_model(config)
    raise ModelError("Select an installed registered checkpoint to verify.")


def build_agent(
    config: Config,
    model: ModelBackend | None = None,
    *,
    oracle: OracleSpec | None = None,
    tools: ToolRegistry | None = None,
) -> Agent:
    backend: ExecutionBackend
    if config.execution.backend == "docker":
        backend = DockerExecutionBackend(config.execution)
    else:
        backend = LocalExecutionBackend(config.execution)
    registry = tools or ToolRegistry(batch_source_reads=config.agent.reasoning.batch_source_reads)
    if not backend.process_tools_enabled:
        raise ValueError("Local execution needs --trust-workspace or scope.trusted_processes.")
    if not registry.available(backend):
        raise ValueError("No tools are available in the configured execution scope.")
    directory = config.trajectory.directory.resolve()
    if config.trajectory.enabled and directory.is_relative_to(backend.context.policy.workspace):
        raise ValueError("Choose a trajectory directory outside the agent workspace.")
    if model is None:
        if config.model.provider in ("qwen", "llama"):
            adapter = LlamaModel if config.model.provider == "llama" else QwenModel
            model = adapter(
                config.model,
                registry,
                backend,
                provenance=model_provenance(config.model),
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
