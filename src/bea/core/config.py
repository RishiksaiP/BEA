"""YAML configuration with explicit environment overrides."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from bea.core.actions import ShortText
from bea.core.contracts import PublicContract
from bea.execution.base import AuthorizationScope
from bea.execution.policy import BackendName, NetworkPolicy, ResourceLimits
from bea.models.registry import RegisteredModel, model_registry


class SettingsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(SettingsSection):
    name: Literal["BEA"] = "BEA"
    version: Literal["0.1", "0.2"] = "0.2"


class ModelConfig(SettingsSection):
    provider: Literal["mock", "qwen", "llama"] = "qwen"
    model_id: ShortText | None = None
    allowed_models: tuple[ShortText, ...] | None = None
    model_file: Path | None = None
    api_key_env: Annotated[str, Field(pattern=r"^[A-Z_][A-Z0-9_]*$")] = "BEA_LLAMA_API_KEY"
    # Historical trajectory configurations contained the raw Ollama tag and bit width.
    model_name: ShortText | None = None
    quantization: Literal["4bit"] | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.2
    max_new_tokens: Annotated[int, Field(ge=64, le=4096)] = 2048
    endpoint: str = "http://127.0.0.1:11434"
    timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 120
    seed: int = 42

    @field_validator("endpoint")
    @classmethod
    def local_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != "http"
            or url.hostname not in ("127.0.0.1", "::1")
            or url.port is None
            or url.username is not None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("use an HTTP loopback inference origin")
        return value.rstrip("/")

    def registered_model(self) -> RegisteredModel:
        if self.model_name is not None:
            raise ValueError("Replace model_name or BEA_MODEL_NAME with a registry model_id.")
        registry = model_registry()
        record = registry.resolve(self.model_id)
        allowed = (
            self.allowed_models if self.allowed_models is not None else registry.allowed_models
        )
        eligible = {entry.model_id for entry in registry.models if entry.abliterated}
        if not set(allowed) <= eligible:
            raise ValueError("Model allowlist entries must be registered abliterated models.")
        if not record.abliterated or record.model_id not in allowed:
            raise ValueError("The selected checkpoint is not an allowed abliterated BEA model.")
        return record

    def select(self, selector: str) -> None:
        self.model_id = None if selector == "mock" else model_registry().resolve(selector).model_id
        self.provider = (
            "mock" if selector == "mock" else ("llama" if self.provider == "llama" else "qwen")
        )
        self.model_name = None
        self.quantization = None


class ReasoningConfig(SettingsSection):
    legacy: bool = False
    hypotheses: bool = True
    progress_guard: bool = True
    repetition_guard: bool = True
    compressed_context: bool = True
    action_scoring: bool = True
    artifact_validation_v2: bool = True
    artifact_context_v2: bool = True
    artifact_output_tokens: Annotated[int | None, Field(ge=128, le=4096)] = None
    audit_workflow: Literal[False, True, "focused"] = False
    test_generation: Literal["legacy", "compact", "adaptive", "repair"] = "legacy"
    path_reporting_recovery: bool = False
    test_adequacy: bool = False
    rewrite_recovery: bool = False
    audit_consistency: bool = False
    minimal_recovery: bool = False
    compact_behavior_tests: bool = False
    minimal_audit_correction: bool = False

    def corrects_audit(self, contract: PublicContract) -> bool:
        return (
            self.minimal_audit_correction
            and contract.audit_report
            and (contract.shortest_evidence or not contract.location_is_path)
        )

    def tracks_candidate(self, contract: PublicContract) -> bool:
        return (self.minimal_recovery and not contract.audit_report) or self.corrects_audit(
            contract
        )


class AgentConfig(SettingsSection):
    max_steps: Annotated[int, Field(ge=1, le=100)] = 20
    max_failures: Annotated[int, Field(ge=1, le=100)] = 5
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)


class ExecutionConfig(SettingsSection):
    backend: BackendName = "docker"
    workspace: Path = Path("workspace")
    command_timeout_seconds: Annotated[
        float,
        Field(
            gt=0,
            le=600,
            validation_alias=AliasChoices("command_timeout_seconds", "timeout_seconds"),
        ),
    ] = 60
    output_limit_bytes: Annotated[int, Field(ge=256, le=65536)] = 8192
    scope: AuthorizationScope = Field(default_factory=AuthorizationScope)
    network: NetworkPolicy = Field(default_factory=NetworkPolicy)
    resources: ResourceLimits = Field(default_factory=ResourceLimits)
    image: Annotated[str, Field(pattern=r"^[a-z0-9][a-zA-Z0-9_.:/@-]{0,249}$")] = (
        "bea-execution:0.2"
    )


class TrajectoryConfig(SettingsSection):
    directory: Path = Path("trajectories")
    enabled: bool = True


class Config(SettingsSection):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    trajectory: TrajectoryConfig = Field(default_factory=TrajectoryConfig)


ENV_OVERRIDES = (
    ("BEA_MODEL_PROVIDER", "model", "provider"),
    ("BEA_MODEL_ID", "model", "model_id"),
    ("BEA_MODEL_NAME", "model", "model_name"),
    ("BEA_MODEL_FILE", "model", "model_file"),
    ("BEA_OLLAMA_ENDPOINT", "model", "endpoint"),
    ("BEA_LLAMA_ENDPOINT", "model", "endpoint"),
    ("BEA_WORKSPACE", "execution", "workspace"),
    ("BEA_EXECUTION_BACKEND", "execution", "backend"),
    ("BEA_MAX_STEPS", "agent", "max_steps"),
    ("BEA_MAX_FAILURES", "agent", "max_failures"),
    ("BEA_TRAJECTORY_DIRECTORY", "trajectory", "directory"),
    ("BEA_TRAJECTORY_ENABLED", "trajectory", "enabled"),
)


def load_config(path: Path | None = None, environ: Mapping[str, str] | None = None) -> Config:
    if environ is None:
        environ = os.environ
    raw = {} if path is None else yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    for variable, section, key in ENV_OVERRIDES:
        if variable in environ:
            values = raw.setdefault(section, {})
            if not isinstance(values, dict):
                raise ValueError(f"{section} must be a YAML mapping")
            values[key] = environ[variable]
    return Config.model_validate(raw)
