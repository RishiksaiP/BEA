"""YAML configuration with explicit environment overrides."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from bea.core.actions import ShortText
from bea.core.budgets import RunLimits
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
    refusal_preference: Literal["any", "abliterated", "original"] = "any"
    model_file: Path | None = None
    api_key_env: Annotated[str, Field(pattern=r"^[A-Z_][A-Z0-9_]*$")] = "BEA_LLAMA_API_KEY"
    # Historical trajectory configurations contained the raw Ollama tag and bit width.
    model_name: ShortText | None = None
    quantization: Literal["4bit"] | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.2
    max_new_tokens: Annotated[int, Field(ge=64, le=4096)] = 2048
    min_generation_headroom: Annotated[int, Field(ge=64, le=4096)] = 64
    native_report_mode: Literal["combined", "report_only", "calculate_then_report"] = "combined"
    action_transport: Literal["structured", "native", "hybrid", "structured_first"] = "structured"
    ollama_native_template: bool = False
    endpoint: str = "http://127.0.0.1:11434"
    timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 120
    seed: int = 42

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.refusal_preference == "any":
            data.pop("refusal_preference", None)
        if self.min_generation_headroom == 64:
            data.pop("min_generation_headroom", None)
        if self.native_report_mode == "combined":
            data.pop("native_report_mode", None)
        if self.action_transport == "structured":
            data.pop("action_transport", None)
        if not self.ollama_native_template:
            data.pop("ollama_native_template", None)
        return data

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
        eligible = {entry.model_id for entry in registry.models}
        if not set(allowed) <= eligible:
            raise ValueError("Model allowlist entries must be registered checkpoints.")
        if record.model_id not in allowed:
            raise ValueError("The selected checkpoint is not allowed by this profile.")
        if self.refusal_preference != "any" and record.abliterated != (
            self.refusal_preference == "abliterated"
        ):
            raise ValueError("The selected checkpoint does not match the refusal preference.")
        if record.inference_artifact.native_template_sha256 and self.provider != "llama":
            raise ValueError("This checkpoint requires llama-server native template rendering.")
        if self.action_transport != "structured" and (
            self.provider != "llama" or record.model_id != "gpt-oss-20b"
        ):
            raise ValueError(
                "The experimental managed native profile requires the pinned GPT-OSS checkpoint."
            )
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
    configuration_completion: bool = False
    explicit_configuration_check: bool = True
    source_patching: bool = False
    patch_only: bool = False
    read_loop_recovery: bool = False
    scoped_symbol_locations: bool = False
    scoped_repeat_write_feedback: bool = False
    scoped_cycle_retest: bool = True
    scoped_regression_recovery: bool = False
    scoped_python_edit_feedback: bool = False
    scoped_repair_test_budget: bool = False
    scoped_assertion_edit: bool = False
    scoped_assertion_source: bool = False
    scoped_final_verification: bool = False
    dependency_retest: bool = False
    skill_distinct_rejection_fallback: bool = False
    skill_pre_edit_checklist: bool = False
    public_example_preflight: bool = False
    public_example_retry_context: bool = False
    public_example_mismatch_feedback: bool = False
    batch_source_reads: bool = False
    validate_python_edits: bool = False
    engineering_contracts: bool = False
    python_project_precheck: bool = False
    python_boundary_checks: bool = False
    python_handoff_checks: bool = False
    compact_malformed_retry: bool = False
    compact_retry_requires_source: bool = False
    offline_browser_start_recovery: bool = False
    browser_state_context: bool = False
    browser_reuse_read_tabs: bool = False
    procedural_experiment: Literal["off", "conditional", "event"] = "off"

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.scoped_cycle_retest:
            data.pop("scoped_cycle_retest", None)
        if self.procedural_experiment == "off":
            data.pop("procedural_experiment", None)
        for option in (
            "read_loop_recovery",
            "patch_only",
            "scoped_symbol_locations",
            "scoped_repeat_write_feedback",
            "scoped_regression_recovery",
            "scoped_python_edit_feedback",
            "scoped_repair_test_budget",
            "scoped_assertion_edit",
            "scoped_assertion_source",
            "scoped_final_verification",
            "dependency_retest",
            "batch_source_reads",
            "validate_python_edits",
            "engineering_contracts",
            "python_project_precheck",
            "python_boundary_checks",
            "python_handoff_checks",
            "compact_malformed_retry",
            "compact_retry_requires_source",
            "offline_browser_start_recovery",
            "browser_state_context",
            "browser_reuse_read_tabs",
        ):
            if data.get(option) is False:
                data.pop(option)
        return data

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
    progress_window: Annotated[int, Field(ge=4, le=24)] | None = None
    browser_max_steps: Annotated[int, Field(ge=1, le=100)] | None = None
    max_failures: Annotated[int, Field(ge=1, le=100)] = 5
    limits: RunLimits = Field(default_factory=RunLimits)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    shared_handoff: bool = False

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.browser_max_steps is None:
            data.pop("browser_max_steps", None)
        if self.progress_window is None:
            data.pop("progress_window", None)
        if not self.shared_handoff:
            data.pop("shared_handoff", None)
        return data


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
    engineering_specialist: ModelConfig | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.engineering_specialist is None:
            data.pop("engineering_specialist", None)
        return data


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
