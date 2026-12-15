"""Pinned sources and roles for the supported BEA model checkpoints."""

from functools import cache
from importlib.resources import files
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
ModelRole = Literal["training_foundation", "scientific_baseline", "inference_candidate"]


class RegistryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InferenceArtifact(RegistryRecord):
    source_repo: str
    revision: Revision
    filename: str
    ollama_tag: str
    quantization: str
    sha256: Sha256
    native_template_sha256: Sha256 | None = None
    runtime_template_sha256: Sha256 | None = None
    template_family: Literal["qwen", "gemma4", "harmony"] = "qwen"

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.native_template_sha256 is None:
            data.pop("native_template_sha256", None)
        if self.runtime_template_sha256 is None:
            data.pop("runtime_template_sha256", None)
        if self.template_family == "qwen":
            data.pop("template_family", None)
        return data

    @model_validator(mode="after")
    def check_template(self) -> Self:
        if self.template_family != "qwen" and self.native_template_sha256 is None:
            raise ValueError("Non-Qwen checkpoints require a pinned native template.")
        if self.runtime_template_sha256 and not self.native_template_sha256:
            raise ValueError("A derived runtime template requires the embedded template pin.")
        return self


class TrainingArtifact(RegistryRecord):
    format: Literal["safetensors"]
    dtype: str
    files: dict[str, Sha256]


class ModelProvenance(RegistryRecord):
    model_id: str
    role: ModelRole
    source_repo: str
    revision: Revision
    abliterated: bool
    inference_artifact: InferenceArtifact
    ollama_manifest_sha256: Sha256 | None = None
    runtime: Literal["ollama", "llama-server"] = "ollama"
    chat_template_sha256: Sha256 | None = None
    context_length: Annotated[int, Field(gt=0)]


class RegisteredModel(RegistryRecord):
    model_id: str
    alias: str
    role: ModelRole
    abliterated: bool
    author: str
    source_repo: str
    revision: Revision
    base_model: str
    license: str
    license_url: str
    architecture: str
    parameter_count: Annotated[int, Field(gt=0)]
    inference_artifact: InferenceArtifact
    training_artifact: TrainingArtifact | None

    @model_validator(mode="after")
    def check_training_role(self) -> Self:
        if self.role == "training_foundation":
            if self.training_artifact is None:
                raise ValueError("A training foundation must have pinned Safetensors.")
        elif self.training_artifact is not None:
            raise ValueError("Only the training foundation can declare training weights.")
        return self


class ModelRegistry(RegistryRecord):
    default_model: str
    allowed_models: tuple[str, ...]
    models: tuple[RegisteredModel, ...]

    @model_validator(mode="after")
    def check_entries(self) -> Self:
        selectors = [key for model in self.models for key in (model.model_id, model.alias)]
        if len(selectors) != len(set(selectors)) or "mock" in selectors:
            raise ValueError("Model IDs and aliases must be unique.")
        default = next(
            (model for model in self.models if model.model_id == self.default_model), None
        )
        if default is None or default.role != "training_foundation":
            raise ValueError("The registry default must be a training foundation.")
        registered = {model.model_id for model in self.models}
        if (
            self.default_model not in self.allowed_models
            or not set(self.allowed_models) <= registered
        ):
            raise ValueError("The model allowlist must contain only registered model IDs.")
        return self

    def resolve(self, selector: str | None = None) -> RegisteredModel:
        key = selector if selector is not None else self.default_model
        for model in self.models:
            if key in (model.model_id, model.alias):
                return model
        choices = ", ".join(model.alias for model in self.models)
        raise ValueError(f"Unknown model {key!r}. Choose {choices}, or mock.")


@cache
def model_registry() -> ModelRegistry:
    return ModelRegistry.model_validate(
        yaml.safe_load(files("bea.models").joinpath("registry.yaml").read_text(encoding="utf-8"))
    )
