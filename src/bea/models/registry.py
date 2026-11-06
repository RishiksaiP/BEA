"""Pinned sources and roles for the supported BEA model checkpoints."""

from functools import cache
from importlib.resources import files
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
ModelRole = Literal["training_foundation", "scientific_baseline"]


class RegistryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InferenceArtifact(RegistryRecord):
    source_repo: str
    revision: Revision
    filename: str
    ollama_tag: str
    quantization: str
    sha256: Sha256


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
            if not self.abliterated or self.training_artifact is None:
                raise ValueError("A training foundation must have abliterated Safetensors.")
        elif self.abliterated or self.training_artifact is not None:
            raise ValueError("The official baseline is for scientific comparison.")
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
            raise ValueError("The registry default must be the abliterated training foundation.")
        abliterated = {model.model_id for model in self.models if model.abliterated}
        if (
            self.default_model not in self.allowed_models
            or not set(self.allowed_models) <= abliterated
        ):
            raise ValueError("The model allowlist must contain only abliterated registry IDs.")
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
