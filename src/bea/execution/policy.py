"""Execution policy and evidence shared by both backends."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

BackendName = Literal["local", "docker"]
Executor = Literal["controller", "host", "container", "none"]


class ResourceLimits(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    memory: Annotated[str, Field(pattern=r"^(?:[1-9][0-9]{0,3}m|[1-9][0-9]?g)$")] = "2g"
    cpus: Annotated[float, Field(ge=0.1, le=64)] = 2
    pids: Annotated[int, Field(ge=16, le=4096)] = 256


class NetworkPolicy(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    enabled: Literal[False] = False


class ExecutionPolicy(BaseModel, frozen=True):
    backend: BackendName
    workspace: Path
    timeout_seconds: float
    isolated: bool
    network_enabled: bool | None
    resources: ResourceLimits | None = None
    image: str | None = None
    image_id: str | None = None
    engine_version: str | None = None
    workspace_read_only: bool | None = None


class ExecutionMetadata(BaseModel, frozen=True):
    backend: BackendName
    executor: Executor
    sandbox_id: str | None = None
    network_enabled: bool | None
    timeout_seconds: float | None = None
    duration_ms: int
    resources: ResourceLimits | None = None
    working_directory: str | None = None
