"""Redacted capability records for matched, independently judged trials."""

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
)

from bea.models.registry import Sha256

Label = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_.-]{1,80}$")]
Count = Annotated[int, Field(ge=0)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class CapabilityTrial(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    task: UUID
    suite: Label
    family: Label
    workload_sha256: Sha256
    profile_sha256: Sha256
    model_id: Label
    model_sha256: Sha256
    model_revision: Label | None = None
    seed: int
    domain: Literal["engineering"] = "engineering"
    language: Literal["python", "rust", "javascript", "c"]
    modules: Count
    context_limit: Count | None = None
    transport: Literal["structured", "native", "hybrid", "structured_first"]
    routing: Literal["fixed", "direct", "handoff", "shared_workspace", "capability_graph"]
    procedure: Label | None = None
    cap: Count
    verified: bool
    failure: Label | None
    actions: Count
    prompt_tokens: Count
    generated_tokens: Count
    seconds: Seconds
    load_seconds: Seconds
    peak_vram_mib: Count | None
    peak_ram_mib: Count | None
    shared_gpu_mib: Count | None = None
    tool_executions: Count | None = None
    public_passed: bool | None = None
    private_replay_passed: bool | None = None
    switch_after_step: Count | None = None
    previous_model_id: Label | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for optional in (
            "tool_executions",
            "public_passed",
            "private_replay_passed",
            "switch_after_step",
            "previous_model_id",
        ):
            if data.get(optional) is None:
                data.pop(optional, None)
        return data


def matched_trials(trials: list[CapabilityTrial]) -> list[CapabilityTrial]:
    """Retain cases shared by every arm in this explicit query."""
    keys: dict[tuple[str, str, str, str, str | None], set[tuple[str, int, int]]] = {}
    for trial in trials:
        arm = (trial.model_id, trial.model_sha256, trial.transport, trial.routing, trial.procedure)
        keys.setdefault(arm, set()).add((trial.workload_sha256, trial.seed, trial.cap))
    common = set.intersection(*keys.values()) if len(keys) > 1 else set()
    return [trial for trial in trials if (trial.workload_sha256, trial.seed, trial.cap) in common]


def verified_performance(trials: list[CapabilityTrial]) -> dict[str, tuple[int, int]]:
    results: dict[str, tuple[int, int]] = {}
    for trial in trials:
        verified, attempts = results.get(trial.model_id, (0, 0))
        results[trial.model_id] = (verified + trial.verified, attempts + 1)
    return results
