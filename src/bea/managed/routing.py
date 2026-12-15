"""Operator opt-in routing for verified, offline engineering tasks."""

from typing import Literal

from pydantic import BaseModel

from bea.core.config import Config
from bea.core.state import Task
from bea.models.registry import model_registry


class EngineeringRoute(BaseModel, frozen=True):
    domain: Literal["engineering"] = "engineering"
    reason: Literal["multi_module_verified_repair"] = "multi_module_verified_repair"
    primary: str
    selected: str
    modules: int
    max_steps: int
    transport: Literal["native", "hybrid", "structured_first"] = "native"


def select_engineering(config: Config, task: Task) -> EngineeringRoute | None:
    candidate = config.engineering_specialist
    scope = config.execution.scope
    if (
        candidate is None
        or config.model.provider == "mock"
        or config.execution.backend != "docker"
        or task.repository_map is None
        or task.verify_after != "shell"
        or task.public_contract is not None
        or task.verify_artifact is not None
        or task.verify_command[0] != "pytest"
        or task.verify_command not in scope.allowed_commands
        or set(scope.allowed_tools) != {"files", "shell"}
        or "." in scope.protected_paths
    ):
        return None
    modules = len(
        {
            item.path
            for item in task.repository_map.files
            if item.path in (scope.writable_paths or ())
        }
    )
    if modules < 2:
        return None
    primary = config.model.registered_model()
    allowed = config.model.allowed_models or model_registry().allowed_models
    specialist = candidate.registered_model()
    if (
        specialist.model_id not in allowed
        or candidate.action_transport == "structured"
        or (config.model.refusal_preference == "abliterated" and not specialist.abliterated)
        or (config.model.refusal_preference == "original" and specialist.abliterated)
    ):
        raise ValueError(
            "The engineering specialist must be explicitly eligible for native execution."
        )
    return EngineeringRoute(
        primary=primary.model_id,
        selected=specialist.model_id,
        modules=modules,
        max_steps=config.agent.max_steps,
        transport=candidate.action_transport,
    )
