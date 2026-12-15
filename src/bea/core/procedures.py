"""Select experimental procedural help from scoped public evidence."""

import ast
from typing import Final, Literal

from pydantic import BaseModel

from bea.core.state import AgentState
from bea.execution.policy import ExecutionPolicy

BOUNDARY_PROCEDURE: Final = "published-integer-division-v2"
BOUNDARY_MODEL = "bea-qwen3-8b-abliterated"
BOUNDARY_HINT = (
    "Before the next edit, use the declared boundary examples to check the exact "
    "integer calculation. Keep integer arithmetic throughout."
)


class ProcedureActivation(BaseModel, frozen=True):
    procedure: Literal["published-integer-division-v2"] = BOUNDARY_PROCEDURE
    trigger: Literal["source_read", "failed_public_test", "failed_public_example"]
    path: str
    source_sha256: str
    observed_step: int


def integer_boundary_activation(
    state: AgentState,
    *,
    mode: Literal["off", "conditional", "event"],
    model: str,
    policy: ExecutionPolicy,
    paths: tuple[str, ...] | None,
    commands: tuple[tuple[str, ...], ...],
) -> ProcedureActivation | None:
    task = state.task
    examples = task.public_examples
    if (
        mode == "off"
        or model != BOUNDARY_MODEL
        or policy.backend != "docker"
        or not policy.isolated
        or policy.network_enabled is not False
        or policy.workspace_read_only is not True
        or task.benchmark_task_id is not None
        or task.verify_after != "shell"
        or task.verify_artifact is not None
        or task.public_contract is not None
        or commands != (task.verify_command,)
        or examples is None
        or paths != (examples.path,)
        or not state.observations
    ):
        return None
    if any(
        type(example.expected) is not int
        or not (example.args or example.kwargs)
        or any(type(value) is not int for value in (*example.args, *example.kwargs.values()))
        for example in examples.examples
    ):
        return None
    last = state.observations[-1]
    observed_step = len(state.observations)
    trigger: Literal["source_read", "failed_public_test", "failed_public_example"]
    if mode == "conditional":
        if not last.success or not any(
            item.path == examples.path for item in last.source_records()
        ):
            return None
        trigger = "source_read"
    elif last.public_preflight and last.public_preflight.status == "rejected":
        trigger = "failed_public_example"
    elif (
        state.last_public_test_step == observed_step
        and last.exit_code == 1
        and not last.success
        and last.execution is not None
        and last.execution.backend == "docker"
        and last.execution.executor == "container"
    ):
        trigger = "failed_public_test"
    else:
        return None
    # Find the latest audited source revision. Any later write invalidates it.
    for observation in reversed(state.observations):
        if any(artifact.path == examples.path for artifact in observation.artifacts):
            return None
        if not observation.success:
            continue
        source = next(
            (item for item in observation.source_records() if item.path == examples.path), None
        )
        if source is not None:
            break
    else:
        return None
    if len(source.text) > 16_384:
        return None
    try:
        module = ast.parse(source.text)
    except (SyntaxError, RecursionError, ValueError):
        return None
    definitions = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == examples.function
    ]
    if len(definitions) != 1 or not any(
        isinstance(node, (ast.FloorDiv, ast.Mod)) for node in ast.walk(definitions[0])
    ):
        return None
    return ProcedureActivation(
        trigger=trigger, path=source.path, source_sha256=source.sha256, observed_step=observed_step
    )
