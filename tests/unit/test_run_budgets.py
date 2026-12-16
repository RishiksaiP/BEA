import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bea.core.actions import Action
from bea.core.agent import Agent
from bea.core.budgets import RunLimits
from bea.core.config import AgentConfig, Config, ExecutionConfig, ModelConfig, ReasoningConfig
from bea.core.observations import Artifact, Observation, VerificationResult
from bea.core.state import AgentState, Task
from bea.execution.base import AuthorizationScope
from bea.execution.local import LocalExecutionBackend
from bea.models import llama
from bea.models.base import InferenceTiming, ModelBudgetError
from bea.models.mock import MockModel
from bea.models.registry import ModelProvenance, model_registry
from bea.tools.registry import ToolRegistry
from bea.trajectories.storage import JsonStorage
from bea.verification.base import Verifier

TASK = Task(description="Inspect two files", verify_command=("verify",))


def test_progress_grant_requires_current_nonregressing_named_test() -> None:
    command = ["pytest", "-v", "test_public.py"]
    task = Task(description="Repair code", verify_command=tuple(command), verify_after="shell")
    state = AgentState.start(task)
    test = Action.model_validate(
        {
            "tool": "shell",
            "arguments": {"argv": command},
            "reason": "Check",
            "expected_result": "Results",
        }
    )
    state.update(
        test,
        Observation(
            success=False,
            exit_code=1,
            stdout="test_public.py::test_a FAILED\ntest_public.py::test_b PASSED\n",
        ),
    )
    state.update(
        test,
        Observation(
            success=False,
            exit_code=1,
            stdout="test_public.py::test_a PASSED\ntest_public.py::test_b FAILED\n",
        ),
    )
    assert state.newly_passing_tests(1) == ()
    state.update(
        test,
        Observation(
            success=False,
            exit_code=1,
            stdout=(
                "test_public.py::test_a PASSED\n"
                "test_public.py::test_b PASSED\n"
                "test_public.py::test_c FAILED\n"
            ),
        ),
    )
    assert state.newly_passing_tests(1) == ("test_public.py::test_a",)
    assert state.newly_passing_tests(3) == ()
    state.update(
        write("mod.py"), Observation(success=True, artifacts=[Artifact(path="mod.py", sha256="x")])
    )
    assert state.newly_passing_tests(1) == ()


class IncompleteVerifier(Verifier):
    async def verify(self, task: Task, state: AgentState) -> VerificationResult:
        return VerificationResult(
            passed=False, evidence="The task is incomplete.", observation=Observation(success=False)
        )


def write(path: str) -> Action:
    return Action(
        tool="files",
        arguments={"operation": "write", "path": path, "text": "observed\n"},
        reason="Prepare",
        expected_result="File exists",
    )


def agent_for(tmp_path: Path, model: MockModel, limits: RunLimits) -> tuple[Agent, JsonStorage]:
    config = Config(
        agent=AgentConfig(max_steps=8, limits=limits),
        execution=ExecutionConfig(
            workspace=tmp_path, scope=AuthorizationScope(allowed_tools=("files",))
        ),
    )
    storage = JsonStorage(tmp_path / "trajectories")
    return Agent(
        config,
        model,
        ToolRegistry(),
        LocalExecutionBackend(config.execution),
        IncompleteVerifier(),
        storage,
    ), storage


async def test_dispatch_limit_is_cumulative_across_checkpoint(tmp_path: Path) -> None:
    agent, storage = agent_for(
        tmp_path,
        MockModel([write("first.txt"), write("second.txt")]),
        RunLimits(tool_executions=1),
    )
    paused = await agent.run(TASK, pause_after=1)
    assert paused.trajectory_path
    original = storage.load(paused.trajectory_path)
    result = await agent.run(TASK, resume=original)
    assert result.termination_reason == "tool execution limit reached"
    assert result.state.usage.tool_executions == 1
    assert (tmp_path / "first.txt").exists() and not (tmp_path / "second.txt").exists()


async def test_python_syntax_guard_leaves_original_bytes_and_scope_intact(tmp_path: Path) -> None:
    project = tmp_path / "mod.py"
    project.write_bytes(b"original = 1\n")
    broken = write("mod.py").model_copy(
        update={"arguments": {"operation": "write", "path": "mod.py", "text": "def bad(:\n"}}
    )
    agent, _ = agent_for(tmp_path, MockModel([broken]), RunLimits())
    agent.config.agent.reasoning = ReasoningConfig(validate_python_edits=True)
    result = await agent.run(TASK, pause_after=1)
    assert result.state.usage.tool_executions == 0
    assert "Python syntax error in mod.py on line 1" in result.state.observations[-1].stderr
    assert project.read_bytes() == b"original = 1\n"


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (RunLimits(retries=0), "retry limit reached"),
        (RunLimits(unproductive_steps=1), "consecutive unproductive step limit reached"),
    ],
)
async def test_limits_stop_before_another_decision(
    tmp_path: Path, limits: RunLimits, reason: str
) -> None:
    agent, _ = agent_for(tmp_path, MockModel(["invalid JSON", write("later.txt")]), limits)
    result = await agent.run(TASK)
    assert result.termination_reason == reason
    assert result.state.step_number == 1 and result.state.usage.tool_executions == 0
    assert not (tmp_path / "later.txt").exists()


async def test_verification_limit_is_cumulative_across_checkpoint(tmp_path: Path) -> None:
    agent, storage = agent_for(
        tmp_path,
        MockModel([write("first.txt"), write("second.txt")]),
        RunLimits(verification_attempts=1),
    )
    paused = await agent.run(TASK, pause_after=1)
    assert paused.trajectory_path
    result = await agent.run(TASK, resume=storage.load(paused.trajectory_path))
    assert result.termination_reason == "verification attempt limit reached"
    assert len(result.state.verification_history) == 1
    assert not (tmp_path / "second.txt").exists()


async def test_elapsed_limit_cancels_inference_and_saves_terminal_checkpoint(
    tmp_path: Path,
) -> None:
    class WaitingModel(MockModel):
        async def generate_action(self, state: AgentState) -> str:
            await asyncio.Event().wait()
            raise AssertionError("the waiting model should be cancelled")

    agent, storage = agent_for(tmp_path, WaitingModel([]), RunLimits(elapsed_seconds=0.03))
    result = await asyncio.wait_for(agent.run(TASK), timeout=3)
    assert result.trajectory_path
    trace = storage.load(result.trajectory_path)
    assert trace.final_outcome == "timed_out" and not trace.steps
    assert result.state.usage.tool_executions == 0


async def test_token_usage_is_charged_before_later_dispatch(tmp_path: Path) -> None:
    class MeteredModel(MockModel):
        supports_token_budget = True

        async def generate_budgeted_action(self, state: AgentState, remaining_tokens: int) -> str:
            assert remaining_tokens == 11
            self.last_timing = InferenceTiming(
                context_bytes=16, prompt_tokens=8, generated_tokens=3
            )
            return await super().generate_action(state)

    agent, _ = agent_for(
        tmp_path,
        MeteredModel([write("first.txt"), write("second.txt")]),
        RunLimits(model_tokens=11),
    )
    result = await agent.run(TASK)
    assert result.termination_reason == "model token limit reached"
    assert result.state.usage.model_tokens == 11 and result.state.usage.tool_executions == 1
    assert not (tmp_path / "second.txt").exists()


async def test_unmetered_model_is_rejected_when_tokens_are_capped(tmp_path: Path) -> None:
    agent, _ = agent_for(tmp_path, MockModel([write("file.txt")]), RunLimits(model_tokens=11))
    with pytest.raises(ValueError, match="token budgeting"):
        await agent.run(TASK)
    assert not (tmp_path / "file.txt").exists()


@pytest.mark.parametrize("native", [False, True])
async def test_native_model_reserves_prompt_tokens_before_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    entry = model_registry().resolve("mimo-9b" if native else None)
    provenance = ModelProvenance(
        model_id=entry.model_id,
        role=entry.role,
        source_repo=entry.source_repo,
        revision=entry.revision,
        abliterated=entry.abliterated,
        inference_artifact=entry.inference_artifact,
        runtime="llama-server",
        context_length=8192,
    )
    backend = LocalExecutionBackend(
        ExecutionConfig(workspace=tmp_path, scope=AuthorizationScope(allowed_tools=("files",)))
    )
    model = llama.LlamaModel(ModelConfig(), ToolRegistry(), backend, provenance=provenance)
    paths = []

    async def post(
        client: httpx.AsyncClient, path: str, payload: dict[str, Any], *, retry: bool = True
    ) -> bytes:
        paths.append(path)
        if path == "/apply-template":
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            return b'{"prompt":"rendered<ff><think></think>"}'
        if path == "/tokenize":
            if native:
                assert payload["content"] == "rendered<ff><think></think>"
            return b'{"tokens":[1,2,3,4]}'
        assert payload["max_tokens"] == model.config.min_generation_headroom and retry is False
        return json.dumps(
            {
                "model": provenance.model_id,
                "usage": {"prompt_tokens": 4, "completion_tokens": 5},
                "choices": [{"text": "{}"}],
            }
        ).encode()

    monkeypatch.setattr(llama, "_post", post)
    state = AgentState.start(TASK)
    with pytest.raises(ModelBudgetError, match="cannot fit"):
        await model.generate_budgeted_action(state, 4)
    assert paths == (["/apply-template", "/tokenize"] if native else ["/tokenize"])
    with pytest.raises(ModelBudgetError, match="generation reserve"):
        await model.generate_budgeted_action(state, 9)
    assert "/v1/completions" not in paths
    assert (
        await model.generate_budgeted_action(state, 4 + model.config.min_generation_headroom)
        == "{}"
    )
    assert paths[-2:] == ["/tokenize", "/v1/completions"]
    assert model.last_timing
    assert model.last_timing.output_token_limit == model.config.min_generation_headroom
    assert model.last_timing.generated_tokens == 5
