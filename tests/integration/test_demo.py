import shutil
from pathlib import Path

from bea.core.agent import Agent
from bea.core.config import Config, ExecutionConfig
from bea.demo import demo_model, repair_task
from bea.execution.base import AuthorizationScope
from bea.execution.local import LocalExecutionBackend
from bea.tools.registry import ToolRegistry
from bea.trajectories.storage import JsonStorage
from bea.verification.command import CommandVerifier


async def test_failing_project_is_repaired_and_trajectory_reloads(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "demo_project"
    workspace = tmp_path / "workspace"
    shutil.copytree(fixture, workspace)
    config = Config(
        execution=ExecutionConfig(
            workspace=workspace,
            scope=AuthorizationScope(
                allowed_tools=("files", "shell"),
                trusted_processes=True,
                protected_paths=("test_calculator.py", "pyproject.toml"),
            ),
        )
    )
    backend = LocalExecutionBackend(config.execution)
    storage = JsonStorage(tmp_path / "trajectories")
    result = await Agent(
        config,
        demo_model(),
        ToolRegistry(),
        backend,
        CommandVerifier(backend),
        storage,
    ).run(repair_task())
    assert result.state.status == "command_passed"
    assert result.trajectory_path is not None
    assert result.state.verification is not None and result.state.verification.passed
    run = storage.load(result.trajectory_path)
    assert run.final_outcome == "command_passed"
    assert run.number_of_actions == len(run.steps) == 4
    assert run.steps[1].observation.exit_code == 1
    assert run.steps[1].verification is not None and not run.steps[1].verification.passed
    assert run.steps[-1].observation.exit_code == 0
    assert run.steps[-1].verification is not None and run.steps[-1].verification.passed
    assert "2 passed" in run.steps[-1].verification.observation.stdout
    assert run.final_state.artifacts["calculator.py"].sha256
    assert (workspace / "test_calculator.py").read_bytes() == (
        fixture / "test_calculator.py"
    ).read_bytes()
