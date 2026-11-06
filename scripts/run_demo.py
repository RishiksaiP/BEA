"""Run the repair demo or the local Qwen diagnosis smoke test."""

import argparse
import asyncio
import shutil
from pathlib import Path
from tempfile import mkdtemp

from bea.core.config import load_config
from bea.core.state import Task
from bea.demo import recovery_model, recovery_task
from bea.execution.base import AuthorizationScope, ExecutionError
from bea.models.base import ModelError
from bea.reporting import configure_logging, show_result
from bea.runtime import build_agent

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "demo_project"


def diagnose_task() -> Task:
    return Task(
        description=(
            "Inspect calculator.py and test_calculator.py to determine why the tests fail. "
            "Write diagnosis.json with keys path, function, observed_operator, expected_operator. "
            "Use arithmetic symbols for both operators. Do not modify the Python files."
        ),
        verify_command=("python", "verify_diagnosis.py"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--backend", choices=("docker", "local"), default=None)
    parser.add_argument("--repair", action="store_true", help="Run Qwen on the repair task.")
    parser.add_argument("--seed", type=int, help="Override the configured model seed.")
    options = parser.parse_args()
    qwen = options.model == "qwen"
    diagnosis = qwen and not options.repair
    config_file = "configs/models/qwen3_8b.yaml" if qwen else "configs/default.yaml"
    config = load_config(ROOT / config_file)
    config.model.provider = options.model
    if options.seed is not None:
        config.model.seed = options.seed
    if options.backend is not None:
        config.execution.backend = options.backend
    workspace = Path(mkdtemp(prefix="demo-", dir=ROOT / "workspace"))
    if config.execution.backend == "docker":
        workspace.chmod(0o755)
    shutil.copytree(
        FIXTURE,
        workspace,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    config.execution.workspace = workspace
    config.execution.scope = AuthorizationScope(
        allowed_tools=("files",) if qwen else ("files", "shell"),
        trusted_processes=config.execution.backend == "local",
        protected_paths=(
            ("calculator.py", "test_calculator.py", "pyproject.toml", "verify_diagnosis.py")
            if diagnosis
            else ("test_calculator.py", "pyproject.toml", "verify_diagnosis.py")
        ),
    )
    task = diagnose_task() if diagnosis else recovery_task(explicit_test_action=not qwen)
    configure_logging()
    print(f"Workspace {workspace}", flush=True)
    try:
        agent = build_agent(config, None if qwen else recovery_model())
    except (ModelError, ValueError, OSError, ExecutionError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Execution backend {agent.backend.context.policy.backend}", flush=True)
    result = asyncio.run(agent.run(task))
    show_result(result)
    return 0 if result.state.status in ("success", "command_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
