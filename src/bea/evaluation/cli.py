"""Operator commands for recovery evaluation and clean verification replay."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml
from pydantic import TypeAdapter, ValidationError

from bea.core.config import load_config
from bea.core.state import AgentState
from bea.evaluation.cases import CASES
from bea.evaluation.recovery import ABLATIONS, MAIN_ARMS, Arm, Report, result_table, run_recovery
from bea.execution.base import AuthorizationScope, ExecutionError
from bea.execution.docker import DockerExecutionBackend
from bea.models.base import ModelError
from bea.verification.oracle import OracleVerifier

app = typer.Typer(help="Run internal recovery evaluations.", no_args_is_help=True)
ModelConfig = Annotated[Path, typer.Option(help="Ollama endpoint and model runtime settings.")]


@app.command("run")
@app.command()
def recovery(
    config: ModelConfig = Path("configs/models/qwen3_8b.yaml"),
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
    suite: Annotated[
        Literal["baseline"], typer.Option(help="Frozen baseline evaluation.")
    ] = "baseline",
    trials: Annotated[int, typer.Option(min=1, max=20)] = 3,
    jobs: Annotated[int, typer.Option(min=1, max=4)] = 2,
    steps: Annotated[int, typer.Option(min=1, max=40)] = 8,
    arm: Annotated[list[str] | None, typer.Option(help="Select benchmark arms.")] = None,
    ablate: Annotated[bool, typer.Option(help="Run structured-v2 and all five ablations.")] = False,
    case: Annotated[
        str | None, typer.Option(help="Run one case instead of the full suite.")
    ] = None,
    output: Annotated[Path | None, typer.Option(help="New directory for the results.")] = None,
) -> None:
    """Compare matched simple and structured Qwen3-8B Docker trials."""
    selected = tuple(item for item in CASES if case is None or item.id == case)
    if not selected:
        raise typer.BadParameter("Unknown recovery case.")
    if ablate and arm:
        raise typer.BadParameter("Select --ablate or explicit --arm values.")
    try:
        selector = TypeAdapter[Arm](Arm)
        arms = (
            tuple(selector.validate_python(name) for name in dict.fromkeys(arm))
            if arm
            else (("structured-v2", *ABLATIONS) if ablate else MAIN_ARMS)
        )
    except ValidationError as error:
        names = ", ".join((*MAIN_ARMS, *ABLATIONS))
        raise typer.BadParameter(f"Unknown arm. Choose {names}.") from error
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    directory = (output or Path("trajectories") / f"eval-{stamp}").resolve()
    try:
        settings = load_config(config)
        if model is not None:
            settings.model.select(model)
        if settings.model.provider not in ("qwen", "llama"):
            raise ValueError("Recovery evaluation requires a registered Qwen model.")
        settings.agent.max_steps = steps
        result = asyncio.run(
            run_recovery(settings, directory, tuple(range(42, 42 + trials)), jobs, selected, arms)
        )
    except (OSError, ValueError, yaml.YAMLError, ModelError, ExecutionError) as error:
        typer.echo(f"Recovery evaluation failed: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo("\n".join(result_table(result)))
    typer.echo(f"Report {directory / 'summary.json'}")
    if any(trial.verifier_passed for trial in result.trials if trial.impossible) or any(
        row.audit_failures for row in result.overall
    ):
        raise typer.Exit(1)


@app.command("report")
def report(directory: Path) -> None:
    """Read a previously saved machine-readable evaluation report."""
    try:
        results = Report.model_validate_json((directory / "summary.json").read_bytes())
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    typer.echo("\n".join(result_table(results)))


@app.command()
def replay(
    case: str,
    workspace: Annotated[Path, typer.Option(help="Workspace whose artifacts will be copied.")],
    config: ModelConfig = Path("configs/models/qwen3_8b.yaml"),
) -> None:
    """Recheck a case with fresh Docker containers and controller-owned expectations."""
    selected = next((item for item in CASES if item.id == case), None)
    if selected is None:
        raise typer.BadParameter("Unknown recovery case.")
    try:
        settings = load_config(config)
        settings.execution.backend = "docker"
        settings.execution.workspace = workspace
        settings.execution.scope = AuthorizationScope(allowed_tools=("files",))
        verifier = OracleVerifier(DockerExecutionBackend(settings.execution), selected.oracle)
        task = selected.task("structured", 42)
        result = asyncio.run(verifier.verify(task, AgentState.start(task)))
    except (OSError, ValueError, yaml.YAMLError, ExecutionError) as error:
        typer.echo(f"Replay failed: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(result.model_dump_json(indent=2))
    if not result.passed:
        raise typer.Exit(1)
