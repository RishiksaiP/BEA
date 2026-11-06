"""BEA command-line interface."""

import asyncio
import shlex
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml

from bea import __version__
from bea.core.config import Config, load_config
from bea.core.state import Task
from bea.doctor import diagnose
from bea.evaluation.cli import app as eval_app
from bea.execution.base import ExecutionError
from bea.execution.docker_cli import DockerClient, DockerUnavailable, sandbox_status
from bea.execution.policy import BackendName
from bea.models.base import ModelError
from bea.reporting import configure_logging, show_result
from bea.runtime import build_agent
from bea.tools.registry import ToolRegistry

ConfigPath = Annotated[
    Path | None, typer.Option("--config", help="Load settings from this YAML file.")
]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

app = typer.Typer(help="Beatrice Engine for Autonomy.", no_args_is_help=True)
sandbox_app = typer.Typer(help="Manage the isolated Docker execution image.", no_args_is_help=True)
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(eval_app, name="eval")


@app.callback()
def main() -> None:
    """Run BEA commands."""


@app.command()
def version() -> None:
    """Print the installed BEA version."""
    typer.echo(__version__)


def _settings(path: Path | None, model: str | None = None) -> Config:
    try:
        settings = load_config(path)
        if model is not None:
            settings.model.select(model)
        return settings
    except (OSError, ValueError, yaml.YAMLError) as error:
        typer.echo(f"Configuration error: {error}", err=True)
        raise typer.Exit(2) from error


@app.command()
def doctor(
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
) -> None:
    """Check the host, workspace, and model runtime."""
    lines, healthy = diagnose(_settings(config, model))
    for line in lines:
        typer.echo(line)
    if not healthy:
        raise typer.Exit(1)


@sandbox_app.command("status")
def check_sandbox(config: ConfigPath = None) -> None:
    """Check the Linux daemon, policy support, and sandbox image."""
    lines, ready = sandbox_status(_settings(config).execution.image)
    for line in lines:
        typer.echo(line)
    if not ready:
        raise typer.Exit(1)


@sandbox_app.command("build")
def build_sandbox(config: ConfigPath = None) -> None:
    """Build the sandbox image from the repository's docker directory."""
    settings = _settings(config)
    try:
        client = DockerClient.discover()
        client.build(Path("docker").resolve(), settings.execution.image)
        identity = client.image_id(settings.execution.image)
    except DockerUnavailable as error:
        typer.echo(f"Sandbox build failed: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Built sandbox image {settings.execution.image} ({identity})")


@app.command()
def tools() -> None:
    """List the built-in tools. Configuration controls their availability."""
    for tool in ToolRegistry().tools:
        typer.echo(f"{tool.name:7} {tool.description}")


@app.command()
def run(
    description: Annotated[str, typer.Argument(help="Task description for the agent.")],
    verify: Annotated[
        str, typer.Option(help="Operator verifier as a quoted argv, e.g. 'pytest -q'.")
    ],
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
    backend: Annotated[
        BackendName | None, typer.Option(help="Select the execution backend.")
    ] = None,
    workspace: Annotated[Path | None, typer.Option(help="Use this existing workspace.")] = None,
    trust_workspace: Annotated[
        bool, typer.Option(help="Allow trusted local subprocesses.")
    ] = False,
    log_level: Annotated[LogLevel, typer.Option(help="Console logging level.")] = "INFO",
) -> None:
    """Run a task and check success against an operator-supplied verifier."""
    settings = _settings(config, model)
    if workspace is not None:
        settings.execution.workspace = workspace
    if backend is not None:
        settings.execution.backend = backend
    if trust_workspace:
        if settings.execution.backend != "local":
            raise typer.BadParameter("--trust-workspace requires the local backend.")
        settings.execution.scope = settings.execution.scope.model_copy(
            update={"trusted_processes": True}
        )
    try:
        task = Task(description=description, verify_command=tuple(shlex.split(verify)))
        agent = build_agent(settings)
    except (OSError, ValueError, ModelError, ExecutionError) as error:
        typer.echo(f"Run setup failed: {error}", err=True)
        raise typer.Exit(2) from error

    configure_logging(log_level)
    policy = agent.backend.context.policy
    typer.echo(
        f"Execution backend {policy.backend} ({'isolated' if policy.isolated else 'trusted host'})"
    )
    result = asyncio.run(agent.run(task))
    show_result(result)
    if result.state.status not in ("success", "command_passed"):
        raise typer.Exit(1)
