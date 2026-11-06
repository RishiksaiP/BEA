"""BEA command-line interface."""

import asyncio
import json
import os
import shlex
import sqlite3
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import typer
import yaml

from bea import __version__
from bea.core.config import Config, load_config
from bea.core.state import Task
from bea.doctor import diagnose
from bea.evaluation.cli import app as eval_app
from bea.execution.base import ExecutionError
from bea.execution.docker_cli import DockerClient, DockerUnavailable, sandbox_status
from bea.execution.offline_vm import VmAssets, inspect_bytes, validate_offline
from bea.execution.policy import BackendName
from bea.managed.engagement import Approval
from bea.managed.ledger import Ledger
from bea.managed.service import binding_for, execute, find_case
from bea.models.base import ModelError
from bea.models.registry import model_registry
from bea.reporting import configure_logging, show_result
from bea.tools.registry import ToolRegistry

ConfigPath = Annotated[
    Path | None, typer.Option("--config", help="Load settings from this YAML file.")
]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

app = typer.Typer(help="Beatrice Engine for Autonomy.", no_args_is_help=True)
sandbox_app = typer.Typer(help="Manage the isolated Docker execution image.", no_args_is_help=True)
models_app = typer.Typer(help="Inspect registered models.", no_args_is_help=True)
audit_app = typer.Typer(help="Inspect audit integrity.", no_args_is_help=True)
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(eval_app, name="eval")
app.add_typer(models_app, name="models")
app.add_typer(audit_app, name="audit")


def _ledger() -> Ledger:
    return Ledger(Path(os.environ.get("BEA_STATE_DB", ".bea/state.sqlite")))


def _fail(error: Exception) -> None:
    typer.echo(str(error), err=True)
    raise typer.Exit(2) from error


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
    try:
        ledger = _ledger()
        lines.append(f"SQLite WAL and FTS5 ready, {ledger.verify()} verified audit events")
    except (OSError, ValueError, sqlite3.Error) as error:
        lines.append(f"Database unavailable or invalid ({error})")
        healthy = False
    lines.append("Hostile VM profile blocked. Run bea sandbox vm-probe for benign WHPX checks.")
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


@sandbox_app.command("vm-probe")
def vm_probe(
    assets: Path,
    scratch: Annotated[Path, typer.Option()] = Path(".bea/vm"),
) -> None:
    """Boot a diskless, offline Windows WHPX guest and run fixed benign checks."""
    try:
        settings = VmAssets.model_validate_json(assets.read_bytes())
        report = asyncio.run(validate_offline(settings, Path(os.path.abspath(scratch))))
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(1)


@sandbox_app.command("vm-inspect")
def vm_inspect(
    assets: Path, sample: Path, scratch: Annotated[Path, typer.Option()] = Path(".bea/vm")
) -> None:
    """Inspect bytes in an offline guest using fixed tools without executing the input."""
    try:
        settings = VmAssets.model_validate_json(assets.read_bytes())
        result = asyncio.run(
            inspect_bytes(settings, Path(os.path.abspath(scratch)), Path(os.path.abspath(sample)))
        )
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def tools() -> None:
    """List the built-in tools. Configuration controls their availability."""
    for tool in ToolRegistry().tools:
        typer.echo(f"{tool.name:7} {tool.description}")


@models_app.command("list")
def list_models() -> None:
    """List model registry entries and the runnable allowlist."""
    registry = model_registry()
    typer.echo(
        json.dumps(
            [
                {
                    **entry.model_dump(mode="json"),
                    "enabled": entry.model_id in registry.allowed_models,
                }
                for entry in registry.models
            ],
            indent=2,
        )
    )


@models_app.command("verify")
def verify_model(
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
) -> None:
    """Verify the selected runtime model against the abliterated registry."""
    from bea.runtime import model_provenance

    try:
        typer.echo(model_provenance(_settings(config, model).model).model_dump_json(indent=2))
    except (OSError, ValueError, ModelError) as error:
        _fail(error)


@audit_app.command("verify")
def verify_audit() -> None:
    """Check the hash chain and each stored task checkpoint."""
    try:
        typer.echo(f"Verified {_ledger().verify()} audit events.")
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)


@app.command()
def status() -> None:
    """List persisted engagement tasks."""
    try:
        typer.echo(json.dumps(_ledger().status(), indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)


@app.command()
def cancel(task_id: UUID) -> None:
    """Request cancellation of an active or interrupted task."""
    try:
        ledger = _ledger()
        ledger.verify()
        ledger.request_cancel(task_id)
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)
    typer.echo(f"Cancellation requested for {task_id}")


@app.command()
def resume(task_id: UUID) -> None:
    """Continue an interrupted task from its last completed action."""
    configure_logging()
    try:
        result = execute(_ledger(), task_id)
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        ModelError,
        ExecutionError,
        yaml.YAMLError,
    ) as error:
        _fail(error)
        return
    show_result(result)
    if result.state.status not in ("success", "command_passed"):
        raise typer.Exit(1)


@app.command()
def run(
    engagement: Annotated[Path, typer.Option(help="Operator authorization manifest.")],
    description: Annotated[
        str | None, typer.Argument(help="Task description for the agent.")
    ] = None,
    task_text: Annotated[str | None, typer.Option("--task", help="Task description.")] = None,
    verify: Annotated[
        str | None, typer.Option(help="An allowlisted verifier argv, e.g. 'pytest -q'.")
    ] = None,
    case: Annotated[
        str | None, typer.Option(help="Use a packaged trusted task and verifier.")
    ] = None,
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
    backend: Annotated[
        BackendName | None, typer.Option(help="Select the execution backend.")
    ] = None,
    workspace: Annotated[Path | None, typer.Option(help="Use this existing workspace.")] = None,
    approve: Annotated[list[str] | None, typer.Option(help="Grant a declared approval.")] = None,
    pause_after: Annotated[
        int | None, typer.Option(min=1, help="Pause at an action checkpoint.")
    ] = None,
    log_level: Annotated[LogLevel, typer.Option(help="Console logging level.")] = "INFO",
) -> None:
    """Run a task and check success against an operator-supplied verifier."""
    settings = _settings(config, model)
    if backend is not None:
        settings.execution.backend = backend
    configure_logging(log_level)
    try:
        from pydantic import TypeAdapter

        selected = find_case(case)
        if selected is not None:
            if any((description, task_text, verify)):
                raise ValueError("--case supplies both the task and the trusted verifier.")
            task = selected.task("structured", settings.model.seed)
        else:
            text = task_text or description
            if text is None or verify is None or (task_text and description):
                raise ValueError(
                    "Provide one task description and an allowlisted --verify command."
                )
            task = Task(description=text, verify_command=tuple(shlex.split(verify)))
        approvals = TypeAdapter[tuple[Approval, ...]](tuple[Approval, ...]).validate_python(
            approve or []
        )
        ledger = _ledger()
        binding, scope = binding_for(settings, task, engagement, ledger, approvals, workspace)
        task_id = uuid4()
        typer.echo(f"Task {task_id}")
        result = execute(ledger, task_id, binding, scope, pause_after=pause_after)
    except (
        OSError,
        ValueError,
        ModelError,
        ExecutionError,
        yaml.YAMLError,
        sqlite3.Error,
    ) as error:
        _fail(error)
        return
    show_result(result)
    if result.state.status not in ("success", "command_passed"):
        raise typer.Exit(1)
