"""Concise console presentation of structured run events."""

import json
import logging
from typing import get_args

import typer

from bea.core.agent import RunResult
from bea.core.observations import Failure
from bea.core.state import ToolName
from bea.execution.policy import ExecutionMetadata


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if record.msg != "agent_step":
            return super().format(record)
        event = record.__dict__
        argv = event["argv"]
        command = f" {json.dumps(argv, ensure_ascii=True)}" if argv is not None else ""
        exit_code = event["exit_code"]
        exit_summary = f" · exit {exit_code}" if exit_code is not None else ""
        tool = event["tool"]
        label = tool if tool in get_args(ToolName) else "model/action"
        metadata = event["execution"]
        assert isinstance(metadata, ExecutionMetadata)
        execution = f"{metadata.backend}/{metadata.executor}"
        if metadata.executor == "container":
            execution += " network=none"
        failure = event["failure"]
        status = (
            "ACTION DENIED" if failure == Failure.SCOPE_DENIED else event["failure_type"] or "ok"
        )
        if event["scope_reason"]:
            status += f" {json.dumps(event['scope_reason'][:200], ensure_ascii=True)}"
        hypothesis = f" · {event['hypothesis']}" if event["hypothesis"] else ""
        return (
            f"Step {event['step']}{hypothesis} · {label}{command}{exit_summary} · {execution} "
            f"· {metadata.duration_ms} ms · {status}"
        )


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(ConsoleFormatter())
    logging.basicConfig(handlers=[handler], level=level, force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def show_result(result: RunResult) -> None:
    status = "VERIFIED_SUCCESS" if result.state.status == "success" else result.state.status.upper()
    typer.echo(f"{status} · {result.termination_reason}")
    verification = result.state.verification
    if verification is not None:
        typer.echo(verification.evidence)
    if result.trajectory_path is not None:
        typer.echo(f"Trajectory {result.trajectory_path}")
