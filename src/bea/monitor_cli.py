"""Operator commands for bounded polling of a single approved website alert."""

import asyncio
import os
import sqlite3
from pathlib import Path
from typing import Annotated, NoReturn
from uuid import UUID

import typer

from bea.managed.ledger import Ledger
from bea.managed.monitor import AlertSchedule, AlertState, Monitor, utc_seconds

app = typer.Typer(
    help="Schedule and inspect one-shot public document alerts.", no_args_is_help=True
)
ApprovedHost = Annotated[str, typer.Option("--approve-host", help="Exact approved hostname.")]


def _monitor() -> Monitor:
    return Monitor(Ledger(Path(os.environ.get("BEA_STATE_DB", ".bea/state.sqlite"))))


def _report_error(error: Exception) -> NoReturn:
    typer.echo(str(error), err=True)
    raise typer.Exit(1) from error


@app.command("add")
def add(
    url: str,
    contains: str,
    approve_host: ApprovedHost,
    interval: Annotated[int, typer.Option(min=60, max=86400)] = 300,
    hours: Annotated[int, typer.Option(min=1, max=168)] = 24,
    retries: Annotated[int, typer.Option(min=0, max=4)] = 2,
) -> None:
    """Register an alert for an exact visible-text match on an approved document."""
    try:
        job = _monitor().register(
            AlertSchedule(
                url=url,
                host=approve_host,
                contains=contains,
                interval_seconds=interval,
                expires_at=utc_seconds() + hours * 3600,
                max_retries=retries,
            )
        )
        typer.echo(str(job))
    except (ValueError, OSError, sqlite3.Error) as error:
        _report_error(error)


async def _poll(monitor: Monitor, job: UUID, host: str, seconds: int) -> AlertState:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    try:
        async with asyncio.timeout_at(deadline):
            while True:
                state = await monitor.poll(job, host)
                if state.status != "pending":
                    return state
                delay = max(1, state.next_due - utc_seconds())
                if loop.time() + delay >= deadline:
                    return state
                await asyncio.sleep(min(delay, 5))
    except TimeoutError:
        return monitor.status(job)


@app.command("run")
def run(
    job: UUID,
    approve_host: ApprovedHost,
    seconds: Annotated[int, typer.Option(min=17, max=3600)] = 60,
) -> None:
    """Poll one job within a foreground time budget and renewed hostname approval."""
    try:
        typer.echo(asyncio.run(_poll(_monitor(), job, approve_host, seconds)).model_dump_json())
    except (ValueError, OSError, sqlite3.Error) as error:
        _report_error(error)


@app.command("status")
def status(job: UUID) -> None:
    """Read a job and its durable observation receipt, if present."""
    try:
        typer.echo(_monitor().status(job).model_dump_json())
    except (ValueError, OSError, sqlite3.Error) as error:
        _report_error(error)


@app.command("cancel")
def cancel(job: UUID) -> None:
    """Cancel a pending job and discard any in-flight result."""
    try:
        typer.echo(_monitor().cancel(job).model_dump_json())
    except (ValueError, OSError, sqlite3.Error) as error:
        _report_error(error)
