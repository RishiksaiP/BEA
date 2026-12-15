"""Opt-in scheduling of exact text alerts using BEA's approved document fetcher."""

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal, Self
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bea.managed.ledger import Ledger, encode
from bea.research import DocumentEvidence, fetch_document, validate_document_url

Status = Literal["pending", "observed", "cancelled", "expired", "failed"]
Fetch = Callable[[str, tuple[str, ...]], Awaitable[DocumentEvidence]]
Clock = Callable[[], int]
LEASE_SECONDS = 30
HOST_INTERVAL_SECONDS = 60
MAX_SCHEDULE_SECONDS = 7 * 24 * 60 * 60


class AlertSchedule(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str = Field(min_length=1, max_length=1024)
    host: str = Field(min_length=3, max_length=253)
    contains: str = Field(min_length=1, max_length=180)
    interval_seconds: int = Field(ge=60, le=86400)
    expires_at: int = Field(gt=0)
    max_retries: int = Field(default=2, ge=0, le=4)

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        parsed = urlsplit(self.url)
        if parsed.query or parsed.fragment or not self.contains.strip():
            raise ValueError("Use a query-free document URL and nonempty literal alert text.")
        validate_document_url(self.url, (self.host,))
        if (
            parsed.hostname != self.host
            or parsed.netloc != self.host
            or not parsed.path
            or str(httpx.URL(self.url)) != self.url
        ):
            raise ValueError(
                "Use the exact lowercase HTTPS hostname and an explicit document path."
            )
        return self


class AlertState(BaseModel, frozen=True):
    id: UUID
    status: Status
    next_due: int
    consecutive_failures: int
    evidence_sha256: str | None
    observed_at: int | None


class DesktopAlert(AlertState, frozen=True):
    url: str
    contains: str
    expires_at: int


def utc_seconds() -> int:
    return int(datetime.now(UTC).timestamp())


class Monitor:
    """Poll a scoped alert until an exact match, expiry, cancellation or retry failure."""

    def __init__(self, ledger: Ledger, *, clock: Clock = utc_seconds) -> None:
        self.ledger = ledger
        self.clock = clock
        with ledger._transaction(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitor_jobs ("
                "id TEXT PRIMARY KEY, schedule TEXT NOT NULL, next_due INTEGER NOT NULL, "
                "status TEXT NOT NULL, failures INTEGER NOT NULL, lease TEXT, lease_until INTEGER)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitor_events ("
                "job_id TEXT PRIMARY KEY, observed_at INTEGER NOT NULL, "
                "evidence_sha256 TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitor_hosts "
                "(host TEXT PRIMARY KEY, due INTEGER NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitor_desktop "
                "(job_id TEXT PRIMARY KEY, owner TEXT NOT NULL)"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS monitor_owner ON monitor_desktop(owner)")

    def register(self, schedule: AlertSchedule, *, desktop_owner: str | None = None) -> UUID:
        now = self.clock()
        if not now < schedule.expires_at <= now + MAX_SCHEDULE_SECONDS:
            raise ValueError("Choose an alert expiration within the next seven days.")
        job = uuid4()
        with self.ledger._transaction(write=True) as connection:
            connection.execute(
                "INSERT INTO monitor_jobs VALUES (?, ?, ?, 'pending', 0, NULL, NULL)",
                (str(job), encode(schedule.model_dump(mode="json")), now),
            )
            if desktop_owner is not None:
                connection.execute(
                    "INSERT INTO monitor_desktop VALUES (?, ?)", (str(job), desktop_owner)
                )
        return job

    @staticmethod
    def _job(connection: sqlite3.Connection, job: UUID) -> sqlite3.Row:
        row = connection.execute(
            "SELECT j.*, e.observed_at, e.evidence_sha256 FROM monitor_jobs j "
            "LEFT JOIN monitor_events e ON e.job_id=j.id WHERE j.id=?",
            (str(job),),
        ).fetchone()
        if not isinstance(row, sqlite3.Row):
            raise ValueError("The requested monitor job does not exist.")
        return row

    def status(self, job: UUID) -> AlertState:
        with self.ledger._transaction() as connection:
            row = self._job(connection, job)
        return self._state(row)

    @staticmethod
    def _state(row: sqlite3.Row) -> AlertState:
        return AlertState(
            id=UUID(row["id"]),
            status=row["status"],
            next_due=row["next_due"],
            consecutive_failures=row["failures"],
            evidence_sha256=row["evidence_sha256"],
            observed_at=row["observed_at"],
        )

    def desktop_snapshot(self, owner: str) -> tuple[list[DesktopAlert], int | None]:
        with self.ledger._transaction() as connection:
            rows = connection.execute(
                "SELECT j.*, e.observed_at, e.evidence_sha256 FROM monitor_desktop d "
                "JOIN monitor_jobs j ON j.id=d.job_id "
                "LEFT JOIN monitor_events e ON e.job_id=j.id WHERE d.owner=? "
                "ORDER BY j.rowid DESC LIMIT 20",
                (owner,),
            ).fetchall()
            due = connection.execute(
                "SELECT MIN(MIN(j.next_due, json_extract(j.schedule,'$.expires_at'))) "
                "FROM monitor_desktop d JOIN monitor_jobs j ON j.id=d.job_id "
                "WHERE d.owner=? AND j.status='pending'",
                (owner,),
            ).fetchone()[0]
        alerts = []
        for row in rows:
            schedule = AlertSchedule.model_validate_json(row["schedule"])
            alerts.append(
                DesktopAlert(
                    **self._state(row).model_dump(),
                    url=schedule.url,
                    contains=schedule.contains,
                    expires_at=schedule.expires_at,
                )
            )
        return alerts, due

    async def desktop_tick(self, owner: str, *, fetch: Fetch = fetch_document) -> None:
        with self.ledger._transaction() as connection:
            row = connection.execute(
                "SELECT j.id, j.schedule FROM monitor_desktop d "
                "JOIN monitor_jobs j ON j.id=d.job_id WHERE d.owner=? AND j.status='pending' "
                "AND MIN(j.next_due, json_extract(j.schedule,'$.expires_at'))<=? "
                "ORDER BY j.next_due, j.rowid LIMIT 1",
                (owner, self.clock()),
            ).fetchone()
        if row is not None:
            schedule = AlertSchedule.model_validate_json(row["schedule"])
            await self.poll(UUID(row["id"]), schedule.host, fetch=fetch)

    def cancel_desktop(self, owner: str, job: UUID) -> AlertState:
        with self.ledger._transaction() as connection:
            owned = connection.execute(
                "SELECT 1 FROM monitor_desktop WHERE owner=? AND job_id=?",
                (owner, str(job)),
            ).fetchone()
        if owned is None:
            raise ValueError("Choose a website alert registered in this browser profile.")
        return self.cancel(job)

    def cancel(self, job: UUID) -> AlertState:
        with self.ledger._transaction(write=True) as connection:
            self._job(connection, job)
            connection.execute(
                "UPDATE monitor_jobs SET status='cancelled', lease=NULL, lease_until=NULL "
                "WHERE id=? AND status='pending'",
                (str(job),),
            )
        return self.status(job)

    async def poll(
        self,
        job: UUID,
        allowed_host: str,
        *,
        fetch: Fetch = fetch_document,
    ) -> AlertState:
        now = self.clock()
        lease = uuid4().hex
        with self.ledger._transaction(write=True) as connection:
            row = self._job(connection, job)
            schedule = AlertSchedule.model_validate_json(row["schedule"])
            if schedule.host != allowed_host:
                raise ValueError("Polling requires renewed approval for the scheduled hostname.")
            ready = (
                row["status"] == "pending"
                and row["next_due"] <= now
                and (row["lease_until"] is None or row["lease_until"] <= now)
                and schedule.expires_at > now
            )
            if row["status"] == "pending" and schedule.expires_at <= now:
                connection.execute(
                    "UPDATE monitor_jobs SET status='expired', lease=NULL, lease_until=NULL "
                    "WHERE id=?",
                    (str(job),),
                )
            if ready:
                failures = row["failures"] + int(row["lease"] is not None)
                host_due = connection.execute(
                    "SELECT due FROM monitor_hosts WHERE host=?", (schedule.host,)
                ).fetchone()
                if failures > schedule.max_retries:
                    ready = False
                    connection.execute(
                        "UPDATE monitor_jobs SET status='failed', failures=?, lease=NULL, "
                        "lease_until=NULL WHERE id=?",
                        (failures, str(job)),
                    )
                elif host_due is not None and host_due[0] > now:
                    ready = False
                    connection.execute(
                        "UPDATE monitor_jobs SET next_due=? WHERE id=?", (host_due[0], str(job))
                    )
                else:
                    connection.execute(
                        "INSERT INTO monitor_hosts VALUES (?, ?) "
                        "ON CONFLICT(host) DO UPDATE SET due=excluded.due",
                        (schedule.host, now + HOST_INTERVAL_SECONDS),
                    )
                    connection.execute(
                        "UPDATE monitor_jobs SET lease=?, lease_until=?, next_due=?, failures=? "
                        "WHERE id=?",
                        (
                            lease,
                            now + LEASE_SECONDS,
                            now + schedule.interval_seconds,
                            failures,
                            str(job),
                        ),
                    )
        if not ready:
            return self.status(job)

        matched: str | None = None
        failed = False
        try:
            async with asyncio.timeout(16):
                document = await fetch(schedule.url, (allowed_host,))
            if document.source_url != schedule.url:
                raise ValueError("The fetched document does not match the approved URL.")
            if schedule.contains in document.text:
                matched = document.sha256
        except (ValueError, OSError, TimeoutError, httpx.HTTPError):
            failed = True
        finished = self.clock()
        with self.ledger._transaction(write=True) as connection:
            row = self._job(connection, job)
            if row["lease"] == lease and row["status"] == "pending":
                state: Status = "pending"
                failures = row["failures"] + 1 if failed else 0
                if finished >= schedule.expires_at:
                    state = "expired"
                elif finished >= row["lease_until"]:
                    failures = row["failures"] + 1
                elif matched is not None:
                    state = "observed"
                    connection.execute(
                        "INSERT INTO monitor_events VALUES (?, ?, ?)",
                        (str(job), finished, matched),
                    )
                if state == "pending" and failures > schedule.max_retries:
                    state = "failed"
                connection.execute(
                    "UPDATE monitor_jobs SET status=?, next_due=?, failures=?, "
                    "lease=NULL, lease_until=NULL WHERE id=?",
                    (state, finished + schedule.interval_seconds, failures, str(job)),
                )
        return self.status(job)
