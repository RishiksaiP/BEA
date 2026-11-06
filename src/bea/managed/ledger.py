"""Transactional checkpoints, scoped memory and an independently checked audit chain."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from bea.core.observations import Failure
from bea.trajectories.models import Trajectory

ZERO = "0" * 64
MIGRATION = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, engagement TEXT NOT NULL, binding TEXT NOT NULL,
  checkpoint TEXT, pending TEXT, cancel INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS audit (
  seq INTEGER PRIMARY KEY, task TEXT NOT NULL, kind TEXT NOT NULL, at TEXT NOT NULL,
  payload TEXT NOT NULL, previous TEXT NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_head (key INTEGER PRIMARY KEY CHECK (key=1), digest TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE VIRTUAL TABLE IF NOT EXISTS memory USING fts5(engagement UNINDEXED, task UNINDEXED, summary);
PRAGMA user_version=1;
COMMIT;
"""


def encode(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(value: object) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            if connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise ValueError("SQLite WAL is unavailable.")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                connection.executescript(MIGRATION)
            elif version != 1:
                raise ValueError("Unsupported BEA database schema.")
            connection.execute("SELECT rowid FROM memory LIMIT 1").fetchone()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            with connection:
                yield connection

    def _row(self, connection: sqlite3.Connection, task: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM runs WHERE id=?", (task,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown task {task}.")
        return cast(sqlite3.Row, row)

    def _event(
        self, connection: sqlite3.Connection, task: str, kind: str, data: dict[str, Any]
    ) -> None:
        head = connection.execute("SELECT digest FROM audit_head WHERE key=1").fetchone()
        previous = str(head[0]) if head else ZERO
        sequence = int(
            connection.execute("SELECT COALESCE(MAX(seq), 0)+1 FROM audit").fetchone()[0]
        )
        at = datetime.now(UTC).isoformat()
        payload = encode({**data, "run_digest": digest(dict(self._row(connection, task)))})
        current = digest([sequence, task, kind, at, payload, previous])
        connection.execute(
            "INSERT INTO audit VALUES (?,?,?,?,?,?,?)",
            (sequence, task, kind, at, payload, previous, current),
        )
        connection.execute(
            "INSERT INTO audit_head VALUES (1,?) "
            "ON CONFLICT(key) DO UPDATE SET digest=excluded.digest",
            (current,),
        )

    def create(self, task: UUID, engagement: str, binding: dict[str, Any]) -> None:
        key = str(task)
        with self._transaction(write=True) as connection:
            connection.execute(
                "INSERT INTO runs (id, engagement, binding) VALUES (?,?,?)",
                (key, engagement, encode(binding)),
            )
            self._event(connection, key, "created", {"engagement": engagement})

    def begin(self, task: UUID, step: int, action: dict[str, Any]) -> None:
        key = str(task)
        with self._transaction(write=True) as connection:
            row = self._row(connection, key)
            if row["pending"] is not None or row["cancel"]:
                raise ValueError("Task has an unfinished dispatch or a cancellation request.")
            token = str(uuid4())
            connection.execute("UPDATE runs SET pending=? WHERE id=?", (encode([step, token]), key))
            self._event(connection, key, "dispatch", {"step": step, "action_id": token, **action})

    def checkpoint(self, trajectory: Trajectory) -> None:
        task = str(trajectory.trajectory_id)
        with self._transaction(write=True) as connection:
            row = self._row(connection, task)
            previous = (
                Trajectory.model_validate_json(row["checkpoint"]) if row["checkpoint"] else None
            )
            prior_steps = len(previous.steps) if previous else 0
            if len(trajectory.steps) not in (prior_steps, prior_steps + 1):
                raise ValueError("Checkpoint skipped or rewrote a step.")
            step = trajectory.steps[-1] if len(trajectory.steps) > prior_steps else None
            pending = json.loads(row["pending"]) if row["pending"] else None
            if pending and step is not None and pending[0] != step.number:
                raise ValueError("Checkpoint does not match the pending action.")
            connection.execute(
                "UPDATE runs SET checkpoint=?, pending=? WHERE id=?",
                (trajectory.model_dump_json(), None if step is not None else row["pending"], task),
            )
            data: dict[str, Any] = {
                "status": trajectory.final_outcome,
                "steps": len(trajectory.steps),
            }
            if step is not None:
                data["action_id"] = pending[1] if pending else str(uuid4())
                data["step"] = step.model_dump(mode="json", exclude={"raw_model_output"})
                data["policy_decision"] = (
                    "denied"
                    if step.failure == Failure.SCOPE_DENIED
                    else "executed"
                    if step.dispatched
                    else "not_executed"
                )
                data["model"] = trajectory.model
                provenance = trajectory.model_provenance
                data["model_revision"] = provenance.revision if provenance else None
                data["prompt_sha256"] = trajectory.prompt_sha256
                parameters = trajectory.configuration.model
                data["model_parameters"] = {
                    "temperature": parameters.temperature,
                    "seed": parameters.seed,
                    "max_new_tokens": parameters.max_new_tokens,
                }
            self._event(connection, task, "checkpoint", data)
            if trajectory.termination_reason and trajectory.final_outcome == "success":
                verification = trajectory.final_state.verification
                if verification and verification.trusted_verifier and verification.passed:
                    connection.execute("DELETE FROM memory WHERE task=?", (task,))
                    connection.execute(
                        "INSERT INTO memory VALUES (?,?,?)",
                        (
                            row["engagement"],
                            task,
                            f"{trajectory.task.description}\n{verification.evidence}",
                        ),
                    )

    def request_cancel(self, task: UUID) -> None:
        key = str(task)
        with self._transaction(write=True) as connection:
            row = self._row(connection, key)
            if row["checkpoint"]:
                state = Trajectory.model_validate_json(row["checkpoint"])
                if state.final_outcome not in ("running", "interrupted"):
                    raise ValueError("The task has already finished.")
                if state.final_outcome == "interrupted":
                    state.final_outcome = "cancelled"
                    state.final_state.status = "cancelled"
                    state.termination_reason = "operator cancellation"
                    connection.execute(
                        "UPDATE runs SET checkpoint=? WHERE id=?", (state.model_dump_json(), key)
                    )
            if not row["cancel"]:
                connection.execute("UPDATE runs SET cancel=1 WHERE id=?", (key,))
                self._event(connection, key, "cancel_requested", {})

    def read(self, task: UUID) -> tuple[dict[str, Any], Trajectory | None, bool, bool]:
        with self._transaction() as connection:
            row = self._row(connection, str(task))
            binding: dict[str, Any] = json.loads(row["binding"])
            checkpoint = (
                Trajectory.model_validate_json(row["checkpoint"]) if row["checkpoint"] else None
            )
            return binding, checkpoint, bool(row["pending"]), bool(row["cancel"])

    def status(self) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            rows = connection.execute("SELECT * FROM runs ORDER BY rowid DESC")
            result = []
            for row in rows:
                run = (
                    Trajectory.model_validate_json(row["checkpoint"]) if row["checkpoint"] else None
                )
                result.append(
                    {
                        "task_id": row["id"],
                        "engagement": str(row["engagement"]).partition(":")[0],
                        "status": run.final_outcome if run else "pending",
                        "cancel_requested": bool(row["cancel"]),
                        "in_flight": bool(row["pending"]),
                        "steps": len(run.steps) if run else 0,
                    }
                )
            return result

    def cancelled(self, task: UUID) -> bool:
        with self._transaction() as connection:
            return bool(self._row(connection, str(task))["cancel"])

    def search(self, engagement: str, query: str) -> list[str]:
        # Quoted terms keep untrusted FTS operators out of the query language.
        terms = ['"' + part.replace('"', '""') + '"' for part in query.split()[:8]]
        if not terms:
            return []
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT summary FROM memory WHERE memory MATCH ? AND engagement=? "
                "ORDER BY rank LIMIT 4",
                (" OR ".join(terms), engagement),
            )
            return [str(row[0])[:800] for row in rows]

    def verify(self) -> int:
        with self._transaction() as connection:
            previous = ZERO
            checkpoints: dict[str, str] = {}
            count = 0
            for row in connection.execute("SELECT * FROM audit ORDER BY seq"):
                count += 1
                fields = [row[k] for k in ("seq", "task", "kind", "at", "payload", "previous")]
                if (
                    row["seq"] != count
                    or row["previous"] != previous
                    or digest(fields) != row["digest"]
                ):
                    raise ValueError(f"Audit chain mismatch at event {count}.")
                previous = str(row["digest"])
                checkpoints[str(row["task"])] = json.loads(row["payload"])["run_digest"]
            head = connection.execute("SELECT digest FROM audit_head WHERE key=1").fetchone()
            if (head[0] if head else ZERO) != previous:
                raise ValueError("Audit head mismatch.")
            if {
                str(row["id"]): digest(dict(row))
                for row in connection.execute("SELECT * FROM runs")
            } != checkpoints:
                raise ValueError("Stored run does not match its audited checkpoint.")
            return count
