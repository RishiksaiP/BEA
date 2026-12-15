"""Transactional checkpoints, scoped memory and an independently checked audit chain."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from bea.core.observations import Failure
from bea.evaluation.project_candidate import ProjectReview
from bea.evaluation.project_experience import verify_project_experience
from bea.managed.capabilities import CapabilityTrial, matched_trials
from bea.managed.capability_graph import GraphState, fingerprint
from bea.managed.learning import (
    CandidateProcedure,
    LearningActivation,
    LearningStudy,
    PracticeExperience,
    TransferReview,
)
from bea.managed.skills import (
    RepairSkillProposal,
    SkillActivation,
    VerifiedRepairSkill,
    derive_repair_skill,
)
from bea.tools.specialists import RoutingOutcome, SubtaskReceipt
from bea.trajectories.models import Trajectory

ZERO = "0" * 64
HOLDOUT_ENGAGEMENT_PREFIX = "holdout-"
PRACTICE_ENGAGEMENT_PREFIX = "practice-"
WORKFLOW_ENGAGEMENT = "capability-workflow"
SKILL_EVENTS = (
    "SELECT audit.seq, audit.kind, audit.payload FROM audit JOIN runs ON runs.id=audit.task "
    "WHERE runs.engagement=? AND audit.kind IN ('skill_registered', 'skill_rollback')"
)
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

    def record_learning(
        self,
        record: (
            PracticeExperience
            | CandidateProcedure
            | TransferReview
            | LearningActivation
            | LearningStudy
        ),
    ) -> None:
        if isinstance(record, PracticeExperience):
            kind, key = "experience", str(record.task)
        elif isinstance(record, CandidateProcedure):
            kind, key = "procedure", f"{record.name}-v{record.version}"
        elif isinstance(record, LearningActivation):
            kind, key = "activation", f"{record.study_sha256}/{record.task}/{record.step}"
        elif isinstance(record, LearningStudy):
            kind, key = "study", record.study_sha256
        else:
            kind, key = "review", f"{record.study_sha256}/{record.arm}"
        payload = encode(record.model_dump(mode="json"))
        with self._transaction(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS learning "
                "(kind TEXT, id TEXT, payload TEXT, PRIMARY KEY(kind,id))"
            )
            row = connection.execute(
                "SELECT payload FROM learning WHERE kind=? AND id=?", (kind, key)
            ).fetchone()
            if row is not None and row[0] != payload:
                raise ValueError("An existing learning receipt cannot be rewritten.")
            connection.execute("INSERT OR IGNORE INTO learning VALUES(?,?,?)", (kind, key, payload))

    def practice_experience(self, task: UUID) -> PracticeExperience:
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='learning'"
            ).fetchone():
                raise ValueError("The practice experience was not recorded.")
            row = connection.execute(
                "SELECT payload FROM learning WHERE kind='experience' AND id=?", (str(task),)
            ).fetchone()
        if row is None:
            raise ValueError("The practice experience was not recorded.")
        return PracticeExperience.model_validate_json(row[0])

    def recent_practice(self) -> list[PracticeExperience]:
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='learning'"
            ).fetchone():
                return []
            rows = connection.execute(
                "SELECT payload FROM learning WHERE kind='experience' ORDER BY rowid DESC LIMIT 12"
            ).fetchall()
        return [PracticeExperience.model_validate_json(row[0]) for row in rows]

    def lookup_public_identity(self, key: str) -> str | None:
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='public_identity'"
            ).fetchone():
                return None
            row = connection.execute(
                "SELECT record FROM public_identity WHERE name=? AND expires > unixepoch()",
                (key,),
            ).fetchone()
            return str(row[0]) if row is not None else None

    def save_public_identity(self, key: str, record: str) -> None:
        with self._transaction(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS public_identity "
                "(name TEXT PRIMARY KEY, record TEXT NOT NULL, expires INTEGER NOT NULL)"
            )
            connection.execute("DELETE FROM public_identity WHERE expires <= unixepoch()")
            connection.execute(
                "INSERT OR REPLACE INTO public_identity VALUES (?, ?, unixepoch() + 604800)",
                (key, record),
            )
            connection.execute(
                "DELETE FROM public_identity WHERE rowid IN "
                "(SELECT rowid FROM public_identity ORDER BY rowid DESC LIMIT -1 OFFSET 128)"
            )

    def candidate_procedure(self, name: str, version: int) -> CandidateProcedure:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT payload FROM learning WHERE kind='procedure' AND id=?",
                (f"{name}-v{version}",),
            ).fetchone()
        if row is None:
            raise ValueError("The candidate procedure was not recorded.")
        return CandidateProcedure.model_validate_json(row[0])

    def desktop_preference(self, operation: str, name: str, value: str) -> str | None:
        """Keep explicitly provided preferences separate from verified task memory."""
        with self._transaction(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS desktop_preferences "
                "(name TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            if operation == "write":
                connection.execute(
                    "INSERT INTO desktop_preferences VALUES (?, ?, ?) "
                    "ON CONFLICT(name) DO UPDATE SET value=excluded.value, "
                    "updated_at=excluded.updated_at",
                    (name, value, datetime.now(UTC).isoformat()),
                )
                return value
            if operation == "delete":
                connection.execute("DELETE FROM desktop_preferences WHERE name=?", (name,))
                return None
            if operation != "read":
                raise ValueError("Unsupported preference operation.")
            row = connection.execute(
                "SELECT value FROM desktop_preferences WHERE name=?", (name,)
            ).fetchone()
            return str(row[0]) if row else None

    def record_desktop_routes(
        self,
        request: UUID,
        turn: UUID,
        model: str,
        completed: bool,
        receipts: list[SubtaskReceipt],
        outcome: RoutingOutcome | None = None,
    ) -> None:
        """Keep bounded routing metadata apart from managed verification records."""
        with self._transaction(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS desktop_routes ("
                "seq INTEGER PRIMARY KEY, request TEXT NOT NULL UNIQUE, turn TEXT NOT NULL, "
                "model TEXT NOT NULL, completed INTEGER NOT NULL, at TEXT NOT NULL, "
                "receipts TEXT NOT NULL, outcome TEXT)"
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(desktop_routes)")}
            if "outcome" not in columns:
                connection.execute("ALTER TABLE desktop_routes ADD COLUMN outcome TEXT")
            connection.execute(
                "INSERT OR IGNORE INTO desktop_routes "
                "(request, turn, model, completed, at, receipts, outcome) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    str(request),
                    str(turn),
                    model,
                    int(completed),
                    datetime.now(UTC).isoformat(),
                    encode([receipt.payload() for receipt in receipts]),
                    encode(asdict(outcome)) if outcome else None,
                ),
            )
            connection.execute(
                "DELETE FROM desktop_routes WHERE seq <= "
                "(SELECT seq FROM desktop_routes ORDER BY seq DESC LIMIT 1 OFFSET 256)"
            )

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            with connection:
                yield connection

    @staticmethod
    def _capability_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS capability_trials ("
            "task TEXT PRIMARY KEY, suite TEXT NOT NULL, payload TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS capability_suite ON capability_trials (suite)"
        )

    def record_capability(self, trial: CapabilityTrial) -> None:
        with self._transaction(write=True) as connection:
            self._capability_table(connection)
            key = str(trial.task)
            payload = encode(trial.model_dump(mode="json"))
            previous = connection.execute(
                "SELECT payload FROM capability_trials WHERE task=?", (key,)
            ).fetchone()
            if previous is None:
                connection.execute(
                    "INSERT INTO capability_trials VALUES(?,?,?)", (key, trial.suite, payload)
                )
            elif previous[0] != payload:
                raise ValueError("A capability trial must not be rewritten.")

    def capability_trials(self, suite: str, *, matched: bool = False) -> list[CapabilityTrial]:
        with self._transaction(write=True) as connection:
            self._capability_table(connection)
            rows = [
                CapabilityTrial.model_validate_json(row[0])
                for row in connection.execute(
                    "SELECT payload FROM capability_trials WHERE suite=? ORDER BY task", (suite,)
                )
            ]
        return matched_trials(rows) if matched else rows

    def load_workflow(self, workflow: UUID) -> GraphState | None:
        with self._transaction() as connection:
            self._verify(connection)
            row = connection.execute(
                "SELECT engagement,checkpoint FROM runs WHERE id=?", (str(workflow),)
            ).fetchone()
            if row is None:
                return None
            if row[0] != WORKFLOW_ENGAGEMENT:
                raise ValueError("Identifier is already in use by a managed task.")
            state = GraphState.model_validate_json(row[1])
            if state.id != workflow:
                raise ValueError("Capability workflow checkpoint integrity failed.")
            return state

    def workflow_lease(self, workflow: UUID) -> AbstractContextManager[None]:
        from bea.managed.service import lease

        return lease(self, workflow)

    def save_workflow(self, state: GraphState, previous: str | None) -> str:
        key = str(state.id)
        with self._transaction(write=True) as connection:
            row = connection.execute(
                "SELECT engagement,checkpoint,cancel FROM runs WHERE id=?", (key,)
            ).fetchone()
            if row is not None and row[0] != WORKFLOW_ENGAGEMENT:
                raise ValueError("Identifier is already in use by a managed task.")
            if (fingerprint(json.loads(row[1])) if row else None) != previous:
                raise ValueError("The capability workflow was concurrently changed.")
            if row and row[2]:
                earlier = GraphState.model_validate_json(row[1])
                state.cancelled = True
                for identity, node in state.nodes.items():
                    prior = earlier.nodes[identity]
                    if prior.phase not in {"pending", "running"}:
                        continue
                    node.phase, node.failure = "cancelled", "operator cancelled"
                    node.result, node.delegated = None, prior.delegated
            value = state.model_dump(mode="json")
            revision = fingerprint(value)
            connection.execute(
                "INSERT INTO runs (id,engagement,binding,checkpoint) VALUES (?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET checkpoint=excluded.checkpoint",
                (key, WORKFLOW_ENGAGEMENT, encode({"binding": state.binding}), encode(value)),
            )
            self._event(connection, key, "capability_checkpoint", {"revision": revision})
        return revision

    def workflow_cancelled(self, workflow: UUID) -> bool:
        return self.cancelled(workflow)

    def _row(self, connection: sqlite3.Connection, task: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM runs WHERE id=?", (task,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown task {task}.")
        return cast(sqlite3.Row, row)

    def _event(
        self, connection: sqlite3.Connection, task: str, kind: str, data: dict[str, Any]
    ) -> int:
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
        return sequence

    def create(self, task: UUID, engagement: str, binding: dict[str, Any]) -> None:
        key = str(task)
        with self._transaction(write=True) as connection:
            connection.execute(
                "INSERT INTO runs (id, engagement, binding) VALUES (?,?,?)",
                (key, engagement, encode(binding)),
            )
            metadata = {"engagement": engagement}
            if binding.get("route"):
                metadata["route"] = binding["route"]
            self._event(connection, key, "created", metadata)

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
            switch = trajectory.specialist_switch
            first_switch = (
                switch is not None and previous is not None and previous.specialist_switch is None
            )
            if first_switch:
                assert switch is not None and previous is not None
                if (
                    pending
                    or row["cancel"]
                    or step is not None
                    or previous.final_outcome != "interrupted"
                    or previous.steps != trajectory.steps
                    or switch.after_step != prior_steps
                    or switch.from_identity != previous.model
                    or switch.from_provenance != previous.model_provenance
                    or switch.from_profile != previous.configuration.model
                    or switch.from_prompt_sha256 != previous.prompt_sha256
                    or switch.to_provenance != trajectory.model_provenance
                    or switch.revision != previous.workspace_revision
                    or trajectory.workspace_revision != previous.workspace_revision
                    or trajectory.task != previous.task
                    or trajectory.configuration.agent != previous.configuration.agent
                    or trajectory.configuration.execution != previous.configuration.execution
                ):
                    raise ValueError("The specialist switch does not match the paused checkpoint.")
            elif (
                previous is not None
                and previous.specialist_switch is not None
                and (
                    switch != previous.specialist_switch
                    or trajectory.model_provenance != previous.model_provenance
                    or trajectory.model != previous.model
                    or trajectory.configuration.model != previous.configuration.model
                )
            ):
                raise ValueError("The audited specialist phase cannot be rewritten.")
            connection.execute(
                "UPDATE runs SET checkpoint=?, pending=? WHERE id=?",
                (trajectory.model_dump_json(), None if step is not None else row["pending"], task),
            )
            data: dict[str, Any] = {
                "status": trajectory.final_outcome,
                "steps": len(trajectory.steps),
            }
            if first_switch and switch is not None:
                data["specialist_switch"] = {
                    "after_step": switch.after_step,
                    "from_model": switch.from_provenance.model_id,
                    "from_revision": switch.from_provenance.revision,
                    "from_artifact": switch.from_provenance.inference_artifact.sha256,
                    "to_model": switch.to_provenance.model_id,
                    "to_revision": switch.to_provenance.revision,
                    "to_artifact": switch.to_provenance.inference_artifact.sha256,
                    "workspace_sha256": switch.revision.sha256,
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
            if (
                trajectory.termination_reason
                and trajectory.final_outcome == "success"
                and not str(row["engagement"]).startswith(HOLDOUT_ENGAGEMENT_PREFIX)
            ):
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
            if row["engagement"] == WORKFLOW_ENGAGEMENT:
                graph = GraphState.model_validate_json(row["checkpoint"])
                if graph.nodes and all(
                    node.phase not in {"pending", "running"} for node in graph.nodes.values()
                ):
                    raise ValueError("The capability workflow has already stopped.")
            elif row["checkpoint"]:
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
            if row["engagement"] == WORKFLOW_ENGAGEMENT:
                raise ValueError("Use the capability workflow checkpoint interface for this task.")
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
                if row["engagement"] == WORKFLOW_ENGAGEMENT:
                    graph = GraphState.model_validate_json(row["checkpoint"])
                    phases = [node.phase for node in graph.nodes.values()]
                    result.append(
                        {
                            "task_id": row["id"],
                            "engagement": WORKFLOW_ENGAGEMENT,
                            "status": "completed"
                            if graph.complete
                            else "running"
                            if "running" in phases
                            else "pending"
                            if "pending" in phases
                            else "incomplete",
                            "cancel_requested": bool(row["cancel"]),
                            "in_flight": "running" in phases,
                            "steps": sum(phase != "pending" for phase in phases),
                        }
                    )
                    continue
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

    def recall_verified(self, engagement: str, query: str) -> list[str]:
        projects = self.search_verified_projects(engagement, query)
        return list(dict.fromkeys((*projects, *self.search(engagement, query))))[:4]

    def search_verified_projects(self, engagement: str, query: str) -> list[str]:
        terms = set(part.casefold() for part in query.split()[:8])
        if not terms:
            return []
        with self._transaction() as connection:
            self._verify(connection)
            rows = connection.execute(
                "SELECT runs.checkpoint, audit.payload FROM audit JOIN runs ON runs.id=audit.task "
                "WHERE runs.engagement=? AND audit.kind='skill_registered' "
                "ORDER BY audit.seq DESC LIMIT 64",
                (engagement,),
            )
            scores: dict[str, int] = {}
            for row in rows:
                if "project" not in json.loads(row["payload"]) or not row["checkpoint"]:
                    continue
                trace = Trajectory.model_validate_json(row["checkpoint"])
                description = trace.task.description
                folded = description.casefold()
                score = sum(term in folded for term in terms)
                if score:
                    summary = f"{description[:700]}\nIndependent project replay verified."
                    scores[summary] = max(score, scores.get(summary, 0))
            return sorted(scores, key=scores.__getitem__, reverse=True)[:4]

    @staticmethod
    def _skill_activation(row: sqlite3.Row) -> SkillActivation:
        payload = json.loads(row["payload"])
        registered = row["kind"] == "skill_registered"
        return SkillActivation(
            activation=row["seq"],
            revision=row["seq"] if registered else payload["revision"],
            operation="registered" if registered else "rollback",
            skill=VerifiedRepairSkill.model_validate(payload["skill"]),
        )

    def _active_skill(
        self, connection: sqlite3.Connection, engagement: str
    ) -> SkillActivation | None:
        row = connection.execute(
            SKILL_EVENTS + " ORDER BY audit.seq DESC LIMIT 1",
            (engagement,),
        ).fetchone()
        return self._skill_activation(row) if row is not None else None

    def register_repair_skill(
        self,
        task: UUID,
        *,
        expect_activation: int | None = None,
        proposal: RepairSkillProposal | None = None,
    ) -> VerifiedRepairSkill:
        return self._register_repair_skill(
            task, expect_activation=expect_activation, proposal=proposal
        )

    def is_holdout_task(self, task: UUID) -> bool:
        with self._transaction() as connection:
            return str(self._row(connection, str(task))["engagement"]).startswith(
                HOLDOUT_ENGAGEMENT_PREFIX
            )

    def is_practice_task(self, task: UUID) -> bool:
        with self._transaction() as connection:
            return str(self._row(connection, str(task))["engagement"]).startswith(
                PRACTICE_ENGAGEMENT_PREFIX
            )

    async def register_project_repair_skill(
        self,
        task: UUID,
        manifest: Path,
        archive: Path,
        *,
        expect_activation: int | None = None,
        proposal: RepairSkillProposal | None = None,
    ) -> VerifiedRepairSkill:
        self.verify()
        if self.is_holdout_task(task):
            raise ValueError("Reserved holdout tasks cannot supply reusable skills.")
        _, trace, pending, cancelled = self.read(task)
        if trace is None or pending or cancelled:
            raise ValueError("A completed managed checkpoint is required for registration.")
        review = await verify_project_experience(trace, manifest, archive, self.path.parent)
        return self._register_repair_skill(
            task, (trace, review), expect_activation=expect_activation, proposal=proposal
        )

    def _register_repair_skill(
        self,
        task: UUID,
        proof: tuple[Trajectory, ProjectReview] | None = None,
        *,
        expect_activation: int | None = None,
        proposal: RepairSkillProposal | None = None,
    ) -> VerifiedRepairSkill:
        key = str(task)
        with self._transaction(write=True) as connection:
            self._verify(connection)
            row = self._row(connection, key)
            if str(row["engagement"]).startswith(HOLDOUT_ENGAGEMENT_PREFIX):
                raise ValueError("Reserved holdout tasks cannot supply reusable skills.")
            if not row["checkpoint"] or row["pending"] or row["cancel"]:
                raise ValueError("A completed managed checkpoint is required for registration.")
            trace = Trajectory.model_validate_json(row["checkpoint"])
            if proof and trace != proof[0]:
                raise ValueError("The managed checkpoint changed during project verification.")
            skill = derive_repair_skill(
                trace,
                project_verification=proof[1].candidate.verification if proof else None,
                proposal=proposal,
            )
            active = self._active_skill(connection, str(row["engagement"]))
            current = active.activation if active else 0
            if expect_activation is not None and expect_activation != current:
                raise ValueError("The active skill changed. Read the current activation first.")
            if active and (expect_activation is None or active.skill == skill):
                return active.skill
            payload: dict[str, Any] = {"skill": skill.model_dump(mode="json")}
            if proposal is not None:
                payload["proposal"] = proposal.model_dump(mode="json")
            if reference := trace.task.research_evidence:
                payload["research"] = {
                    "evidence_sha256": reference.evidence_sha256,
                    "reference_sha256": digest(reference.model_dump(mode="json")),
                }
            if references := trace.task.additional_research_evidence:
                payload["additional_research"] = [
                    {
                        "evidence_sha256": reference.evidence_sha256,
                        "reference_sha256": digest(reference.model_dump(mode="json")),
                    }
                    for reference in references
                ]
            if proof:
                review = proof[1]
                payload["project"] = {
                    "manifest_sha256": review.manifest_sha256,
                    "oracle_sha256": review.oracle_sha256,
                    "candidate_sha256": review.candidate.source_sha256,
                }
            self._event(connection, key, "skill_registered", payload)
            return skill

    def skill_history(self, task: UUID) -> tuple[SkillActivation, ...]:
        with self._transaction() as connection:
            self._verify(connection)
            engagement = self._row(connection, str(task))["engagement"]
            rows = connection.execute(SKILL_EVENTS + " ORDER BY audit.seq DESC", (engagement,))
            return tuple(self._skill_activation(row) for row in rows)

    def rollback_repair_skill(
        self, task: UUID, revision: int, expect_activation: int
    ) -> SkillActivation:
        key = str(task)
        with self._transaction(write=True) as connection:
            self._verify(connection)
            engagement = self._row(connection, key)["engagement"]
            active = self._active_skill(connection, engagement)
            if active is None or active.activation != expect_activation:
                raise ValueError("Rollback requires the current skill activation.")
            row = connection.execute(
                SKILL_EVENTS + " AND audit.kind='skill_registered' AND audit.seq=?",
                (engagement, revision),
            ).fetchone()
            if row is None or revision >= active.activation:
                raise ValueError("Select a prior verified skill revision in this engagement.")
            selected = self._skill_activation(row)
            if selected.revision == active.revision:
                return active
            activation = self._event(
                connection,
                key,
                "skill_rollback",
                {"revision": revision, "skill": selected.skill.model_dump(mode="json")},
            )
            return SkillActivation(
                activation=activation, revision=revision, operation="rollback", skill=selected.skill
            )

    def repair_skill(self, engagement: str) -> VerifiedRepairSkill | None:
        with self._transaction() as connection:
            self._verify(connection)
            active = self._active_skill(connection, engagement)
            return active.skill if active else None

    def repair_skill_for_task(self, task: UUID) -> VerifiedRepairSkill | None:
        with self._transaction() as connection:
            self._verify(connection)
            active = self._active_skill(
                connection, str(self._row(connection, str(task))["engagement"])
            )
            return active.skill if active else None

    def verify(self) -> int:
        with self._transaction() as connection:
            return self._verify(connection)

    def _verify(self, connection: sqlite3.Connection) -> int:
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
            str(row["id"]): digest(dict(row)) for row in connection.execute("SELECT * FROM runs")
        } != checkpoints:
            raise ValueError("Stored run does not match its audited checkpoint.")
        return count
