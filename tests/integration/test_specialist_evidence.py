"""Regression checks for approved evidence and artifact-scoped specialist admission."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from bea.cli import app
from bea.core.budgets import RunLimits
from bea.desktop_context import ChatMessage, SessionEnvelope
from bea.execution.base import AuthorizationScope
from bea.managed import specialist_discovery
from bea.managed.capability_graph import run_plan
from bea.managed.evidence_search import (
    FTS_APPROVAL,
    FTS_DEPENDENCY,
    EvidenceCorpus,
    RankedEvidence,
    RankRequest,
    install_ranker,
    rank,
    ranked_evidence,
    sqlite_identity,
)
from bea.managed.intelligence import CapabilityEnvironment, CapabilityFailure, CapabilityRegistry
from bea.managed.ledger import Ledger
from bea.managed.objective_planning import ObjectiveRoute, plan_objective
from bea.research import DocumentEvidence


def document(path: Path, text: str) -> None:
    content = text.encode()
    observation = DocumentEvidence(
        source_url="https://example.org/approval",
        retrieved_at=datetime(2025, 1, 1, tzinfo=UTC),
        media_type="text/plain",
        sha256=hashlib.sha256(content).hexdigest(),
        bytes_received=len(content),
        last_modified_header=None,
        title="Allocation",
        text=text,
    )
    path.write_text(observation.model_dump_json(), "utf-8")


async def test_registered_evidence_requires_approval_and_binds_exact_source(tmp_path: Path) -> None:
    source = sqlite_identity()
    if source is None:
        pytest.skip("The SQLite runtime was built without FTS5.")
    path = tmp_path / "observed.json"
    text = "Tickets are tracked separately.\r\nCapacity for gallery tickets is 81.\r\n"
    document(path, text)
    corpus = EvidenceCorpus((path,))
    registry = CapabilityRegistry()
    install_ranker(registry, corpus, source)
    decision = plan_objective(
        SessionEnvelope(
            messages=[ChatMessage(role="user", content="Rank saved evidence for tickets capacity.")]
        ),
        (ObjectiveRoute("ranking", ranked_evidence),),
        RunLimits(elapsed_seconds=3, tool_executions=1),
    )
    plan = decision.plan
    assert plan is not None
    ledger = Ledger(tmp_path / "runs.sqlite")
    env = CapabilityEnvironment(
        scope=AuthorizationScope(allowed_tools=()),
        dependencies=frozenset({FTS_DEPENDENCY}),
        ram_mib=64,
        experimental=True,
    )
    denied = await run_plan(plan, registry, env, ledger, workflow=uuid4())
    assert not denied.complete and denied.usage.tool_executions == 0
    assert denied.nodes["results"].failure == "No eligible implementation for rank_saved_evidence."
    allowed = env.model_copy(update={"approvals": frozenset({FTS_APPROVAL})})
    identity = uuid4()
    state = await run_plan(
        plan,
        registry,
        allowed,
        ledger,
        workflow=identity,
        current=lambda item: item.revision == corpus.digest,
    )
    result = state.nodes["results"].result
    assert state.complete and result and state.usage.tool_executions == 1
    (match,) = RankedEvidence.model_validate(result.value).matches
    assert match.start_line == 2
    assert text[match.start_offset : match.end_offset] == match.excerpt
    assert not corpus.validate(match.model_copy(update={"end_offset": match.end_offset - 1}))
    document(path, "Capacity for gallery tickets is 64.\n")
    altered = CapabilityRegistry()
    install_ranker(altered, EvidenceCorpus((path,)), source)
    with pytest.raises(ValueError, match="registered contracts changed"):
        await run_plan(plan, altered, allowed, ledger, workflow=identity)


def test_wrong_artifact_is_quarantined(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(specialist_discovery, "sqlite_identity", lambda: "different source")
    assessed = specialist_discovery.assess("sqlite-evidence-ranker")
    assert assessed.state == "quarantined" and not assessed.production_enabled


def test_ordinary_arithmetic_does_not_open_evidence(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"BEA_STATE_DB": str(tmp_path / "ledger.sqlite")}
    absent = str(tmp_path / "nonexistent.json")
    result = runner.invoke(
        app, ["capability-plan", "What is 2 + 3?", "--evidence", absent], env=env
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["nodes"]["result"]["result"]["value"]["numerator"] == 5
    denied = runner.invoke(
        app, ["capability-plan", "Rank saved evidence for capacity.", "--evidence", absent], env=env
    )
    assert denied.exit_code == 2
    assert "requires the experimental profile" in denied.stderr


def test_unsupported_rank_query_stays_unresolved() -> None:
    text = ChatMessage(role="user", content="Rank saved evidence for *****.")
    decision = plan_objective(
        SessionEnvelope(messages=[text]),
        (ObjectiveRoute("ranking", ranked_evidence),),
        RunLimits(elapsed_seconds=3),
    )
    assert decision.plan is None and decision.unresolved == ("Provide valid search terms.",)


def test_publisher_sized_document_fits_the_bounded_index(tmp_path: Path) -> None:
    path = tmp_path / "observed.json"
    document(path, "Meeting agenda item.\n" * 2895 + "Gallery capacity is 81 tickets.\n")
    corpus = EvidenceCorpus((path,))
    assert len(corpus.rows) == 2896
    if sqlite_identity() is None:
        pytest.skip("The SQLite runtime was built without FTS5.")
    stop = Event()
    stop.set()
    with pytest.raises(CapabilityFailure, match="within its local limits"):
        rank(corpus, RankRequest(query="capacity"), cancelled=stop)
