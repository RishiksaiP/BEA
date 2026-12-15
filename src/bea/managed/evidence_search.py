"""Rank approved source lines with SQLite FTS5 and verify their exact spans."""

import asyncio
import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from bea.core.budgets import RunUsage
from bea.desktop_context import SessionEnvelope
from bea.managed.capability_graph import CapabilityNode, fingerprint
from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityFailure,
    CapabilityRegistry,
    Invocation,
    Product,
    ResourceEstimate,
)
from bea.managed.objective_planning import ObjectiveShape
from bea.research import (
    MAX_EVIDENCE_FILES,
    MAX_EXCERPT_CHARS,
    DocumentEvidence,
    EvidenceReference,
    ResearchExcerpt,
    _read_evidence,
)
from bea.tools.specialists import SpecialistDescriptor

FTS_DEPENDENCY = "sqlite-fts5"
FTS_APPROVAL = "rank-approved-evidence"
FTS_OBJECTIVE = "rank_saved_evidence"
_QUERY = re.compile(r"rank (?:the )?saved evidence for[ \t]+([^\r\n]+)", re.IGNORECASE)
_TERM = re.compile(r"[A-Za-z0-9]+")
MAX_CORPUS_BYTES = 256 * 1024
MAX_CORPUS_LINES = 8192


class RankRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, Field(min_length=1, max_length=128)]
    limit: Annotated[int, Field(ge=1, le=4)] = 4


class RankedEvidence(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    matches: Annotated[tuple[ResearchExcerpt, ...], Field(max_length=4)]
    corpus_sha256: str
    sqlite_source_id: str


def terms(query: str) -> tuple[str, ...]:
    tokens = tuple(dict.fromkeys(token.casefold() for token in _TERM.findall(query)))
    if (
        not query.isascii()
        or not tokens
        or len(tokens) > 12
        or any(len(token) > 40 for token in tokens)
    ):
        raise ValueError("Use one to twelve ASCII search terms, each up to 40 characters.")
    return tokens


class EvidenceCorpus:
    """Retains only the bounded, explicitly selected snapshots for the current run."""

    def __init__(self, paths: tuple[Path, ...]) -> None:
        if not 1 <= len(paths) <= MAX_EVIDENCE_FILES:
            raise ValueError("Select between one and twelve saved research evidence files.")
        documents: dict[str, DocumentEvidence] = {}
        sources: dict[tuple[str, str], str] = {}
        total = 0
        for path in paths:
            raw = _read_evidence(path)
            total += len(raw)
            if total > MAX_CORPUS_BYTES:
                raise ValueError("Approved evidence exceeds the 256 KiB corpus limit.")
            document = DocumentEvidence.model_validate_json(raw)
            prior = sources.setdefault((document.sha256, document.media_type), document.text)
            if prior != document.text:
                raise ValueError(
                    "Evidence with the same body hash has inconsistent extracted text."
                )
            documents[hashlib.sha256(raw).hexdigest()] = document
        self.documents = documents
        self.digest = fingerprint(sorted(documents))
        rows = []
        for digest, doc in documents.items():
            start = 0
            for line, excerpt in enumerate(doc.text.splitlines(keepends=True), 1):
                if len(excerpt) <= MAX_EXCERPT_CHARS and excerpt.strip():
                    rows.append((digest, line, start, excerpt))
                    if len(rows) > MAX_CORPUS_LINES:
                        raise ValueError(
                            f"Approved evidence exceeds the {MAX_CORPUS_LINES}-line index limit."
                        )
                start += len(excerpt)
        self.rows = tuple(rows)

    def excerpt(self, digest: str, line: int, start: int, text: str) -> ResearchExcerpt:
        doc = self.documents[digest]
        return ResearchExcerpt(
            source=EvidenceReference(
                source_url=doc.source_url,
                title=doc.title,
                retrieved_at=doc.retrieved_at,
            ),
            body_sha256=doc.sha256,
            evidence_sha256=digest,
            start_line=line,
            end_line=line,
            start_offset=start,
            end_offset=start + len(text),
            excerpt=text,
        )

    def validate(self, item: ResearchExcerpt) -> bool:
        doc = self.documents.get(item.evidence_sha256)
        if doc is None:
            return False
        lines = doc.text.splitlines(keepends=True)
        index = item.start_line - 1
        return (
            index < len(lines)
            and item.start_line == item.end_line
            and sum(map(len, lines[:index])) == item.start_offset
            and lines[index] == item.excerpt
            and doc.text[item.start_offset : item.end_offset] == item.excerpt
            and self.excerpt(item.evidence_sha256, item.start_line, item.start_offset, item.excerpt)
            == item
        )


def sqlite_identity() -> str | None:
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
            row = db.execute("SELECT sqlite_source_id()").fetchone()
            return str(row[0])
    except sqlite3.Error:
        return None


def rank(
    corpus: EvidenceCorpus,
    request: RankRequest,
    seconds: float = 1,
    cancelled: Event | None = None,
) -> tuple[ResearchExcerpt, ...]:
    expression = " AND ".join(f'"{token}"' for token in terms(request.query))
    deadline = monotonic() + min(seconds, 1)
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.set_progress_handler(
                lambda: int(monotonic() >= deadline or bool(cancelled and cancelled.is_set())),
                1000,
            )
            db.execute(
                "CREATE VIRTUAL TABLE sources USING fts5(body, digest UNINDEXED, "
                "line UNINDEXED, offset UNINDEXED, tokenize='ascii')"
            )
            db.executemany(
                "INSERT INTO sources(digest, line, offset, body) VALUES (?, ?, ?, ?)",
                corpus.rows,
            )
            rows = db.execute(
                "SELECT digest, line, offset, body FROM sources WHERE sources MATCH ? "
                "ORDER BY rank, digest, line LIMIT ?",
                (expression, request.limit),
            ).fetchall()
    except sqlite3.Error as error:
        raise CapabilityFailure(
            "FTS5 could not complete within its local limits.", RunUsage(tool_executions=1)
        ) from error
    return tuple(corpus.excerpt(digest, line, start, body) for digest, line, start, body in rows)


def install_ranker(registry: CapabilityRegistry, corpus: EvidenceCorpus, source_id: str) -> None:
    async def search(request: RankRequest, context: Invocation) -> Product[RankedEvidence]:
        if sqlite_identity() != source_id:
            raise ValueError("The approved FTS5 runtime changed.")
        stop = Event()
        worker = asyncio.create_task(
            asyncio.to_thread(rank, corpus, request, context.budget.elapsed_seconds or 1, stop)
        )
        try:
            matches = await asyncio.shield(worker)
        except asyncio.CancelledError:
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        return Product(
            RankedEvidence(
                matches=matches,
                corpus_sha256=corpus.digest,
                sqlite_source_id=source_id,
            ),
            usage=RunUsage(tool_executions=1),
            revision=corpus.digest,
        )

    def verify(request: RankRequest, result: RankedEvidence) -> str | None:
        # SQLite determines order. This checker verifies the source and term
        # coverage independently against immutable input bytes.
        required = set(terms(request.query))
        locations = {(x.evidence_sha256, x.start_line) for x in result.matches}
        if (
            not result.matches
            or len(result.matches) != len(locations)
            or len(result.matches) > request.limit
            or result.corpus_sha256 != corpus.digest
            or result.sqlite_source_id != source_id
            or any(
                not corpus.validate(item)
                or not required.issubset(token.casefold() for token in _TERM.findall(item.excerpt))
                for item in result.matches
            )
        ):
            return None
        return fingerprint((corpus.digest, source_id, sorted(locations), sorted(required)))

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor("sqlite-evidence-ranker", "research", "exact-span"),
                kind="retrieval",
                objectives=(FTS_OBJECTIVE,),
                approvals=(FTS_APPROVAL,),
                dependencies=(FTS_DEPENDENCY,),
                resource=ResourceEstimate(ram_mib=32),
                status="experimental",
                min_tools=1,
                provenance=fingerprint((source_id, corpus.digest)),
                limitations=(
                    "ASCII token conjunction over bounded saved evidence. "
                    "Ranking does not establish relevance or factual correctness.",
                ),
            ),
            RankRequest,
            RankedEvidence,
            search,
            verify,
        )
    )


def ranked_evidence(turn: SessionEnvelope) -> ObjectiveShape | None:
    match = _QUERY.fullmatch(turn.latest.content.strip())
    if match is None:
        return None
    query = match.group(1).strip().rstrip("?.")
    try:
        RankRequest(query=query)
        terms(query)
    except ValueError:
        return ObjectiveShape(nodes=(), deliverables={}, unknowns=("Provide valid search terms.",))
    return ObjectiveShape(
        nodes=(CapabilityNode(id="results", objective=FTS_OBJECTIVE, arguments={"query": query}),),
        deliverables={"results": "Return exact source spans with all requested terms."},
        entities=(query,),
        constraints=("Search only the supplied saved evidence.",),
    )
