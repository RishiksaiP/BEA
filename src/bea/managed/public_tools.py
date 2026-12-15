"""Read-only public documents authorized by the operator for a managed run."""

import hashlib
import json
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from httpx import HTTPError, InvalidURL
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from bea.browser_research import inspect_public_pages
from bea.core.observations import Failure, Observation
from bea.execution.base import ExecutionBackend
from bea.research import DocumentEvidence, fetch_document
from bea.tools.base import Tool


def document_line_id(source: str, sha256: str, line: int, excerpt: str) -> str:
    data = json.dumps((source, sha256, line, excerpt), ensure_ascii=True).encode()
    return "doc-" + hashlib.sha256(data).hexdigest()[:24]


class PublicDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    document: Annotated[int, Field(ge=1, le=8)]
    match: Annotated[str, Field(max_length=100)] = ""


def public_tools(urls: tuple[str, ...]) -> tuple[Tool[PublicDocumentRequest], ...]:
    if not urls:
        return ()
    snapshots: dict[tuple[str, int], DocumentEvidence] = {}

    def make_tool(name: Literal["research", "browser"]) -> Tool[PublicDocumentRequest]:
        async def retrieve(
            request: PublicDocumentRequest, backend: ExecutionBackend
        ) -> Observation:
            if request.document > len(urls):
                return backend.context.observe(
                    Observation(
                        success=False,
                        failure=Failure.TOOL_ERROR,
                        stderr="Select a document number from the approved catalog.",
                    ),
                    "controller",
                )
            url = urls[request.document - 1]
            hosts = (urlsplit(url).hostname or "",)
            key = (name, request.document)
            try:
                source = snapshots.get(key)
                if source is None:
                    if name == "browser":
                        inspection = await inspect_public_pages(url, hosts, "msedge")
                        source = inspection.pages[0].source
                    else:
                        source = await fetch_document(url, hosts)
                    snapshots[key] = source
            except (HTTPError, InvalidURL, RuntimeError, OSError, ValueError):
                return backend.context.observe(
                    Observation(
                        success=False,
                        failure=Failure.TOOL_ERROR,
                        stderr=(
                            "The approved document could not be retrieved or displayed. "
                            "Try another approved document or inspect available local evidence."
                        ),
                    ),
                    "controller",
                )
            lines = source.text.splitlines()
            match = request.match.casefold()

            def excerpts(phrase: str) -> list[dict[str, int | str]]:
                selected: list[dict[str, int | str]] = []
                for index, line in enumerate(lines):
                    offset = line.casefold().find(phrase)
                    if offset >= 0:
                        if offset > 40 and not line.isascii():
                            folded = 0
                            for position, char in enumerate(line):
                                folded += len(char.casefold())
                                if folded > offset:
                                    offset = position
                                    break
                        start = max(0, offset - 40)
                        excerpt = line[start : start + 240]
                        selected.append(
                            {
                                "line": index + 1,
                                "text": excerpt,
                                "reference": document_line_id(
                                    source.source_url, source.sha256, index + 1, excerpt
                                ),
                            }
                        )
                        if len(selected) == 4:
                            break
                return selected

            selected = excerpts(match)
            matched_by = None
            if not selected and re.fullmatch(r"(?:\w+\.)+\w+", match):
                terminal = match.rsplit(".", 1)[-1]
                selected = excerpts(terminal + "(")
                if selected:
                    matched_by = terminal + "("
            evidence = {
                "source": source.source_url,
                "sha256": source.sha256,
                "retrieved_at": source.retrieved_at.isoformat(),
                "lines": selected,
            }
            if not selected:
                evidence["hint"] = "No matching lines. Try the API identifier as the match phrase."
            elif matched_by:
                evidence["matched_by"] = matched_by
            return backend.context.observe(
                Observation(
                    success=True,
                    stdout=json.dumps(evidence, ensure_ascii=False),
                    document_tool=name,
                ),
                "controller",
            )

        catalog = ", ".join(f"{number}={url}" for number, url in enumerate(urls, 1))
        mode = (
            "Inspect an inert Playwright snapshot"
            if name == "browser"
            else "Retrieve API documentation"
        )
        return Tool(
            name,
            f"{mode}. Approved document numbers: {catalog}. Match is local only.",
            TypeAdapter(PublicDocumentRequest),
            retrieve,
        )

    return make_tool("research"), make_tool("browser")
