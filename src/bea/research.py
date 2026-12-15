"""Operator-authorized retrieval of public text documents."""

import asyncio
import hashlib
import ipaddress
import json
import re
import socket
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode, urljoin, urlsplit

import httpx
from pydantic import BaseModel, Field, model_validator

MAX_BYTES = 512 * 1024
FETCH_TIMEOUT = 15.0
MAX_EVIDENCE_FILES = 12
MAX_EVIDENCE_JSON = MAX_BYTES * 6 + 16_384
MAX_MATCHES = 8
MAX_DISCOVERED_LINKS = 64
MAX_EXCERPT_CHARS = 1600
MEDIA_TYPES = {"text/plain", "text/html", "text/markdown"}
HOSTNAME = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", re.ASCII)


class DocumentEvidence(BaseModel, frozen=True):
    source_url: str
    retrieved_at: datetime
    media_type: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes_received: int = Field(ge=0, le=MAX_BYTES)
    last_modified_header: str | None
    title: str | None
    text: str
    links: tuple[str, ...] = ()


SearchProvider = Literal["github", "crossref"]


class SearchHit(BaseModel, frozen=True):
    title: str
    url: str
    description: str | None = None


class SearchEvidence(BaseModel, frozen=True):
    provider: SearchProvider
    query: str
    source_url: str
    retrieved_at: datetime
    sha256: str
    hits: tuple[SearchHit, ...]
    incomplete: bool = False


class EvidenceReference(BaseModel, frozen=True):
    source_url: str
    retrieved_at: datetime
    title: str | None


class EvidenceMatch(BaseModel, frozen=True):
    line: int
    column: int
    excerpt: str
    excerpt_start_column: int


class SourceComparison(BaseModel, frozen=True):
    sha256: str
    media_type: str
    sources: tuple[EvidenceReference, ...]
    matching_lines: int
    matches: tuple[EvidenceMatch, ...]


class ResearchComparison(BaseModel, frozen=True):
    query: str
    documents: tuple[SourceComparison, ...]


class ResearchExcerpt(BaseModel, frozen=True):
    source: EvidenceReference
    body_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=1)
    excerpt: str = Field(min_length=1, max_length=MAX_EXCERPT_CHARS)

    @model_validator(mode="after")
    def validate_span(self) -> "ResearchExcerpt":
        line_count = self.end_line - self.start_line + 1
        character_count = self.end_offset - self.start_offset
        if line_count != len(self.excerpt.splitlines()) or character_count != len(self.excerpt):
            raise ValueError("Research excerpt line range or character span is inconsistent.")
        return self


def _read_evidence(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError("Research evidence must be a regular file.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_EVIDENCE_JSON + 1)
    if len(raw) > MAX_EVIDENCE_JSON:
        raise ValueError("A research evidence file exceeded the byte limit.")
    return raw


def extract_excerpt(path: Path, start_line: int, end_line: int) -> ResearchExcerpt:
    """Copy complete lines, with character offsets in the saved extracted text."""
    raw = _read_evidence(path)
    evidence = DocumentEvidence.model_validate_json(raw)
    lines = evidence.text.splitlines(keepends=True)
    if not 1 <= start_line <= end_line <= len(lines):
        raise ValueError(f"Select an inclusive line range within 1–{len(lines)}.")
    start = sum(map(len, lines[: start_line - 1]))
    end = start + sum(map(len, lines[start_line - 1 : end_line]))
    if end - start > MAX_EXCERPT_CHARS:
        raise ValueError(f"A research excerpt must fit within {MAX_EXCERPT_CHARS} characters.")
    return ResearchExcerpt(
        source=EvidenceReference(
            source_url=evidence.source_url, retrieved_at=evidence.retrieved_at, title=evidence.title
        ),
        body_sha256=evidence.sha256,
        evidence_sha256=hashlib.sha256(raw).hexdigest(),
        start_line=start_line,
        end_line=end_line,
        start_offset=start,
        end_offset=end,
        excerpt=evidence.text[start:end],
    )


def compare_documents(paths: tuple[Path, ...], query: str) -> ResearchComparison:
    """Find literal matches in saved evidence without making network requests."""
    query = query.strip()
    if not query or len(query) > 128 or len(query.splitlines()) != 1:
        raise ValueError("Provide one line of search text, up to 128 characters.")
    if not 1 <= len(paths) <= MAX_EVIDENCE_FILES:
        raise ValueError(f"Provide between 1 and {MAX_EVIDENCE_FILES} evidence files.")
    groups: dict[tuple[str, str], list[DocumentEvidence]] = {}
    for path in paths:
        evidence = DocumentEvidence.model_validate_json(_read_evidence(path))
        groups.setdefault((evidence.sha256, evidence.media_type), []).append(evidence)
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    documents = []
    for (digest, media_type), group in groups.items():
        text = group[0].text
        if any(item.text != text for item in group):
            raise ValueError("Evidence with the same body hash has inconsistent extracted text.")
        matches: list[EvidenceMatch] = []
        matching_lines = 0
        for line_number, line in enumerate(text.splitlines(), 1):
            if match := pattern.search(line):
                matching_lines += 1
                if len(matches) < MAX_MATCHES:
                    start = max(0, match.start() - 80)
                    end = match.end() + 80
                    matches.append(
                        EvidenceMatch(
                            line=line_number,
                            column=match.start() + 1,
                            excerpt=line[start:end],
                            excerpt_start_column=start + 1,
                        )
                    )
        references = tuple(
            EvidenceReference(source_url=url, retrieved_at=stamp, title=title)
            for url, stamp, title in dict.fromkeys(
                (item.source_url, item.retrieved_at, item.title) for item in group
            )
        )
        documents.append(
            SourceComparison(
                sha256=digest,
                media_type=media_type,
                sources=references,
                matching_lines=matching_lines,
                matches=tuple(matches),
            )
        )
    return ResearchComparison(query=query, documents=tuple(documents))


def build_research_brief(
    question: str, excerpts: tuple[ResearchExcerpt, ...], gaps: tuple[str, ...]
) -> dict[str, object]:
    """Bundle reviewed citations and operator-supplied gaps without inventing conclusions."""
    if not question.strip() or len(question) > 512 or not 1 <= len(excerpts) <= 4:
        raise ValueError("Provide a question of up to 512 characters and one to four excerpts.")
    if len(gaps) > 8 or any(not gap.strip() or len(gap) > 512 for gap in gaps):
        raise ValueError("Provide at most eight gaps of up to 512 characters each.")
    identities = {(ref.evidence_sha256, ref.start_offset, ref.end_offset) for ref in excerpts}
    if len(identities) != len(excerpts):
        raise ValueError("The research brief contains duplicate excerpts.")
    return {
        "question": question.strip(),
        "citations": [ref.model_dump(mode="json") for ref in excerpts],
        "open_questions": list(gaps),
    }


class _VisibleText(HTMLParser):
    BLOCKS = {
        "p",
        "div",
        "article",
        "section",
        "li",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "br",
        "tr",
        "main",
    }
    SKIP = frozenset(("script", "style", "template", "noscript", "svg"))

    def __init__(self) -> None:
        super().__init__()
        self.suppressed: list[str] = []
        self.in_title = False
        self.title: list[str] = []
        self.body: list[str] = []
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.suppressed.append(tag)
        elif not self.suppressed:
            if tag == "title":
                self.in_title = True
            elif tag in self.BLOCKS:
                self.body.append("\n")
            elif tag == "a":
                href = next((value for key, value in attrs if key == "href"), None)
                if href:
                    self.hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        if self.suppressed:
            if self.suppressed[-1] == tag:
                self.suppressed.pop()
        elif tag == "title":
            self.in_title = False
        elif tag in self.BLOCKS:
            self.body.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.suppressed:
            (self.title if self.in_title else self.body).append(data)


def _approved_url(raw: str, allowed_hosts: tuple[str, ...]) -> httpx.URL:
    if any(ord(character) < 32 or ord(character) == 127 for character in raw):
        raise ValueError("The research URL contains a control character.")
    parsed = urlsplit(raw)
    if parsed.scheme != "https" or "@" in parsed.netloc or parsed.port not in (None, 443):
        raise ValueError("Research requires HTTPS on port 443 without URL credentials.")
    url = httpx.URL(raw)
    host = url.raw_host.decode("ascii")
    if (
        not HOSTNAME.fullmatch(host)
        or "." not in host
        or ".." in host
        or host not in {name.casefold() for name in allowed_hosts}
    ):
        raise ValueError("The exact research hostname must be on the operator allowlist.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return url.copy_with(fragment=None)
    raise ValueError("Research requires an approved DNS hostname.")


async def _public_ipv4(host: str) -> str:
    answers = await asyncio.get_running_loop().getaddrinfo(
        host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM
    )
    addresses = tuple(dict.fromkeys(ipaddress.IPv4Address(item[4][0]) for item in answers))
    if not addresses or any(
        not address.is_global or address.is_multicast or address.is_reserved
        for address in addresses
    ):
        raise ValueError("Research host must resolve exclusively to public IPv4 addresses.")
    return str(addresses[0])


def _discovered_links(
    url: httpx.URL,
    hrefs: list[str],
    allowed_hosts: tuple[str, ...],
    discovery_domain: str | None = None,
) -> tuple[str, ...]:
    source = str(url)
    links: dict[str, None] = {}
    for href in hrefs:
        if any(ord(character) < 32 or ord(character) == 127 for character in href):
            continue
        try:
            target = urljoin(source, href)
            host = urlsplit(target).hostname or ""
            # Discovery only. An eventual fetch still requires its own exact host and DNS check.
            authorities = allowed_hosts
            if discovery_domain and (
                host == discovery_domain or host.endswith("." + discovery_domain)
            ):
                authorities = (*allowed_hosts, host)
            link = str(_approved_url(target, authorities))
        except (ValueError, httpx.InvalidURL):
            continue
        if link != source:
            links[link] = None
            if len(links) >= MAX_DISCOVERED_LINKS:
                break
    return tuple(links)


async def _fetch_payload(
    url: httpx.URL, media_types: set[str], *, headers: dict[str, str] | None = None
) -> tuple[bytes, str, str | None]:
    host = url.raw_host.decode("ascii")
    async with asyncio.timeout(FETCH_TIMEOUT):
        address = await _public_ipv4(host)
        async with (
            httpx.AsyncClient(trust_env=False, follow_redirects=False) as client,
            client.stream(
                "GET",
                url.copy_with(host=address),
                headers={
                    "Host": host,
                    "Accept-Encoding": "identity",
                    "User-Agent": "BEA/0.2",
                    **(headers or {}),
                },
                extensions={"sni_hostname": host},
            ) as response,
        ):
            response.raise_for_status()
            media_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower().strip()
            if (
                media_type not in media_types
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise ValueError("Research accepts only uncompressed UTF-8 text documents.")
            payload = bytearray()
            async for chunk in response.aiter_raw():
                if len(payload) + len(chunk) > MAX_BYTES:
                    raise ValueError("Research document exceeded the byte limit.")
                payload.extend(chunk)
            last_modified = response.headers.get("Last-Modified")
    return bytes(payload), media_type, last_modified


async def fetch_document(
    raw: str, allowed_hosts: tuple[str, ...], *, discovery_domain: str | None = None
) -> DocumentEvidence:
    """Fetch one bounded UTF-8 document with no redirects, credentials, or proxy."""
    url = _approved_url(raw, allowed_hosts)
    if discovery_domain and not (
        url.host == discovery_domain or url.host.endswith("." + discovery_domain)
    ):
        raise ValueError("The link discovery domain must own the retrieved document.")
    payload, media_type, last_modified = await _fetch_payload(url, MEDIA_TYPES)
    source = payload.decode("utf-8-sig")
    title = None
    links: tuple[str, ...] = ()
    if media_type == "text/html":
        parser = _VisibleText()
        parser.feed(source)
        parser.close()
        title = " ".join("".join(parser.title).split()) or None
        source = "\n".join(
            " ".join(line.split()) for line in "".join(parser.body).splitlines() if line.strip()
        )
        links = _discovered_links(url, parser.hrefs, allowed_hosts, discovery_domain)
    return DocumentEvidence(
        source_url=str(url),
        retrieved_at=datetime.now(UTC),
        media_type=media_type,
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes_received=len(payload),
        last_modified_header=last_modified,
        title=title,
        text=source,
        links=links,
    )


def validate_document_url(raw: str, allowed_hosts: tuple[str, ...]) -> None:
    _approved_url(raw, allowed_hosts)


async def search_public(provider: SearchProvider, query: str, limit: int = 5) -> SearchEvidence:
    """Search a fixed public catalog without visiting URLs returned by the provider."""
    query = query.strip()
    if not 1 <= len(query) <= 256 or not query.isprintable() or not 1 <= limit <= 10:
        raise ValueError("Use a printable public query of 1–256 characters and 1–10 results.")
    if provider == "github":
        host, path = "api.github.com", "/search/repositories"
        params = {"q": query, "per_page": str(limit)}
    elif provider == "crossref":
        host, path = "api.crossref.org", "/works"
        params = {"query.bibliographic": query, "rows": str(limit), "select": "DOI,title"}
    else:
        raise ValueError("Select the github or crossref catalog.")
    url = _approved_url(f"https://{host}{path}?{urlencode(params)}", (host,))
    payload, _, _ = await _fetch_payload(url, {"application/json"})
    response = json.loads(payload.decode("utf-8-sig"))
    try:
        rows = response["items"] if provider == "github" else response["message"]["items"]
        if not isinstance(rows, list):
            raise TypeError("Expected a result list.")
        hits = []
        for row in rows[:limit]:
            if provider == "github":
                name = row["full_name"]
                if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", name):
                    continue
                hits.append(
                    SearchHit(
                        title=name,
                        url=f"https://github.com/{name}",
                        description=(row.get("description") or "")[:400] or None,
                    )
                )
            else:
                doi = row["DOI"]
                titles = row.get("title", [])
                if not titles or not re.fullmatch(r"10\.\d{4,9}/[^\s?#]+", doi):
                    continue
                hits.append(SearchHit(title=titles[0][:400], url=f"https://doi.org/{doi}"))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("The public catalog returned an unexpected response.") from error
    return SearchEvidence(
        provider=provider,
        query=query,
        source_url=str(url),
        retrieved_at=datetime.now(UTC),
        sha256=hashlib.sha256(payload).hexdigest(),
        hits=tuple(hits),
        incomplete=response.get("incomplete_results") is True,
    )
