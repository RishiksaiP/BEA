"""Bounded search and passage receipts for the first-party BEA workspace."""

import asyncio
import json
import os
import re
from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urlencode, urljoin, urlsplit
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bea.research import (
    MAX_BYTES,
    DocumentEvidence,
    _approved_url,
    _fetch_payload,
    fetch_document,
    search_public,
    validate_document_url,
)

Provider = Literal[
    "auto", "wikipedia", "github", "crossref", "searxng", "brave", "models", "federal_register"
]
Depth = Literal["quick", "standard", "deep"]
MAX_SOURCES = {"quick": 2, "standard": 3, "deep": 5}
FEDERAL_REGISTER = "www.federalregister.gov"
REGISTER_FULL_TEXT = re.compile(r"/documents/full_text/html/\d{4}/\d{2}/\d{2}/[\w-]+\.html")
GITHUB_SLUG = r"[A-Za-z0-9-]{1,39}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}"
MODEL_QUERY_TAIL = re.compile(
    r"\s+(?:(?:ai|language)\s+)?(?:model\s+(?:sizes?|parameters?|weights|comparison)"
    r"|parameter\s+counts?|documentation|model\s+cards?)\b.*",
    re.I,
)


def model_queries(queries: list[str]) -> list[str]:
    """Return up to three distinct model names from the given queries.

    The function splits each query on ``vs.``/``versus``/``and`` (case‑insensitive),
    strips the trailing model‑query tail, removes surrounding quotes, and then
    deduplicates the resulting names in a case‑insensitive manner while
    preserving the original casing of the first occurrence.
    """
    subjects = (
        MODEL_QUERY_TAIL.sub("", fragment).strip().strip("\"'")
        for query in queries
        for fragment in re.split(r"\s+(?:vs\.?|versus|and)\s+", query, flags=re.I)
    )
    # Deduplicate case‑insensitively but keep the first seen original string.
    seen = set()
    result = []
    for subject in subjects:
        if not subject:
            continue
        key = subject.casefold()
        if key not in seen:
            seen.add(key)
            result.append(subject)
            if len(result) == 3:
                break
    return result


def comparison_subjects(question: str) -> tuple[str, ...]:
    """Extract names from explicit comparisons with a clear model topic boundary."""
    match = re.search(
        r"\b(?:difference(?:s)? between|compare)\s+(.+?)\s+"
        r"(?:(?:ai |language )?model\s+(?:sizes?|weights|parameters)|"
        r"(?:as|for) (?:local )?(?:ai |language )?models?)\b",
        question,
        re.I,
    )
    if not match:
        return ()
    # Split on vs/versus/and, case‑insensitive
    subjects = re.split(r"\s+(?:vs\.?|versus|and)\s+", match[1], flags=re.I)
    # Deduplicate using Unicode caseless matching while preserving first spelling
    seen: dict[str, str] = {}
    for raw in subjects:
        name = raw.strip().strip("\"'")
        key = name.casefold()
        if key not in seen:
            seen[key] = name
    names = tuple(seen.values())
    # Validate name count and allowed characters
    if 2 <= len(names) <= 3 and all(re.fullmatch(r"[\w][\w .+-]{0,47}", name) for name in names):
        return names
    return ()


def names_model(value: str, subject: str) -> bool:
    # Match the family as written by publishers (Gemma 3, Gemma-3), while
    # distinguishing Qwen3 from Qwen3.5. URL path components are valid boundaries.
    parts = re.split(r"[\s_-]+", subject)
    name = r"[\s_-]*".join(re.escape(part) for part in parts)
    return bool(re.search(rf"(?<!\w){name}(?!\w|\.\d)", value, re.I))


class SearchRequest(BaseModel):
    provider: Provider = "auto"
    queries: list[str] = Field(min_length=1, max_length=3)
    domain: str = Field(default="", max_length=253, pattern=r"^[a-zA-Z0-9.-]*$")
    freshness: Literal["", "day", "week", "month", "year"] = ""
    allow_paid: bool = True


class SearchResult(BaseModel):
    id: str
    title: str
    url: str
    domain: str
    snippet: str = ""
    published: str | None = None
    retrieved_at: datetime
    query: str
    provider: Provider


class EvidenceRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    urls: list[str] = Field(min_length=1, max_length=5)
    depth: Depth = "standard"
    focus_metadata: bool = False


class Passage(BaseModel):
    id: str
    url: str
    title: str
    retrieved_at: datetime
    sha256: str
    start: int
    end: int
    text: str


class SavedCitations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID
    response_id: UUID
    sources: list[Passage] = Field(max_length=10)

    def checked(self, conversation_id: UUID, response_id: UUID) -> list[Passage]:
        if (self.conversation_id, self.response_id) != (conversation_id, response_id):
            raise ValueError("Saved citations belong to a different Chat reply.")
        seen: set[str] = set()
        for source in self.sources:
            if (
                not re.fullmatch(r"E[1-9][0-9]{0,2}", source.id)
                or source.id in seen
                or not re.fullmatch(r"[0-9a-f]{64}", source.sha256)
                or source.start < 0
                or not 1 <= source.end - source.start == len(source.text) <= 1000
                or source.retrieved_at.utcoffset() is None
                or not 1 <= len(source.title) <= 240
            ):
                raise ValueError("The saved source receipt is invalid.")
            public_url(source.url)
            if urlsplit(source.url).query:
                raise ValueError("The saved source URL contains a query.")
            seen.add(source.id)
        return self.sources


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    sources: list[str] = Field(min_length=1, max_length=5)


class Report(BaseModel):
    claims: list[Claim] = Field(min_length=1, max_length=8)


def _provider_order(provider: Provider, freshness: str, allow_paid: bool) -> tuple[Provider, ...]:
    if provider != "auto":
        if provider == "brave" and not allow_paid:
            raise ValueError("Brave Search must be enabled in Tools and Integrations.")
        if provider == "brave" and not os.environ.get("BEA_BRAVE_SEARCH_KEY"):
            raise ValueError("Brave Search requires BEA_BRAVE_SEARCH_KEY in BEA's environment.")
        if provider == "searxng" and not os.environ.get("BEA_SEARXNG_URL"):
            raise ValueError("SearXNG requires BEA_SEARXNG_URL in BEA's environment.")
        if provider == "searxng" and freshness == "week":
            raise ValueError("SearXNG supports day, month, and year filters.")
        if freshness and provider not in ("searxng", "brave", "federal_register"):
            raise ValueError(
                "This catalog cannot filter by date. Choose a dated catalog or a web provider."
            )
        return (provider,)
    available: list[Provider] = []
    if os.environ.get("BEA_SEARXNG_URL") and freshness != "week":
        available.append("searxng")
    if allow_paid and os.environ.get("BEA_BRAVE_SEARCH_KEY"):
        available.append("brave")
    if not freshness:
        available.append("wikipedia")
    if not available:
        raise ValueError("Configure Brave or SearXNG to search by date.")
    return tuple(available)


def public_url(raw: str) -> str:
    if len(raw) > 1800 or "\\" in raw:
        raise ValueError("Use a bounded public HTTPS URL.")
    parsed = urlsplit(raw)
    host = parsed.hostname or ""
    return str(_approved_url(raw, (host,)))


async def _search_payload(
    provider: Provider, query: str, freshness: str
) -> list[tuple[str, str, str, str | None]]:
    if provider == "github" and re.fullmatch(GITHUB_SLUG, query):
        host = "api.github.com"
        repo_url = _approved_url(f"https://{host}/repos/{query}", (host,))
        payload, _, _ = await _fetch_payload(repo_url, {"application/json"})
        repo = json.loads(payload)
        name = repo["full_name"]
        if (
            not isinstance(name, str)
            or name.casefold() != query.casefold()
            or repo["private"] is not False
        ):
            return []
        return [(name, f"https://github.com/{name}", repo.get("description") or "", None)]
    if provider in ("github", "crossref"):
        result = await search_public(provider, query, 8)
        return [(row.title, row.url, row.description or "", None) for row in result.hits]

    headers: dict[str, str] = {}
    if provider == "wikipedia":
        host = "en.wikipedia.org"
        url = f"https://{host}/w/rest.php/v1/search/page?{urlencode({'q': query, 'limit': 8})}"
    elif provider == "models":
        host = "huggingface.co"
        params = {
            "search": "-".join(query.split()),
            "limit": "8",
            "sort": "downloads",
            "direction": "-1",
        }
        url = f"https://{host}/api/models?{urlencode(params)}"
    elif provider == "brave":
        key = os.environ.get("BEA_BRAVE_SEARCH_KEY")
        if not key:
            raise ValueError("Brave Search has no configured API key.")
        host = "api.search.brave.com"
        params = {"q": query, "count": "8"}
        if freshness:
            params["freshness"] = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}[
                freshness
            ]
        url = f"https://{host}/res/v1/web/search?{urlencode(params)}"
        headers["X-Subscription-Token"] = key
    elif provider == "federal_register":
        host = FEDERAL_REGISTER
        params = {"conditions[term]": query, "per_page": "8", "order": "relevance"}
        if freshness:
            today = datetime.now(UTC).date()
            days = {"day": 1, "week": 7, "month": 31, "year": 366}[freshness]
            params["conditions[publication_date][gte]"] = (today - timedelta(days=days)).isoformat()
            params["conditions[publication_date][lte]"] = today.isoformat()
        fields = ("title", "body_html_url", "publication_date", "abstract")
        query_string = urlencode([*params.items(), *(("fields[]", field) for field in fields)])
        url = f"https://{host}/api/v1/documents.json?{query_string}"
    elif provider == "searxng":
        target = os.environ.get("BEA_SEARXNG_URL")
        if not target:
            raise ValueError("SearXNG has no configured instance URL.")
        endpoint = urlsplit(target)
        if endpoint.query or endpoint.fragment or endpoint.username or endpoint.password:
            raise ValueError("Configure a SearXNG base URL without credentials.")
        host = endpoint.hostname or ""
        args = {"q": query, "format": "json"}
        if freshness:
            args["time_range"] = freshness
        url = f"{target.rstrip('/')}/search?{urlencode(args)}"
    else:
        raise ValueError("Choose a concrete search provider.")

    if provider == "searxng" and host == "127.0.0.1" and urlsplit(url).scheme == "http":
        payload = await _local_search(url)
    elif headers:
        payload, _, _ = await _fetch_payload(
            _approved_url(url, (host,)), {"application/json"}, headers=headers
        )
    else:
        payload, _, _ = await _fetch_payload(_approved_url(url, (host,)), {"application/json"})
    data = json.loads(payload)
    if provider == "models":
        name_prefix = "-".join(query.casefold().split())
        models: list[tuple[str, str, str, str | None]] = [
            (
                name,
                f"https://huggingface.co/{name}",
                tag if isinstance(tag := row.get("pipeline_tag"), str) else "Public model card",
                None,
            )
            for row in data[:8]
            if isinstance(name := row.get("id"), str)
            and re.fullmatch(r"[\w.-]+/[\w.-]+", name)
            and all(part not in {".", ".."} for part in name.split("/"))
        ]
        exact = [
            row
            for row in models
            if row[0].split("/", 1)[-1].casefold() == name_prefix
            or row[0].split("/", 1)[-1].casefold().startswith(name_prefix + "-")
        ]
        return exact or models
    if provider == "wikipedia":
        return [
            (
                row["title"],
                f"https://en.wikipedia.org/wiki/{row['key']}",
                row.get("description") or "",
                None,
            )
            for row in data["pages"][:8]
        ]
    if provider == "federal_register":
        return [
            (
                row["title"],
                row["body_html_url"],
                row.get("abstract") or "",
                row.get("publication_date"),
            )
            for row in data["results"][:8]
            if isinstance(row.get("body_html_url"), str)
            and (page := urlsplit(row["body_html_url"])).hostname == FEDERAL_REGISTER
            and REGISTER_FULL_TEXT.fullmatch(page.path)
            and not page.query
        ]
    rows = data.get("web", {}).get("results", []) if provider == "brave" else data["results"]
    return [
        (
            row["title"],
            row["url"],
            row.get("description") or row.get("content") or "",
            row.get("publishedDate") or row.get("page_age"),
        )
        for row in rows[:8]
    ]


async def _local_search(url: str) -> bytes:
    """The exact operator-configured IPv4 loopback instance is a provider, never a source."""
    async with (
        asyncio.timeout(12),
        httpx.AsyncClient(trust_env=False, follow_redirects=False) as client,
        client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response,
    ):
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("The local search provider returned compressed output.")
        body = bytearray()
        async for chunk in response.aiter_raw():
            if len(body) + len(chunk) > MAX_BYTES:
                raise ValueError("The local search provider exceeded its response limit.")
            body.extend(chunk)
    return bytes(body)


def _error(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code == 429:
            return "Provider rate limit reached."
        return f"HTTP {error.response.status_code}."
    if isinstance(error, httpx.TimeoutException | TimeoutError):
        return "Request timed out."
    if isinstance(error, httpx.RequestError | OSError):
        return "Could not connect to the host."
    return "The provider or source returned unsupported data."


async def search(request: SearchRequest) -> tuple[list[SearchResult], list[str]]:
    providers = _provider_order(request.provider, request.freshness, request.allow_paid)
    queries = list(dict.fromkeys(query.strip() for query in request.queries))
    if any(not 1 <= len(query) <= 256 or not query.isprintable() for query in queries):
        raise ValueError("Use one to three printable queries of at most 256 characters each.")
    domain = request.domain.casefold()

    async def find(query: str) -> tuple[list[SearchResult], list[str]]:
        errors: list[str] = []
        for provider in providers:
            if domain and provider == "wikipedia" and domain != "en.wikipedia.org":
                errors.append("Wikipedia cannot search other domains.")
                continue
            submitted = (
                f"{query} site:{domain}" if domain and provider in ("brave", "searxng") else query
            )
            try:
                rows = await _search_payload(provider, submitted, request.freshness)
            except (
                ValueError,
                httpx.HTTPError,
                OSError,
                TimeoutError,
                KeyError,
                TypeError,
            ) as error:
                errors.append(f"{provider} · {_error(error)}")
                continue
            results = []
            for title, raw, snippet, published in rows:
                if not isinstance(raw, str) or not isinstance(title, str):
                    continue
                try:
                    url = public_url(raw)
                except (ValueError, httpx.InvalidURL):
                    continue
                host = urlsplit(url).hostname or ""
                if domain and host != domain and not host.endswith(f".{domain}"):
                    continue
                results.append(
                    SearchResult(
                        id="",
                        title=title[:240],
                        url=url,
                        domain=host,
                        snippet=snippet[:420] if isinstance(snippet, str) else "",
                        published=published[:60] if isinstance(published, str) else None,
                        retrieved_at=datetime.now(UTC),
                        query=query,
                        provider=provider,
                    )
                )
            if results:
                return results, errors
        return [], errors

    unique: dict[str, SearchResult] = {}
    warnings: list[str] = []
    for results, errors in await asyncio.gather(*(find(query) for query in queries)):
        warnings.extend(errors)
        for result in results:
            if result.url not in unique:
                result.id = f"R{len(unique) + 1}"
                unique[result.url] = result
    return list(unique.values()), list(dict.fromkeys(warnings))


def extract_passages(
    doc: DocumentEvidence, question: str, source: int, *, focus_metadata: bool = False
) -> list[Passage]:
    terms = {
        word.casefold()
        for word in re.findall(r"\w{4,}", question)
        if word.casefold() not in {"does", "with", "from", "what", "when", "about", "there", "have"}
    }
    spans: list[tuple[int, int, int]] = []
    if focus_metadata:
        fields = r"created|published|released|filed|effective|[\w-]*version|abstract"
        labels = re.compile(rf"(?mi)^(?:{fields})(?:\s+date)?\s*:?\s*(?=\n|\d)")
        for match in list(labels.finditer(doc.text))[:8]:
            start = max(0, match.start() - 48)
            end = min(len(doc.text), max(start + 620, match.end() + 420))
            nearby = doc.text[start:end]
            spans.append((24 + 8 * len(labels.findall(nearby)), start, end))
    for match in re.finditer(r"[^\n]+", doc.text):
        for offset in range(match.start(), match.end(), 620):
            end = min(offset + 620, match.end())
            excerpt = doc.text[offset:end]
            if len(excerpt.strip()) < 45:
                continue
            start = max(0, offset - 50)
            stop = min(len(doc.text), max(end, start + 580))
            text = doc.text[start:stop].casefold()
            score = sum(2 + min(text.count(term), 3) for term in terms if term in text)
            if terms & {"sizes", "size", "parameters", "parameter", "billion"}:
                counts = re.findall(r"\b\d+(?:\.\d+)?\s*(?:billion|[bm]\b)", text)
                score += min(len(counts), 8) * 3
            spans.append((score, start, stop))
    best: list[tuple[int, int, int]] = []
    for candidate in sorted(spans, key=lambda item: (-item[0], item[1])):
        _, start, end = candidate
        if not any(start < other_end and end > other_start for _, other_start, other_end in best):
            best.append(candidate)
            if len(best) == 2:
                break
    return [
        Passage(
            id=f"S{source}P{index}",
            url=doc.source_url,
            title=(doc.title or doc.source_url)[:240],
            retrieved_at=doc.retrieved_at,
            sha256=doc.sha256,
            start=start,
            end=end,
            text=doc.text[start:end],
        )
        for index, (_, start, end) in enumerate(sorted(best, key=lambda item: item[1]), 1)
    ]


async def _read_source(url: str) -> DocumentEvidence:
    host = urlsplit(url).hostname or ""
    async with asyncio.timeout(17):
        for _ in range(3):
            try:
                return await fetch_document(url, (host,))
            except httpx.HTTPStatusError as error:
                location = error.response.headers.get("Location")
                if not error.response.is_redirect or location is None:
                    raise
                target = urljoin(url, location)
                validate_document_url(target, (host,))
                if urlsplit(target).query:
                    raise ValueError(
                        "Redirects to query-bearing source URLs are not permitted."
                    ) from error
                url = target
    raise ValueError("The source exceeded its same-host redirect limit.")


async def collect(request: EvidenceRequest) -> tuple[list[Passage], list[str]]:
    sources = tuple(dict.fromkeys(public_url(raw) for raw in request.urls))
    if len(sources) > MAX_SOURCES[request.depth]:
        raise ValueError("Select fewer sources for the chosen research depth.")
    for url in sources:
        if urlsplit(url).query:
            raise ValueError("Use public source URLs without query strings.")
    allowed_hosts = tuple(urlsplit(url).hostname or "" for url in sources)
    for url in sources:
        validate_document_url(url, allowed_hosts)
    results = await asyncio.gather(*(_read_source(url) for url in sources), return_exceptions=True)
    passages: list[Passage] = []
    errors: list[str] = []
    for index, (source, result) in enumerate(zip(sources, results, strict=True), 1):
        if isinstance(result, Exception):
            errors.append(f"{source} · {_error(result)}")
        elif isinstance(result, DocumentEvidence):
            excerpts = extract_passages(
                result, request.question, index, focus_metadata=request.focus_metadata
            )
            if not excerpts:
                errors.append(f"{source} · No usable text.")
            passages.extend(excerpts)
    return passages, errors


def verify_report(text: str, passages: list[Passage]) -> Report | None:
    normalized = text.strip()
    if normalized.startswith("```json") and normalized.endswith("```"):
        normalized = normalized[7:-3].strip()
    try:
        report = Report.model_validate_json(normalized)
    except ValidationError:
        return None
    ids = {item.id for item in passages}
    if any(not claim.text.strip() or not set(claim.sources) <= ids for claim in report.claims):
        return None
    return report
