"""Resolve named public sites and retrieve issuer evidence for leadership claims."""

import asyncio
import json
import re
from datetime import date, datetime
from typing import Any, Protocol
from urllib.parse import urlencode, urljoin, urlsplit

import httpx
from pydantic import BaseModel

from bea.desktop_research import Passage, public_url
from bea.research import DocumentEvidence, _approved_url, _fetch_payload, fetch_document

WIKIDATA = "www.wikidata.org"
WIKIPEDIA = "en.wikipedia.org"
LEADER = r"(?:ceo|chief executive(?: officer)?)"
ROLE = re.compile(rf"\b{LEADER}\b", re.I)
EVENT = re.compile(
    r"\b(?:appoint\w*|reappoint\w*|reinstat\w*|resign\w*|retir\w*|"
    r"succeed\w*|steps? down|stepped down|interim|effective|transition|to become)\b",
    re.I,
)
DATED = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2},\s+20\d{2}\b",
    re.I,
)
COMPANY = re.compile(r"\b(?:company|corporation|conglomerate|manufacturer|business)\b", re.I)
NEWS_TOPIC = re.compile(
    r"(?:okay\s+)?(?:what(?:'s|s| is) going on with|what happ(?:ened|ens|ne) to|"
    r"what is new with)\s+([A-Za-z][\w.& -]{1,55})[?!.]?",
    re.I,
)
NEWS_PATH = re.compile(
    r"/(?:[a-z]{2}(?:-[a-z]{2})?/)?(?:news|newsroom|press-releases)"
    r"(?:/topics/company-news)?/?$",
    re.I,
)


class Entity(BaseModel, frozen=True):
    identity: str
    name: str
    homepage: str
    description: str = ""


class PublicIdentityCache(Protocol):
    def lookup_public_identity(self, key: str) -> str | None: ...
    def save_public_identity(self, key: str, record: str) -> None: ...


class Announcement(BaseModel, frozen=True):
    date: date
    passage: Passage


def name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def subject(text: str) -> str | None:
    """Read a named role-holder scope from user text, without mining old answers."""
    if not ROLE.search(text):
        return None
    before = re.search(rf"\b([A-Za-z][\w.-]{{1,44}})(?:'s|’s)?\s+{LEADER}\b", text, re.I)
    after = re.search(
        rf"\b{LEADER}\s+(?:of|at)\s+([A-Za-z][\w.& -]{{1,56}}?)(?=\s+(?:today|now|"
        r"recently|still|step|resign|leave|was|is|did|last|this|ever)\b|[?!.;,]|$)",
        text,
        re.I,
    )
    for match in (after, before):
        if match and match[1].casefold() not in {
            "the",
            "its",
            "current",
            "former",
            "interim",
            "acting",
            "a",
            "new",
            "that",
            "as",
            "was",
        }:
            return match[1].strip()
    return None


def leadership_subject(text: str, prior_questions: list[str]) -> str | None:
    if not ROLE.search(text) or not (
        "?" in text
        or re.match(
            r"(?:okay\s+)?(?:what|who|when|did|was|is|has|why|how|tell|check|find|look)", text, re.I
        )
    ):
        return None
    if named := subject(text):
        return named
    if re.search(r"\b(?:he|she|they|its|their|the|that|this)\b", text, re.I):
        for question in reversed(prior_questions):
            if name := subject(question):
                return name
            if match := NEWS_TOPIC.fullmatch(question.strip()):
                return match[1].strip()
    return None


def needs_leadership_context(text: str) -> bool:
    return bool(
        ROLE.search(text)
        and re.search(
            r"\b(?:what happened|resign\w*|leadership change|step(?:ped)? down|"
            r"interim|reinstat\w*|retir\w*|leave|not the)\b",
            text,
            re.I,
        )
    )


def public_name(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 .&'+-]{1,68}", value)) and not re.search(
        r"\b(?:secret|password|token|credential|file|directory|private)\b", value, re.I
    )


async def wiki_api(host: str, **params: str) -> dict[str, Any]:
    url = f"https://{host}/w/api.php?" + urlencode({"format": "json", **params})
    data, _, _ = await _fetch_payload(_approved_url(url, (host,)), {"application/json"})
    result = json.loads(data)
    if not isinstance(result, dict) or "error" in result:
        raise ValueError("The public identity catalogue returned unsupported data.")
    return result


async def wiki_pages(value: str, company: bool) -> dict[str, tuple[str, str]]:
    titles = f"{value}|{value} Inc." if company else value
    response = await wiki_api(
        WIKIPEDIA,
        action="query",
        formatversion="2",
        redirects="1",
        prop="pageprops",
        titles=titles,
    )
    found = {}
    for page in response.get("query", {}).get("pages", []):
        properties = page.get("pageprops", {})
        identity = properties.get("wikibase_item", "")
        description = properties.get("wikibase-shortdesc", "")
        if (
            "disambiguation" not in properties
            and re.fullmatch(r"Q[1-9][0-9]{0,13}", identity)
            and (not company or COMPANY.search(description))
        ):
            found[identity] = (page["title"], description)
    return found


async def wikipedia_homepage(title: str) -> list[tuple[bool, bool, str]]:
    response = await wiki_api(
        WIKIPEDIA, action="parse", formatversion="2", page=title, section="0", prop="text"
    )
    html = response.get("parse", {}).get("text", "")
    homes = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, re.S | re.I):
        if not re.search(r">\s*(?:Official website|Website)\s*</th>", row, re.I):
            continue
        for link in re.findall(r'\bhref="(https://[^"\s]+)"', row):
            try:
                url = public_url(link)
            except (ValueError, httpx.InvalidURL):
                continue
            parts = urlsplit(url)
            if not parts.query and parts.hostname != WIKIPEDIA:
                homes.append((parts.path not in ("", "/"), True, url))
    return homes


async def resolve_public_entity(
    value: str,
    *,
    company: bool = False,
    corrections: bool = True,
    cache: PublicIdentityCache | None = None,
) -> Entity | None:
    if not public_name(value):
        return None
    key = ("issuer:" if company else "site:") + " ".join(value.casefold().split())
    if cache and (previous := cache.lookup_public_identity(key)):
        return Entity.model_validate_json(previous)

    async def matches(query: str) -> dict[str, tuple[str, str]]:
        response = await wiki_api(
            WIKIDATA, action="wbsearchentities", search=query, language="en", limit="5"
        )
        found = {}
        for row in response.get("search", []):
            identity, label = row.get("id", ""), row.get("label", "")
            matched = row.get("match", {}).get("text", "")
            description = row.get("description", "")
            if (
                re.fullmatch(r"Q[1-9][0-9]{0,13}", identity)
                and (name_key(label) == name_key(query) or name_key(matched) == name_key(query))
                and (not company or COMPANY.search(description))
            ):
                found[identity] = (label, description)
        return found

    candidates = await wiki_pages(value, company)
    if not candidates:
        try:
            candidates = await matches(value)
        except httpx.HTTPError:
            candidates = {}
    if not candidates and company and corrections and re.fullmatch(r"[A-Za-z]{4,7}", value):
        # Bound correction to an extra vowel in a short ticker. Require one public company match.
        for index, character in enumerate(value.casefold()):
            if character in "aeiou":
                try:
                    candidates.update(await matches(value[:index] + value[index + 1 :]))
                except httpx.HTTPError:
                    break
    if len(candidates) != 1:
        return None
    identity, (label, description) = next(iter(candidates.items()))
    try:
        claims = await wiki_api(WIKIDATA, action="wbgetclaims", entity=identity, property="P856")
    except httpx.HTTPError:
        claims = {}
    destinations: list[tuple[bool, bool, str]] = []
    for claim in claims.get("claims", {}).get("P856", []):
        raw = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
        if claim.get("rank") == "deprecated" or not isinstance(raw, str):
            continue
        try:
            url = public_url(raw)
        except (ValueError, httpx.InvalidURL):
            continue
        parts = urlsplit(url)
        if not parts.query:
            destinations.append(
                (parts.path not in ("", "/"), claim.get("rank") != "preferred", url)
            )
    if not destinations:
        destinations = await wikipedia_homepage(label)
    if not destinations:
        return None
    # Prefer a registered service root to a product-marketing subpage.
    home = min(destinations, key=lambda item: item[:2])[2]
    entity = Entity(identity=identity, name=label, homepage=home, description=description)
    if cache:
        cache.save_public_identity(key, entity.model_dump_json())
    return entity


def publisher_host(url: str, authority: str) -> str | None:
    try:
        host = urlsplit(public_url(url)).hostname
    except (ValueError, httpx.InvalidURL):
        return None
    return host if host and (host == authority or host.endswith("." + authority)) else None


async def publisher_page(url: str, authority: str) -> DocumentEvidence | None:
    # Redirects are explicit, rechecked on every hop, and stay on the issuer's DNS family.
    for _ in range(3):
        host = publisher_host(url, authority)
        if not host:
            return None
        try:
            return await fetch_document(url, (host,), discovery_domain=authority)
        except httpx.HTTPStatusError as error:
            location = error.response.headers.get("location")
            if not error.response.is_redirect or not location:
                return None
            url = urljoin(url, location)
        except (ValueError, httpx.RequestError, OSError, TimeoutError):
            return None
    return None


def announcement(document: DocumentEvidence, earliest: date, today: date) -> Announcement | None:
    """Bind a dated, explicit appointment or departure statement to its exact source span."""
    title = document.title or ""
    if not ROLE.search(title) or not EVENT.search(title):
        return None
    # A title alone, a profile boilerplate, or a navigation teaser cannot establish an event.
    for match in re.finditer(r"(?m)^[^\n]{30,}$", document.text):
        snippet = match[0]
        if not ROLE.search(snippet) or not EVENT.search(snippet) or "." not in snippet:
            continue
        if not re.search(
            r"\b(?:announced|appointed|reinstated|resigned|steps? down|stepped down|"
            r"named|will succeed|will retire|will become)\b",
            snippet,
            re.I,
        ):
            continue
        nearby = document.text[max(0, match.start() - 500) : min(match.end(), match.start() + 130)]
        dates = list(DATED.finditer(nearby))
        if not dates:
            continue
        raw_date = re.sub(r"\b([A-Za-z]{3})[A-Za-z]*\.?", r"\1", dates[-1][0], count=1)
        try:
            published = datetime.strptime(raw_date, "%b %d, %Y").date()
        except ValueError:
            continue
        if not earliest <= published <= today:
            continue
        # Keep whole short sentences. When a source runs sentences together, cap the exact span.
        first = re.search(r"(?<=[.!?])\s+(?=[A-Z])", snippet[80:440])
        end = 80 + first.start() if first else min(len(snippet), 440)
        excerpt = snippet[:end]
        if not ROLE.search(excerpt) or not EVENT.search(excerpt):
            continue
        return Announcement(
            date=published,
            passage=Passage(
                id="E1",
                url=document.source_url,
                title=title[:240],
                retrieved_at=document.retrieved_at,
                sha256=document.sha256,
                start=match.start(),
                end=match.start() + end,
                text=excerpt,
            ),
        )
    return None


async def leadership_announcements(
    entity: Entity, earliest: date, today: date
) -> list[Announcement]:
    authority = (urlsplit(entity.homepage).hostname or "").removeprefix("www.")
    if not authority:
        return []
    origin = f"https://{urlsplit(entity.homepage).netloc}"
    seeds = (
        entity.homepage,
        origin + "/newsroom/",
        f"https://investor.{authority}/news/press-releases/default.aspx",
        f"https://newsroom.{authority}/",
        f"https://news.{authority}/",
    )

    async def pages(urls: list[str]) -> list[DocumentEvidence]:
        found = await asyncio.gather(*(publisher_page(url, authority) for url in urls))
        return [doc for doc in found if doc is not None]

    documents = await pages(list(seeds))
    links = dict.fromkeys(link for doc in documents for link in doc.links)
    archives = [
        link
        for link in links
        if NEWS_PATH.fullmatch(urlsplit(link).path) and not urlsplit(link).query
    ]
    documents += await pages(archives[:3])
    pagination = dict.fromkeys(
        link
        for doc in documents
        for link in doc.links
        if NEWS_PATH.fullmatch(urlsplit(link).path) and urlsplit(link).query in {"page=2", "page=3"}
    )
    documents += await pages(list(pagination)[:4])
    events = dict.fromkeys(
        link
        for doc in documents
        for link in doc.links
        if not urlsplit(link).query
        and ROLE.search(urlsplit(link).path.replace("-", " "))
        and EVENT.search(urlsplit(link).path.replace("-", " "))
    )
    documents += await pages(list(events)[:6])
    unique: dict[tuple[date, str], Announcement] = {}
    for doc in documents:
        if result := announcement(doc, earliest, today):
            key = result.date, name_key(result.passage.text)[:250]
            unique.setdefault(key, result)
    return sorted(unique.values(), key=lambda item: item.date)[-4:]
