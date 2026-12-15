"""Controller routes for explicit desktop actions and capability discovery."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import date, timedelta
from functools import partial
from urllib.parse import urlencode, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from bea.core.budgets import RunLimits
from bea.desktop_agent import ChatOptions
from bea.desktop_publishers import (
    Entity,
    PublicIdentityCache,
    leadership_announcements,
    leadership_subject,
    needs_leadership_context,
    public_name,
    resolve_public_entity,
)
from bea.desktop_research import GITHUB_SLUG, Passage, SearchRequest, public_url, search
from bea.execution.base import AuthorizationScope
from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityEnvironment,
    CapabilityRegistry,
    Invocation,
    Product,
)
from bea.research import fetch_document
from bea.tools.specialists import SpecialistDescriptor

Host = Callable[[str, dict[str, JsonValue]], Awaitable[str]]
Activity = Callable[[str, str, str], None]

PREFIX = r"(?:(?:please|can you|could you|would you)\s+)?"
OPEN = re.compile(
    PREFIX + r"(?:open(?: up)?|launch|go to|navigate to|visit|take me to|pull up|bring up)\s+(.+)",
    re.I,
)
WRONG_DESTINATION = re.compile(
    r"(?:(?:that(?: was|'s| is)|you opened) (?:the )?wrong (?:page|site|website|tab)|"
    r"wrong (?:page|site|website|tab))(?:[.,;]\s*(.+))?",
    re.I,
)
GITHUB = re.compile(
    r"(?:a\s+)?new\s+github\s+(?:repo|repository)|github(?:'s)?\s+"
    r"(?:new\s+(?:repo|repository)|(?:repo|repository)\s+creation\s+page)",
    re.I,
)
GYM = re.compile(r"\bbea[ -]gym\b", re.I)
CODE_REQUEST = re.compile(
    PREFIX
    + r"(?:run|execute|create|write|make|build|implement|fix|debug|diagnose|figure out|find out)\b"
    r"[^.\r\n]{0,180}\b(?:python|program|script|unit tests?|tests?|crashes|code)\b",
    re.I,
)
INVENTORY = re.compile(
    r"(?:what (?:are you|can you do|tools do you have)|"
    r"(?:show|list)(?: me)? (?:your |available )?(?:tools|capabilities)|"
    r"can you (?:access my browser|create tools|improve yourself|monitor websites))",
    re.I,
)
ACTIVE_PAGE = re.compile(
    PREFIX + r"(?:look at|read|inspect|describe)\s+(?:my|the|this)\s+"
    r"(?:(?:current|active)\s+)?(?:browser\s+)?(?:tab|page)",
    re.I,
)
ALERTS = re.compile(
    PREFIX + r"(?:show|list)(?: me)? (?:my |the )?(?:monitoring jobs|website alerts)", re.I
)
CANCEL_ALERT = re.compile(
    PREFIX + r"cancel (?:my |the )?(?:website alert|monitoring job)(?: ([\w-]+))?", re.I
)
PROJECT_FILES = re.compile(
    PREFIX + r"(?:inspect|list|show(?: me)?)\s+(?:my|the)\s+(?:authorized\s+)?project files",
    re.I,
)
GITHUB_READ = re.compile(
    PREFIX + rf"(?:inspect|check|look up)\s+(?:the\s+)?(?:public\s+)?"
    rf"github\s+(?:repo(?:sitory)?\s+)?({GITHUB_SLUG})",
    re.I,
)
GITHUB_PRIVATE_FORM = re.compile(
    PREFIX + r"create\s+(?:a\s+)?private\s+github\s+(?:repo|repository)\s+"
    r"(?:named|called)\s+([A-Za-z0-9_.-]{1,100})",
    re.I,
)
PYTHON_RELEASE = re.compile(
    PREFIX + r"(?:(?:search (?:the (?:internet|web)|online) for|look up|find|what is)\s+)?"
    r"(?:the\s+)?(?:latest|current)\s+(?:stable\s+)?python\s+(?:release|version)",
    re.I,
)


class Input(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(default="", max_length=2048)


class TabReceipt(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    requested: str
    observed: str
    matches: bool = Field(strict=True)
    selected: bool = Field(strict=True)
    tab_id: str = Field(min_length=1, max_length=100)


class PageReceipt(BaseModel, frozen=True):
    title: str
    page: str
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class CodingReviewReceipt(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    review_id: str = Field(pattern=r"^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$")
    accepted: bool


class Reply(BaseModel, frozen=True):
    text: str
    evidence: str = ""
    completed: bool = True
    sources: tuple[Passage, ...] = ()


def open_target(text: str) -> str | None:
    match = OPEN.fullmatch(text)
    if match is None:
        return None
    target = match[1].strip()
    phrase = target.rstrip(".!?").lower()
    if phrase in {"a new tab", "new tab", "a browser tab", "a new browser tab"}:
        return "about:blank"
    if phrase in {"github", "github.com", "the github website"}:
        return "https://github.com/"
    if GITHUB.fullmatch(phrase):
        return "https://github.com/new"
    if re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}(?:/[\w./%-]*)?", phrase, re.I):
        return public_url("https://" + target.rstrip("."))
    if re.match(r"\w[\w+.-]*:", target):
        # Navigation is a direct user request. Never accept an action proposed
        # by the model, a page, an attachment or an earlier assistant turn.
        url = target.removesuffix(".")
        if len(url) > 2048 or re.search(r'[\s"<>\\]|[\x00-\x1f\x7f]', url):
            raise ValueError("Provide one valid public HTTPS URL.")
        return public_url(url)
    return None


def _tab_location(url: str) -> tuple[str, str, int, str]:
    parts = urlsplit(url)
    return (
        parts.scheme,
        (parts.hostname or "").removeprefix("www."),
        parts.port or 443,
        parts.path.removesuffix("/"),
    )


def _describe(registry: CapabilityRegistry, environment: CapabilityEnvironment) -> str:
    details = []
    for entry in registry.discover(environment):
        label = entry["specialist"]["id"].replace("-", " ").capitalize()
        limit = "; ".join(entry["limitations"])
        status = entry["ineligible"] or "available"
        details.append(f"- {label} — {status}. {limit}")
    return (
        "I’m BEA, a local assistant with a browser, project workspace and scoped tools.\n\n"
        + "\n".join(details)
        + "\n\n"
        "Chat also supports public-source research, exact calculations, saved preferences, "
        "project reads with a selected project, and local OCR for attached images. "
        "Terminal, editing, testing and Git writes use the scoped Code workspace. "
        "Model switching, experimental specialists, reviewed self-development and training "
        "use their separate authorized workflows."
    )


async def desktop_action(
    question: str,
    options: ChatOptions,
    host: Host,
    gym: Callable[[str], Awaitable[Reply]],
    activity: Activity,
    *,
    gecko: bool,
    prior_questions: Sequence[str] = (),
    identity_cache: Callable[[], PublicIdentityCache] | None = None,
) -> Reply | None:
    text = question.strip()
    phrase = text.rstrip(".!?")
    if correction := WRONG_DESTINATION.fullmatch(phrase):
        revised = (correction[1] or "").removesuffix(" instead").strip()
        if not OPEN.fullmatch(revised):
            return Reply(
                text="Which page did you mean? Give me its HTTPS address "
                "or ask me to open it by name.",
                completed=False,
            )
        text = phrase = revised
    elif (
        prior_questions
        and WRONG_DESTINATION.fullmatch(prior_questions[-1].strip().rstrip(".!?"))
        and re.fullmatch(r"https://\S+", text, re.I)
    ):
        text = phrase = "Open " + text
    name: str
    target = ""
    prepared_form = False
    try:
        destination = open_target(text)
    except ValueError as error:
        return Reply(text=str(error), completed=False)
    if destination:
        name, target = "browser-open", destination
    elif open_match := OPEN.fullmatch(text):
        name, target = "browser-discover", open_match[1].strip().rstrip(".!?")
    elif publisher := leadership_subject(text, list(prior_questions)):
        name, target = "leadership-research", publisher
    elif needs_leadership_context(text):
        return Reply(text="Which company’s leadership should I check?", completed=False)
    elif ACTIVE_PAGE.fullmatch(phrase):
        name = "browser-read"
    elif PROJECT_FILES.fullmatch(phrase):
        name = "project-list"
    elif PYTHON_RELEASE.fullmatch(phrase):
        name = "python-release"
    elif match := GITHUB_READ.fullmatch(phrase):
        name, target = "github-metadata", match[1]
    elif match := GITHUB_PRIVATE_FORM.fullmatch(phrase):
        prepared_form = True
        name = "browser-open"
        target = "https://github.com/new?" + urlencode({"name": match[1], "visibility": "private"})
    elif ALERTS.fullmatch(phrase):
        name = "alerts-list"
    elif match := CANCEL_ALERT.fullmatch(phrase):
        name, target = "alerts-cancel", match[1] or ""
    elif GYM.search(phrase):
        name = "gym-discovery"
        target = phrase
    elif INVENTORY.fullmatch(phrase):
        name = "discovery"
    elif re.fullmatch(PREFIX + r"create\b.*\bgithub\b.*\b(?:repo|repository)\b.*", phrase, re.I):
        return Reply(
            text="Repository creation requires an authenticated account and confirmation of the "
            "owner, name and visibility. Ask me to open the GitHub creation page to continue.",
            completed=False,
        )
    elif re.fullmatch(
        PREFIX + r"(?:list|show(?: me)?)\s+my\s+github\s+(?:repos|repositories)", phrase, re.I
    ):
        return Reply(
            text="Chat has no authenticated GitHub repository-list connection. "
            "I can open GitHub in your browser profile or inspect a named public repository.",
            completed=False,
        )
    elif CODE_REQUEST.match(phrase):
        name, target = "coding-review", text
    else:
        return None

    registry = CapabilityRegistry()

    async def check_lookup(queries: list[JsonValue]) -> None:
        if not options.web:
            raise ValueError("Enable web access in BEA to look up the public name.")
        if (
            options.private_context
            and await host("research_review", {"queries": queries}) != "approved"
        ):
            raise ValueError("The public lookup was declined.")

    async def navigation_entity(label: str) -> Entity | None:
        cache = identity_cache() if identity_cache else None
        if re.fullmatch(r"(?:my |the )?(?:email|e-mail|mail|webmail|inbox)", label, re.I):
            for old in reversed(prior_questions[-4:]):
                if match := OPEN.fullmatch(old.strip()):
                    candidate = match[1].strip().rstrip(".!?")
                    if not public_name(candidate) or re.search(
                        r"\b(?:my|inbox|email)\b", candidate, re.I
                    ):
                        continue
                    await check_lookup([candidate])
                    result = await resolve_public_entity(candidate, cache=cache)
                    if result and re.search(r"\b(?:e-?mail|webmail)\b", result.description, re.I):
                        return result
            raise ValueError("Which email provider should I open?")
        label = re.sub(r"^(?:the )|(?:\s+(?:site|website))$", "", label, flags=re.I)
        if not public_name(label):
            raise ValueError("Which public website should I open?")
        await check_lookup([label])
        return await resolve_public_entity(label, cache=cache)

    async def invoke(identity: str, request: Input, _: Invocation) -> Product[Reply]:
        match identity:
            case "browser-open" | "browser-discover":
                target_url = request.target
                if identity == "browser-discover":
                    async with asyncio.timeout(20):
                        entity = await navigation_entity(target_url)
                    if entity is None:
                        raise ValueError("I couldn’t identify one official site for that name.")
                    target_url = entity.homepage
                if target_url != "about:blank" and not options.web:
                    raise ValueError("Enable web access in BEA to open an external page.")
                receipt = TabReceipt.model_validate_json(
                    await host("open_browser_tab", {"url": target_url})
                )
                if receipt.requested != target_url:
                    raise ValueError("Firefox did not confirm the requested tab.")
                if not receipt.matches or _tab_location(receipt.observed) != _tab_location(
                    target_url
                ):
                    return Product(
                        Reply(
                            text=f"Firefox loaded `{receipt.observed}` in a new tab. "
                            "It differs from the requested page. Which address should I open?",
                            evidence=receipt.tab_id,
                            completed=False,
                        )
                    )
                if not receipt.selected:
                    return Product(
                        Reply(
                            text=f"Firefox loaded `{receipt.observed}` in a background tab. "
                            "The selected tab changed during the request.",
                            evidence=receipt.tab_id,
                            completed=False,
                        )
                    )
                if target_url == "about:blank":
                    answer = "I opened a new blank tab."
                else:
                    answer = f"I opened `{receipt.observed}` in a new tab."
                    if prepared_form:
                        answer = (
                            "I opened the GitHub creation link with the requested name and private "
                            "visibility. Review the settings on GitHub before submitting."
                        )
                    elif target_url == "https://github.com/new":
                        answer = (
                            "I opened GitHub’s new repository page in a tab. "
                            "GitHub may ask you to sign in there."
                        )
                return Product(Reply(text=answer, evidence=receipt.tab_id))
            case "leadership-research":
                await check_lookup([request.target])
                async with asyncio.timeout(40):
                    issuer = await resolve_public_entity(
                        request.target,
                        company=True,
                        corrections=not options.private_context,
                        cache=identity_cache() if identity_cache else None,
                    )
                    if not issuer:
                        raise ValueError(
                            "I couldn’t resolve the company. Which organization do you mean?"
                        )
                    today = date.today()
                    events = await leadership_announcements(
                        issuer, today - timedelta(days=366), today
                    )
                if not events:
                    raise ValueError(
                        f"I couldn’t verify a dated leadership announcement from {issuer.name}."
                    )
                passages = tuple(
                    event.passage.model_copy(update={"id": f"E{index}"})
                    for index, event in enumerate(events, 1)
                )
                timeline = "\n".join(
                    f"- **{event.date:%B %d, %Y}** — {passage.text} [{passage.id}]"
                    for event, passage in zip(events, passages, strict=True)
                )
                years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
                outside = years - {str(event.date.year) for event in events}
                if outside:
                    header = "The announcements I found do not establish what happened in "
                    header += ", ".join(sorted(outside)) + ". The dated events I could verify were:"
                elif re.search(r"\b(?:why|health|medical|because)\b", question, re.I):
                    header = "The company announcements establish the timing below. "
                    header += "I could not verify the proposed reason from these passages."
                else:
                    header = f"I found these dated leadership statements from {issuer.name}."
                return Product(
                    Reply(
                        text=header + "\n\n" + timeline,
                        evidence=passages[-1].sha256,
                        sources=passages,
                        completed=not outside,
                    )
                )
            case "browser-read":
                page = PageReceipt.model_validate_json(await host("browser", {"operation": "read"}))
                return Product(
                    Reply(
                        text=f"I read **{page.title}**.\n\n{page.text[:500]}",
                        evidence=page.document_id,
                    )
                )
            case "coding-review":
                review = CodingReviewReceipt.model_validate_json(
                    await host("prepare_coding_review", {"objective": request.target})
                )
                if not review.accepted:
                    raise ValueError("The Code workspace did not confirm the staged request.")
                return Product(
                    Reply(
                        text="I put your request in Code’s offline task review. "
                        "Select the project’s manifest and approve its scope to start.",
                        evidence=review.review_id,
                    )
                )
            case "project-list":
                entries = json.loads(await host("files", {"operation": "list", "path": "."}))
                if not isinstance(entries, list):
                    raise ValueError("The workspace did not return a project listing.")
                paths = [entry["path"] for entry in entries if isinstance(entry.get("path"), str)]
                listing = "\n".join(f"- {path}" for path in paths[:24])
                return Product(
                    Reply(
                        text="Visible entries in the selected project:\n\n"
                        + (listing or "No entries."),
                        evidence="selected-project-list",
                    )
                )
            case "github-metadata":
                if not options.web:
                    raise ValueError(
                        "Enable web access in BEA to inspect a public GitHub repository."
                    )
                hits, warnings = await search(
                    SearchRequest(
                        provider="github",
                        queries=[request.target],
                        allow_paid=False,
                    )
                )
                exact = next(
                    (hit for hit in hits if hit.title.casefold() == request.target.casefold()), None
                )
                if (
                    exact is None
                    or exact.url.casefold() != f"https://github.com/{request.target}".casefold()
                ):
                    if warnings:
                        raise ValueError(
                            "The public GitHub metadata request was unavailable. Try again."
                        )
                    raise ValueError("GitHub did not return that exact public repository.")
                description = exact.snippet or "No public description."
                return Product(
                    Reply(
                        text=f"[{exact.title}]({exact.url})\n\n{description}",
                        evidence=exact.url,
                    )
                )
            case "python-release":
                if not options.web:
                    raise ValueError("Enable web access in BEA to check the release publisher.")
                document = await fetch_document(
                    "https://www.python.org/downloads/", ("www.python.org",)
                )
                current = list(
                    re.finditer(
                        r"Download the latest (?:version of Python|source release)\s+"
                        r"Download Python (\d+\.\d+\.\d+)\b",
                        document.text,
                    )
                )
                if len({item[1] for item in current}) != 1:
                    raise ValueError("I could not verify one current stable release on Python.org.")
                match = current[0]
                source = Passage(
                    id="E1",
                    url=document.source_url,
                    title=document.title or "Python downloads",
                    retrieved_at=document.retrieved_at,
                    sha256=document.sha256,
                    start=match.start(),
                    end=match.end(),
                    text=match[0],
                )
                return Product(
                    Reply(
                        text=f"Python.org lists **Python {match[1]}** as the stable release. [E1]",
                        evidence=document.sha256,
                        sources=(source,),
                    )
                )
            case "alerts-list" | "alerts-cancel":
                return Product(
                    Reply.model_validate_json(
                        await host(
                            "website_alerts",
                            {
                                "operation": "list" if identity == "alerts-list" else "cancel",
                                "job": request.target,
                            },
                        )
                    )
                )
            case "gym-discovery":
                return Product(await gym(request.target))
            case _:
                raise ValueError("Unknown desktop capability.")

    for identity, domain, backend, dependencies, description in (
        (
            "browser-open",
            "browser",
            "gecko",
            (),
            "Open a blank tab or a user-specified HTTPS page.",
        ),
        (
            "browser-read",
            "browser",
            "gecko",
            ("selected-page",),
            "Read the eligible selected HTTPS page.",
        ),
        ("alerts-list", "research", "gecko", (), "Display alerts for this browser profile."),
        ("browser-discover", "browser", "gecko", (), "Resolve a named public site and open it."),
        ("alerts-cancel", "research", "gecko", (), "Cancel a specific scheduled alert."),
        (
            "project-list",
            "engineering",
            "gecko",
            ("selected-project",),
            "List readable project files.",
        ),
        (
            "coding-review",
            "engineering",
            "gecko",
            ("selected-project",),
            "Stage an offline Code review.",
        ),
        (
            "github-metadata",
            "research",
            "controller",
            (),
            "Inspect an exact public GitHub repository.",
        ),
        (
            "python-release",
            "research",
            "controller",
            (),
            "Check the stable Python release on Python.org.",
        ),
        ("gym-discovery", "learning", "controller", (), "Discover and use bounded local practice."),
        (
            "leadership-research",
            "research",
            "controller",
            (),
            "Check dated issuer leadership statements.",
        ),
    ):
        registry.register(
            Capability(
                CapabilityDescriptor(
                    specialist=SpecialistDescriptor(identity, domain, "desktop-receipt"),
                    kind="tool",
                    objectives=(identity,),
                    backend="gecko" if backend == "gecko" else "controller",
                    dependencies=dependencies,
                    status="available",
                    read_only=identity
                    not in {"browser-open", "browser-discover", "alerts-cancel", "coding-review"},
                    limitations=(description,),
                ),
                Input,
                Reply,
                partial(invoke, identity),
                lambda request, reply: reply.evidence if reply.completed else None,
            )
        )
    environment = CapabilityEnvironment(
        scope=AuthorizationScope(allowed_tools=(), allowed_commands=(), writable_paths=()),
        backends=frozenset({"controller", "gecko"} if gecko else {"controller"}),
        dependencies=frozenset(
            item
            for item, enabled in (
                ("selected-page", options.page),
                ("selected-project", options.project),
            )
            if enabled
        ),
    )
    if name == "discovery":
        return Reply(text=_describe(registry, environment))
    label = {
        "browser-open": "browser.open",
        "browser-discover": "browser.open",
        "browser-read": "browser.read",
        "alerts-list": "monitor.list",
        "alerts-cancel": "monitor.cancel",
        "gym-discovery": "gym.practice",
        "project-list": "files.list",
        "coding-review": "coding.review",
        "github-metadata": "github.inspect",
        "python-release": "research.read",
        "leadership-research": "research.read",
    }[name]
    activity("started", label, "")
    try:
        item = registry.resolve(name)
        if reason := registry.ineligible(item.descriptor, environment):
            actions = {
                "browser-read": "Select an HTTPS page in a regular BEA tab and enable page access.",
                "project-list": "Open a project in Code and enable project access.",
                "coding-review": "Select an authorized project in Code before staging a review.",
            }
            detail = actions.get(name, f"This action is unavailable because {reason}.")
            raise ValueError(detail)
        result = await item.execute(
            {"target": target}, Invocation(question, RunLimits(tool_executions=1))
        )
        reply = Reply.model_validate(result.value)
    except httpx.HTTPError:
        detail = "The public catalogue or publisher is unavailable. Try again later."
        activity("failed", label, detail)
        return Reply(text=detail, completed=False)
    except TimeoutError:
        detail = "The operation reached its time limit."
        activity("failed", label, detail)
        return Reply(text=detail, completed=False)
    except (ValueError, OSError) as error:
        detail = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
        activity("failed", label, detail)
        return Reply(text=detail, completed=False)
    activity(
        "completed" if result.verified else "failed",
        label,
        "" if result.verified else reply.text[:300],
    )
    return reply.model_copy(
        update={"completed": result.verified and not prepared_form and name != "coding-review"}
    )
