"""Managed Playwright actions for a trusted offline site."""

import asyncio
import hashlib
import re
from contextlib import AsyncExitStack
from importlib import import_module
from typing import Annotated, Any, Literal
from urllib.parse import urljoin

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from bea.browser_workflow import ORIGIN, serve
from bea.core.observations import (
    BrowserSiteState,
    BrowserTabState,
    Failure,
    Observation,
    VerificationResult,
    VerificationVerdict,
)
from bea.core.state import AgentState, Task
from bea.evaluation.source_candidate import _read_artifact
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.managed.engagement import Engagement
from bea.tools.base import Tool
from bea.verification.base import Verifier

BROWSER_VERIFIER = ("bea-browser-receipt",)
MAX_TABS = 3
ACTIVE_MARKUP = re.compile(
    r"<\s*(?:script|form|input|select|textarea|iframe|object|embed|svg|meta|base)\b|\son\w+\s*=",
    re.IGNORECASE,
)


class SiteAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class NavigateSite(SiteAction):
    operation: Literal["navigate", "open_tab"]
    path: str = Field(min_length=1, max_length=200)


class InspectSite(SiteAction):
    operation: Literal["inspect", "back", "close_tab"]


class SwitchTab(SiteAction):
    operation: Literal["switch_tab"]
    tab: int = Field(ge=1, le=MAX_TABS)


class FillSite(SiteAction):
    operation: Literal["fill"]
    label: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=1000)


class ClickSite(SiteAction):
    operation: Literal["click"]
    name: str = Field(min_length=1, max_length=200)
    role: Literal["button", "link"]


class DownloadSite(SiteAction):
    operation: Literal["download"]
    path: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    role: Literal["button", "link"]


type BrowserAction = Annotated[
    NavigateSite | InspectSite | SwitchTab | FillSite | ClickSite | DownloadSite,
    Field(discriminator="operation"),
]


class BrowserSession(Verifier):
    def __init__(
        self,
        engagement: Engagement,
        stack: AsyncExitStack,
        *,
        state_context: bool = False,
        reuse_read_tabs: bool = False,
    ) -> None:
        assert engagement.browser_site is not None
        self.routes = engagement.browser_site.request_routes()
        self.expected_url = ORIGIN + str(engagement.browser_success_path)
        self.expected_text = engagement.browser_success_text
        self.required_download = engagement.browser_required_download
        self.stack = stack
        self.requests: list[dict[str, str]] = []
        self.blocked: list[str] = []
        self.page: Any = None
        self.context: Any = None
        self.tabs: dict[int, Any] = {}
        self.active_tab = 1
        self.permitted_download: str | None = None
        self.downloads: set[str] = set()
        self.capture_state = state_context or reuse_read_tabs
        self.reuse_read_tabs = reuse_read_tabs
        self.tab_evidence: dict[int, BrowserTabState] = {}

    async def open(self) -> None:
        try:
            api = import_module("playwright.async_api")
        except ModuleNotFoundError as error:
            raise ValueError("Install Playwright using the BEA browser extra.") from error
        playwright = await self.stack.enter_async_context(api.async_playwright())
        try:
            browser = await playwright.chromium.launch(
                channel="chrome", headless=True, chromium_sandbox=True, timeout=12000
            )
        except api.Error as error:
            raise ValueError("Chrome could not start for the approved browser site.") from error

        async def close_browser() -> None:
            async with asyncio.timeout(8):
                await browser.close()

        self.stack.push_async_callback(close_browser)
        context = await browser.new_context(
            offline=True,
            service_workers="block",
            accept_downloads=any(route.download for route in self.routes.values()),
        )
        context.set_default_timeout(2500)

        async def route_request(route: Any) -> None:
            permitted = self.permitted_download
            if permitted and (
                route.request.url != permitted or route.request.frame != self.page.main_frame
            ):
                permitted = None
            await serve(route, self.routes, self.blocked, self.requests, permitted)

        async def close_socket(socket: Any) -> None:
            await socket.close()

        async def reject_unsolicited_download(download: Any) -> None:
            if download.url != self.permitted_download or download.page != self.page:
                await download.cancel()

        def watch_downloads(page: Any) -> None:
            page.on("download", reject_unsolicited_download)

        await context.route("**/*", route_request)
        await context.route_web_socket("**/*", close_socket)
        context.on("page", watch_downloads)
        self.page = await context.new_page()
        self.tabs[1] = self.page
        self.context = context

    def tool(self) -> Tool[BrowserAction]:
        paths = ", ".join(
            r.path for r in self.routes.values() if r.method == "GET" and not r.download
        )
        downloads = ", ".join(
            r.path for r in self.routes.values() if r.method == "GET" and r.download
        )
        attachment_help = (
            f" Use download with an exact control and attachment path: {downloads}."
            if downloads
            else ""
        )
        return Tool(
            "browser_site",
            "Operate the approved offline site. Start with navigate, path '/'. "
            f"GET paths: {paths}. "
            "Use exact labels and link or button names from the accessibility output. "
            "Navigate changes the active tab. Open_tab opens a separate tab at a path. "
            "Use switch_tab with its number and close_tab on an extra tab. "
            "Each action returns current tabs and controls." + attachment_help,
            TypeAdapter(BrowserAction),
            self.act,
        )

    async def act(self, step: BrowserAction, backend: ExecutionBackend) -> Observation:
        def reject(message: str, failure: Failure = Failure.TOOL_ERROR) -> Observation:
            return backend.context.observe(
                Observation(success=False, failure=failure, stderr=message),
                "controller",
            )

        if isinstance(step, NavigateSite | DownloadSite):
            target = self.routes.get(("GET", ORIGIN + step.path))
            if target is None or target.download != isinstance(step, DownloadSite):
                return reject(
                    "Select a declared page or attachment for this operation.", Failure.SCOPE_DENIED
                )
        api = import_module("playwright.async_api")
        page = self.page
        if (
            page.url == "about:blank"
            and self.active_tab == 1
            and (
                not isinstance(step, NavigateSite)
                or step.operation != "navigate"
                or step.path != "/"
            )
        ):
            return backend.context.observe(
                Observation(
                    success=False,
                    failure=Failure.TOOL_ERROR,
                    stderr="Start the site with navigate and path '/'.",
                    browser_requires_root=True,
                ),
                "controller",
            )
        detail = ""
        reused_tab = None
        try:
            if isinstance(step, NavigateSite):
                if step.operation == "open_tab":
                    reused_tab = await self._existing_read_tab(step.path)
                if reused_tab is not None:
                    detail = (
                        f"Page evidence is already available in tab {reused_tab}. "
                        f"Tab {self.active_tab} remains active.\n"
                    )
                elif step.operation == "open_tab":
                    tab = next(
                        (tab for tab in range(1, MAX_TABS + 1) if tab not in self.tabs), None
                    )
                    if tab is None:
                        return reject("Tab limit reached. Close an extra tab first.")
                    page = await self.context.new_page()
                    self.tab_evidence.pop(tab, None)
                    self.tabs[tab] = page
                    self.active_tab, self.page = tab, page
                if reused_tab is None:
                    await page.goto(ORIGIN + step.path, wait_until="domcontentloaded")
            elif isinstance(step, SwitchTab):
                if step.tab not in self.tabs:
                    return reject("Switch to a listed tab.")
                if step.tab == self.active_tab:
                    return reject("That tab is already active. Use its controls or go back.")
                self.active_tab, self.page = step.tab, self.tabs[step.tab]
                page = self.page
            elif step.operation == "close_tab":
                if self.active_tab == 1:
                    return reject("The initial tab stays open. Switch to an extra tab to close it.")
                await page.close()
                del self.tabs[self.active_tab]
                self.tab_evidence.pop(self.active_tab, None)
                self.active_tab, self.page = 1, self.tabs[1]
                page = self.page
            elif step.operation == "back":
                await page.go_back(wait_until="domcontentloaded")
            elif isinstance(step, FillSite):
                await page.get_by_label(step.label, exact=True).fill(step.text)
            elif isinstance(step, ClickSite):
                control = page.get_by_role(step.role, name=step.name, exact=True)
                if step.role == "link" and (href := await control.get_attribute("href")):
                    route = self.routes.get(("GET", urljoin(page.url, href)))
                    if route is not None and route.download:
                        return reject("Use download with the declared attachment path.")
                await control.click()
            elif isinstance(step, DownloadSite):
                detail = await self.download(step)
            if not self.controlled_tabs() or not page.url.startswith(ORIGIN + "/"):
                for unexpected in self.context.pages:
                    if unexpected not in self.tabs.values():
                        await unexpected.close()
                return reject("The site left its approved state. Inspect or navigate to '/'.")
            snapshot = await page.locator("body").aria_snapshot(depth=5)
        except (api.Error, ExecutionError, OSError):
            return reject("The action failed. Inspect, switch tabs, or navigate to '/'.")
        except ValueError as error:
            return reject(str(error))
        tabs = ", ".join(
            f"{tab}={self.tabs[tab].url.removeprefix(ORIGIN)[:64]}" for tab in sorted(self.tabs)
        )
        return backend.context.observe(
            Observation(
                success=True,
                browser_page=page.url[:200],
                browser_state=self._state(snapshot, reused_tab) if self.capture_state else None,
                stdout=(
                    f"{page.url[:200]}\nActive tab {self.active_tab} of {tabs}\n"
                    f"{detail}{snapshot[:1400]}"
                ),
            ),
            "controller",
        )

    async def _existing_read_tab(self, path: str) -> int | None:
        if not self.reuse_read_tabs:
            return None
        route = self.routes[("GET", ORIGIN + path)]
        if ACTIVE_MARKUP.search(route.body):
            return None
        for tab, cached in self.tab_evidence.items():
            candidate = self.tabs[tab]
            if cached.path != path or candidate.url != ORIGIN + path:
                continue
            snapshot = await candidate.locator("body").aria_snapshot(depth=5)
            if cached.revision == hashlib.sha256(snapshot.encode()).hexdigest():
                return tab
        return None

    def _state(self, snapshot: str, reused_tab: int | None) -> BrowserSiteState:
        self.tab_evidence[self.active_tab] = BrowserTabState(
            tab=self.active_tab,
            path=self.page.url.removeprefix(ORIGIN)[:200],
            observed_controls=snapshot[:1000],
            revision=hashlib.sha256(snapshot.encode()).hexdigest(),
        )
        tabs = []
        for tab, page in sorted(self.tabs.items()):
            path = page.url.removeprefix(ORIGIN)[:200]
            existing = self.tab_evidence.get(tab)
            tabs.append(
                existing
                if existing and existing.path == path
                else BrowserTabState(tab=tab, path=path)
            )
        return BrowserSiteState(
            active_tab=self.active_tab,
            tabs=tuple(tabs),
            submissions=self.requests.count(
                {"method": "POST", "path": self.expected_url.removeprefix(ORIGIN)}
            ),
            attachment_observed=bool(
                self.required_download and self.required_download in self.downloads
            ),
            reused_tab=reused_tab,
        )

    def controlled_tabs(self) -> bool:
        return set(self.context.pages) == set(self.tabs.values())

    async def download(self, step: DownloadSite) -> str:
        url = ORIGIN + step.path
        self.permitted_download = url
        try:
            async with self.page.expect_download() as pending:
                await self.page.get_by_role(step.role, name=step.name, exact=True).click()
            download = await pending.value
        finally:
            self.permitted_download = None
        if download.url != url:
            await download.cancel()
            raise ValueError("Unexpected download URL.")
        try:
            data = _read_artifact(await download.path(), 65536)
        finally:
            await download.delete()
        if data != self.routes[("GET", url)].body.encode():
            raise ValueError("Downloaded bytes differ from the declared attachment.")
        self.downloads.add(step.path)
        digest = hashlib.sha256(data).hexdigest()
        return f"Verified attachment {step.path} ({len(data)} bytes, sha256={digest}).\n"

    async def verify(self, task: Task, state: AgentState) -> VerificationResult:
        submitted = self.requests.count(
            {"method": "POST", "path": self.expected_url.removeprefix(ORIGIN)}
        )
        attachment_pending = bool(
            self.required_download and self.required_download not in self.downloads
        )
        passed = bool(
            self.page is not None
            and self.controlled_tabs()
            and not attachment_pending
            and self.page.url == self.expected_url
            and submitted == 1
            and await self.page.get_by_text(self.expected_text, exact=True).first.is_visible()
        )
        if passed:
            evidence = "The approved form submission and visible receipt were verified."
            if self.required_download:
                evidence += f" Verified attachment {self.required_download}."
        elif submitted == 0:
            evidence = "The approved form has not been submitted."
        elif submitted > 1:
            evidence = "The approved form was submitted more than once."
        elif attachment_pending:
            evidence = "The approved form was submitted. The required attachment is pending."
        else:
            evidence = "The approved form was submitted. The visible receipt is pending."
        return VerificationResult(
            passed=passed,
            evidence=evidence,
            observation=Observation(success=passed),
            verdict=VerificationVerdict.COMMAND_PASSED if passed else VerificationVerdict.FAILED,
        )
