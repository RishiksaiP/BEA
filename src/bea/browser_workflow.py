"""Run an operator-authored JavaScript site and workflow in an offline browser."""

import asyncio
import hashlib
import re
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bea.browser_fixture import BrowserChannel
from bea.evaluation.source_candidate import _read_artifact

ORIGIN = "https://bea-workflow.invalid"
PAGE_PATH = re.compile(r"/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]*")
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "form-action 'self'; base-uri 'none'; frame-src 'none'; object-src 'none'"
)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal[
        "navigate", "back", "fill", "click", "assert_text", "inspect", "screenshot", "download"
    ]
    name: str = Field(default="", max_length=200)
    value: str = Field(default="", max_length=1000)
    role: Literal["button", "link"] = "button"


class SiteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    method: Literal["GET", "POST"] = "GET"
    body: str = Field(max_length=65536)
    expected_form: str | None = Field(default=None, max_length=2048)
    download: bool = False


class BrowserSite(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    routes: tuple[SiteResponse, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_routes(self) -> "BrowserSite":
        if len({(r.method, r.path) for r in self.routes}) != len(self.routes):
            raise ValueError("Site routes must be unique by method and path.")
        for route in self.routes:
            if not valid_path(route.path) or (route.method == "POST") != (
                route.expected_form is not None
            ):
                raise ValueError(
                    "Use canonical local paths and declare the exact body for each POST."
                )
        return self

    def request_routes(self) -> dict[tuple[str, str], SiteResponse]:
        return {(route.method, ORIGIN + route.path): route for route in self.routes}


class BrowserPlan(BrowserSite):
    steps: tuple[Step, ...] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def validate_steps(self) -> "BrowserPlan":
        if self.steps[0].operation != "navigate" or self.steps[-1].operation != "assert_text":
            raise ValueError("Start with navigation and finish with a visible-text assertion.")
        return self


def valid_path(path: str) -> bool:
    return bool(PAGE_PATH.fullmatch(path)) and not any(
        part in (".", "..") for part in path.split("/")
    )


async def run_workflow(plan_path: Path, output: Path, channel: BrowserChannel) -> dict[str, object]:
    raw = _read_artifact(plan_path, 512 * 1024)
    plan = BrowserPlan.model_validate_json(raw)
    routes = plan.request_routes()
    try:
        api = import_module("playwright.async_api")
    except ModuleNotFoundError as error:
        raise RuntimeError("Install Playwright using the BEA browser extra.") from error
    blocked: list[str] = []
    requests: list[dict[str, str]] = []
    events: list[dict[str, object]] = []
    output.mkdir(exist_ok=False)
    try:
        async with asyncio.timeout(60), api.async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                channel=channel, headless=True, chromium_sandbox=True
            )
            try:
                context = await browser.new_context(
                    offline=True, service_workers="block", accept_downloads=True
                )
                context.set_default_timeout(3500)

                permitted_download: str | None = None

                async def route_request(route: Any) -> None:
                    await serve(route, routes, blocked, requests, permitted_download)

                async def close_socket(socket: Any) -> None:
                    await socket.close()

                await context.route("**/*", route_request)
                await context.route_web_socket("**/*", close_socket)
                page = await context.new_page()
                for index, step in enumerate(plan.steps, 1):
                    event: dict[str, object] = {"step": index, "operation": step.operation}
                    if step.operation == "navigate":
                        if ("GET", ORIGIN + step.value) not in routes or not valid_path(step.value):
                            raise ValueError("Navigation requires a declared local GET route.")
                        await page.goto(ORIGIN + step.value)
                    elif step.operation == "back":
                        await page.go_back()
                    elif step.operation == "fill":
                        await page.get_by_label(step.name, exact=True).fill(step.value)
                    elif step.operation == "click":
                        await page.get_by_role(step.role, name=step.name, exact=True).click()
                    elif step.operation == "assert_text":
                        await page.get_by_text(step.name, exact=True).wait_for(state="visible")
                    elif step.operation == "inspect":
                        body = page.locator("body")
                        event["text"] = (await body.inner_text())[:8000]
                        event["aria"] = (await body.aria_snapshot(depth=6))[:8000]
                    elif step.operation == "screenshot":
                        filename = f"step-{index}.png"
                        await page.screenshot(path=output / filename, animations="disabled")
                        event["file"] = filename
                    else:
                        target = routes.get(("GET", ORIGIN + step.value))
                        if not target or not target.download:
                            raise ValueError("Downloads require an exact declared download route.")
                        permitted_download = ORIGIN + target.path
                        try:
                            async with page.expect_download() as pending:
                                await page.get_by_role(
                                    step.role, name=step.name, exact=True
                                ).click()
                            download = await pending.value
                        finally:
                            permitted_download = None
                        if download.url != ORIGIN + target.path:
                            await download.cancel()
                            raise ValueError("Unexpected download URL.")
                        data = _read_artifact(await download.path(), 65536)
                        if data != target.body.encode():
                            raise ValueError("Downloaded bytes differ from the declared resource.")
                        filename = f"step-{index}.txt"
                        with (output / filename).open("xb") as stream:
                            stream.write(data)
                        event.update(file=filename, sha256=hashlib.sha256(data).hexdigest())
                    if len(context.pages) != 1 or not page.url.startswith(ORIGIN + "/"):
                        raise RuntimeError(
                            f"The workflow left its approved page at step {index} "
                            f"({len(context.pages)} pages, {page.url[:120]})."
                        )
                    event["url"] = page.url
                    events.append(event)
                return {
                    "plan_sha256": hashlib.sha256(raw).hexdigest(),
                    "version": browser.version,
                    "events": events,
                    "requests": requests,
                    "blocked": blocked,
                }
            finally:
                async with asyncio.timeout(8):
                    await browser.close()
    except (TimeoutError, api.Error) as error:
        raise RuntimeError(f"Browser workflow failed: {error}") from error


async def serve(
    route: Any,
    routes: dict[tuple[str, str], SiteResponse],
    blocked: list[str],
    requests: list[dict[str, str]],
    permitted_download: str | None,
) -> None:
    request = route.request
    response = routes.get((request.method, request.url))
    if (
        response is None
        or (response.method == "POST" and (request.post_data or "") != response.expected_form)
        or (
            response.download
            and (request.resource_type != "document" or request.url != permitted_download)
        )
    ):
        if len(blocked) < 64:
            blocked.append(request.url[:256])
        await route.abort("blockedbyclient")
        return
    if len(requests) >= 64:
        await route.abort("blockedbyclient")
        return
    requests.append({"method": request.method, "path": response.path})
    headers = {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff"}
    if response.download:
        headers.update(
            {
                "Content-Type": "text/plain; charset=utf-8",
                "Content-Disposition": 'attachment; filename="document.txt"',
            }
        )
    else:
        headers["Content-Type"] = "text/html; charset=utf-8"
    await route.fulfill(status=200, headers=headers, body=response.body)
