"""Operator browser probe against a built-in, synthetic fixture."""

import asyncio
from functools import partial
from importlib import import_module
from typing import Literal, Protocol

from pydantic import BaseModel

BrowserChannel = Literal["msedge", "chrome"]
BrowserWorkflow = Literal["preview", "confirmed"]
ORIGIN = "https://bea-fixture.invalid"
PROBE = "https://outside-fixture.invalid/probe.png"
CODE = "BEA-LOCAL-42"
FORM = f"""<!doctype html>
<title>BEA browser fixture</title>
<h1>Order preview</h1>
<form method="post" action="/receipt">
  <label for="code">Order code</label>
  <input id="code" name="code" required>
  <button type="submit">Create preview</button>
</form>
<img src="{PROBE}" alt="">
"""
RECEIPT = "<!doctype html><title>Receipt</title><h1>Preview receipt</h1><p>BEA-LOCAL-42</p>"
CONFIRM = (
    RECEIPT + '<form method="post" action="/confirmed">'
    f'<input type="hidden" name="code" value="{CODE}">'
    '<button type="submit">Confirm preview</button></form>'
)
CONFIRMED = "<!doctype html><title>Confirmed</title><h1>Confirmed receipt</h1><p>BEA-LOCAL-42</p>"
CSP = "default-src 'none'; base-uri 'none'; form-action 'self'; img-src " + PROBE


class BrowserProbeEvidence(BaseModel, frozen=True):
    channel: BrowserChannel
    version: str
    receipt_url: str
    submitted_code: str
    blocked_requests: tuple[str, ...]
    workflow: BrowserWorkflow = "preview"


class FixtureRequest(Protocol):
    @property
    def method(self) -> str: ...

    @property
    def url(self) -> str: ...

    @property
    def post_data(self) -> str | None: ...


class FixtureRoute(Protocol):
    @property
    def request(self) -> FixtureRequest: ...

    async def fulfill(self, *, status: int, headers: dict[str, str], body: str) -> None: ...

    async def abort(self, error_code: str) -> None: ...


async def _route_fixture(
    route: FixtureRoute,
    submissions: list[str],
    blocked: list[str],
    *,
    workflow: BrowserWorkflow = "preview",
) -> None:
    request = route.request
    headers = {"Content-Type": "text/html; charset=utf-8", "Content-Security-Policy": CSP}
    if request.method == "GET" and request.url == ORIGIN + "/":
        await route.fulfill(status=200, headers=headers, body=FORM)
    elif request.method == "POST" and request.url == ORIGIN + "/receipt":
        data = request.post_data or ""
        if data == f"code={CODE}" and (workflow == "preview" or not submissions):
            submissions.append(CODE)
            await route.fulfill(
                status=200, headers=headers, body=CONFIRM if workflow == "confirmed" else RECEIPT
            )
        else:
            await route.fulfill(status=400, headers=headers, body="Unexpected fixture submission.")
    elif (
        workflow == "confirmed"
        and request.method == "POST"
        and request.url == ORIGIN + "/confirmed"
    ):
        if submissions == [CODE] and request.post_data == f"code={CODE}":
            submissions.append(CODE)
            await route.fulfill(status=200, headers=headers, body=CONFIRMED)
        else:
            await route.fulfill(status=400, headers=headers, body="Unexpected confirmation.")
    else:
        blocked.append(request.url)
        await route.abort("blockedbyclient")


async def run_browser_probe(
    channel: BrowserChannel, workflow: BrowserWorkflow = "preview"
) -> BrowserProbeEvidence:
    try:
        api = import_module("playwright.async_api")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the browser extra with uv sync --locked --extra browser."
        ) from error
    submissions: list[str] = []
    blocked: list[str] = []
    receipt = ORIGIN + "/receipt"
    try:
        async with asyncio.timeout(30), api.async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                channel=channel, headless=True, chromium_sandbox=True, timeout=12_000
            )
            try:
                context = await browser.new_context(
                    offline=True, service_workers="block", accept_downloads=False
                )
                context.set_default_timeout(5_000)
                await context.route(
                    "**/*",
                    partial(
                        _route_fixture, submissions=submissions, blocked=blocked, workflow=workflow
                    ),
                )
                page = await context.new_page()
                await page.goto(ORIGIN + "/")
                await page.get_by_label("Order code").fill(CODE)
                await page.get_by_role("button", name="Create preview", exact=True).click()
                await page.wait_for_url(receipt)
                await page.get_by_role("heading", name="Preview receipt", exact=True).wait_for()
                await page.get_by_text(CODE, exact=True).wait_for()
                if workflow == "confirmed":
                    await page.get_by_role("button", name="Confirm preview", exact=True).click()
                    await page.wait_for_url(ORIGIN + "/confirmed")
                    await page.get_by_role(
                        "heading", name="Confirmed receipt", exact=True
                    ).wait_for()
                    await page.get_by_text(CODE, exact=True).wait_for()
                if (
                    submissions != [CODE] * (2 if workflow == "confirmed" else 1)
                    or PROBE not in blocked
                    or len(context.pages) != 1
                ):
                    raise RuntimeError("Browser fixture did not verify submission and blocking.")
                return BrowserProbeEvidence(
                    channel=channel,
                    version=browser.version,
                    receipt_url=page.url,
                    submitted_code=submissions[0],
                    blocked_requests=tuple(blocked),
                    workflow=workflow,
                )
            finally:
                await browser.close()
    except (TimeoutError, api.Error) as error:
        raise RuntimeError(f"Browser fixture failed: {error}") from error
