"""Playwright inspection of public documents fetched by BEA's HTTPS client."""

import asyncio
from html import escape
from importlib import import_module

from pydantic import BaseModel

from bea.browser_fixture import BrowserChannel
from bea.research import DocumentEvidence, fetch_document, validate_document_url


class BrowserDocument(BaseModel, frozen=True):
    source: DocumentEvidence
    matching_lines: tuple[str, ...] = ()


class BrowserResearch(BaseModel, frozen=True):
    channel: BrowserChannel
    browser_version: str
    pages: tuple[BrowserDocument, ...]


async def inspect_public_pages(
    url: str,
    allowed_hosts: tuple[str, ...],
    channel: BrowserChannel,
    *,
    query: str = "",
    follow: int | None = None,
    expect_link: str | None = None,
) -> BrowserResearch:
    """Inspect inert text and optionally follow an operator-selected link by number."""
    if len(query) > 128 or (query and not query.isprintable()):
        raise ValueError("Provide a printable search phrase up to 128 characters.")
    validate_document_url(url, allowed_hosts)
    if expect_link is not None:
        if follow is None:
            raise ValueError("An expected link requires a numbered link selection.")
        validate_document_url(expect_link, allowed_hosts)
    try:
        api = import_module("playwright.async_api")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the browser extra with uv sync --locked --extra browser."
        ) from error
    try:
        async with asyncio.timeout(45), api.async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                channel=channel, headless=True, chromium_sandbox=True, timeout=12_000
            )
            try:
                context = await browser.new_context(
                    offline=True,
                    java_script_enabled=False,
                    service_workers="block",
                    accept_downloads=False,
                )
                context.set_default_timeout(5_000)
                # Only inert text and numbered controls are rendered. Remote markup is never loaded.
                page = await context.new_page()
                pages: list[BrowserDocument] = []
                current = await fetch_document(url, allowed_hosts)
                for index in range(2 if follow is not None else 1):
                    links = "".join(
                        f'<li><button type="button">Source {number}</button> {escape(link)}</li>'
                        for number, link in enumerate(current.links, 1)
                    )
                    await page.set_content(
                        '<!doctype html><meta http-equiv="Content-Security-Policy" '
                        "content=\"default-src 'none'; base-uri 'none'; form-action 'none'\">"
                        f"<h1>{escape(current.title or current.source_url)}</h1>"
                        f'<pre id="document">{escape(current.text)}</pre><ol>{links}</ol>'
                    )
                    observed = await page.locator("#document").text_content() or ""
                    # HTML parses CRLF and CR as LF, and strips the first LF in a pre element.
                    expected = (
                        current.text.replace("\r\n", "\n").replace("\r", "\n").removeprefix("\n")
                    )
                    if observed != expected:
                        raise RuntimeError(
                            "The browser did not render the fetched document text exactly."
                        )
                    matches = (
                        tuple(
                            line[:400]
                            for line in observed.splitlines()
                            if query.casefold() in line.casefold()
                        )[:8]
                        if query
                        else ()
                    )
                    pages.append(BrowserDocument(source=current, matching_lines=matches))
                    if index == 0 and follow is not None:
                        if not 1 <= follow <= len(current.links):
                            raise ValueError(
                                "The selected link is outside the displayed source list."
                            )
                        destination = current.links[follow - 1]
                        if expect_link is not None and destination != expect_link:
                            raise ValueError("The selected link changed since it was reviewed.")
                        await page.get_by_role(
                            "button", name=f"Source {follow}", exact=True
                        ).click()
                        current = await fetch_document(destination, allowed_hosts)
                return BrowserResearch(
                    channel=channel, browser_version=browser.version, pages=tuple(pages)
                )
            finally:
                await browser.close()
    except (TimeoutError, api.Error) as error:
        raise RuntimeError(f"Browser research failed: {error}") from error
