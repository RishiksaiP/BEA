"""Watch Amazon US prices through Keepa. Offline fixtures use a separate inbox."""

import argparse
import gzip
import io
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

KEEPA_EPOCH = 1_293_840_000
LIMIT_CENTS = 10_000
MAX_PAYLOAD = 4 * 1024 * 1024
ASIN = re.compile(r"[A-Z0-9]{10}")
CAPACITY = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(tb|gb)\b")


@dataclass(frozen=True)
class Offer:
    asin: str
    title: str
    cents: int
    observed_at: int


class FeedError(Exception):
    def __init__(self, message: str, retry_after: int = 0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def product_list(payload: object) -> list[object]:
    if not isinstance(payload, dict) or not isinstance(payload.get("products"), list):
        raise FeedError("Price feed omitted the product list")
    if len(payload["products"]) > 20:
        raise FeedError("Price feed exceeded the expected result limit")
    return list(payload["products"])


def identity(product: object) -> tuple[str, str] | None:
    if (
        not isinstance(product, dict)
        or type(domain := product.get("domainId")) is not int
        or domain != 1
    ):
        return None
    asin, title = product.get("asin"), product.get("title")
    if not isinstance(asin, str) or not ASIN.fullmatch(asin) or not isinstance(title, str):
        return None
    title = " ".join(unicodedata.normalize("NFKC", title).split())
    if not title or len(title) > 500 or not title.isprintable():
        return None
    lower = title.casefold()
    capacities = {
        float(value) * (1000 if unit == "tb" else 1) for value, unit in CAPACITY.findall(lower)
    }
    if (
        capacities != {1000}
        or not re.search(r"\b(?:nvme|nvm express)\b", lower)
        or not re.search(r"\b(?:ssd|solid[ -]state drive)\b", lower)
        or re.search(r"\b(?:sata|enclosure|adapter|duplicator|hdd|multi[ -]pack)\b", lower)
        or re.search(r"\b(?:[2-9]\s*[x×]|\d+\s*[- ]pack)\s*(?:\d|of|$)", lower)
    ):
        return None
    return asin, title


def quote(product: object, now: int) -> Offer | None:
    match = identity(product)
    if (
        match is None
        or not isinstance(product, dict)
        or not isinstance(stats := product.get("stats"), dict)
    ):
        return None
    price, shipping, minute = (
        stats.get(key) for key in ("buyBoxPrice", "buyBoxShipping", "lastBuyBoxUpdate")
    )
    if (
        type(price) is not int
        or price <= 0
        or type(shipping) is not int
        or shipping < 0
        or type(minute) is not int
        or not 0 < minute < 100_000_000
        or stats.get("buyBoxAvailabilityMessage") != "IN_STOCK"
        or stats.get("buyBoxIsShippable") is not True
        or any(
            stats.get(key) is not False
            for key in (
                "buyBoxIsUnqualified",
                "buyBoxIsPreorder",
                "buyBoxIsBackorder",
                "buyBoxIsPrimeExclusive",
            )
        )
        or stats.get("buyBoxPriceIncludesImportFees") is True
    ):
        return None
    observed = KEEPA_EPOCH + minute * 60
    if not now - 86_400 <= observed <= now + 60:
        return None
    return Offer(*match, price + shipping, observed)


class NoRedirects(HTTPRedirectHandler):
    def http_error_302(
        self, req: Request, fp: object, code: int, msg: str, headers: object
    ) -> None:
        raise FeedError("Price feed attempted an unexpected redirect")

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def keepa_request(endpoint: str, key: str, **parameters: str | int) -> list[object]:
    request = Request(
        f"https://api.keepa.com/{endpoint}?" + urlencode({"key": key, "domain": 1, **parameters}),
        headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
    )
    try:
        with build_opener(NoRedirects()).open(request, timeout=15) as response:
            data = response.read(MAX_PAYLOAD + 1)
            if len(data) > MAX_PAYLOAD:
                raise FeedError("Price feed response was too large")
            if response.headers.get("Content-Encoding") == "gzip":
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as decoded:
                    data = decoded.read(MAX_PAYLOAD + 1)
            if len(data) > MAX_PAYLOAD:
                raise FeedError("Decoded price feed response was too large")
            return product_list(json.loads(data))
    except HTTPError as exc:
        with exc:
            retry = exc.headers.get("Retry-After", "")
        delay = int(retry) if re.fullmatch(r"[0-9]{1,8}", retry) else 0
        raise FeedError(f"Price feed returned HTTP {exc.code}", delay) from None
    except (OSError, EOFError, ValueError) as exc:
        raise FeedError(f"Price feed request failed ({type(exc).__name__})") from None


def live_products(key: str) -> list[object]:
    discovered = keepa_request("search", key, type="product", term="1TB NVMe SSD", history=0)
    ids = {match[0] for product in discovered if (match := identity(product))}
    if not ids:
        return []
    products = keepa_request(
        "product", key, asin=",".join(sorted(ids)), history=0, buybox=1, stats=1
    )
    return [
        product for product in products if isinstance(product, dict) and product.get("asin") in ids
    ]


@contextmanager
def inbox(path: Path, mode: str) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=1, autocommit=True)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS schedule (
                mode TEXT PRIMARY KEY, next_due INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0, last_error TEXT
            );
            CREATE TABLE IF NOT EXISTS products (
                mode TEXT NOT NULL, asin TEXT NOT NULL, below INTEGER NOT NULL,
                observed_at INTEGER NOT NULL, PRIMARY KEY (mode, asin)
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY, mode TEXT NOT NULL, asin TEXT NOT NULL, title TEXT NOT NULL,
                cents INTEGER NOT NULL, observed_at INTEGER NOT NULL, detected_at INTEGER NOT NULL
            );
        """)
        db.execute("INSERT OR IGNORE INTO schedule (mode) VALUES (?)", (mode,))
        yield db


def poll(
    db: sqlite3.Connection, mode: str, feed: Callable[[], Sequence[object]], interval: int, now: int
) -> dict[str, object]:
    # Claim the slot before network I/O. A crashed process leaves a temporary lease.
    lease = now + 600
    claim = db.execute(
        "UPDATE schedule SET next_due = ? WHERE mode = ? AND next_due <= ?", (lease, mode, now)
    )
    if claim.rowcount == 0:
        return {
            "status": "waiting",
            **dict(db.execute("SELECT * FROM schedule WHERE mode = ?", (mode,)).fetchone()),
        }
    try:
        products = feed()
    except FeedError as exc:
        failures = (
            int(db.execute("SELECT failures FROM schedule WHERE mode = ?", (mode,)).fetchone()[0])
            + 1
        )
        delay = max(exc.retry_after, min(86_400, interval * 2 ** min(failures - 1, 12)))
        db.execute(
            "UPDATE schedule SET failures = ?, next_due = ?, last_error = ? "
            "WHERE mode = ? AND next_due = ?",
            (failures, now + delay, str(exc), mode, lease),
        )
        return {"status": "feed_error", "error": str(exc), "next_due": now + delay}

    offers: dict[str, Offer] = {}
    conflicting: set[str] = set()
    for product in products:
        if (offer := quote(product, now)) is not None:
            if offer.asin in offers and offers[offer.asin] != offer:
                conflicting.add(offer.asin)
            offers[offer.asin] = offer
    alerts: list[dict[str, object]] = []
    db.execute("BEGIN IMMEDIATE")
    try:
        updated = db.execute(
            "UPDATE schedule SET failures = 0, next_due = ?, last_error = NULL "
            "WHERE mode = ? AND next_due = ?",
            (now + interval, mode, lease),
        )
        if updated.rowcount == 0:
            db.execute("ROLLBACK")
            return {"status": "lease_lost"}
        for offer in sorted(offers.values(), key=lambda item: item.asin):
            if offer.asin in conflicting:
                continue
            previous = db.execute(
                "SELECT below, observed_at FROM products WHERE mode = ? AND asin = ?",
                (mode, offer.asin),
            ).fetchone()
            if previous is not None and previous["observed_at"] >= offer.observed_at:
                continue
            below = offer.cents < LIMIT_CENTS
            db.execute(
                "INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?)",
                (mode, offer.asin, below, offer.observed_at),
            )
            if below and (previous is None or not previous["below"]):
                db.execute(
                    "INSERT INTO alerts (mode, asin, title, cents, observed_at, detected_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (mode, offer.asin, offer.title, offer.cents, offer.observed_at, now),
                )
                alerts.append({**asdict(offer), "url": f"https://www.amazon.com/dp/{offer.asin}"})
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    return {"status": "checked", "new_alerts": alerts, "quoted": len(offers) - len(conflicting)}


def fixture_products(path: Path) -> list[object]:
    try:
        with path.open("rb") as fixture:
            data = fixture.read(MAX_PAYLOAD + 1)
        if len(data) > MAX_PAYLOAD:
            raise FeedError("Fixture exceeded the input size limit")
        return product_list(json.loads(data))
    except (OSError, ValueError) as exc:
        raise FeedError(f"Fixture could not be read ({type(exc).__name__})") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("once", "watch", "alerts"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true", help="Use your authorized Keepa API plan")
    source.add_argument("--fixture", type=Path, help="Read a local Keepa product response")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BEA" / "prices.sqlite",
    )
    parser.add_argument("--interval", type=int, default=60, metavar="MINUTES")
    parser.add_argument(
        "--sound", action="store_true", help="Play the Windows notification sound on new alerts"
    )
    args = parser.parse_args()
    if not 15 <= args.interval <= 1440:
        parser.error("the polling interval must be 15–1440 minutes")
    if args.sound and sys.platform != "win32":
        parser.error("--sound is available on Windows")
    key = os.environ.get("BEA_KEEPA_API_KEY", "")
    if args.live and args.action != "alerts" and not key.strip():
        parser.error("live polling requires a Keepa plan and BEA_KEEPA_API_KEY")
    mode = "live" if args.live else "fixture:" + str(args.fixture.resolve())

    def feed() -> list[object]:
        return live_products(key) if args.live else fixture_products(args.fixture)

    interval = args.interval * 60
    try:
        with inbox(args.db, mode) as db:
            if args.action == "alerts":
                for row in db.execute(
                    "SELECT * FROM alerts WHERE mode = ? ORDER BY id DESC LIMIT 100", (mode,)
                ):
                    print(
                        json.dumps(
                            {**dict(row), "url": f"https://www.amazon.com/dp/{row['asin']}"},
                            ensure_ascii=True,
                        )
                    )
                return 0
            while True:
                result = poll(db, mode, feed, interval, int(time.time()))
                print(json.dumps(result, ensure_ascii=True), flush=True)
                if result.get("new_alerts") and args.sound:
                    import winsound

                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                if args.action == "once":
                    return int(result["status"] not in {"checked", "waiting"})
                due = db.execute(
                    "SELECT next_due FROM schedule WHERE mode = ?", (mode,)
                ).fetchone()[0]
                time.sleep(max(1, due - time.time()))
    except KeyboardInterrupt:
        return 130
    except (OSError, sqlite3.Error) as exc:
        print(f"Local watcher failed ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
