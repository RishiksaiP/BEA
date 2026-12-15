"""Parse explicit website alert requests and scope them to a browser profile."""

import hashlib
import os
import re
from collections.abc import Mapping
from typing import Any, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bea.managed.ledger import Ledger
from bea.managed.monitor import AlertSchedule, Monitor

REQUEST = re.compile(
    r'(?:(?:please|can you)\s+)?(?:monitor|watch)\s+(?P<url>https://[^\s<>"]+)\s+'
    r"(?:for\s+|and\s+(?:notify|alert|tell)\s+me\s+when\s+(?:it|the page)\s+"
    r'(?:contains|shows|says)\s+)["“](?P<text>[^"”\r\n]+)["”]'
    r"(?:\s+every\s+(?:(?P<interval>[0-9]{1,4})\s+)?(?P<unit>minutes?|hours?))?"
    r"(?:\s+for\s+(?P<hours>[0-9]{1,3})\s+(?:hour|hours))?[.!?]?",
    re.IGNORECASE,
)


class MonitorIntent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str
    contains: str
    interval_minutes: int = Field(ge=1, le=1440)
    hours: int = Field(ge=1, le=168)

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if any(ord(character) < 32 or ord(character) == 127 for character in self.contains):
            raise ValueError("Enter one line of visible text for the alert condition.")
        self.schedule(0)
        return self

    def schedule(self, now: int) -> AlertSchedule:
        return AlertSchedule(
            url=self.url,
            host=urlsplit(self.url).hostname or "",
            contains=self.contains,
            interval_seconds=self.interval_minutes * 60,
            expires_at=now + self.hours * 3600,
        )


def preview(text: str) -> MonitorIntent:
    if len(text) > 1600 or not (match := REQUEST.fullmatch(text.strip())):
        if (
            '"' not in text
            and "“" not in text
            and re.match(r"^\s*(?:(?:please|can you)\s+)?(?:monitor|watch)\s+https://", text, re.I)
        ):
            raise ValueError(
                "What exact visible text should I watch for? Put the phrase in quotes."
            )
        raise ValueError(
            'Use “Monitor https://example.org/path and notify me when it says "exact text"”. '
            "You can add an interval in minutes and an expiration in hours."
        )
    count = int(match["interval"] or 1)
    interval = (
        (60 if match["unit"].lower().startswith("hour") else 1) * count if match["unit"] else 5
    )
    return MonitorIntent(
        url=match["url"],
        contains=match["text"],
        interval_minutes=interval,
        hours=int(match["hours"] or 24),
    )


def profile_owner(profile: object) -> str:
    if not isinstance(profile, str) or not os.path.isabs(profile) or len(profile) > 32767:
        raise ValueError("A regular local browser profile is required.")
    return hashlib.sha256(os.path.normcase(os.path.normpath(profile)).encode()).hexdigest()


async def desktop_monitor(request: Mapping[str, Any], ledger: Ledger) -> object:
    operation = request["op"]
    if operation == "monitor_preview":
        return preview(request["text"]).model_dump(mode="json")
    owner = profile_owner(request.get("monitor_profile"))
    monitor = Monitor(ledger)
    if operation == "monitor_register":
        intent = MonitorIntent.model_validate(request["intent"])
        job = monitor.register(intent.schedule(monitor.clock()), desktop_owner=owner)
        return {"job": str(job)}
    if operation == "monitor_cancel":
        return monitor.cancel_desktop(owner, UUID(request["job"])).model_dump(mode="json")
    if operation == "monitor_tick":
        await monitor.desktop_tick(owner)
    elif operation != "monitor_list":
        raise ValueError("Unknown browser alert operation.")
    alerts, due = monitor.desktop_snapshot(owner)
    return {"alerts": [alert.model_dump(mode="json") for alert in alerts], "next_due": due}
