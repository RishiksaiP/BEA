"""Check explicit research deliverables against retrieved passages."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from bea.desktop_research import Passage

Fact = Literal["name", "date", "version", "operator", "keyword", "quantity"]
FACT_REQUESTS: dict[Fact, str] = {
    "name": r"\b(?:exact|official|formal) name\b",
    "date": r"\b(?:creation|publication|release|effective|filing|exact) date\b",
    "version": r"\b(?:exact|python|release) version\b",
    "operator": r"\b(?:exact (?:[\w-]+ )?|give the )operator\b",
    "keyword": r"\b(?:exact |the )keyword argument\b",
    "quantity": r"\b(?:how many|exact count|number of parameters)\b",
}
DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%B %d %Y", "%d %B %Y", "%b %d %Y", "%d %b %Y")
DATE = re.compile(
    r"\b(?:\d{4}-\d\d-\d\d|\d{1,2}-[A-Za-z]{3}-\d{4}|"
    r"[A-Za-z]+ \d{1,2},? \d{4}|\d{1,2} [A-Za-z]+ \d{4})\b"
)
VERSION = re.compile(r"(?<![\w.])v?(\d+\.\d+(?:\.\d+)?)(?!\w|\.\d)")
QUANTITY = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(?![\w.])")
OPERATOR = re.compile(
    r"(?<![<>:=!|&+*/%-])(?::=|==|!=|<=|>=|\|=|\*\*|//|<<|>>|\||&|%)(?![<>:=!|&+*/%-])"
)
LITERAL = re.compile(
    r"""[`“"]([^`”"\n]{1,70})[`”"]|\*\*([^*\n]{1,70})\*\*|(?<!\w)'([^'\n]{1,70})'(?!\w)"""
)
PROPER = re.compile(r"\b[A-Z][a-zA-Z0-9-]+(?: [A-Z][a-zA-Z0-9-]+){0,3}\b")
WORD = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
FACT_LABELS: dict[Fact, str] = {
    "name": "the exact name used by the source",
    "date": "the requested date",
    "version": "the requested version number",
    "operator": "the exact operator",
    "keyword": "the exact keyword argument",
    "quantity": "the requested numerical count",
}


@dataclass(frozen=True)
class ResearchObjective:
    facts: tuple[Fact, ...]
    compare: bool
    date_kind: str | None = None

    @classmethod
    def from_request(cls, text: str) -> "ResearchObjective":
        date_kind = re.search(
            r"\b(creation|publication|release|effective|filing) date\b", text, re.I
        )
        return cls(
            tuple(
                fact for fact, pattern in FACT_REQUESTS.items() if re.search(pattern, text, re.I)
            ),
            bool(re.search(r"\b(?:compare|comparison|difference between|contrast)\b", text, re.I)),
            date_kind[1].casefold() if date_kind else None,
        )

    def missing(self, answer: str, evidence: Iterable[Passage]) -> tuple[Fact, ...]:
        source = "\n".join(passage.text for passage in evidence)
        aliases = {
            "creation": "created|creation",
            "publication": "published|publication",
            "release": "released|release",
            "effective": "effective",
            "filing": "filed|filing",
        }
        date_source = source
        if self.date_kind:
            label = aliases[self.date_kind]
            relevant = re.findall(
                rf"\b(?:{label})(?:\s+date)?(?:\s+on)?[:\s]+(?:{DATE.pattern})",
                source,
                flags=re.I,
            )
            if relevant:
                date_source = "\n".join(relevant)
        return tuple(
            fact
            for fact in self.facts
            if not supported(fact, answer, date_source if fact == "date" else source)
        )


def supported(fact: Fact, answer: str, source: str) -> bool:
    claims = fact_values(fact, answer)
    if fact in ("name", "keyword"):
        return any(
            re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", source, re.I) for value in claims
        )
    return bool(claims & fact_values(fact, source))


def fact_values(fact: Fact, text: str) -> set[str]:
    if fact == "date":
        days = set()
        for match in DATE.findall(text):
            for layout in DATE_FORMATS:
                try:
                    day = datetime.strptime(match.replace(",", ""), layout).date()
                except ValueError:
                    continue
                days.add(day.isoformat())
                break
        return days
    if fact == "version":
        return set(VERSION.findall(text))
    if fact == "quantity":
        return {amount.replace(",", "") for amount in QUANTITY.findall(text)}
    if fact == "operator":
        return set(OPERATOR.findall(text))
    literals = [double or bold or single for double, bold, single in LITERAL.findall(text)]
    if fact == "keyword":
        return {
            word.casefold()
            for word in [
                *literals,
                *re.findall(r"\b([a-zA-Z_]\w*)\s*=\s*(?:True|False|None|\d+)", text),
            ]
            if word.isidentifier()
        }
    names = {
        match[0].strip()
        for match in PROPER.finditer(text)
        if match[0].casefold() not in {"a", "an", "and", "i", "it", "our", "the", "this", "we"}
    }
    names.update(label for label in literals if 1 <= len(WORD.findall(label)) <= 6)
    return {name.casefold() for name in names}
