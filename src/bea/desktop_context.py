"""Deterministic context and bounded utilities for desktop conversations."""

from __future__ import annotations

import ast
import operator
import platform
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from typing import Literal, Self
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator

LOOKUP_FOLLOWUP = re.compile(
    r"\s*(?:(?:please )?(?:search (?:it|that|this) up|"
    r"look (?:it|that|this) up|search for (?:it|that|this)))"
    r"(?: (?:online|on the web))?[?!.]*\s*",
    re.I,
)
SOURCE_FOLLOWUP = re.compile(
    r"\s*(?:where did you get (?:that|this|the information)|"
    r"what (?:are|were) (?:your|the) sources|which sources did you (?:use|cite)|"
    r"(?:show|list)(?: me)? (?:your|the) sources|"
    r"show(?: me)? (?:source|citation) \[?(?P<id>E[1-9][0-9]{0,2})\]?)"
    r"[?!.]*\s*",
    re.I,
)
LINEAR_REQUEST = re.compile(r"solve for ([a-z])\s*:\s*([^=]+)=([^=]+?)[?]?", re.I)
DECIMAL = r"(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,12})?"
ARITHMETIC_WORDS = {
    "times": "*",
    "multiplied by": "*",
    "divided by": "/",
    "plus": "+",
    "minus": "-",
    "×": "*",
    "÷": "/",
    "−": "-",
}
ARITHMETIC_WORD = re.compile(r"\b(?:multiplied by|divided by|times|plus|minus)\b|[×÷−]", re.I)
ARITHMETIC_REQUEST = re.compile(
    r"(?:what is|calculate|compute|evaluate)(?: exactly)?\s+(.+?)"
    r"(?:[.?]\s+(?:give|return)\s+(?:only\s+)?(?:the\s+)?"
    r"(?:integer\s+|numeric\s+)?(?:answer|result))?[?.!]?",
    re.I,
)


class ChatMessage(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: UUID | None = None
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class SessionEnvelope(BaseModel, frozen=True):
    """One ordered turn from the persisted desktop conversation."""

    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID | None = None
    message_id: UUID | None = None
    response_id: UUID | None = None
    messages: list[ChatMessage] = Field(min_length=1, max_length=19)

    @model_validator(mode="after")
    def check_turn(self) -> Self:
        if len(self.messages) % 2 != 1 or any(
            message.role != ("assistant" if index % 2 else "user")
            for index, message in enumerate(self.messages)
        ):
            raise ValueError("Chat requires complete exchanges and one current user message.")
        correlation = (self.conversation_id, self.message_id, self.response_id)
        if any(correlation) and not all(correlation):
            raise ValueError("Chat request identity is incomplete.")
        known = [message.id for message in self.messages if message.id is not None]
        if (
            len(known) != len(set(known))
            or self.response_id in known
            or (self.latest.id is not None and self.latest.id != self.message_id)
        ):
            raise ValueError("Chat request and message identities do not match.")
        return self

    @property
    def latest(self) -> ChatMessage:
        return self.messages[-1]

    @property
    def prior_reply(self) -> ChatMessage | None:
        return self.messages[-2] if len(self.messages) > 1 else None

    @property
    def lookup_objective(self) -> str | None:
        if not LOOKUP_FOLLOWUP.fullmatch(self.latest.content):
            return None
        for message in reversed(self.messages[:-1:2]):
            if not (
                LOOKUP_FOLLOWUP.fullmatch(message.content)
                or SOURCE_FOLLOWUP.fullmatch(message.content)
            ):
                return message.content
        return None

    def correlation(self) -> dict[str, str]:
        return {
            name: str(value)
            for name in ("conversation_id", "message_id", "response_id")
            if (value := getattr(self, name)) is not None
        }


@dataclass(frozen=True)
class RuntimeContext:
    local: datetime
    os: str

    @classmethod
    def capture(cls) -> RuntimeContext:
        return cls(datetime.now().astimezone(), platform.system())

    def metadata(self) -> dict[str, str | None]:
        return {
            "local_date": self.local.date().isoformat(),
            "local_time": self.local.isoformat(timespec="seconds"),
            "timezone": self.local.tzname(),
            "utc_time": self.local.astimezone(UTC).isoformat(timespec="seconds"),
            "operating_system": self.os,
        }


def recent_turns(history: Sequence[ChatMessage], byte_budget: int) -> list[ChatMessage]:
    """Keep a contiguous suffix of complete exchanges, never a partial serialized turn."""
    retained: list[ChatMessage] = []
    for index in range(len(history) - 1, 0, -2):
        user, assistant = history[index - 1], history[index]
        if (user.role, assistant.role) != ("user", "assistant"):
            break
        cost = sum(len(item.content.encode("utf-8")) + 44 for item in (user, assistant))
        if cost > byte_budget:
            break
        byte_budget -= cost
        retained.extend((assistant, user))
    return list(reversed(retained))


def relevant_turns(
    history: Sequence[ChatMessage], objective: str, byte_budget: int
) -> list[ChatMessage]:
    """Keep the last complete exchange, then rank older complete exchanges for relevance."""
    terms = set(re.findall(r"\b[\w.-]{4,}\b", objective.casefold()))
    turns = [
        (index, history[index], history[index + 1])
        for index in range(0, len(history) - 1, 2)
        if (history[index].role, history[index + 1].role) == ("user", "assistant")
    ]

    def relevance(turn: tuple[int, ChatMessage, ChatMessage]) -> tuple[bool, int, int]:
        index, user, assistant = turn
        words = set(
            re.findall(r"\b[\w.-]{4,}\b", (user.content + " " + assistant.content).casefold())
        )
        return (index == len(history) - 2, len(words & terms), index)

    retained: list[tuple[int, ChatMessage, ChatMessage]] = []
    seen: set[tuple[str, str]] = set()
    for index, user, assistant in sorted(turns, key=relevance, reverse=True):
        signature = (user.content, assistant.content)
        cost = sum(len(message.content.encode("utf-8")) + 44 for message in (user, assistant))
        if signature in seen or cost > byte_budget:
            continue
        retained.append((index, user, assistant))
        seen.add(signature)
        byte_budget -= cost
    return [message for _, user, assistant in sorted(retained) for message in (user, assistant)]


DAY_QUERY = re.compile(
    r"(?:(?:what(?: is|'s) (?:the )?(?:current date|date today|today's date|today))"
    r"|(?:what day is it|today's date|current date))"
    r"(?:\s*[.!?]\s*search it up)?[.!?]*",
    re.I,
)
TIME_QUERY = re.compile(
    r"(?:(?:what(?: is|'s) (?:the )?(?:current |local )?time)(?: now)?"
    r"|(?:current|local) time|what time is it(?: now)?)[.!?]*",
    re.I,
)
SOCIAL = re.compile(
    r"(?:hi|hello|hey|thanks|thank you|good (?:morning|afternoon|evening)|"
    r"how are you(?: doing)?)[?!.]*",
    re.I,
)
POINTER_QUERY = re.compile(
    r"where(?: is|'s) (?:my |the )?(?:mouse|pointer|cursor)(?: (?:right )?now)?[?!.]*",
    re.I,
)
PREFERENCE_WRITE = re.compile(
    r"remember (?:that )?my ([\w -]{1,48}) preference is (.{1,180})", re.I
)
PREFERENCE_READ = re.compile(r"what is my ([\w -]{1,48}) preference[?.]?", re.I)
PREFERENCE_DELETE = re.compile(r"forget my ([\w -]{1,48}) preference[?.]?", re.I)
SENSITIVE_PREFERENCE = re.compile(
    r"\b(?:password|credential|api key|access token|secret|private key|pin)\b|@|https?://",
    re.I,
)


def preference_command(question: str) -> tuple[str, str, str] | None:
    for operation, pattern in (
        ("write", PREFERENCE_WRITE),
        ("read", PREFERENCE_READ),
        ("delete", PREFERENCE_DELETE),
    ):
        match = pattern.fullmatch(question.strip())
        if match:
            name = " ".join(match[1].casefold().split())
            value = match[2].rstrip(".").strip() if operation == "write" else ""
            if not name or SENSITIVE_PREFERENCE.search(f"{name} {value}"):
                raise ValueError(
                    "Keep passwords, contact details, and credentials out of preferences."
                )
            if operation == "write" and not value:
                raise ValueError("Provide a preference value to remember.")
            return operation, name, value
    return None


OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
FACTORS = {
    "km": ("length", Fraction(1000)),
    "m": ("length", Fraction(1)),
    "cm": ("length", Fraction("0.01")),
    "mm": ("length", Fraction("0.001")),
    "mi": ("length", Fraction("1609.344")),
    "ft": ("length", Fraction("0.3048")),
    "in": ("length", Fraction("0.0254")),
    "kg": ("mass", Fraction(1)),
    "g": ("mass", Fraction("0.001")),
    "lb": ("mass", Fraction("0.45359237")),
    "s": ("time", Fraction(1)),
    "min": ("time", Fraction(60)),
    "h": ("time", Fraction(3600)),
}


def calculate(expression: str) -> Fraction:
    if len(expression) > 128 or not re.fullmatch(r"[\d\s.()+*/%^-]+", expression):
        raise ValueError("Enter a bounded numeric expression.")
    source = expression.replace("^", "**").strip()
    try:
        nodes = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError("Invalid arithmetic expression.") from error
    if len(list(ast.walk(nodes))) > 65:
        raise ValueError("That expression exceeds the operation limit.")

    def value(node: ast.expr) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(source, node)
            if literal is None:
                raise ValueError("Missing number.")
            return Fraction(literal)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
            return value(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right) > 20:
                    raise ValueError("Use integer powers from -20 to 20.")
                output = left ** int(right)
            else:
                output = Fraction(OPERATIONS[type(node.op)](left, right))
            if max(output.numerator.bit_length(), output.denominator.bit_length()) > 4096:
                raise ValueError("That result exceeds the numeric limit.")
            return output
        raise ValueError("Use numbers and supported arithmetic operators.")

    return value(nodes.body)


def _number(value: Fraction) -> str:
    """Return a human‑readable representation of *value*.

    * If *value* is an integer (denominator == 1) the integer string is
      returned.
    * Otherwise an attempt is made to produce a short floating‑point
      approximation.  If the approximation can be converted back to the
      original fraction the approximation string is returned.
    * If the approximation cannot be represented as a finite float (e.g.
      ``float(value)`` raises ``OverflowError``) or the approximation does
      not match the original fraction, the exact fraction text is
      returned.
    """
    if value.denominator == 1:
        return str(value.numerator)

    try:
        approximate = f"{float(value):.10g}"
    except OverflowError:
        # The value is outside the range of a finite float; return the exact fraction.
        return f"{value}"

    # If the float approximation rounds back to the same fraction, use it.
    if Fraction(approximate) == value:
        return approximate
    # Otherwise, show the exact fraction with an approximate hint.
    return f"{value} (approximately {approximate})"


def solve_linear(question: str) -> str | None:
    """Use exact arithmetic for explicit affine equations and check the solution by substitution."""
    matched = LINEAR_REQUEST.fullmatch(question) if len(question) <= 128 else None
    if not matched:
        return None
    variable, lhs, rhs = matched.groups()
    term = re.compile(
        rf"(?P<sign>[+-]?)\s*(?:(?P<scale>{DECIMAL})\s*\*?\s*)?{re.escape(variable)}"
        rf"(?:\s*(?P<offset_sign>[+-])\s*(?P<offset>{DECIMAL}))?"
    )
    sides: list[tuple[Fraction, Fraction, str]] = []
    for side in (lhs.strip(), rhs.strip()):
        affine = term.fullmatch(side)
        if affine:
            scale = Fraction((affine["sign"] or "+") + (affine["scale"] or "1"))
            offset = Fraction((affine["offset_sign"] or "+") + (affine["offset"] or "0"))
            expression = re.sub(rf"([0-9])\s*{re.escape(variable)}", rf"\1*{variable}", side)
        elif re.fullmatch(rf"[+-]?{DECIMAL}", side):
            scale, offset, expression = Fraction(0), Fraction(side), side
        else:
            return None
        sides.append((scale, offset, expression))
    (a, b, left), (c, d, right) = sides
    if a == c:
        if b == d:
            return "Every real value is a solution because both sides are identical."
        return "No solution. The variable terms cancel and the constants differ."
    value = (d - b) / (a - c)
    replacement = f"({value.numerator}/{value.denominator})"
    evaluated = calculate(left.replace(variable, replacement))
    if evaluated != calculate(right.replace(variable, replacement)):
        raise ArithmeticError("The solution failed its substitution check.")
    return f"{variable} = {value}. Substituting this value gives {evaluated} on both sides."


def arithmetic_expression(text: str, *, word_arithmetic: bool = False) -> str | None:
    expression = re.fullmatch(
        r"(?:(?:what is|calculate|evaluate)\s+)?([\d.() +*/%^-]+)[?=]?", text, re.I
    )
    if word_arithmetic and not expression and len(text) <= 256:
        request = ARITHMETIC_REQUEST.fullmatch(text)
        if request and ARITHMETIC_WORD.search(request[1]):
            normalized = ARITHMETIC_WORD.sub(
                lambda item: ARITHMETIC_WORDS[item[0].casefold()], request[1]
            )
            expression = re.fullmatch(r"([\d.() +*/%^-]+)", normalized)
    if expression and any(symbol in expression[1] for symbol in "+-*/%^"):
        return expression[1]
    return None


def utility(
    question: str, clock: RuntimeContext, *, word_arithmetic: bool = False
) -> tuple[str, str] | None:
    text = question.strip()
    if DAY_QUERY.fullmatch(text):
        return "clock", clock.local.strftime("%A, %B %d, %Y").replace(" 0", " ")
    if TIME_QUERY.fullmatch(text):
        return "clock", clock.local.strftime("%I:%M:%S %p %Z").lstrip("0")
    if solution := solve_linear(text):
        return "linear_equation", solution
    if expression := arithmetic_expression(text, word_arithmetic=word_arithmetic):
        try:
            return "calculate", _number(calculate(expression))
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            return "calculate", str(error) or "Division by zero is undefined."
    units = re.fullmatch(
        r"convert\s+(-?\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in)\s+([a-z]+)[?.]?", text, re.I
    )
    if units:
        amount, origin, target = units.groups()
        origin, target = origin.lower(), target.lower()
        if origin in FACTORS and target in FACTORS and FACTORS[origin][0] == FACTORS[target][0]:
            return (
                "convert",
                f"{_number(Fraction(amount) * FACTORS[origin][1] / FACTORS[target][1])} {target}",
            )
    days = re.fullmatch(
        r"(?:what is )?(\d{1,5}) days (after|before) (\d{4}-\d{2}-\d{2})[?.]?", text, re.I
    )
    if days:
        try:
            result = date.fromisoformat(days[3]) + timedelta(
                days=int(days[1]) * (1 if days[2].lower() == "after" else -1)
            )
            return "calendar", result.isoformat()
        except (ValueError, OverflowError):
            return "calendar", "That date or offset is outside the calendar range."
    zone = re.fullmatch(r"(?:current time|what time is it) in ([\w/+\-]{1,80})[?.]?", text, re.I)
    if zone:
        try:
            remote = clock.local.astimezone(ZoneInfo(zone[1]))
        except ZoneInfoNotFoundError:
            return (
                "clock",
                "That timezone is unavailable. Use an IANA name such as America/New_York.",
            )
        return "clock", remote.isoformat(timespec="seconds") + f" ({zone[1]})"
    return None
