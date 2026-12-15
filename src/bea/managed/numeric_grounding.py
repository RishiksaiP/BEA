"""Bind numerical proposals to explicit, controller-owned source constraints."""

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from bea.desktop_context import calculate
from bea.managed.intelligence_tools import PartitionRequest

NumericRoute = Literal["exact", "allocation"]

_SOURCE = re.compile(
    r"Return (?P<result>the exact quantity|full groups and leftovers)\.\n"
    r"Quantity: (?P<expression>[^\r\n]{1,128})"
    r"(?:\nPrevious width: [0-9]{1,30})?"
    r"(?:\nCurrent width: (?P<width>[+-]?[0-9]{1,30}))?",
    re.IGNORECASE,
)


def _syntax(expression: str) -> None:
    if (
        not re.fullmatch(r"[0-9. \t()+*/-]{1,128}", expression)
        or "**" in expression
        or "//" in expression
    ):
        raise ValueError("The source contract uses only decimal literals and +, -, *, /.")


def _equivalent(left: str, right: str) -> bool:
    """Compare the parsed structure while preserving exact constant spellings."""

    def canonical(expression: str) -> str:
        _syntax(expression)
        source = expression.strip()
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as error:
            raise ValueError("The proposal is not a valid numeric expression.") from error
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                # Numeric source text avoids binary-float rounding in AST constants.
                literal = ast.get_source_segment(source, node)
                node.value = literal
        return ast.dump(tree)

    return canonical(left) == canonical(right)


@dataclass(frozen=True)
class NumericGrounding:
    route: NumericRoute
    expression: str
    width: int | None
    source_sha256: str

    @classmethod
    def from_source(cls, text: str) -> "NumericGrounding":
        lines = text.replace("\r\n", "\n").removesuffix("\n")
        match = _SOURCE.fullmatch(lines)
        if match is None:
            raise ValueError("The request has no supported explicit numerical contract.")
        expression = match["expression"]
        _syntax(expression)
        value = calculate(expression)
        width = int(match["width"]) if match["width"] is not None else None
        if match["result"].casefold() == "the exact quantity":
            if width is not None:
                raise ValueError("An exact quantity cannot declare a group width.")
            route: NumericRoute = "exact"
        else:
            if width is None:
                raise ValueError("A current group width is required.")
            PartitionRequest.model_validate(
                {"total": value.numerator, "denominator": value.denominator, "width": width}
            )
            route = "allocation"
        return cls(route, expression, width, hashlib.sha256(text.encode()).hexdigest())

    def check(self, route: str, expression: str | None, width: int | None) -> None:
        if route != self.route:
            raise ValueError("The proposed capability omits or changes the requested deliverable.")
        if width != self.width:
            raise ValueError("The proposed width contradicts the current source width.")
        if expression is None or not _equivalent(self.expression, expression):
            raise ValueError("The proposed expression contradicts the signed source operands.")
