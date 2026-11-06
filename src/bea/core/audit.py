"""Public audit annotations and exact, advisory source fragments."""

import ast
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

AuditPhrase = Annotated[str, Field(min_length=1, max_length=128)]


class AuditFinding(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    observation: AuditPhrase
    mechanism: AuditPhrase
    precondition: AuditPhrase
    claim: AuditPhrase
    uncertainty: AuditPhrase
    validation: AuditPhrase


def audit_fragments(text: str) -> tuple[str, ...]:
    """Suggest source substrings without assigning a meaning, label, or priority to them."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return ()
    fragments: dict[str, None] = {}

    def add(fragment: str | None) -> None:
        if fragment and fragment.strip() and fragment in text:
            fragments.setdefault(fragment, None)

    for node in ast.walk(tree):
        if isinstance(node, ast.arguments):
            positional = [*node.posonlyargs, *node.args]
            pairs = zip(reversed(positional), reversed(node.defaults), strict=False)
            for parameter, default in (
                *pairs,
                *zip(node.kwonlyargs, node.kw_defaults, strict=True),
            ):
                if (
                    default
                    and parameter.lineno == default.end_lineno
                    and default.end_col_offset is not None
                ):
                    span = ast.copy_location(ast.Pass(), parameter)
                    span.end_col_offset = default.end_col_offset
                    add(ast.get_source_segment(text, span))
        elif isinstance(
            node,
            (
                ast.Call,
                ast.Subscript,
                ast.Compare,
                ast.BoolOp,
                ast.BinOp,
                ast.Return,
                ast.Attribute,
            ),
        ):
            add(ast.get_source_segment(text, node))
    # This bounds the advisory prompt. Citation validation accepts longer spans.
    return tuple(fragment for fragment in fragments if len(fragment) <= 160)[:18]
