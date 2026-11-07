"""Public audit annotations and exact, advisory source fragments."""

import ast
import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

AuditPhrase = Annotated[str, Field(min_length=1, max_length=128)]


class AuditFinding(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    observation: Annotated[
        str, StringConstraints(strip_whitespace=False, min_length=1, max_length=128)
    ]
    mechanism: AuditPhrase
    precondition: AuditPhrase
    claim: AuditPhrase
    uncertainty: AuditPhrase
    validation: AuditPhrase


def check_finding(report: str, finding: AuditFinding | None) -> tuple[str, ...]:
    """Check explicit relations between fields after public source validation."""
    if finding is None:
        return ("Supply the short finding annotation for the audit report.",)
    try:
        value = json.loads(report)
    except (ValueError, RecursionError):
        return ("Supply a valid audit report object.",)
    if not isinstance(value, dict):
        return ("Supply an audit report object.",)
    verdict = value.get("verdict")
    if finding.claim != verdict:
        return ("Use the exact selected verdict label in both the claim and the report.",)
    if finding.observation != value.get("evidence"):
        return ("Use the exact cited source fragment as the observation.",)
    if finding.mechanism.casefold() == finding.claim.casefold():
        return ("Describe the observable mechanism in addition to naming the verdict.",)
    negative = {"clean", "false-positive", "insufficient", "unverified", "unknown"}
    if finding.precondition.casefold() == "unmet" and verdict not in negative:
        return ("A positive finding conflicts with the stated unmet precondition.",)
    if finding.uncertainty.casefold() == "insufficient" and verdict not in {
        "insufficient",
        "unverified",
        "unknown",
    }:
        return ("The verdict conflicts with the stated insufficient evidence.",)
    return ()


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
