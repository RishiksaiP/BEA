"""Bounded recovery for incomplete generated-test actions."""

import ast

from pydantic import BaseModel
from pydantic_core import from_json


class TestDraftFeedback(BaseModel, frozen=True):
    syntax: str
    prefix: str = ""


def syntax_feedback(error: SyntaxError) -> str:
    return f"Correct invalid Python syntax at line {error.lineno or 1}: {error.msg}."


def truncated_test_feedback(raw: str, artifact: str) -> TestDraftFeedback:
    """Extract an advisory prefix from a length-stopped write, never a dispatchable action."""
    absent = TestDraftFeedback(syntax="The generation ended before a complete test write.")
    try:
        value = from_json(raw, allow_partial="trailing-strings")
    except (ValueError, RecursionError):
        return absent
    if not isinstance(value, dict) or value.get("tool") != "files":
        return absent
    args = value.get("arguments")
    if not isinstance(args, dict) or (args.get("operation"), args.get("path")) != (
        "write",
        artifact,
    ):
        return absent
    code = args.get("text")
    if not isinstance(code, str) or not code:
        return absent
    syntax = "The action JSON ended early. Reissue one complete write."
    try:
        ast.parse(code)
    except SyntaxError as error:
        syntax = syntax_feedback(error)
    except (ValueError, RecursionError):
        return absent
    # Use only complete lines inside a small advisory window. Do not complete or execute code.
    lines = code[:960].splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines.pop()
    for end in range(len(lines), max(0, len(lines) - 12), -1):
        prefix = "".join(lines[:end])
        try:
            tree = ast.parse(prefix)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if any(isinstance(node, ast.FunctionDef) for node in tree.body):
            return TestDraftFeedback(syntax=syntax, prefix=prefix)
    return TestDraftFeedback(syntax=syntax)


def adaptive_test_budget(public_characters: int, *, retry: bool) -> int:
    budget = 1152 + 256 * min(3, public_characters // 768)
    return max(1152, budget - 256) if retry else budget
