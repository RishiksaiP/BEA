"""Compact, source-bound contract cues for supported engineering profiles."""

import ast
import re
from typing import Any

from bea.core.contracts import ObservedSource
from bea.core.state import AgentState

RUST_FUNCTION = re.compile(
    r"(?m)^\s*pub\s+(?:const\s+)?fn\s+(\w+)\s*\(([^{}()]*)\)\s*->\s*([^{}\n]+)\s*\{"
)
FIXED_WIDTH = re.compile(r"\b([ui])(8|16|32|64|128)\b")
RUST_NON_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|r(\#*)".*?"\1|"(?:\\.|[^"\\])*"', re.S)


def validate_python_change(
    path: str, baseline: str, proposed: str, exports: tuple[str, ...]
) -> str | None:
    """Compare an operator-declared module contract without running candidate code."""
    if len(baseline) > 65536 or len(proposed) > 65536:
        return f"{path} exceeds the 64 KiB source contract limit."
    try:
        before, after = ast.parse(baseline, filename=path), ast.parse(proposed, filename=path)
    except (SyntaxError, ValueError, RecursionError) as error:
        return f"{path} cannot be checked as Python. {error}"

    def diagnostics(tree: ast.Module) -> dict[str, list[tuple[str, str | None, bool]]]:
        result: dict[str, list[tuple[str, str | None, bool]]] = {name: [] for name in exports}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in result:
                result[node.name].append(
                    (
                        ast.dump(node.args),
                        ast.dump(node.returns) if node.returns else None,
                        isinstance(node, ast.AsyncFunctionDef),
                    )
                )
        return result

    imports = {
        ast.unparse(node)
        for node in ast.walk(before)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    for node in ast.walk(after):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and ast.unparse(node) not in imports:
            return f"{path}:{node.lineno} adds undeclared dependency `{ast.unparse(node)}`."
    before_signatures, after_signatures = diagnostics(before), diagnostics(after)
    for name in exports:
        if len(before_signatures[name]) != 1 or after_signatures[name] != before_signatures[name]:
            return f"{path} must preserve one definition of the public signature `{name}`."
    return None


def _python_signatures(source: ObservedSource) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source.text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    result = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        args = tuple(
            (arg.arg, (ast.get_source_segment(source.text, arg.annotation) or "")[:120])
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            if arg.annotation
        )
        if args or node.returns:
            result.append(
                {
                    "symbol": node.name,
                    "line": node.lineno,
                    "inputs": args,
                    "returns": (ast.get_source_segment(source.text, node.returns) or "")[:120]
                    if node.returns
                    else None,
                }
            )
        if len(result) == 4:
            break
    return result


def _rust_signatures(source: ObservedSource) -> list[dict[str, Any]]:
    result = []
    code = RUST_NON_CODE.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source.text)
    for match in RUST_FUNCTION.finditer(code):
        name, arguments, returns = match.groups()
        result.append(
            {
                "symbol": name,
                "line": source.text.count("\n", 0, match.start(1)) + 1,
                "inputs": arguments.strip()[:200],
                "returns": returns.strip()[:120],
            }
        )
        if len(result) == 4:
            break
    return result


def engineering_contracts(state: AgentState, writable: tuple[str, ...]) -> dict[str, Any]:
    """Derive test ideas from current observed declarations, without accessing an oracle."""
    declarations = []
    integer_ranges: dict[str, tuple[int, int]] = {}
    review = set()
    for path in writable[:8]:
        _, source = state.file_reads(path)
        current = state.artifacts.get(path)
        if source is None or (current and current.sha256 != source.sha256):
            continue
        if len(source.text) > 8192:
            continue
        if path.endswith(".py"):
            signatures = _python_signatures(source)
        elif path.endswith(".rs"):
            signatures = _rust_signatures(source)
        else:
            continue
        if not signatures:
            continue
        declarations.append({"path": path, "sha256": source.sha256, "signatures": signatures})
        types = str([(item["inputs"], item["returns"]) for item in signatures])
        if path.endswith(".rs"):
            for sign, bits in FIXED_WIDTH.findall(types):
                shift = int(bits) - (sign == "i")
                integer_ranges[sign + bits] = (
                    -(1 << shift) if sign == "i" else 0,
                    (1 << shift) - 1,
                )
        if "Option" in types or "None" in types:
            review.add("Check absence versus valid zero or empty values at the declared interface.")
        if "Result" in types:
            review.add(
                "Check which errors callers must receive and preserve the declared error type."
            )
        if re.search(r"\b(?:Vec|list|tuple|dict|set|Sequence|Iterable)\b", types):
            review.add(
                "Consider empty, single and repeated inputs where relevant to the objective."
            )
    if integer_ranges:
        review.add(
            "Check zero, signedness and range endpoints. Check every intermediate for "
            "overflow before applying a final cap or conversion."
        )
    if not declarations:
        return {}
    return {
        "observed_declarations": declarations,
        "integer_ranges": integer_ranges,
        "review_candidates": sorted(review),
    }
