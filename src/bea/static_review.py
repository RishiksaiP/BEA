"""Bounded, read-only checks for explicit TLS verification opt-outs in Python."""

import ast
import hashlib
from collections import Counter
from itertools import accumulate
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from bea.core.contracts import SourceSpan
from bea.execution.workspace import _relative_path, check_entry

MAX_SOURCE_BYTES = 256 * 1024
MAX_FINDINGS = 100
HTTP_METHODS = {"delete", "get", "head", "options", "patch", "post", "put", "request"}
TLS_CLIENT_CALLS = {
    *(f"{module}.{method}" for module in ("requests", "httpx") for method in HTTP_METHODS),
    "httpx.AsyncClient",
    "httpx.Client",
    "httpx.stream",
}


class TLSFinding(BaseModel, frozen=True):
    rule: Literal["tls-verification-disabled"] = "tls-verification-disabled"
    api: str
    evidence: SourceSpan
    remediation: str


class TLSReview(BaseModel, frozen=True):
    path: str
    sha256: str
    findings: tuple[TLSFinding, ...]
    truncated: bool


class TLSWorkspaceReview(BaseModel, frozen=True):
    files: tuple[TLSReview, ...]
    skipped: dict[str, str]


def review_tls_workspace(root: Path, paths: tuple[Path, ...]) -> TLSWorkspaceReview:
    """Review a bounded set of explicitly selected workspace files without running them."""
    if not 1 <= len(paths) <= 64:
        raise ValueError("Select between one and 64 Python files.")
    check_entry(root)
    if not root.is_dir():
        raise ValueError("Select an existing review workspace.")
    root = root.resolve()
    files = []
    skipped = {}
    for relative in dict.fromkeys(paths):
        if relative.anchor:
            raise ValueError("Use workspace-relative paths for every review file.")
        normalized = _relative_path(relative.as_posix())
        path = root
        for component in normalized.parts:
            path /= component
            check_entry(path)
        try:
            files.append(review_tls(path))
        except (OSError, ValueError, SyntaxError, RecursionError) as error:
            skipped[relative.as_posix()] = str(error)
    return TLSWorkspaceReview(files=tuple(files), skipped=skipped)


def _imported_names(tree: ast.Module, nodes: list[ast.AST]) -> dict[str, str]:
    imports: dict[str, str] = {}
    bindings: Counter[str] = Counter()
    top_level = set(tree.body)
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return {}
                local = alias.asname or alias.name.split(".", 1)[0]
                bindings[local] += 1
                if node in top_level:
                    if isinstance(node, ast.Import):
                        imports[local] = alias.name if alias.asname else local
                    elif node.level == 0 and node.module:
                        imports[local] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if isinstance(node.value, ast.Name):
                bindings[node.value.id] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[node.name] += 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] += 1
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            bindings[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bindings[node.rest] += 1
    return {name: target for name, target in imports.items() if bindings[name] == 1}


def _api(function: ast.expr, imports: dict[str, str]) -> str:
    if isinstance(function, ast.Name):
        return imports.get(function.id, "")
    if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
        return f"{imports.get(function.value.id, '')}.{function.attr}"
    return ""


def review_tls(path: Path) -> TLSReview:
    check_entry(path)
    if path.suffix.lower() != ".py" or not path.is_file():
        raise ValueError("Select a regular Python source file.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Python source exceeds the 256 KiB review limit.")
    text = raw.decode("utf-8")
    tree = ast.parse(text, filename=str(path))
    nodes = list(ast.walk(tree))
    imports = _imported_names(tree, nodes)
    digest = hashlib.sha256(raw).hexdigest()
    line_starts = [0, *accumulate(len(line) for line in raw.splitlines(keepends=True))]
    findings: list[TLSFinding] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        api = _api(node.func, imports)
        evidence: ast.expr | ast.keyword
        if api == "ssl._create_unverified_context":
            evidence = node.func
            remediation = "Use ssl.create_default_context() with the appropriate trusted CA."
        elif api in TLS_CLIENT_CALLS:
            disabled = next(
                (
                    item
                    for item in node.keywords
                    if item.arg == "verify"
                    and isinstance(item.value, ast.Constant)
                    and item.value.value is False
                ),
                None,
            )
            if disabled is None:
                continue
            evidence = disabled
            remediation = "Keep certificate verification enabled and configure a trusted CA."
        else:
            continue
        assert evidence.end_lineno is not None and evidence.end_col_offset is not None
        start = line_starts[evidence.lineno - 1] + evidence.col_offset
        end = line_starts[evidence.end_lineno - 1] + evidence.end_col_offset
        findings.append(
            TLSFinding(
                api=api,
                remediation=remediation,
                evidence=SourceSpan(
                    path=str(path),
                    sha256=digest,
                    start_byte=start,
                    end_byte=end,
                    start_line=evidence.lineno,
                    end_line=evidence.end_lineno,
                    quote=raw[start:end].decode("utf-8"),
                ),
            )
        )
    findings.sort(key=lambda finding: finding.evidence.start_byte)
    return TLSReview(
        path=str(path),
        sha256=digest,
        findings=tuple(findings[:MAX_FINDINGS]),
        truncated=len(findings) > MAX_FINDINGS,
    )
