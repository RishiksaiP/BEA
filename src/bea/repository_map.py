"""Bounded Python symbol inventory for an operator-selected source tree."""

import ast
import os
from importlib.util import resolve_name
from itertools import islice
from pathlib import Path

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer


class RepositoryFile(BaseModel, frozen=True):
    path: str = Field(max_length=256)
    symbols: tuple[str, ...] = Field(max_length=12)
    local_imports: tuple[str, ...] = Field(default=(), max_length=8)

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.local_imports:
            data.pop("local_imports", None)
        return data


class RepositoryMap(BaseModel, frozen=True):
    files: tuple[RepositoryFile, ...] = Field(max_length=24)
    partial: bool = False

    def dependents(self, paths: set[str]) -> tuple[str, ...]:
        """Trace known local imports. An absent edge does not prove independence."""
        reachable = set(paths)
        for _ in self.files:
            related = {
                file.path for file in self.files if reachable.intersection(file.local_imports)
            }
            if related <= reachable:
                break
            reachable.update(related)
        return tuple(sorted(reachable - paths))


def top_level_symbols(source: str | bytes) -> tuple[str, ...]:
    return _symbols(ast.parse(source))


def _symbols(tree: ast.Module) -> tuple[str, ...]:
    # Deduplicate names while preserving first-seen order
    seen = set()
    result = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            if name not in seen:
                seen.add(name)
                result.append(name)
    return tuple(result)


def _import_names(tree: ast.Module, package: str) -> tuple[str, ...]:
    names: dict[str, None] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(dict.fromkeys(alias.name for alias in node.names))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                try:
                    module = resolve_name("." * node.level + module, package)
                except ImportError:
                    continue
            names.update(dict.fromkeys(f"{module}.{alias.name}" for alias in node.names))
            names[module] = None
    return tuple(names)


def map_python_sources(
    workspace: Path, directory: str, *, symbol: str | None = None
) -> RepositoryMap:
    from bea.execution.base import ExecutionError
    from bea.execution.workspace import _relative_path, check_entry

    root = workspace.resolve(strict=True)
    if symbol is not None and (not symbol.isidentifier() or len(symbol) > 80):
        raise ValueError("Use a Python identifier of up to 80 characters for the symbol filter.")
    start = root
    for component in _relative_path(directory).parts:
        start /= component
        check_entry(start)
    if not start.is_dir():
        raise ValueError("Select an existing source directory inside the workspace.")
    files: list[RepositoryFile] = []
    imports: dict[str, tuple[str, ...]] = {}
    pending = [start]
    remaining = 256
    partial = False
    while pending and remaining and len(files) < 24:
        parent = pending.pop()
        try:
            check_entry(parent)
            with os.scandir(parent) as listing:
                names = sorted(entry.name for entry in islice(listing, remaining + 1))
        except (ExecutionError, OSError):
            if parent == start:
                raise
            partial = True
            continue
        partial |= len(names) > remaining
        children = []
        for name in names[:remaining]:
            remaining -= 1
            if name.startswith(".") or name in {"__pycache__", "node_modules"}:
                continue
            path = parent / name
            relative = path.relative_to(root).as_posix()
            try:
                _relative_path(relative)
                check_entry(path)
                if path.is_dir():
                    children.append(path)
                elif path.suffix == ".py" and len(relative) <= 256:
                    with path.open("rb") as stream:
                        raw = stream.read(32769)
                    if len(raw) > 32768:
                        partial = True
                        continue
                    tree = ast.parse(raw)
                    symbols = tuple(name for name in _symbols(tree) if len(name) <= 80)
                    imports[relative] = _import_names(
                        tree, ".".join(path.relative_to(root).parts[:-1])
                    )
                    if symbol is not None and symbol not in symbols:
                        continue
                    if symbol is not None:
                        symbols = (symbol, *(name for name in symbols if name != symbol))
                    partial |= len(symbols) > 12
                    files.append(RepositoryFile(path=relative, symbols=symbols[:12]))
                    if len(files) == 24:
                        partial = True
                        break
            except (ExecutionError, OSError, ValueError, SyntaxError, RecursionError):
                partial = True
        pending.extend(reversed(children))
    modules: dict[str, set[str]] = {}
    for path_name in imports:
        for anchor in (root, start):
            parts = (root / path_name).relative_to(anchor).with_suffix("").parts
            module_name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if module_name:
                modules.setdefault(module_name, set()).add(path_name)
    for index, file in enumerate(files):
        local = tuple(
            dict.fromkeys(
                target
                for name in imports[file.path]
                if len(candidates := modules.get(name, set())) == 1
                for target in candidates
                if target != file.path
            )
        )
        partial |= len(local) > 8
        if local:
            files[index] = file.model_copy(update={"local_imports": local[:8]})
    return RepositoryMap(files=tuple(files), partial=partial or bool(pending))
