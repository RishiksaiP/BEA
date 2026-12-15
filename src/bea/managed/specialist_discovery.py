"""Advisory research and local attestation for selected specialist candidates."""

import asyncio
import ctypes
import hashlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from httpx import HTTPError
from pydantic import BaseModel, ConfigDict

from bea.managed.evidence_search import sqlite_identity
from bea.research import fetch_document

SQLITE_REVISION = (
    "2026-03-06 16:01:44 557aeb43869d3585137b17690cb3b64f7de6921774daae9e56403c3717dceab6"
)
SQLITE_SHA256 = "15d98c3185773b5454de419895080293629db7a30f2ea31c2547bbfabe160df4"


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total_physical", ctypes.c_uint64),
        ("available_physical", ctypes.c_uint64),
        ("remaining_fields", ctypes.c_uint64 * 5),
    ]


def available_ram_mib() -> int:
    if sys.platform != "win32":
        return 0
    memory = _MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        return 0
    return int(memory.available_physical) // (1024 * 1024)


class Candidate(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    identity: str
    gap: str
    artifact: str
    repository: str
    maintainer: str
    version: str
    license: str
    architecture: str
    params: int | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    runtime: str
    resources: str
    interface: str
    limitations: str
    evaluation: str
    sources: tuple[str, ...]


CANDIDATES = {
    candidate.identity: candidate
    for candidate in (
        Candidate(
            identity="sqlite-evidence-ranker",
            gap="Literal phrase search misses reordered evidence terms.",
            artifact="Installed CPython SQLite FTS5",
            repository="https://sqlite.org/src/",
            maintainer="SQLite authors and Hwaci",
            version=SQLITE_REVISION,
            license="Public domain",
            architecture="Inverted lexical index and BM25",
            size_bytes=3202560,
            sha256=SQLITE_SHA256,
            runtime="Existing CPython sqlite3 with built-in FTS5",
            resources="CPU; 32 MiB incremental RAM admission estimate; zero model weights",
            interface="Approved saved research documents and query to exact source spans",
            limitations="Withdrawn SQLite release. Disposable in-memory index for evaluation only.",
            evaluation="Sealed relevance labels, exact spans and matched local alternatives.",
            sources=(
                "https://www.sqlite.org/fts5.html",
                "https://www.sqlite.org/copyright.html",
                "https://www.sqlite.org/releaselog/3_52_0.html",
            ),
        ),
        Candidate(
            identity="pypdf-acroform",
            gap="Flattened PDF text can omit interactive form values.",
            artifact="pypdf 7.1.1 wheel",
            repository="https://github.com/py-pdf/pypdf",
            maintainer="pypdf project",
            version="7.1.1 at f0174823a10baf2a6bf387470c2ecb29f8637ab4",
            license="BSD-3-Clause",
            architecture="PDF object-tree parser",
            size_bytes=421000,
            sha256="04c5680d4b4cfa04ab505b09393fc949860c34a4dad6565284d11a2f5c3ce8b1",
            runtime="Existing CPython on the desktop; absent from current managed Docker image",
            resources="CPU; peak parse memory unmeasured",
            interface="Approved PDF AcroForm to field names and typed values",
            limitations="No scan OCR; evaluate untrusted PDF parsing in a confined runtime.",
            evaluation="Generated form fixtures with detached field and document-digest oracle.",
            sources=(
                "https://pypdf.readthedocs.io/en/latest/modules/PdfReader.html",
                "https://pypi.org/project/pypdf/7.1.1/",
            ),
        ),
        Candidate(
            identity="bge-small-en-v1.5",
            gap="Lexical search cannot bridge genuine paraphrases.",
            artifact="onnx/model.onnx",
            repository="https://huggingface.co/BAAI/bge-small-en-v1.5",
            maintainer="Beijing Academy of Artificial Intelligence",
            version="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            license="MIT",
            architecture="BERT-family English text embeddings",
            params=33360000,
            size_bytes=133093490,
            sha256="828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            runtime="Proposed ONNX Runtime CPU evaluation",
            resources="Memory and activation cost unmeasured on this host.",
            interface="Query and candidate passages to similarity-ranked evidence IDs.",
            limitations="English scope; similarity cannot establish evidence truth.",
            evaluation="Matched paraphrase and lexical controls with independent relevance labels.",
            sources=(
                "https://huggingface.co/BAAI/bge-small-en-v1.5/raw/"
                "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md",
                "https://arxiv.org/abs/2210.07316",
            ),
        ),
    )
}

Lifecycle = Literal["candidate", "awaiting_authorization", "experimental", "quarantined"]


class Assessment(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    candidate: Candidate
    state: Lifecycle
    observed_runtime: str | None = None
    observed_sha256: str | None = None
    production_enabled: Literal[False] = False


def _loaded_sqlite_sha256() -> str | None:
    if sys.platform != "win32":
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    handle = kernel.GetModuleHandleW("sqlite3.dll")
    name = ctypes.create_unicode_buffer(32768)
    length = kernel.GetModuleFileNameW(handle, name, len(name)) if handle else 0
    if not 0 < length < len(name):
        return None
    with Path(name.value).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assess(identity: str) -> Assessment:
    candidate = CANDIDATES.get(identity)
    if candidate is None:
        raise ValueError("Unknown specialist candidate.")
    if identity == "sqlite-evidence-ranker":
        observed = sqlite_identity()
        sha = _loaded_sqlite_sha256()
        return Assessment(
            candidate=candidate,
            observed_runtime=observed,
            observed_sha256=sha,
            state="experimental"
            if observed == SQLITE_REVISION and sha == SQLITE_SHA256
            else "quarantined",
        )
    if identity == "pypdf-acroform":
        try:
            installed = version("pypdf")
        except PackageNotFoundError:
            installed = None
        return Assessment(candidate=candidate, state="candidate", observed_runtime=installed)
    return Assessment(candidate=candidate, state="awaiting_authorization")


async def research(assessment: Assessment) -> list[dict[str, object]]:
    async def source(url: str) -> dict[str, object]:
        host = urlsplit(url).hostname
        if host is None:
            raise ValueError("Candidate source has no publisher hostname.")
        try:
            observed = await fetch_document(url, (host,))
        except (HTTPError, OSError, TimeoutError, ValueError) as error:
            return {"source": url, "error": str(error)}
        return {
            "source": observed.source_url,
            "title": observed.title,
            "sha256": observed.sha256,
            "bytes_received": observed.bytes_received,
            "retrieved_at": observed.retrieved_at.isoformat(),
        }

    return list(await asyncio.gather(*(source(url) for url in assessment.candidate.sources)))
