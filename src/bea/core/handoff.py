"""Bounded revision and public evidence carried between managed model phases."""

import hashlib
import json
from difflib import unified_diff
from typing import Any

from pydantic import BaseModel, ConfigDict, SerializerFunctionWrapHandler, model_serializer

from bea.core.observations import ProjectVerificationReceipt


class WorkspaceRevision(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    files: dict[str, str]
    directories: tuple[str, ...] = ()

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.directories:
            data.pop("directories", None)
        return data

    @property
    def hashes(self) -> dict[str, str]:
        return {
            name: hashlib.sha256(text.encode()).hexdigest() for name, text in self.files.items()
        }

    @property
    def sha256(self) -> str:
        identity = (
            self.hashes
            if not self.directories
            else {
                "files": self.hashes,
                "directories": self.directories,
            }
        )
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class HandoffContext(BaseModel, frozen=True):
    after_step: int
    revision: str
    modified: dict[str, str]
    diff: str
    previous_worker: str
    approved_writes: tuple[str, ...]
    tools: tuple[str, ...]
    verifier_argv: tuple[str, ...]
    public_checks: dict[str, Any]
    failed_attempts: tuple[dict[str, str | int | None], ...]
    remaining: dict[str, int | float | None]
    contract_diagnostics: tuple[str, ...] = ()
    contract_receipt: ProjectVerificationReceipt | None = None

    @model_serializer(mode="wrap")
    def serialize_review(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.contract_diagnostics:
            data.pop("contract_diagnostics", None)
        if self.contract_receipt is None:
            data.pop("contract_receipt", None)
        return data

    @staticmethod
    def changed(before: WorkspaceRevision, after: WorkspaceRevision) -> tuple[dict[str, str], str]:
        modified = {
            name: digest
            for name, digest in after.hashes.items()
            if before.files.get(name) != after.files[name]
        }
        diff = "".join(
            line
            for name in sorted(modified)
            for line in unified_diff(
                before.files.get(name, "").splitlines(keepends=True),
                after.files[name].splitlines(keepends=True),
                fromfile=f"before/{name}",
                tofile=f"current/{name}",
                n=2,
            )
        )
        return modified, diff[:4000] + ("\n[diff truncated]" if len(diff) > 4000 else "")
