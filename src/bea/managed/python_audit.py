"""Operator-approved, read-only Python review in a managed engagement."""

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from bea.core.contracts import SourceSpan
from bea.core.observations import Failure, Observation
from bea.execution.base import ExecutionBackend, ExecutionError
from bea.python_security_review import audit_python_workspace, corroborate_source_span
from bea.tools.base import Tool


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence: SourceSpan | None = None


def finding_reference(rule: str, evidence: SourceSpan) -> str:
    return (
        "scan-"
        + hashlib.sha256(
            json.dumps((rule, evidence.model_dump()), sort_keys=True).encode()
        ).hexdigest()[:24]
    )


def python_audit_tool(ruff: Path) -> Tool[ReviewRequest]:
    reported: set[tuple[Path, str]] = set()

    async def review(request: ReviewRequest, backend: ExecutionBackend) -> Observation:
        workspace = backend.context.policy.workspace
        try:
            if request.evidence is not None:
                issued = (workspace, request.evidence.model_dump_json()) in reported
                matched = issued and await asyncio.to_thread(
                    corroborate_source_span, workspace, request.evidence
                )
                return backend.context.observe(
                    Observation(
                        success=matched,
                        stdout="Quote and source digest match." if matched else "",
                        stderr=(
                            ""
                            if matched
                            else "Call python_audit with {} to scan. For corroboration, pass an "
                            "unchanged evidence object from the latest successful scan."
                        ),
                        failure=None if matched else Failure.TOOL_ERROR,
                    ),
                    "controller",
                )
            result = await asyncio.to_thread(audit_python_workspace, workspace, ".", ruff)
        except (OSError, ValueError, ExecutionError, subprocess.SubprocessError, SyntaxError):
            observation = Observation(
                success=False,
                failure=Failure.TOOL_ERROR,
                stderr="The approved Python source review could not complete.",
            )
        else:
            findings = result["findings"]
            settings = result["verified_settings"]
            assert isinstance(findings, list) and isinstance(settings, list)
            visible = [*settings[:4], *findings[: max(0, 4 - len(settings))]]
            for item in visible:
                if isinstance(rule := item.get("rule"), str):
                    item["reference"] = finding_reference(
                        rule, SourceSpan.model_validate(item["evidence"])
                    )
            reported.clear()
            reported.update(
                (workspace, SourceSpan.model_validate(item["evidence"]).model_dump_json())
                for item in visible
            )
            observation = Observation(
                success=True,
                python_audit_scan=True,
                stdout=json.dumps(
                    {
                        "analyzer": result["analyzer"],
                        "partial": result["partial"] or len(findings) + len(settings) > 4,
                        "source_sha256": result.get("source_sha256", {}),
                        "verified_settings": settings[:4],
                        "potential_findings": findings[: max(0, 4 - len(settings))],
                    },
                    ensure_ascii=True,
                ),
            )
        return backend.context.observe(observation, "controller")

    return Tool(
        "python_audit",
        "Scan authorized Python source without executing project code. Start with {}. "
        "The optional evidence argument is only for corroboration after a successful scan. "
        "Copy the complete evidence object verbatim from that scan. "
        "Use file reads to corroborate evidence before making approved defensive edits. "
        "A verified setting confirms source configuration only.",
        TypeAdapter(ReviewRequest),
        review,
    )
