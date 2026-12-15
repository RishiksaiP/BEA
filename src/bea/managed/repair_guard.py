"""Check proposed repairs in Docker before promoting the observed source revision."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from bea.core.actions import Action
from bea.core.observations import Failure, Observation, ReportDiagnostic
from bea.core.state import AgentState
from bea.execution.docker import DockerExecutionBackend


class RepairGuard:
    def __init__(
        self,
        backend: DockerExecutionBackend,
        files: tuple[str, ...],
        argv: tuple[str, ...],
        *,
        require_original_audit: bool = False,
    ) -> None:
        self.backend = backend
        self.files = files
        self.argv = argv
        self.require_original_audit = require_original_audit

    async def __call__(
        self, action: Action, expected: str | None = None, state: AgentState | None = None
    ) -> Observation | None:
        text = action.arguments.get("text")
        path = action.arguments.get("path")
        if not isinstance(text, str) or not isinstance(path, str):
            return None
        path = self.backend.authorize_file_write(path)
        if path not in self.files:
            return None
        original = (await self.backend.read_file(path)).source
        if original is None:
            return self.reject("A guarded repair requires a complete existing source file.")
        if self.require_original_audit:
            assert state is not None
            baseline, _ = state.file_reads(path)
            if baseline is None:
                return self.prerequisite(path, "files", "Read the full source before editing.")
            if path not in state.artifacts and baseline.sha256 != original.sha256:
                return self.prerequisite(
                    path, "files", "Read the changed source revision before editing."
                )
            if not state.has_audit_revision(path, baseline.sha256):
                return self.prerequisite(
                    path,
                    "python_audit",
                    f"Run python_audit with empty arguments before editing {path}.",
                )
        if expected is not None and expected != original.sha256:
            return self.reject("The patch source changed. Read the current revision.")
        try:
            compile(text, path, "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError) as error:
            return self.reject(f"Candidate Python is invalid. {error}")
        snapshots = {name: self.backend.snapshot_bytes(name) for name in self.files}
        if sha256(snapshots[path]).hexdigest() != original.sha256:
            return self.reject("Candidate input changed before verification. Read it again.")
        candidate = text.encode("utf-8")
        if len(candidate) > 65536:
            return self.reject("Candidate source exceeds 64 KiB.")
        with TemporaryDirectory(prefix="bea-repair-") as directory:
            root = Path(directory).resolve()
            for name, data in snapshots.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(candidate if name == path else data)
            result = await self.backend.verify_candidate(root, self.argv)
        if result.failure == Failure.SANDBOX_ERROR:
            return result
        execution = result.execution
        if (
            not result.success
            or result.exit_code != 0
            or execution is None
            or execution.executor != "container"
            or execution.network_enabled is not False
        ):
            detail = (result.stdout[-850:] + "\n" + result.stderr[-350:]).strip()
            rejected = self.reject(
                "Candidate rejected. The existing source was preserved.\n" + detail
            )
            rejected.execution = result.execution
            return rejected
        if any(self.backend.snapshot_bytes(name) != data for name, data in snapshots.items()):
            return self.reject("An input changed during candidate verification. Read it again.")
        promoted = await self.backend.write_observed_file(original, text)
        if promoted.success:
            promoted.stdout += "\nIsolated repair check passed."
            promoted.repair_verification = execution
        return promoted

    def prerequisite(
        self, path: str, tool: Literal["files", "python_audit"], detail: str
    ) -> Observation:
        return self.reject(
            detail,
            diagnostic=ReportDiagnostic(
                requirement="missing_repair_evidence",
                field="source",
                detail=detail,
                evidence_path=path,
                tool=tool,
                needs_evidence=True,
            ),
        )

    def reject(self, detail: str, *, diagnostic: ReportDiagnostic | None = None) -> Observation:
        return self.backend.context.observe(
            Observation(
                success=False,
                stderr=detail,
                failure=Failure.VERIFICATION_FAILED,
                report_diagnostic=diagnostic,
            ),
            "controller",
        )
