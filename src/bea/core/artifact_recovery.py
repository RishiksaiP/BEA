"""Bounded public history for candidate revisions."""

import hashlib
import re
from typing import Literal

from pydantic import BaseModel

from bea.core.contracts import ArtifactStatus


class CandidateRevision(BaseModel, frozen=True):
    sha256: str
    inputs: tuple[tuple[str, str], ...]
    stage: Literal["ready", "contract_error", "parse_error"]
    signatures: tuple[str, ...]
    errors: tuple[str, ...]
    preview: str = ""
    written: bool = False
    repeated: bool = False
    rejected: bool = False
    improved: bool = False


class ArtifactRecovery(BaseModel, frozen=True):
    path: str
    revisions: tuple[CandidateRevision, ...] = ()
    attempts: int = 0
    current_sha256: str | None = None
    last_valid_sha256: str | None = None
    last_valid_preview: str = ""
    duplicate_proposals: int = 0
    rejected_revisions: int = 0
    valid_preservations: int = 0

    def propose(
        self,
        content: str,
        status: ArtifactStatus | None,
        inputs: tuple[tuple[str, str], ...],
        *,
        parse_error: str = "",
        digest: str | None = None,
        minimal: bool = False,
    ) -> CandidateRevision:
        digest = (
            digest or hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
        )
        errors = status.errors if status else (parse_error,)
        signatures = (
            (hashlib.sha256(repr(errors).encode()).hexdigest(),)
            if minimal and errors
            else tuple(
                sorted(
                    {re.sub(r"\bline \d+\b", "line", error.casefold())[:200] for error in errors}
                )
            )
        )
        stage: Literal["ready", "contract_error", "parse_error"] = (
            ("contract_error" if status.errors else "ready") if status else "parse_error"
        )
        previous = self.revisions[-1] if self.revisions else None
        repeated = any(
            digest == item.sha256
            and inputs == item.inputs
            and stage == item.stage
            and signatures == item.signatures
            and (item.stage != "ready" or item.rejected)
            for item in self.revisions
        )
        return CandidateRevision(
            sha256=digest,
            inputs=inputs,
            stage=stage,
            signatures=signatures,
            errors=errors,
            preview=content[:900] if status and not minimal else "",
            repeated=repeated,
            improved=bool(
                previous
                and previous.inputs == inputs
                and set(signatures) < set(previous.signatures)
            ),
        )

    def record(self, revision: CandidateRevision) -> "ArtifactRecovery":
        valid = revision.written and revision.stage == "ready"
        rejected = revision.stage != "ready" or revision.rejected
        return self.model_copy(
            update={
                "revisions": (*self.revisions[-3:], revision),
                "attempts": self.attempts + 1,
                "current_sha256": revision.sha256 if revision.written else self.current_sha256,
                "last_valid_sha256": revision.sha256 if valid else self.last_valid_sha256,
                "last_valid_preview": revision.preview if valid else self.last_valid_preview,
                "duplicate_proposals": self.duplicate_proposals + revision.repeated,
                "rejected_revisions": self.rejected_revisions + rejected,
                "valid_preservations": self.valid_preservations
                + bool(
                    not revision.written
                    and rejected
                    and self.last_valid_sha256
                    and self.current_sha256 == self.last_valid_sha256
                ),
            }
        )

    def feedback(self) -> dict[str, object]:
        latest = self.revisions[-1]
        previous = self.revisions[-2] if len(self.revisions) > 1 else None
        if latest.repeated:
            instruction = (
                "This exact candidate already failed with the same inputs. Change the behavior."
            )
        elif latest.signatures and previous and latest.signatures == previous.signatures:
            instruction = (
                "The new candidate has the same public error. Correct the indicated issue."
            )
        elif latest.stage == "contract_error" and self.last_valid_sha256:
            instruction = (
                "The rewrite introduced a public error. The last valid file was preserved."
            )
        else:
            instruction = "Submit one complete correction for the reported issue."
        return {
            "attempts": self.attempts,
            "latest_errors": latest.errors[:2],
            "instruction": instruction,
            "latest_candidate": latest.preview,
            "last_valid_candidate": (
                self.last_valid_preview if self.last_valid_sha256 != latest.sha256 else ""
            ),
            "improved_public_validation": latest.improved,
        }

    def short_feedback(self) -> str | None:
        if not self.revisions:
            return None
        latest = self.revisions[-1]
        if latest.repeated:
            if latest.errors:
                return f"Same rejected bytes. {latest.errors[0][:120]}"
            return "These exact bytes already failed. Submit a different candidate."
        return latest.errors[0][:150] if latest.errors else None
