"""Typed P-code results carried by the existing native observation ledger."""

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Address = Annotated[str, Field(pattern=r"^[0-9a-f]{4,32}$")]
ResultId = Annotated[str, Field(pattern=r"^pcode-[0-9a-f]{16}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class FixedWidthBits(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    width: Annotated[int, Field(ge=8, le=64, multiple_of=8)]
    bits: Annotated[int, Field(ge=0, lt=2**64)]

    @model_validator(mode="after")
    def fits_width(self) -> "FixedWidthBits":
        if self.bits >= 1 << self.width:
            raise ValueError("Bits exceed the recorded width.")
        return self


class PathOperation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    site: Address
    operation: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,31}$")]
    successor: Address | None = None
    target: Address | None = None


class DerivedCall(FixedWidthBits, frozen=True):
    status: Literal["derived"]
    site: Address
    caller: Address
    callee: Address
    arguments: Annotated[list[FixedWidthBits], Field(max_length=4)]
    dependencies: Annotated[list[PathOperation], Field(min_length=1, max_length=96)]
    signed: Annotated[int, Field(ge=-(2**63), lt=2**63)]

    @model_validator(mode="after")
    def check_signed_view(self) -> "DerivedCall":
        modulus = 1 << self.width
        if self.signed != (self.bits if self.bits < modulus // 2 else self.bits - modulus):
            raise ValueError("Signed interpretation disagrees with the recorded bits.")
        return self


class RecordedDerivedCall(DerivedCall, frozen=True):
    sha256: Digest
    result_id: ResultId

    @classmethod
    def record(cls, sha256: str, result: DerivedCall) -> "RecordedDerivedCall":
        payload = {"sha256": sha256, **result.model_dump(exclude_none=True)}
        return cls.model_validate({**payload, "result_id": cls._identity(payload)})

    @staticmethod
    def _identity(payload: dict[str, object]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return "pcode-" + hashlib.sha256(canonical).hexdigest()[:16]

    @model_validator(mode="after")
    def check_identity(self) -> "RecordedDerivedCall":
        if self.result_id != self._identity(
            self.model_dump(exclude={"result_id"}, exclude_none=True)
        ):
            raise ValueError("Result identifier does not match its provenance.")
        return self
