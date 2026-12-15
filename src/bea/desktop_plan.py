"""Validate a guest-side Windows UI Automation workflow before provisioning it."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bea.evaluation.source_candidate import _read_artifact

DesktopOperation = Literal["inspect", "set_value", "invoke", "assert_value"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class DesktopStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: DesktopOperation
    automation_id: str = Field(min_length=1, max_length=160)
    value: str | None = Field(default=None, max_length=2048)

    @model_validator(mode="after")
    def validate_value(self) -> "DesktopStep":
        if (self.operation in ("set_value", "assert_value")) != (self.value is not None):
            raise ValueError("Only value operations accept text.")
        return self


class DesktopPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    executable_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_automation_id: str = Field(min_length=1, max_length=160)
    steps: tuple[DesktopStep, ...] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def require_verification(self) -> "DesktopPlan":
        if self.steps[-1].operation != "assert_value":
            raise ValueError("Finish with a value assertion from the target application.")
        return self


def read_desktop_plan(path: Path) -> DesktopPlan:
    return DesktopPlan.model_validate_json(_read_artifact(path, 64 * 1024))


def prepare_guest_workflow(plan_path: Path, runner_path: Path, output: Path) -> dict[str, str]:
    """Stage two immutable transfer inputs for an operator-managed guest."""
    plan = read_desktop_plan(plan_path).model_dump_json(indent=2).encode()
    runner = _read_artifact(runner_path, 64 * 1024)
    output.mkdir(exist_ok=False)
    manifest = {}
    for name, data in (("plan.json", plan), ("invoke_guest_desktop.ps1", runner)):
        with (output / name).open("xb") as stream:
            stream.write(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    return manifest


class DesktopEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation: DesktopOperation
    automation_id: str = Field(min_length=1, max_length=160)
    control_type: str = Field(min_length=1, max_length=160)


class DesktopReceipt(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
    plan_sha256: Digest
    runner_sha256: Digest
    executable_sha256: Digest
    window_automation_id: str = Field(min_length=1, max_length=160)
    events: Annotated[list[DesktopEvent], Field(min_length=1, max_length=24)]


def validate_desktop_receipt(staged: Path, receipt_path: Path) -> DesktopReceipt:
    """Match the returned receipt to the host's original staged files."""
    plan_bytes = _read_artifact(staged / "plan.json", 64 * 1024)
    runner = _read_artifact(staged / "invoke_guest_desktop.ps1", 64 * 1024)
    plan = DesktopPlan.model_validate_json(plan_bytes)
    receipt = DesktopReceipt.model_validate_json(_read_artifact(receipt_path, 64 * 1024))
    if (
        receipt.plan_sha256 != hashlib.sha256(plan_bytes).hexdigest()
        or receipt.runner_sha256 != hashlib.sha256(runner).hexdigest()
        or receipt.executable_sha256 != plan.executable_sha256
        or receipt.window_automation_id != plan.window_automation_id
    ):
        raise ValueError("The desktop receipt does not match the staged workflow and target.")
    expected = [(step.operation, step.automation_id) for step in plan.steps]
    observed = [(event.operation, event.automation_id) for event in receipt.events]
    if observed != expected:
        raise ValueError("The desktop receipt does not contain the full ordered workflow.")
    return receipt
