"""The model-to-agent action contract."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, JsonValue, StringConstraints, ValidationError

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Argument = Annotated[str, StringConstraints(min_length=1, max_length=2048, pattern=r"^[^\x00]+$")]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tool: ShortText
    arguments: dict[str, JsonValue]


class Action(ToolCall):
    reason: ShortText
    expected_result: ShortText


def validation_details(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, issue['loc'])) or 'response'}: {issue['msg']}"
        for issue in error.errors(include_input=False, include_url=False, include_context=False)
    )[:2000]
