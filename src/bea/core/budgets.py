"""Run limits and the usage persisted in a task checkpoint."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer


class RunLimits(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    elapsed_seconds: Annotated[float, Field(gt=0, le=7200)] | None = None
    model_tokens: Annotated[int, Field(ge=1)] | None = None
    tool_executions: Annotated[int, Field(ge=1)] | None = None
    retries: Annotated[int, Field(ge=0)] | None = None
    unproductive_steps: Annotated[int, Field(ge=1)] | None = None
    verification_attempts: Annotated[int, Field(ge=1)] | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.verification_attempts is None:
            data.pop("verification_attempts", None)
        return data


class RunUsage(BaseModel):
    prompt_tokens: int = 0
    generated_tokens: int = 0
    tool_executions: int = 0
    unproductive_steps: int = 0

    @property
    def model_tokens(self) -> int:
        return self.prompt_tokens + self.generated_tokens
