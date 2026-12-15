"""Opt-in, scoped subtask delegation for read-oriented desktop Chat."""

import json
from collections.abc import Collection
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

from bea.core.actions import ToolCall
from bea.core.config import ModelConfig
from bea.core.decision import NextAction
from bea.models.base import ModelError
from bea.models.llama import _headers, _post, template_options
from bea.models.registry import ModelProvenance
from bea.tools.specialists import TRANSPORTS, Subtask


class SpecialistProfiles(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    read_sources: ModelConfig | None = None
    synthesize_evidence: ModelConfig | None = None

    @model_validator(mode="after")
    def check_bindings(self) -> Self:
        profiles = [profile for task in TRANSPORTS if (profile := self.profile(task))]
        if len({profile.endpoint for profile in profiles}) != len(profiles):
            raise ValueError("Use a dedicated loopback runtime for each resident specialist.")
        for task, (expected, _) in TRANSPORTS.items():
            profile = self.profile(task)
            if profile is not None and (
                profile.provider != "llama" or profile.registered_model().model_id != expected
            ):
                raise ValueError(f"{task} requires the pinned {expected} checkpoint.")
        return self

    def profile(self, task: Subtask) -> ModelConfig | None:
        return self.read_sources if task == "read_sources" else self.synthesize_evidence


def select_subtask(
    *,
    can_read: bool,
    evidence_sources: int,
    incomplete_coverage: bool,
    actions_left: int,
    available: Collection[Subtask],
    attempted: Collection[Subtask],
) -> Subtask | None:
    """Reserve two actions for the controller to recover and verify."""
    if actions_left < 3:
        return None
    if can_read and "read_sources" in available and "read_sources" not in attempted:
        return "read_sources"
    if (
        evidence_sources > 0
        and (evidence_sources > 1 or incomplete_coverage)
        and "synthesize_evidence" in available
        and "synthesize_evidence" not in attempted
    ):
        return "synthesize_evidence"
    return None


async def native_report(
    config: ModelConfig,
    provenance: ModelProvenance,
    instructions: str,
    context: str,
    parameters: dict[str, Any],
) -> tuple[str, int, int]:
    """Only request a report proposal. The regular controller still validates it."""
    async with httpx.AsyncClient(
        base_url=ModelConfig.local_endpoint(config.endpoint),
        headers=_headers(config),
        timeout=min(config.timeout_seconds, 15),
        trust_env=False,
    ) as client:
        content = await _post(
            client,
            "/v1/chat/completions",
            {
                "model": provenance.model_id,
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": context},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "report",
                            "description": "Submit the final evidenced answer for review.",
                            "parameters": parameters,
                        },
                    }
                ],
                "parallel_tool_calls": False,
                "tool_choice": "required",
                "chat_template_kwargs": template_options(provenance.inference_artifact),
                "seed": config.seed,
                "temperature": config.temperature,
                "max_tokens": min(config.max_new_tokens, 768),
            },
        )
    try:
        payload = json.loads(content)
        if payload["model"] != provenance.model_id:
            raise ValueError("The native response came from a different checkpoint.")
        calls = payload["choices"][0]["message"]["tool_calls"]
        if len(calls) != 1 or calls[0]["type"] != "function":
            raise ValueError("Expected one native report proposal.")
        function = calls[0]["function"]
        call = ToolCall(tool=function["name"], arguments=json.loads(function["arguments"]))
        if call.tool != "report":
            raise ValueError("The specialist attempted an out-of-subtask action.")
        usage = payload["usage"]
        tokens, generated = usage["prompt_tokens"], usage["completion_tokens"]
        if type(tokens) is not int or type(generated) is not int:
            raise ValueError("The native response had invalid token accounting.")
        return (
            NextAction(
                tool=call.tool, arguments=call.arguments, reason="Propose a grounded answer"
            ).model_dump_json(),
            tokens,
            generated,
        )
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ModelError("The specialist did not provide a valid native report.") from error
