"""Cancellable requests to an operator-owned, single-model llama-server."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from bea.core.config import ModelConfig
from bea.core.state import AgentState
from bea.core.testgen import adaptive_test_budget
from bea.models.base import InferenceTiming, ModelError
from bea.models.qwen import QwenModel
from bea.models.registry import ModelProvenance

LIMIT = 1_000_000


def _grammar_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Let llama.cpp generate escaped JSON strings; Pydantic still rejects NUL."""

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            # The schema-to-grammar converter replaces the JSON string rule with this
            # regex, whose character class also accepts unescaped quotes and newlines.
            return {
                key: convert(item)
                for key, item in value.items()
                if not (key == "pattern" and item == r"^[^\x00]+$")
            }
        return value

    return {key: convert(value) for key, value in schema.items()}


def _headers(config: ModelConfig) -> dict[str, str]:
    token = os.environ.get(config.api_key_env)
    return {"Authorization": f"Bearer {token}"} if token else {}


def attest_llama(config: ModelConfig) -> ModelProvenance:
    entry = config.registered_model()
    if config.model_file is None:
        raise ModelError("Configure model.model_file to the pinned local GGUF.")
    path = config.model_file.resolve(strict=True)
    if not path.is_file():
        raise ModelError("The pinned GGUF path is not a file.")
    try:
        with httpx.Client(
            base_url=ModelConfig.local_endpoint(config.endpoint),
            headers=_headers(config),
            trust_env=False,
            timeout=5,
        ) as client:
            client.get("/health").raise_for_status()
            listing = client.get("/v1/models").raise_for_status().json()["data"]
            props = client.get("/props").raise_for_status().json()
        if len(listing) != 1 or listing[0]["id"] != entry.model_id:
            raise ModelError("llama-server must serve one allowlisted model under its registry ID.")
        if Path(props["model_path"]).resolve(strict=True) != path or props["total_slots"] != 1:
            raise ModelError("llama-server model path or single-slot configuration differs.")
        metadata = listing[0]["meta"]
        if metadata["n_params"] != entry.parameter_count:
            raise ModelError("llama-server parameter count differs from the pinned model.")
        if (
            metadata["ftype"] != "Q4_K - Medium"
            or entry.inference_artifact.quantization != "Q4_K_M"
        ):
            raise ModelError("llama-server quantization differs from the pinned model.")
        settings = props["default_generation_settings"]
        if settings["params"]["lora"] != []:
            raise ModelError("llama-server reports an active adapter.")
        template = props["chat_template"]
        if (
            not isinstance(template, str)
            or "<|im_start|>" not in template
            or "<|im_end|>" not in template
        ):
            raise ModelError("The required Qwen ChatML template is missing.")
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 != entry.inference_artifact.sha256:
            raise ModelError("The live llama-server file differs from the pinned GGUF hash.")
        return ModelProvenance(
            model_id=entry.model_id,
            role=entry.role,
            source_repo=entry.source_repo,
            revision=entry.revision,
            abliterated=entry.abliterated,
            inference_artifact=entry.inference_artifact,
            runtime="llama-server",
            context_length=min(int(settings["n_ctx"]), int(metadata["n_ctx"])),
            chat_template_sha256=hashlib.sha256(template.encode()).hexdigest(),
        )
    except (httpx.HTTPError, OSError, ValueError, TypeError, IndexError, KeyError) as error:
        raise ModelError(
            "Could not attest the localhost llama-server model and configuration."
        ) from error


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class Choice(BaseModel):
    text: str
    finish_reason: str | None = None


class NativeTiming(BaseModel):
    prompt_ms: float | None = None
    prompt_n: int | None = None
    predicted_ms: float | None = None


class Completion(BaseModel):
    model: str
    usage: Usage
    choices: list[Choice]
    timings: NativeTiming | None = None


async def _post(client: httpx.AsyncClient, path: str, payload: dict[str, Any]) -> bytes:
    for attempt in range(2):
        async with client.stream("POST", path, json=payload) as response:
            if attempt == 0 and response.status_code in (502, 503, 504):
                await asyncio.sleep(0.25)
                continue
            response.raise_for_status()
            content = bytearray()
            async for chunk in response.aiter_bytes():
                if len(content) + len(chunk) > LIMIT:
                    raise ModelError("llama-server response exceeded the transport limit.")
                content.extend(chunk)
            return bytes(content)
    raise AssertionError("Bounded request loop did not return.")


class LlamaModel(QwenModel):
    async def generate_action(self, state: AgentState) -> str:
        self.last_timing = None
        system, context, schema = self.render(state)
        prompt = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{context}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        try:
            async with (
                asyncio.timeout(self.config.timeout_seconds),
                httpx.AsyncClient(
                    base_url=ModelConfig.local_endpoint(self.config.endpoint),
                    headers=_headers(self.config),
                    trust_env=False,
                    timeout=None,
                ) as client,
            ):
                started = perf_counter()
                tokens = json.loads(
                    await _post(
                        client,
                        "/tokenize",
                        {
                            "content": prompt,
                            "add_special": True,
                            "parse_special": True,
                        },
                    )
                )["tokens"]
                tokenize_ms = (perf_counter() - started) * 1000
                if not isinstance(tokens, list):
                    raise ModelError("llama-server returned an invalid token count.")
                available = self.provenance.context_length - len(tokens) - 32
                if available < 64:
                    raise ModelError("The task context exceeds the local model budget.")
                max_tokens = min(available, self.config.max_new_tokens)
                policy = self.reasoning
                contract = state.task.public_contract
                if (
                    policy
                    and (
                        policy.test_generation == "adaptive"
                        or (policy.test_generation == "repair" and state.test_draft is not None)
                    )
                    and contract
                    and contract.kind == "python_test"
                ):
                    characters = len(state.task.description) + sum(
                        len(source.text) for source in state.observed_sources.values()
                    )
                    max_tokens = min(
                        max_tokens,
                        adaptive_test_budget(characters, retry=state.test_draft is not None),
                    )
                if (
                    self.reasoning is not None
                    and self.reasoning.artifact_output_tokens is not None
                    and state.task.public_contract is not None
                    and state.task.public_contract.kind == "python_test"
                ):
                    max_tokens = min(max_tokens, self.reasoning.artifact_output_tokens)
                data = await _post(
                    client,
                    "/v1/completions",
                    {
                        "model": self.provenance.model_id,
                        "prompt": prompt,
                        "json_schema": _grammar_schema(schema),
                        "temperature": self.config.temperature,
                        "max_tokens": max_tokens,
                        "seed": self.config.seed,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                        "stream": False,
                        "timings_per_token": True,
                    },
                )
            result = Completion.model_validate_json(data)
            if result.model != self.provenance.model_id or len(result.choices) != 1:
                raise ModelError("llama-server returned an unexpected model or completion count.")
            self.input_tokens += result.usage.prompt_tokens
            self.output_tokens += result.usage.completion_tokens
            timing = result.timings
            self.last_timing = InferenceTiming(
                context_bytes=len(context.encode()),
                prompt_tokens=result.usage.prompt_tokens,
                generated_tokens=result.usage.completion_tokens,
                tokenize_ms=tokenize_ms,
                prefill_ms=timing.prompt_ms if timing else None,
                prefill_tokens=timing.prompt_n if timing else None,
                decode_ms=timing.predicted_ms if timing else None,
                finish_reason=result.choices[0].finish_reason,
                output_token_limit=max_tokens,
                recovery_feedback=self.recovery_feedback,
                recovery_feedback_ms=self.recovery_feedback_ms,
            )
            return result.choices[0].text
        except (httpx.HTTPError, TimeoutError, ValidationError, ValueError, KeyError) as error:
            raise ModelError("llama-server inference failed or returned invalid data.") from error
