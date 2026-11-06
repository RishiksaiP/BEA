"""Qwen inference over Ollama's local structured-output API."""

import asyncio
import hashlib
import json
import re
from copy import deepcopy
from http.client import HTTPConnection, HTTPException
from importlib.resources import files
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ValidationError

from bea.core.config import ModelConfig, ReasoningConfig
from bea.core.decision import Decision, NextAction
from bea.core.state import AgentState
from bea.execution.base import ExecutionBackend
from bea.models.base import ModelBackend, ModelError
from bea.models.registry import ModelProvenance
from bea.tools.base import Tool
from bea.tools.registry import ToolRegistry

CONTEXT_LENGTH = 8192
MODEL_LAYER = re.compile(r"^FROM .*[/\\]sha256-([a-f0-9]{64})\r?$", re.MULTILINE)
ADAPTER_LAYER = re.compile(r"^ADAPTER\s", re.MULTILINE)


class OllamaResponse(BaseModel):
    response: str
    prompt_eval_count: int = 0
    eval_count: int = 0


class OllamaTag(BaseModel):
    name: str
    digest: str


class OllamaTags(BaseModel):
    models: list[OllamaTag]


class OllamaDetails(BaseModel):
    format: str
    quantization_level: str


class OllamaShow(BaseModel):
    modelfile: str
    details: OllamaDetails


def _request(
    config: ModelConfig,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float | None = None,
) -> bytes:
    origin = urlsplit(config.endpoint)
    assert origin.hostname is not None
    connection = HTTPConnection(
        origin.hostname, origin.port, timeout=timeout or config.timeout_seconds
    )
    try:
        connection.request(
            "GET" if payload is None else "POST",
            path,
            body=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            details = response.read(500).decode("utf-8", errors="replace")
            raise ModelError(f"Ollama HTTP {response.status}: {details}")
        data = response.read(1_000_001)
        if len(data) > 1_000_000:
            raise ModelError("Ollama response exceeded the transport size limit.")
        return data
    except (OSError, HTTPException) as error:
        raise ModelError(f"Ollama at {config.endpoint}: {error}") from error
    finally:
        connection.close()


def installed_models(config: ModelConfig) -> dict[str, str]:
    try:
        tags = OllamaTags.model_validate_json(_request(config, "/api/tags", timeout=3))
    except ValidationError as error:
        raise ModelError("Ollama returned an invalid model listing.") from error
    return {model.name: model.digest for model in tags.models}


def attest_model(config: ModelConfig) -> ModelProvenance:
    record = config.registered_model()
    artifact = record.inference_artifact
    tag = artifact.ollama_tag
    digest = installed_models(config).get(tag)
    if digest is None:
        raise ModelError(f"Install the pinned model {record.model_id} in Ollama as {tag}.")
    try:
        show = OllamaShow.model_validate_json(
            _request(config, "/api/show", {"model": tag}, timeout=10)
        )
        hashes = MODEL_LAYER.findall(show.modelfile)
        if (
            hashes != [artifact.sha256]
            or ADAPTER_LAYER.search(show.modelfile)
            or show.details.format != "gguf"
            or show.details.quantization_level != artifact.quantization
        ):
            raise ModelError(
                f"Ollama tag {tag} does not match the pinned GGUF for {record.model_id}."
            )
        return ModelProvenance(
            model_id=record.model_id,
            role=record.role,
            source_repo=record.source_repo,
            revision=record.revision,
            abliterated=record.abliterated,
            inference_artifact=artifact,
            ollama_manifest_sha256=digest,
            context_length=CONTEXT_LENGTH,
        )
    except ValidationError as error:
        raise ModelError("Ollama returned invalid model provenance.") from error


def _context(state: AgentState) -> dict[str, Any]:
    verification = state.verification
    active = state.active_hypothesis
    hypotheses = sorted(
        state.hypotheses,
        key=lambda idea: (idea.id == active, idea.updated_step),
        reverse=True,
    )[:6]
    facts = sorted(
        state.known_facts,
        key=lambda fact: (fact.status == "verified", fact.source_step),
        reverse=True,
    )[:4]
    return {
        "task": state.task.description,
        "goal": state.current_goal,
        "step": state.step_number,
        "remaining_steps": max(0, state.step_limit - max(1, state.step_number) + 1),
        "verifier_runs_after": state.task.verify_after or "each dispatched action",
        "failures": state.failures,
        "active_hypothesis": active,
        "hypotheses": [
            {
                "id": idea.id,
                "description": idea.description[:220],
                "status": idea.status,
                "confidence": idea.confidence,
                "attempts": idea.attempts,
                "last_contradiction": (
                    idea.contradicting_evidence[-1].model_dump()
                    if idea.contradicting_evidence
                    else None
                ),
                "last_support": (
                    idea.supporting_evidence[-1].model_dump() if idea.supporting_evidence else None
                ),
            }
            for idea in hypotheses
        ],
        "unknowns": [item.question for item in state.unknowns if item.resolved_step is None][:4],
        "recent_failures": [
            failure.model_dump(mode="json") for failure in state.failure_history[-3:]
        ],
        "progress": state.progress.model_dump(mode="json"),
        "recent_actions": [
            {
                "tool": action.tool,
                "arguments_json": json.dumps(
                    {key: value for key, value in action.arguments.items() if key != "text"},
                    ensure_ascii=False,
                )[:700],
            }
            for action in state.attempted_actions[-3:]
        ],
        "known_facts": [fact.model_dump(mode="json") for fact in facts],
        "artifacts": list(state.artifacts)[-10:],
        "verification": {
            "passed": verification.passed,
            "evidence": verification.evidence,
            "stdout": verification.observation.stdout[-800:],
            "stderr": verification.observation.stderr[:400],
        }
        if verification is not None
        else None,
        "recent_observations": [
            {
                "step": index,
                "success": observation.success,
                "stdout": observation.stdout[:1200],
                "stderr": observation.stderr[:500],
                "exit_code": observation.exit_code,
                "failure": observation.failure,
            }
            for index, observation in enumerate(
                state.observations[-4:],
                start=max(1, len(state.observations) - 3),
            )
        ],
    }


def _compact_context(state: AgentState) -> dict[str, Any]:
    hypotheses = sorted(
        (h for h in state.hypotheses if h.status not in ("rejected", "resolved")),
        key=lambda h: (h.id == state.active_hypothesis, h.status == "supported", h.confidence),
        reverse=True,
    )[:3]
    observation = state.latest_useful_observation
    file_evidence = state.file_evidence
    verification = state.verification
    failure = state.failure_history[-1] if state.failure_history else None
    facts: dict[str, Any] = {}
    if verification is not None:
        facts["verification"] = {
            "signal": verification.observation.signal,
            "result": verification.evidence[:600],
        }
    if file_evidence is not None and file_evidence != observation:
        facts["last_file"] = file_evidence.model_dump(exclude_none=True)
    if state.task.verify_artifact is not None:
        facts.pop("last_file", None)
        facts["files_already_observed"] = {
            path: item.model_dump(exclude={"path", "tool"})
            for path, item in state.recent_files.items()
            if observation is None or path != observation.path
        }
        facts["completion"] = f"Write the requested artifact to {state.task.verify_artifact}."
    return {
        "task": state.task.description,
        "goal": state.current_goal if state.current_goal != state.task.description else None,
        "important_facts": facts,
        "important_unknowns": [
            item.question
            for item in state.unknowns
            if item.resolved_step is None
            and item.id not in {h.id for h in state.hypotheses}
            and item.id != "task"
        ][:3],
        "hypotheses": [
            {
                "id": idea.id,
                "description": idea.description[:180],
                "status": idea.status,
                "evidence": idea.supporting_evidence[-1].excerpt
                if idea.supporting_evidence
                else None,
            }
            for idea in hypotheses
        ],
        "latest_useful_observation": observation.model_dump(exclude_none=True)
        if observation is not None
        else None,
        "latest_failure": {"category": failure.category, "detail": failure.detail[:240]}
        if failure is not None and failure.step == state.step_number - 1
        else None,
        "remaining_steps": state.step_limit - state.step_number + 1,
    }


def _tool_schema(
    available: list[Tool[Any]], decision: type[BaseModel], *, hypotheses: bool = True
) -> dict[str, Any]:
    schema = decision.model_json_schema()
    definitions: dict[str, Any] = schema.pop("$defs", {})
    order = (
        "candidates",
        "hypothesis_id",
        "goal",
        "reason",
        "expected_evidence",
        "tool",
        "arguments",
    )
    properties = {
        name: schema["properties"][name]
        for name in order
        if hypotheses or name not in ("candidates", "hypothesis_id")
    }
    if not hypotheses:
        definitions.clear()
    variants: list[dict[str, Any]] = []
    for tool in available:
        argument_schema = tool.arguments.json_schema()
        definitions.update(argument_schema.pop("$defs", {}))
        variants.append(
            {
                **schema,
                "properties": {
                    **properties,
                    "tool": {"type": "string", "enum": [tool.name]},
                    "arguments": argument_schema,
                },
            }
        )
    return {"$defs": definitions, **(variants[0] if len(variants) == 1 else {"oneOf": variants})}


class QwenModel(ModelBackend):
    provenance: ModelProvenance

    def __init__(
        self,
        config: ModelConfig,
        registry: ToolRegistry,
        backend: ExecutionBackend,
        *,
        provenance: ModelProvenance,
        reasoning: ReasoningConfig | None = None,
    ) -> None:
        self.config = config
        self.input_tokens = 0
        self.output_tokens = 0
        self.context_bytes = 0
        self.decisions = 0
        self.reasoning = reasoning
        root = backend.context.policy.workspace
        self.workspace_paths = (str(root), str(root).replace("\\", "\\\\"), root.as_posix())
        self.provenance = provenance
        if provenance.runtime == "llama-server":
            self.identity = (
                f"llama-server:{provenance.model_id}@{provenance.inference_artifact.sha256}"
            )
        else:
            tag = provenance.inference_artifact.ollama_tag
            self.identity = f"ollama:{tag}@{provenance.ollama_manifest_sha256}"
        available = registry.available(backend)
        if not available:
            raise ValueError("No tools are available in the configured execution scope.")
        self.schema = _tool_schema(available, Decision)
        self.action_schema = _tool_schema(
            available, NextAction, hypotheses=reasoning is None or reasoning.hypotheses
        )
        catalog = {tool.name: tool.description for tool in available}
        self.available_tools = tuple(catalog)
        scope = backend.scope
        catalog_lines = (
            f"Available tools {json.dumps(catalog)}",
            f"Exact shell argv allowlist {json.dumps(scope.allowed_commands)}",
            f"Approved Python scripts {json.dumps(scope.allowed_scripts)}",
            f"Paths protected against file writes {json.dumps(scope.protected_paths)}",
            *(
                (f"Exact writable paths {json.dumps(scope.writable_paths)}",)
                if scope.writable_paths is not None
                else ()
            ),
        )

        def system_prompt(name: str, schema: dict[str, Any]) -> str:
            prompt = files("bea").joinpath(f"prompts/{name}").read_text(encoding="utf-8")
            return "\n".join(
                (
                    prompt,
                    *catalog_lines,
                    f"Action schema {json.dumps(schema, separators=(',', ':'))}",
                )
            )

        self.system_prompt = system_prompt("agent_system.txt", self.schema)
        self.action_prompt = system_prompt("action_system.txt", self.action_schema)
        self.prompt_sha256 = hashlib.sha256(
            (self.system_prompt + "\n" + self.action_prompt).encode()
        ).hexdigest()

    def _format_for(self, state: AgentState) -> dict[str, Any]:
        if state.active_hypothesis is None or state.observations:
            return self.schema
        # A task can seed a working hypothesis. The model still chooses how to test it.
        schema = deepcopy(self.schema)
        for branch in schema.get("oneOf", [schema]):
            branch["properties"]["hypothesis_id"] = {
                "type": "string",
                "enum": [state.active_hypothesis],
            }
        return schema

    def render(self, state: AgentState) -> tuple[str, str, dict[str, Any]]:
        policy = self.reasoning
        active = (
            policy is not None and not policy.legacy and state.task.evaluation_strategy != "simple"
        )
        compact = active and policy is not None and policy.compressed_context
        view = _compact_context(state) if compact else _context(state)
        if active:
            view["available_tools"] = {
                "names": self.available_tools,
                "ranked_next": [s.operation for s in state.action_scores[:3]],
            }
        context = json.dumps(view, ensure_ascii=False, separators=(",", ":") if compact else None)
        for path in self.workspace_paths:
            context = context.replace(json.dumps(path, ensure_ascii=False)[1:-1], ".")
        context = context.replace("<", r"\u003c")
        system = (self.action_prompt if active else self.system_prompt).replace("<", r"\u003c")
        self.context_bytes += len(context.encode("utf-8"))
        self.decisions += 1
        return system, context, self.action_schema if active else self._format_for(state)

    async def generate_action(self, state: AgentState) -> str:
        # Raw generation uses Qwen3's non-thinking prefix and avoids the GGUF chat parser.
        system, context, schema = self.render(state)
        payload = {
            "model": self.provenance.inference_artifact.ollama_tag,
            "stream": False,
            "raw": True,
            "format": schema,
            "prompt": (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{context}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_new_tokens,
                "num_ctx": self.provenance.context_length,
                "seed": self.config.seed,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        }
        data = await asyncio.to_thread(_request, self.config, "/api/generate", payload)
        try:
            response = OllamaResponse.model_validate_json(data)
        except ValidationError as error:
            raise ModelError("Ollama returned an invalid generation response.") from error
        self.input_tokens += response.prompt_eval_count
        self.output_tokens += response.eval_count
        return response.response
