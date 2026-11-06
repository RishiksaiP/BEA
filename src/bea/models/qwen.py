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
from bea.core.contracts import RetryLimit
from bea.core.decision import Decision, NextAction
from bea.core.state import AgentState
from bea.core.world import FailureType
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
        facts["completion"] = {
            "artifact": state.task.verify_artifact,
            "written": state.task.verify_artifact in state.artifacts,
            "verified": bool(verification and verification.passed),
        }
    if state.artifact_status:
        facts["completion"] = state.artifact_status.model_dump(exclude={"evidence"})
    if state.task.public_contract:
        contract = state.task.public_contract
        if contract.kind == "python_test":
            facts["public_contract"] = {
                "entry": "def check(implementation):",
                "allowed_imports": contract.allowed_imports,
                "test": "Use built-in assertions against the supplied callable. Return None.",
            }
        facts["attempt_budget"] = state.counts().model_dump()
    if file_evidence and file_evidence.path and file_evidence.path.casefold().endswith(".json"):
        if file_evidence.path in state.original_json_keys:
            facts["preserve_json_keys"] = state.original_json_keys[file_evidence.path]
        limit = RetryLimit.declared(state.task.description)
        if limit:
            facts["configuration_attempt_limit"] = limit.model_dump()
            facts["attempt_budget"] = state.counts().model_dump()
    if state.failed_reads and (
        state.task.verify_artifact is not None
        or (
            file_evidence and file_evidence.path and file_evidence.path.casefold().endswith(".json")
        )
    ):
        facts["unavailable_files"] = state.failed_reads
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
    available: list[Tool[Any]],
    decision: type[BaseModel],
    *,
    hypotheses: bool = True,
    json_writes: bool = True,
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
        tool_defs = argument_schema.pop("$defs", {})
        if tool.name == "files" and not json_writes and "WriteJson" in tool_defs:
            for name in ("WriteJson", "JsonField"):
                tool_defs.pop(name)
            argument_schema["oneOf"] = [
                item for item in argument_schema["oneOf"] if item["$ref"] != "#/$defs/WriteJson"
            ]
            argument_schema["discriminator"]["mapping"].pop("write_json")
        definitions.update(tool_defs)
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


def _artifact_schema(
    schema: dict[str, Any], choices: tuple[str, ...], paths: tuple[str, ...]
) -> dict[str, Any]:
    variant = next(
        (
            branch
            for branch in schema.get("oneOf", [schema])
            if branch["properties"]["tool"]["enum"] == ["files"]
        ),
        None,
    )
    if variant is None or any(choice not in schema.get("$defs", {}) for choice in choices):
        return schema
    scoped = deepcopy({**variant, "$defs": schema["$defs"]})
    arguments = scoped["properties"]["arguments"]
    arguments["oneOf"] = [{"$ref": f"#/$defs/{choice}"} for choice in choices]
    arguments.pop("discriminator", None)
    if "reason" in scoped["properties"]:
        scoped["properties"]["reason"]["maxLength"] = 160
    for name in choices:
        scoped["$defs"][name]["properties"]["path"] = {"type": "string", "enum": list(paths)}
    return scoped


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
        self.schema = _tool_schema(available, Decision, json_writes=False)
        self.action_schema = _tool_schema(
            available, NextAction, hypotheses=reasoning is None or reasoning.hypotheses
        )
        self.general_schema = _tool_schema(
            available,
            NextAction,
            hypotheses=reasoning is None or reasoning.hypotheses,
            json_writes=False,
        )
        catalog: dict[str, str] = {tool.name: tool.description for tool in available}
        general_catalog = catalog.copy()
        if "files" in general_catalog:
            general_catalog["files"] = (
                "List a directory, read or write a UTF-8 file, or search one file."
            )
        self.available_tools = tuple(catalog)
        scope = backend.scope
        self.writable_paths = scope.writable_paths
        self.protected_paths = scope.protected_paths
        catalog_lines = (
            f"Exact shell argv allowlist {json.dumps(scope.allowed_commands)}",
            f"Approved Python scripts {json.dumps(scope.allowed_scripts)}",
            f"Paths protected against file writes {json.dumps(scope.protected_paths)}",
            *(
                (f"Exact writable paths {json.dumps(scope.writable_paths)}",)
                if scope.writable_paths is not None
                else ()
            ),
        )

        def system_prompt(prompt: str, schema: dict[str, Any], descriptions: dict[str, str]) -> str:
            return "\n".join(
                (
                    prompt,
                    f"Available tools {json.dumps(descriptions)}",
                    *catalog_lines,
                    f"Action schema {json.dumps(schema, separators=(',', ':'))}",
                )
            )

        prompt_root = files("bea").joinpath("prompts")
        agent_prompt = prompt_root.joinpath("agent_system.txt").read_text(encoding="utf-8")
        general_prompt = prompt_root.joinpath("action_system.txt").read_text(encoding="utf-8")
        artifact_prompt = prompt_root.joinpath("artifact_system.txt").read_text(encoding="utf-8")
        json_tool = " For a flat JSON object, use write_json with typed key and value fields."
        action_prompt = general_prompt + "\n" + artifact_prompt.format(json_tool=json_tool)
        text_prompt = general_prompt + "\n" + artifact_prompt.format(json_tool="")
        self.system_prompt = system_prompt(agent_prompt, self.schema, general_catalog)
        self.action_prompt = system_prompt(action_prompt, self.action_schema, catalog)
        self.general_prompt = system_prompt(general_prompt, self.general_schema, general_catalog)
        self.text_artifact_prompt = system_prompt(text_prompt, self.general_schema, general_catalog)
        self.prompt_sha256 = hashlib.sha256(
            "\n".join(
                (
                    self.system_prompt,
                    self.action_prompt,
                    self.general_prompt,
                    self.text_artifact_prompt,
                )
            ).encode()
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
        artifact = state.task.verify_artifact
        last_file = state.file_evidence
        destination = artifact or (last_file.path if last_file else None)
        json_mode = destination is not None and destination.casefold().endswith(".json")
        schema = (
            (self.action_schema if json_mode else self.general_schema)
            if active
            else self._format_for(state)
        )
        if active:
            view["available_tools"] = {
                "names": self.available_tools,
                "ranked_next": [s.operation for s in state.action_scores[:3]],
            }
        latest = state.failure_history[-1] if state.failure_history else None
        contract = state.task.public_contract
        if (
            compact
            and artifact is not None
            and self.writable_paths == (artifact,)
            and "files" in self.available_tools
            and (
                (contract is not None and bool(state.observations))
                or (
                    latest is not None
                    and latest.step == state.step_number - 1
                    and latest.category == FailureType.REPEATED_ACTION
                    and state.attempted_actions
                    and state.attempted_actions[-1].arguments.get("operation")
                    in ("read", "list", "search")
                )
            )
        ):
            needed = contract.sources if contract else self.protected_paths
            seen = (
                state.observed_sources
                if contract and contract.kind == "report"
                else state.recent_files
            )
            missing = tuple(
                path for path in needed if path not in seen and path not in state.failed_reads
            )
            if missing:
                view["next_requirement"] = {"inspect_remaining_inputs": missing}
                schema = _artifact_schema(schema, ("ReadFile",), missing)
            elif state.recent_files:
                view["next_requirement"] = {"produce_or_correct_artifact": artifact}
                options = ("WriteJson", "WriteFile") if json_mode else ("WriteFile",)
                schema = _artifact_schema(schema, options, (artifact,))
        context = json.dumps(view, ensure_ascii=False, separators=(",", ":") if compact else None)
        for path in self.workspace_paths:
            context = context.replace(json.dumps(path, ensure_ascii=False)[1:-1], ".")
        context = context.replace("<", r"\u003c")
        system = self.system_prompt
        if active:
            system = self.general_prompt
            if json_mode:
                system = self.action_prompt
            elif artifact is not None:
                system = self.text_artifact_prompt
        system = system.replace("<", r"\u003c")
        self.context_bytes += len(context.encode("utf-8"))
        self.decisions += 1
        return system, context, schema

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
