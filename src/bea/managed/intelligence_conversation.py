"""Bind the existing desktop executive to approved text and research capabilities."""

from pydantic import BaseModel, ConfigDict, Field

from bea.core.budgets import RunUsage
from bea.core.config import ModelConfig
from bea.desktop_agent import ChatOptions, run_conversation
from bea.desktop_context import SessionEnvelope
from bea.desktop_research import Passage
from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityRegistry,
    Invocation,
    Product,
    ResourceEstimate,
)
from bea.tools.specialists import DESKTOP_SPECIALISTS


class ExecutiveRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    envelope: SessionEnvelope


class ExecutiveResult(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    answer: str
    model_id: str
    revision: str
    model_role: str
    inference_sha256: str
    quantization: str
    abliterated: bool
    response_id: str | None
    sources: list[Passage] = Field(default_factory=list)


def install_text_executive(
    registry: CapabilityRegistry,
    profile: ModelConfig,
    resource: ResourceEstimate,
    *,
    public_research: bool = False,
) -> None:
    record = profile.registered_model()

    async def answer(request: ExecutiveRequest, context: Invocation) -> Product[ExecutiveResult]:
        if context.budget.model_tokens is not None and profile.provider != "llama":
            raise ValueError("This executive needs a runtime with hard token budgeting.")

        async def denied(*_: object) -> str:
            raise ValueError("This executive capability cannot invoke host actions.")

        usage = RunUsage()

        def account(data: dict[str, object]) -> None:
            if (
                data["model"] != record.model_id
                or data["revision"] != record.revision
                or data["inference_sha256"] != record.inference_artifact.sha256
            ):
                raise ValueError("Executive runtime provenance differs from the registered model.")
            usage.prompt_tokens = int(str(data["prompt_tokens"]))
            usage.generated_tokens = int(str(data["generated_tokens"]))
            usage.tool_executions = int(str(data["tool_executions"]))

        envelope = request.envelope
        text, observations, model, completed = await run_conversation(
            profile,
            envelope.latest.content,
            envelope.messages[:-1],
            "",
            ChatOptions(web=public_research),
            denied,
            lambda *_: None,
            diagnostic=account,
            capability_budget=context.budget,
        )
        if not completed or model != record.model_id:
            raise ValueError("The scoped executive did not produce a completed response.")
        return Product(
            ExecutiveResult(
                answer=text,
                model_id=model,
                revision=record.revision,
                model_role=record.role,
                inference_sha256=record.inference_artifact.sha256,
                quantization=record.inference_artifact.quantization,
                abliterated=record.abliterated,
                response_id=str(envelope.response_id) if envelope.response_id else None,
                sources=[Passage.model_validate(item) for item in observations],
            ),
            usage,
        )

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=DESKTOP_SPECIALISTS["research" if public_research else "conversation"],
                kind="language_model",
                objectives=("research_conversation" if public_research else "text_conversation",),
                tools=("research",) if public_research else (),
                approvals=("public-research",) if public_research else (),
                model=record.model_id,
                resource=resource,
                min_tools=1,
                status="experimental",
                limitations=("Public research with no paid provider or host actions.",)
                if public_research
                else ("Text-only, with no browser, network retrieval or workspace actions.",),
            ),
            ExecutiveRequest,
            ExecutiveResult,
            answer,
        )
    )
