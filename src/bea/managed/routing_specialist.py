"""Load an approved local classifier as an experimental proposal capability."""

import hashlib
import re
from collections import Counter
from math import exp, sqrt
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from bea.managed.intelligence import (
    Capability,
    CapabilityDescriptor,
    CapabilityRegistry,
    Invocation,
    Product,
)
from bea.models.registry import Sha256
from bea.tools.specialists import SpecialistDescriptor

RouteLabel = Literal["exact", "allocation", "evidence", "recovery", "direct", "clarify"]
LABELS: tuple[RouteLabel, ...] = (
    "exact",
    "allocation",
    "evidence",
    "recovery",
    "direct",
    "clarify",
)
OBJECTIVE = "propose_specialist_route"
TOKENS = re.compile(r"(?u)\b\w\w+\b")


class RoutingRequest(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, Field(min_length=1, max_length=640)]


class RoutingProposal(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    label: RouteLabel
    confidence: Annotated[float, Field(ge=0, le=1)]


class RoutingWeights(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    algorithm: Literal["logistic", "neural"]
    dataset_version: str
    training_source_sha256: Sha256
    authorization_sha256: Sha256
    classes: tuple[RouteLabel, ...]
    features: tuple[str, ...]
    idf: tuple[FiniteFloat, ...]
    weights: tuple[tuple[tuple[FiniteFloat, ...], ...], ...]
    biases: tuple[tuple[FiniteFloat, ...], ...]
    train_count: int
    training_ids: tuple[str, ...]
    promotion: Literal["experimental"]

    @model_validator(mode="after")
    def check_shapes(self) -> Self:
        if (
            len(self.features) != len(self.idf)
            or len(set(self.features)) != len(self.features)
            or not self.features
            or any(not 1 <= scale <= 20 for scale in self.idf)
            or set(self.classes) != set(LABELS)
            or len(self.classes) != len(LABELS)
            or self.train_count != len(set(self.training_ids))
        ):
            raise ValueError("Invalid feature, class or training identity manifest.")
        dimensions = (
            (len(self.features), len(self.classes))
            if self.algorithm == "logistic"
            else (len(self.features), 16, len(self.classes))
        )
        shapes = tuple(zip(dimensions, dimensions[1:], strict=False))
        if len(self.weights) != len(shapes) or len(self.biases) != len(shapes):
            raise ValueError("Unexpected layer count.")
        for (inputs, outputs), matrix, bias in zip(shapes, self.weights, self.biases, strict=True):
            if (
                len(matrix) != inputs
                or len(bias) != outputs
                or any(len(x) != outputs for x in matrix)
            ):
                raise ValueError("Incompatible classifier dimensions.")
        return self


def install_routing_candidate(registry: CapabilityRegistry, artifact: Path, sha256: str) -> str:
    with artifact.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Routing artifact differs from the reviewed bytes.")
    model = RoutingWeights.model_validate_json(raw)
    features = {word: index for index, word in enumerate(model.features)}
    artifact_id = f"p5-{model.algorithm}-{sha256[:12]}"

    async def predict(request: RoutingRequest, _: Invocation) -> Product[RoutingProposal]:
        words = TOKENS.findall(request.text.lower())
        terms = Counter(words)
        terms.update(f"{first} {second}" for first, second in zip(words, words[1:], strict=False))
        counts = {
            index: count * model.idf[index]
            for term, count in terms.items()
            if (index := features.get(term)) is not None
        }
        norm = sqrt(sum(weight**2 for weight in counts.values())) or 1
        values = {index: value / norm for index, value in counts.items()}
        for layer, (matrix, bias) in enumerate(zip(model.weights, model.biases, strict=True)):
            scores = [
                offset + sum(values[index] * matrix[index][out] for index in values)
                for out, offset in enumerate(bias)
            ]
            if layer < len(model.weights) - 1:
                values = {index: max(0, score) for index, score in enumerate(scores)}
        best = max(range(len(scores)), key=scores.__getitem__)
        confidence = 1 / sum(exp(score - scores[best]) for score in scores)
        return Product(
            RoutingProposal(label=model.classes[best], confidence=confidence), revision=sha256
        )

    registry.register(
        Capability(
            CapabilityDescriptor(
                specialist=SpecialistDescriptor(
                    artifact_id, "routing", "external-objective-oracle"
                ),
                kind="neural_network" if model.algorithm == "neural" else "symbolic",
                objectives=(OBJECTIVE,),
                provenance=sha256,
                status="experimental",
                limitations=(
                    "Produces a proposal only. Scope and completion checks are external.",
                ),
            ),
            RoutingRequest,
            RoutingProposal,
            predict,
        )
    )
    return artifact_id
