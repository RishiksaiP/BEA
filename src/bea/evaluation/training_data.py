"""Admission and segregation for P5's reviewed synthetic objective corpus."""

import hashlib
import json
import re
from difflib import SequenceMatcher
from itertools import combinations
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from bea.models.registry import Sha256

Split = Literal["train", "development", "validation", "sealed_evaluation", "production_regression"]
Route = Literal["exact", "allocation", "decline"]
TrainingPurpose = Literal[
    "objective-routing-weights", "adapter-mechanics-weights", "source-grounded-adapter-weights"
]


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


class SyntheticExample(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: Annotated[str, Field(min_length=1, max_length=80)]
    split: Split
    family: Annotated[str, Field(min_length=1, max_length=80)]
    text: Annotated[str, Field(min_length=1, max_length=640)]

    @property
    def sha256(self) -> str:
        return digest(self.model_dump(mode="json"))


class ObjectiveExample(SyntheticExample, frozen=True):
    expression: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    width: Annotated[int, Field(gt=0, le=10**30)] | None = None
    answer: tuple[int, int] | None
    math_allowed: bool = True

    @model_validator(mode="after")
    def check_shape(self) -> Self:
        if (self.expression is None) != (self.answer is None):
            raise ValueError("Executable examples need both a canonical expression and an oracle.")
        if self.expression is None and self.width is not None:
            raise ValueError("Declines cannot carry executable arguments.")
        if self.expression is not None and not self.math_allowed:
            raise ValueError("A forbidden invocation cannot be a verified target.")
        return self

    @property
    def route(self) -> Route:
        if self.answer is None:
            return "decline"
        return "allocation" if self.width is not None else "exact"


class Dataset(BaseModel, frozen=True):
    """One reviewed source per corpus, with cross-corpus segregation checks."""

    model_config = ConfigDict(extra="forbid")

    version: str
    source_sha256: Sha256
    license: str
    examples: tuple[ObjectiveExample, ...]

    @classmethod
    def load(cls, raw: bytes, *, version: str, license: str) -> Self:
        return cls(
            version=version,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            license=license,
            examples=TypeAdapter(tuple[ObjectiveExample, ...]).validate_json(raw),
        )


class TrainingCorpus[Example: SyntheticExample](Protocol):
    @property
    def version(self) -> str: ...

    @property
    def source_sha256(self) -> str: ...

    @property
    def examples(self) -> tuple[Example, ...]: ...


def check_segregation(corpora: tuple[TrainingCorpus[SyntheticExample], ...]) -> None:
    """Reject repeated records and related source or task groups across splits."""
    identities: set[str] = set()
    sources: dict[str, str] = {}
    families: dict[str, Split] = {}
    normalized: list[tuple[tuple[str, ...], tuple[str, ...], SyntheticExample]] = []
    for corpus in corpora:
        if corpus.source_sha256 in sources:
            raise ValueError("Repeated dataset source.")
        sources[corpus.source_sha256] = corpus.version
        splits = {row.split for row in corpus.examples}
        if "train" in splits and len(splits) != 1:
            raise ValueError("Training requires a separate source from all evaluation data.")
        for row in corpus.examples:
            if row.id in identities:
                raise ValueError(f"Duplicate example ID {row.id}.")
            identities.add(row.id)
            if families.setdefault(row.family, row.split) != row.split:
                raise ValueError(f"Family {row.family} crosses partitions.")
            words = tuple(re.findall(r"[^\W_]+", row.text.casefold()))
            masked = tuple("#" if word.isdecimal() else word for word in words)
            normalized.append((words, masked, row))
    for (left, left_masked, row), (right, right_masked, other) in combinations(normalized, 2):
        if left == right:
            raise ValueError(f"Duplicate objective text in {row.id} and {other.id}.")
        # Ignore numerical substitutions within otherwise nearly identical wording.
        if (
            row.split != other.split
            and SequenceMatcher(None, left_masked, right_masked, autojunk=False).ratio() >= 0.9
        ):
            raise ValueError(f"Near duplicate across partitions in {row.id} and {other.id}.")


class TrainingGrant(BaseModel, frozen=True):
    """An operator-reviewed allowlist supplied outside model execution."""

    model_config = ConfigDict(extra="forbid")

    authorization_reference: Annotated[str, Field(min_length=1)]
    dataset_version: str
    source_sha256: Sha256
    purpose: TrainingPurpose
    examples: dict[str, Sha256]


class VerifiedObjective(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    example_sha256: Sha256
    evidence_sha256: Sha256


def training_rows[Example: SyntheticExample](
    corpus: TrainingCorpus[Example],
    *,
    against: tuple[TrainingCorpus[SyntheticExample], ...],
    grant: TrainingGrant | None,
    verified: dict[str, VerifiedObjective],
    purpose: TrainingPurpose = "objective-routing-weights",
) -> tuple[Example, ...]:
    """Admit only exact samples from a separate, reviewed training source.

    Grants and replay receipts come from the trusted controller. This function
    does not authenticate an operator or promote verification claims in inputs.
    """
    check_segregation((corpus, *against))
    if grant is None:
        return ()
    if grant.purpose != purpose:
        raise ValueError("Training grant does not match the requested purpose.")
    if (grant.dataset_version, grant.source_sha256) != (corpus.version, corpus.source_sha256):
        raise ValueError("Training grant does not match the dataset version and source.")
    rows = {row.id: row for row in corpus.examples}
    admitted = []
    for identity, approved_digest in sorted(grant.examples.items()):
        row = rows.get(identity)
        if row is None or row.split != "train" or row.sha256 != approved_digest:
            raise ValueError(f"Training grant references an ineligible example {identity}.")
        receipt = verified.get(identity)
        if receipt is None or receipt.example_sha256 != approved_digest:
            raise ValueError(f"Training example {identity} lacks a matching verification receipt.")
        admitted.append(row)
    return tuple(admitted)
