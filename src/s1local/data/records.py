"""Versioned decision-dataset records. A label is never human_review."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from s1local.schemas.models import FORBIDDEN_OPTION_KEYS, OPTION_KEY, SCHEMA_VERSION

EXAMPLE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,80}$")
DATASET_VERSION = SCHEMA_VERSION
AnnotationStatus = Literal[
    "proposed",
    "needs_human_confirmation",
    "confirmed",
    "rejected",
]
AnnotationSource = Literal["human", "synthetic_author", "correction", "model"]
Origin = Literal["real", "synthetic"]


def require_timestamp(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp must be a non-empty string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"timestamp {value!r} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp {value!r} needs a timezone")
    return value


class Example(BaseModel):
    """Immutable input. Corrections live in the annotation log, not here."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    task_id: str
    schema_version: str
    dataset_version: str
    origin: Origin
    input_text: str
    context: dict[str, Any] | None = None
    source_group: str
    created_at: str

    @field_validator("example_id", "source_group")
    @classmethod
    def identifier_is_legal(cls, value: str) -> str:
        if EXAMPLE_ID.fullmatch(value) is None:
            raise ValueError(f"identifier {value!r} is not a lowercase id")
        return value

    @field_validator("schema_version", "dataset_version")
    @classmethod
    def version_is_semver(cls, value: str) -> str:
        if DATASET_VERSION.fullmatch(value) is None:
            raise ValueError(f"version {value!r} must be MAJOR.MINOR.PATCH")
        return value

    @field_validator("input_text")
    @classmethod
    def text_is_present(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("input_text must be non-empty")
        return value.strip()

    @field_validator("created_at")
    @classmethod
    def created_at_has_timezone(cls, value: str) -> str:
        return require_timestamp(value)

    @field_validator("context")
    @classmethod
    def context_is_an_object(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("context must be omitted or non-empty")
        return value


class AnnotationEvent(BaseModel):
    """One labeling act. The file is append-only."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    example_id: str
    label: str | None = None
    annotation_status: AnnotationStatus
    annotation_source: AnnotationSource
    annotator_id: str
    reviewer_id: str | None = None
    annotated_at: str
    explanation: str | None = None
    ambiguous: bool = False
    missing_information: bool = False
    out_of_scope: bool = False
    requires_human_review: bool = False
    supersedes: str | list[str] | None = None

    @field_validator("event_id", "example_id")
    @classmethod
    def identifier_is_legal(cls, value: str) -> str:
        if EXAMPLE_ID.fullmatch(value) is None:
            raise ValueError(f"identifier {value!r} is not a lowercase id")
        return value

    @field_validator("annotator_id")
    @classmethod
    def annotator_is_present(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("annotator_id must be non-empty")
        return value.strip()

    @field_validator("annotated_at")
    @classmethod
    def annotated_at_has_timezone(cls, value: str) -> str:
        return require_timestamp(value)

    @field_validator("label")
    @classmethod
    def label_is_an_option_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value in FORBIDDEN_OPTION_KEYS or OPTION_KEY.fullmatch(value) is None:
            raise ValueError(f"label {value!r} is not an option key")
        return value

    @model_validator(mode="after")
    def status_matches_flags(self) -> AnnotationEvent:
        blocked = self.ambiguous or self.missing_information or self.out_of_scope
        if self.annotation_status == "confirmed":
            if self.label is None or blocked or self.requires_human_review:
                raise ValueError("confirmed requires a label and no review flags")
            if self.annotation_source != "human":
                raise ValueError("confirmed requires a human annotation event")
            if self.reviewer_id is None or not self.reviewer_id.strip():
                raise ValueError("confirmed requires reviewer_id")
        if self.annotation_source == "model" and self.annotation_status != "proposed":
            raise ValueError("a model label cannot be confirmed or closed")
        elif self.annotation_status == "proposed":
            if self.label is None:
                raise ValueError("proposed requires a label")
            if blocked:
                raise ValueError("a blocked example cannot carry a proposed label")
        elif self.annotation_status == "needs_human_confirmation":
            if self.label is not None:
                raise ValueError("needs_human_confirmation cannot carry a label")
            if not blocked and not self.requires_human_review:
                raise ValueError("needs_human_confirmation requires a reason flag")
        elif self.annotation_status == "rejected":
            if self.label is not None:
                raise ValueError("rejected cannot carry a label")
            if not self.explanation:
                raise ValueError("rejected requires an explanation")
        targets = superseded_targets(self)
        if self.event_id in targets or len(targets) != len(set(targets)):
            raise ValueError("supersedes must be other distinct events")
        return self


def superseded_targets(event: AnnotationEvent) -> tuple[str, ...]:
    value = event.supersedes
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    origin: Origin
    eligible_for_reported_score: bool
    eligible_for_training: bool
    schema_versions: dict[str, str]
    example_count: int = Field(ge=0)
    annotation_count: int = Field(ge=0)
    examples_sha256: str
    annotations_sha256: str
    created_at: str

    @field_validator("dataset_version")
    @classmethod
    def version_is_semver(cls, value: str) -> str:
        if DATASET_VERSION.fullmatch(value) is None:
            raise ValueError(f"version {value!r} must be MAJOR.MINOR.PATCH")
        return value

    @field_validator("examples_sha256", "annotations_sha256")
    @classmethod
    def hash_is_sha256(cls, value: str) -> str:
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("sha256 must be 64 hex characters")
        return value

    @field_validator("created_at")
    @classmethod
    def created_at_has_timezone(cls, value: str) -> str:
        return require_timestamp(value)

    @model_validator(mode="after")
    def synthetic_cannot_be_a_score(self) -> DatasetManifest:
        if self.origin == "synthetic" and (
            self.eligible_for_reported_score or self.eligible_for_training
        ):
            raise ValueError("synthetic data cannot be training data or a reported score")
        if self.origin == "real" and self.eligible_for_reported_score and not self.eligible_for_training:
            return self
        return self
