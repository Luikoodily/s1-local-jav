"""Typed schema objects. human_review is never an option key."""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OPTION_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
SCHEMA_ID = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
SCHEMA_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
FORBIDDEN_OPTION_KEYS = frozenset({"human_review"})


class TaskType(str, Enum):
    choice = "choice"
    noul = "noul"
    score = "score"


class Option(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    text: str

    @field_validator("key")
    @classmethod
    def key_is_legal(cls, value: str) -> str:
        if value in FORBIDDEN_OPTION_KEYS or OPTION_KEY.fullmatch(value) is None:
            raise ValueError(
                f"option key {value!r} is not allowed; "
                "pattern is ^[a-z][a-z0-9_]{0,63}$ and human_review is reserved"
            )
        return value

    @field_validator("text")
    @classmethod
    def text_is_present(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("option text must be non-empty")
        return value


class Thresholds(BaseModel):
    """Probability cutoff and optional cost rule. Not a statistical guarantee."""

    model_config = ConfigDict(extra="forbid")

    default_min_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    max_selective_error: float | None = Field(default=None, gt=0.0, le=1.0)
    review_cost: float | None = Field(default=None, ge=0.0)
    action_costs: dict[str, float] | None = None

    @field_validator("action_costs")
    @classmethod
    def costs_are_non_negative(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("action_costs must be omitted or non-empty")
        for key, cost in value.items():
            if key in FORBIDDEN_OPTION_KEYS or OPTION_KEY.fullmatch(key) is None:
                raise ValueError(f"action cost key {key!r} is not an option key")
            if cost < 0:
                raise ValueError(f"action cost for {key!r} must be >= 0")
        return value


class DecisionSchema(BaseModel):
    """One typed question. Abstention is a policy on top of this, not an option."""

    model_config = ConfigDict(extra="forbid")

    id: str
    version: str
    task_type: TaskType
    head: Literal["fixed_label", "cross_encoder"]
    instructions: str
    options: list[Option]
    thresholds: Thresholds = Field(default_factory=Thresholds)
    numeric_range: tuple[float, float] | None = None

    @field_validator("id")
    @classmethod
    def id_is_legal(cls, value: str) -> str:
        if SCHEMA_ID.fullmatch(value) is None or len(value) > 64:
            raise ValueError(f"schema id {value!r} is not a dotted lowercase id")
        return value

    @field_validator("version")
    @classmethod
    def version_is_semver(cls, value: str) -> str:
        if SCHEMA_VERSION.fullmatch(value) is None:
            raise ValueError(f"schema version {value!r} must be MAJOR.MINOR.PATCH")
        return value

    @field_validator("instructions")
    @classmethod
    def instructions_are_present(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("instructions must be non-empty")
        return value

    @model_validator(mode="after")
    def options_match_task(self) -> DecisionSchema:
        keys = [option.key for option in self.options]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate option keys")
        count = len(keys)
        if self.task_type is TaskType.choice:
            if not 2 <= count <= 16:
                raise ValueError("choice schemas need 2 to 16 options")
            if self.numeric_range is not None:
                raise ValueError("choice schemas must set numeric_range to null")
        elif self.task_type is TaskType.noul:
            if keys != ["no", "yes"]:
                raise ValueError("noul options must be exactly no then yes")
            if self.numeric_range is not None:
                raise ValueError("noul schemas must set numeric_range to null")
        elif self.task_type is TaskType.score:
            if not 2 <= count <= 8:
                raise ValueError("score schemas need 2 to 8 levels")
            if self.numeric_range is None:
                raise ValueError("score schemas require numeric_range")
            low, high = self.numeric_range
            if not low < high:
                raise ValueError("numeric_range low must be < high")
        else:
            raise ValueError(f"unsupported task_type {self.task_type!r}")
        if self.thresholds.action_costs is not None:
            cost_keys = set(self.thresholds.action_costs)
            if cost_keys != set(keys):
                raise ValueError("action_costs keys must match option keys exactly")
        return self

    @property
    def option_keys(self) -> tuple[str, ...]:
        return tuple(option.key for option in self.options)
