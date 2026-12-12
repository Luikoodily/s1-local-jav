"""Load JSON schemas. One id maps to one loaded version."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from s1local.schemas.models import DecisionSchema


class DuplicateSchemaError(ValueError):
    """Raised when two loaded documents share an id."""


class SchemaRegistry:
    def __init__(self) -> None:
        self._schemas: dict[str, DecisionSchema] = {}

    def __len__(self) -> int:
        return len(self._schemas)

    def register(self, schema: DecisionSchema) -> None:
        if schema.id in self._schemas:
            raise DuplicateSchemaError(f"schema id {schema.id!r} is already loaded")
        self._schemas[schema.id] = schema

    def get(self, schema_id: str) -> DecisionSchema:
        try:
            return self._schemas[schema_id]
        except KeyError as exc:
            raise KeyError(f"schema id {schema_id!r} is not loaded") from exc

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._schemas))

    def load_file(self, path: Path) -> DecisionSchema:
        schema = _read_schema(path)
        self.register(schema)
        return schema

    def load_dir(self, directory: Path) -> None:
        paths = sorted(Path(directory).glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"no JSON schemas in {directory}")
        loaded = [_read_schema(path) for path in paths]
        ids = [schema.id for schema in loaded]
        if len(ids) != len(set(ids)):
            raise DuplicateSchemaError("duplicate schema id in directory")
        for schema in loaded:
            self.register(schema)


def _read_schema(path: Path) -> DecisionSchema:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    try:
        return DecisionSchema.model_validate(payload)
    except ValidationError:
        raise
