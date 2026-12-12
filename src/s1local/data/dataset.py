"""Load a versioned dataset and report quality. Does not train."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from s1local.data.records import AnnotationEvent, DatasetManifest, Example, superseded_targets
from s1local.data.redact import find_sensitive
from s1local.data.serialize import SerializationError, serialize_state
from s1local.data.splits import assign_splits, find_split_leaks
from s1local.data.validate import InvalidLabelError, validate_label
from s1local.schemas.registry import SchemaRegistry

CONFIRMED_FLOOR_PER_CLASS = 50


class DatasetError(ValueError):
    """Raised when a dataset file cannot be read."""


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: str
    example_id: str | None = None
    detail: str


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    structurally_valid: bool
    ready_for_training: bool
    ready_for_real_collection: bool
    eligible_for_reported_score: bool
    origin: str | None
    dataset_version: str | None
    example_count: int
    annotation_count: int
    confirmed_count: int
    proposed_label_counts: dict[str, dict[str, int]]
    confirmed_label_counts: dict[str, dict[str, int]]
    split_counts: dict[str, int]
    issues: list[Issue]

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dumps_model(model: BaseModel) -> str:
    payload = model.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise DatasetError(f"missing file {path}") from exc
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path} line {line_number} is not JSON") from exc
        if not isinstance(payload, dict):
            raise DatasetError(f"{path} line {line_number} must be an object")
        rows.append(payload)
    return rows


def write_jsonl(path: Path, models: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(dumps_model(model) + "\n" for model in models)
    path.write_text(body, encoding="utf-8", newline="\n")


def load_examples(path: Path) -> list[Example]:
    try:
        return [Example.model_validate(row) for row in read_jsonl(path)]
    except ValidationError as exc:
        raise DatasetError(str(exc)) from exc


def load_annotations(path: Path) -> list[AnnotationEvent]:
    try:
        return [AnnotationEvent.model_validate(row) for row in read_jsonl(path)]
    except ValidationError as exc:
        raise DatasetError(str(exc)) from exc


def load_manifest(path: Path) -> DatasetManifest:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise DatasetError(f"manifest {path} is unreadable") from exc
    try:
        return DatasetManifest.model_validate(payload)
    except ValidationError as exc:
        raise DatasetError(str(exc)) from exc


def active_events(events: list[AnnotationEvent]) -> list[AnnotationEvent]:
    superseded = {target for event in events for target in superseded_targets(event)}
    return [event for event in events if event.event_id not in superseded]


def assess(
    examples: list[Example],
    events: list[AnnotationEvent],
    manifest: DatasetManifest,
    registry: SchemaRegistry,
    *,
    examples_sha256: str | None = None,
    annotations_sha256: str | None = None,
) -> QualityReport:
    issues: list[Issue] = []
    _check_manifest_hashes(manifest, examples_sha256, annotations_sha256, issues)
    _check_identity(examples, events, manifest, registry, issues)
    events_by_example = _events_by_example(examples, events, issues)
    proposed, confirmed = _check_annotations(examples, events_by_example, registry, issues)
    assignments = assign_splits(examples, events_by_example)
    for leak in find_split_leaks(examples, assignments):
        issues.append(Issue(code="split_leakage", severity="blocking", detail=leak))
    _check_sufficiency(confirmed, registry, issues)
    split_counts: dict[str, int] = defaultdict(int)
    for assignment in assignments:
        split_counts[assignment.split] += 1
    blocking = any(issue.severity == "blocking" for issue in issues)
    confirmed_total = sum(sum(counts.values()) for counts in confirmed.values())
    ready = (
        not blocking
        and manifest.origin == "real"
        and manifest.eligible_for_training
        and confirmed_total > 0
        and not any(issue.code == "insufficient_examples" for issue in issues)
        and not any(issue.code == "annotation_disagreement" for issue in issues)
        and "test" in split_counts
    )
    return QualityReport(
        structurally_valid=not blocking,
        ready_for_training=ready,
        ready_for_real_collection=not blocking,
        eligible_for_reported_score=manifest.eligible_for_reported_score and not blocking,
        origin=manifest.origin,
        dataset_version=manifest.dataset_version,
        example_count=len(examples),
        annotation_count=len(events),
        confirmed_count=confirmed_total,
        proposed_label_counts=proposed,
        confirmed_label_counts=confirmed,
        split_counts=dict(split_counts),
        issues=issues,
    )


def assess_directory(directory: Path, registry: SchemaRegistry) -> QualityReport:
    root = Path(directory)
    examples_path = root / "examples.jsonl"
    annotations_path = root / "annotations.jsonl"
    manifest_path = root / "manifest.json"
    examples = load_examples(examples_path)
    events = load_annotations(annotations_path)
    manifest = load_manifest(manifest_path)
    return assess(
        examples,
        events,
        manifest,
        registry,
        examples_sha256=file_sha256(examples_path),
        annotations_sha256=file_sha256(annotations_path),
    )


def state_key(example: Example) -> str:
    context = "" if example.context is None else serialize_state(example.context)
    return example.task_id + "\n" + _fold(example.input_text) + "\n" + context


def _check_manifest_hashes(
    manifest: DatasetManifest,
    examples_sha256: str | None,
    annotations_sha256: str | None,
    issues: list[Issue],
) -> None:
    if examples_sha256 is not None and examples_sha256 != manifest.examples_sha256:
        issues.append(
            Issue(code="hash_mismatch", severity="blocking", detail="examples.jsonl hash")
        )
    if annotations_sha256 is not None and annotations_sha256 != manifest.annotations_sha256:
        issues.append(
            Issue(
                code="hash_mismatch",
                severity="blocking",
                detail="annotations.jsonl hash",
            )
        )


def _check_identity(
    examples: list[Example],
    events: list[AnnotationEvent],
    manifest: DatasetManifest,
    registry: SchemaRegistry,
    issues: list[Issue],
) -> None:
    if len(examples) != manifest.example_count or len(events) != manifest.annotation_count:
        issues.append(
            Issue(code="version_mismatch", severity="blocking", detail="manifest counts")
        )
    seen: set[str] = set()
    states: dict[str, str] = {}
    for example in examples:
        if example.example_id in seen:
            issues.append(
                Issue(
                    code="duplicate_example_id",
                    severity="blocking",
                    example_id=example.example_id,
                    detail="example id repeated",
                )
            )
        seen.add(example.example_id)
        if example.origin != manifest.origin:
            issues.append(
                Issue(
                    code="mixed_origin",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=example.origin,
                )
            )
        if example.dataset_version != manifest.dataset_version:
            issues.append(
                Issue(
                    code="version_mismatch",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=example.dataset_version,
                )
            )
        try:
            schema = registry.get(example.task_id)
        except KeyError:
            issues.append(
                Issue(
                    code="unknown_task",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=example.task_id,
                )
            )
            schema = None
        if schema is not None and example.schema_version != schema.version:
            issues.append(
                Issue(
                    code="schema_version_mismatch",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=example.schema_version,
                )
            )
        if example.schema_version != manifest.schema_versions.get(example.task_id):
            issues.append(
                Issue(
                    code="schema_version_mismatch",
                    severity="blocking",
                    example_id=example.example_id,
                    detail="manifest schema version",
                )
            )
        residual = find_sensitive(example.input_text)
        if example.context is not None:
            try:
                residual.update(find_sensitive(serialize_state(example.context)))
            except SerializationError as exc:
                issues.append(
                    Issue(
                        code="missing_field",
                        severity="blocking",
                        example_id=example.example_id,
                        detail=str(exc),
                    )
                )
        if residual:
            issues.append(
                Issue(
                    code="unredacted_sensitive",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=",".join(sorted(residual)),
                )
            )
        try:
            key = state_key(example)
        except SerializationError as exc:
            issues.append(
                Issue(
                    code="missing_field",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=str(exc),
                )
            )
            continue
        prior = states.get(key)
        if prior is not None:
            issues.append(
                Issue(
                    code="duplicate_state",
                    severity="blocking",
                    example_id=example.example_id,
                    detail=f"same state as {prior}",
                )
            )
        else:
            states[key] = example.example_id


def _events_by_example(
    examples: list[Example],
    events: list[AnnotationEvent],
    issues: list[Issue],
) -> dict[str, list[AnnotationEvent]]:
    known = {example.example_id for example in examples}
    by_id = {event.event_id: event for event in events}
    if len(by_id) != len(events):
        issues.append(Issue(code="duplicate_example_id", severity="blocking", detail="event id"))
    grouped: dict[str, list[AnnotationEvent]] = defaultdict(list)
    for event in events:
        if event.example_id not in known:
            issues.append(
                Issue(
                    code="missing_field",
                    severity="blocking",
                    example_id=event.example_id,
                    detail="annotation has no example",
                )
            )
        unknown = [target for target in superseded_targets(event) if target not in by_id]
        if unknown:
            issues.append(
                Issue(
                    code="superseded_unknown",
                    severity="blocking",
                    example_id=event.example_id,
                    detail=",".join(unknown),
                )
            )
        grouped[event.example_id].append(event)
    return grouped


def _check_annotations(
    examples: list[Example],
    events_by_example: dict[str, list[AnnotationEvent]],
    registry: SchemaRegistry,
    issues: list[Issue],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    proposed: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    confirmed: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for example in examples:
        try:
            schema = registry.get(example.task_id)
        except KeyError:
            continue
        active = active_events(events_by_example.get(example.example_id, []))
        if not active:
            issues.append(
                Issue(
                    code="unreviewed",
                    severity="review",
                    example_id=example.example_id,
                    detail="no annotation",
                )
            )
            continue
        labels = {event.label for event in active}
        if len(active) > 1 and (len(labels) > 1 or any(event.label is None for event in active)):
            issues.append(
                Issue(
                    code="annotation_disagreement",
                    severity="review",
                    example_id=example.example_id,
                    detail=",".join(sorted(label or "null" for label in labels)),
                )
            )
        for event in active:
            if event.label is not None:
                try:
                    validate_label(event.label, schema)
                except InvalidLabelError as exc:
                    issues.append(
                        Issue(
                            code="invalid_label",
                            severity="blocking",
                            example_id=example.example_id,
                            detail=str(exc),
                        )
                    )
            if example.origin == "synthetic" and event.annotation_status == "confirmed":
                issues.append(
                    Issue(
                        code="synthetic_confirmed",
                        severity="blocking",
                        example_id=example.example_id,
                        detail=event.event_id,
                    )
                )
            if event.annotation_status == "proposed" and event.label is not None:
                proposed[example.task_id][event.label] += 1
            if event.annotation_status == "confirmed" and event.label is not None:
                confirmed[example.task_id][event.label] += 1
            if event.requires_human_review or event.ambiguous or event.missing_information:
                issues.append(
                    Issue(
                        code="unresolved_review",
                        severity="review",
                        example_id=example.example_id,
                        detail=event.annotation_status,
                    )
                )
    return (
        {task: dict(counts) for task, counts in proposed.items()},
        {task: dict(counts) for task, counts in confirmed.items()},
    )


def _check_sufficiency(
    confirmed: dict[str, dict[str, int]],
    registry: SchemaRegistry,
    issues: list[Issue],
) -> None:
    for task in registry.ids():
        schema = registry.get(task)
        counts = confirmed.get(task, {})
        smallest = min((counts.get(key, 0) for key in schema.option_keys), default=0)
        if smallest < CONFIRMED_FLOOR_PER_CLASS:
            issues.append(
                Issue(
                    code="insufficient_examples",
                    severity="review",
                    detail=(
                        f"{task} confirmed floor {CONFIRMED_FLOOR_PER_CLASS}, "
                        f"smallest class {smallest}"
                    ),
                )
            )


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())
