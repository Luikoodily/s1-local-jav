"""Real-ticket intake. Does not invent labels or connect to a mailbox."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from s1local.data.dataset import (
    active_events,
    file_sha256,
    load_annotations,
    load_examples,
    load_manifest,
)
from s1local.data.records import AnnotationEvent, DatasetManifest, Example
from s1local.data.redact import redact_required
from s1local.data.workflow import WorkflowError, add_annotation, add_example

REAL_VERSION = "0.1.0"
TASKS = ("support.route", "support.is_refund", "support.urgency")
SCHEMA_VERSIONS = {task: "1.0.0" for task in TASKS}
UnlabeledReason = Literal["ambiguous", "missing_information", "out_of_scope"]


def init_real_dataset(directory: Path, *, created_at: str) -> DatasetManifest:
    """Create an empty real dataset. Refuses to wipe an existing manifest."""

    root = Path(directory)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        current = load_manifest(manifest_path)
        if current.origin != "real":
            raise WorkflowError("refusing to treat a non-real dataset as real")
        return current
    root.mkdir(parents=True, exist_ok=True)
    (root / "examples.jsonl").write_text("", encoding="utf-8")
    (root / "annotations.jsonl").write_text("", encoding="utf-8")
    manifest = DatasetManifest(
        dataset_version=REAL_VERSION,
        origin="real",
        eligible_for_reported_score=False,
        eligible_for_training=False,
        schema_versions=SCHEMA_VERSIONS,
        example_count=0,
        annotation_count=0,
        examples_sha256=file_sha256(root / "examples.jsonl"),
        annotations_sha256=file_sha256(root / "annotations.jsonl"),
        created_at=created_at,
    )
    _write_manifest(root, manifest)
    return manifest


def import_conversation(
    directory: Path,
    *,
    source_group: str,
    input_text: str,
    created_at: str,
    context: dict[str, Any] | None = None,
) -> list[Example]:
    """Store one redacted conversation as three unlabeled task rows.

    `source_group` is supplied by the operator. It is not inferred from a mailbox.
    No annotation is written.
    """

    root = Path(directory)
    manifest = _real_manifest(root)
    cleaned_context = None if context is None else _redact_context(context)
    cleaned = redact_required(input_text)
    existing = load_examples(root / "examples.jsonl") if (root / "examples.jsonl").exists() else []
    if any(row.source_group == source_group for row in existing):
        raise WorkflowError(f"source_group {source_group} is already imported")
    created: list[Example] = []
    for task_id in TASKS:
        example = Example(
            example_id=f"{source_group}-{task_id.split('.')[-1]}",
            task_id=task_id,
            schema_version=SCHEMA_VERSIONS[task_id],
            dataset_version=manifest.dataset_version,
            origin="real",
            input_text=cleaned,
            context=cleaned_context,
            source_group=source_group,
            created_at=created_at,
        )
        add_example(root / "examples.jsonl", example)
        created.append(example)
    _refresh(root, manifest)
    return created


def reject_synthetic_example(directory: Path, example: Example) -> None:
    """Synthetic rows stay out of a real directory."""

    _real_manifest(Path(directory))
    if example.origin != "real":
        raise WorkflowError("synthetic examples cannot enter the real dataset")


def propose_label(
    directory: Path,
    *,
    example_id: str,
    event_id: str,
    label: str,
    annotator_id: str,
    annotated_at: str,
    annotation_source: str = "human",
    explanation: str | None = None,
) -> AnnotationEvent:
    if annotation_source not in {"human", "model"}:
        raise WorkflowError("a proposal source must be human or model")
    event = AnnotationEvent(
        event_id=event_id,
        example_id=example_id,
        label=label,
        annotation_status="proposed",
        annotation_source=annotation_source,  # type: ignore[arg-type]
        annotator_id=annotator_id,
        reviewer_id=None,
        annotated_at=annotated_at,
        explanation=explanation,
        requires_human_review=True,
    )
    _append_event(directory, event)
    return event


def mark_unlabeled(
    directory: Path,
    *,
    example_id: str,
    event_id: str,
    annotator_id: str,
    annotated_at: str,
    reason: UnlabeledReason,
    explanation: str,
    supersedes: str | list[str] | None = None,
) -> AnnotationEvent:
    event = AnnotationEvent(
        event_id=event_id,
        example_id=example_id,
        label=None,
        annotation_status="needs_human_confirmation",
        annotation_source="human",
        annotator_id=annotator_id,
        reviewer_id=None,
        annotated_at=annotated_at,
        explanation=explanation,
        ambiguous=reason == "ambiguous",
        missing_information=reason == "missing_information",
        out_of_scope=reason == "out_of_scope",
        requires_human_review=True,
        supersedes=supersedes,
    )
    _append_event(directory, event)
    return event


def confirm_label(
    directory: Path,
    *,
    example_id: str,
    event_id: str,
    label: str,
    reviewer_id: str,
    annotated_at: str,
    explanation: str,
) -> AnnotationEvent:
    """Human reviewer closes every active event. A model event cannot confirm."""

    root = Path(directory)
    events = load_annotations(root / "annotations.jsonl")
    mine = [event for event in events if event.example_id == example_id]
    active = active_events(mine)
    if any(event.annotation_status == "confirmed" for event in active):
        raise WorkflowError(f"{example_id} already has a confirmation")
    targets = [event.event_id for event in active]
    event = AnnotationEvent(
        event_id=event_id,
        example_id=example_id,
        label=label,
        annotation_status="confirmed",
        annotation_source="human",
        annotator_id=reviewer_id,
        reviewer_id=reviewer_id,
        annotated_at=annotated_at,
        explanation=explanation,
        requires_human_review=False,
        supersedes=_one_or_many(targets),
    )
    _append_event(root, event)
    return event


def leave_unresolved(
    directory: Path,
    *,
    example_id: str,
    event_id: str,
    reviewer_id: str,
    annotated_at: str,
    reason: UnlabeledReason,
    explanation: str,
) -> AnnotationEvent:
    """Reviewer refuses a class. Prior events stay in the log and become inactive."""

    root = Path(directory)
    events = load_annotations(root / "annotations.jsonl")
    active = active_events(event for event in events if event.example_id == example_id)
    return mark_unlabeled(
        root,
        example_id=example_id,
        event_id=event_id,
        annotator_id=reviewer_id,
        annotated_at=annotated_at,
        reason=reason,
        explanation=explanation,
        supersedes=_one_or_many([event.event_id for event in active]),
    )


def active_labels(directory: Path, example_id: str) -> list[str | None]:
    events = load_annotations(Path(directory) / "annotations.jsonl")
    return [event.label for event in active_events(event for event in events if event.example_id == example_id)]


def _append_event(directory: Path, event: AnnotationEvent) -> None:
    root = Path(directory)
    manifest = _real_manifest(root)
    add_annotation(root / "annotations.jsonl", event, root / "examples.jsonl")
    _refresh(root, manifest)


def _real_manifest(root: Path) -> DatasetManifest:
    path = root / "manifest.json"
    if not path.exists():
        raise WorkflowError(f"real dataset manifest is missing at {path}")
    manifest = load_manifest(path)
    if manifest.origin != "real":
        raise WorkflowError("synthetic datasets cannot accept real intake")
    return manifest


def _refresh(root: Path, manifest: DatasetManifest) -> None:
    examples = load_examples(root / "examples.jsonl")
    events = load_annotations(root / "annotations.jsonl") if (root / "annotations.jsonl").stat().st_size else []
    if any(row.origin != "real" for row in examples):
        raise WorkflowError("synthetic examples cannot enter the real dataset")
    updated = manifest.model_copy(
        update={
            "example_count": len(examples),
            "annotation_count": len(events),
            "examples_sha256": file_sha256(root / "examples.jsonl"),
            "annotations_sha256": file_sha256(root / "annotations.jsonl"),
            "eligible_for_reported_score": False,
            "eligible_for_training": False,
        }
    )
    _write_manifest(root, updated)


def _write_manifest(root: Path, manifest: DatasetManifest) -> None:
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _redact_context(context: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for key, value in context.items():
        if isinstance(value, str):
            redacted[key] = redact_required(value)
        else:
            raise WorkflowError("context values must be strings so they can be redacted")
    return redacted


def _one_or_many(targets: list[str]) -> str | list[str] | None:
    if not targets:
        return None
    if len(targets) == 1:
        return targets[0]
    return targets
