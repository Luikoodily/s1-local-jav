"""Operator steps around intake. Preview does not write."""

from __future__ import annotations

from pathlib import Path

from s1local.data.dataset import active_events, load_annotations, load_examples
from s1local.data.intake import (
    TASKS,
    confirm_label,
    import_conversation,
    mark_unlabeled,
    propose_label,
)
from s1local.data.records import EXAMPLE_ID
from s1local.data.redact import manual_review_items, redact
from s1local.data.validate import validate_label
from s1local.data.workflow import WorkflowError
from s1local.schemas.registry import SchemaRegistry


def preview_import(
    *,
    source_group: str,
    input_text: str,
    subject: str | None = None,
) -> dict:
    """Redact for display. Does not create a source_group or write a file."""

    if not isinstance(source_group, str) or EXAMPLE_ID.fullmatch(source_group) is None:
        raise WorkflowError("source_group is required and is not inferred")
    if not isinstance(input_text, str) or not input_text.strip():
        raise WorkflowError("message is required")
    cleaned, counts = redact(input_text.strip())
    context = None
    if subject is not None:
        if not isinstance(subject, str) or not subject.strip():
            raise WorkflowError("subject must be a non-empty string or omitted")
        subject_text, subject_counts = redact(subject.strip())
        for name, count in subject_counts.items():
            counts[name] = counts.get(name, 0) + count
        context = {"subject": subject_text}
    return {
        "source_group": source_group,
        "input_text": cleaned,
        "context": context,
        "auto_redactions": counts,
        "manual_review": list(manual_review_items()),
        "example_ids": [f"{source_group}-{task.split('.')[-1]}" for task in TASKS],
        "saved": False,
    }


def save_import(
    directory: Path,
    preview: dict,
    *,
    created_at: str,
    authorized: bool,
    confirm_save: bool,
) -> list[Example]:
    """Write only after the operator authorizes storage and accepts the redacted text."""

    if not authorized or not confirm_save:
        raise WorkflowError(
            "not saved: pass authorization and redaction confirmation before writing"
        )
    if preview.get("saved") is not False:
        raise WorkflowError("preview is not a fresh redaction")
    return import_conversation(
        directory,
        source_group=preview["source_group"],
        input_text=preview["input_text"],
        created_at=created_at,
        context=preview["context"],
    )


def list_unannotated(directory: Path) -> list[str]:
    root = Path(directory)
    events = load_annotations(root / "annotations.jsonl")
    seen = {event.example_id for event in events}
    return [example.example_id for example in load_examples(root / "examples.jsonl") if example.example_id not in seen]


def list_disagreements(directory: Path) -> list[dict]:
    root = Path(directory)
    grouped: dict[str, list] = {}
    for event in load_annotations(root / "annotations.jsonl"):
        grouped.setdefault(event.example_id, []).append(event)
    rows = []
    for example_id, events in grouped.items():
        active = active_events(events)
        labels = [event.label for event in active]
        if len(active) > 1 and (len(set(labels)) > 1 or any(label is None for label in labels)):
            rows.append({"example_id": example_id, "labels": labels})
    return rows


def annotation_history(directory: Path, example_id: str) -> list[dict]:
    """Event log only. The customer message is not included."""

    rows = []
    for event in load_annotations(Path(directory) / "annotations.jsonl"):
        if event.example_id != example_id:
            continue
        rows.append(
            {
                "event_id": event.event_id,
                "label": event.label,
                "annotation_status": event.annotation_status,
                "annotation_source": event.annotation_source,
                "annotator_id": event.annotator_id,
                "reviewer_id": event.reviewer_id,
                "annotated_at": event.annotated_at,
                "supersedes": event.supersedes,
                "ambiguous": event.ambiguous,
                "missing_information": event.missing_information,
                "out_of_scope": event.out_of_scope,
            }
        )
    return rows


def propose(
    directory: Path,
    registry: SchemaRegistry,
    *,
    example_id: str,
    event_id: str,
    label: str,
    annotator_id: str,
    annotated_at: str,
    annotation_source: str = "human",
    explanation: str | None = None,
):
    schema = _schema_for_example(directory, registry, example_id)
    validate_label(label, schema)
    if annotation_source == "model":
        explanation = explanation or "Model proposal. Not a confirmation."
    return propose_label(
        directory,
        example_id=example_id,
        event_id=event_id,
        label=label,
        annotator_id=annotator_id,
        annotated_at=annotated_at,
        annotation_source=annotation_source,
        explanation=explanation,
    )


def confirm(
    directory: Path,
    registry: SchemaRegistry,
    *,
    example_id: str,
    event_id: str,
    label: str,
    reviewer_id: str,
    annotated_at: str,
    explanation: str,
):
    schema = _schema_for_example(directory, registry, example_id)
    validate_label(label, schema)
    return confirm_label(
        directory,
        example_id=example_id,
        event_id=event_id,
        label=label,
        reviewer_id=reviewer_id,
        annotated_at=annotated_at,
        explanation=explanation,
    )


def _schema_for_example(directory: Path, registry: SchemaRegistry, example_id: str):
    for example in load_examples(Path(directory) / "examples.jsonl"):
        if example.example_id == example_id:
            return registry.get(example.task_id)
    raise WorkflowError(f"example {example_id} is not in this dataset")
