"""Append-only labeling. Example text is never rewritten."""

from __future__ import annotations

from pathlib import Path

from s1local.data.dataset import dumps_model, load_annotations, load_examples, load_manifest
from s1local.data.records import AnnotationEvent, Example, superseded_targets


class WorkflowError(ValueError):
    """Raised when a correction would destroy history or the original input."""


def add_example(path: Path, example: Example) -> None:
    manifest_path = path.parent / "manifest.json"
    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        if manifest.origin != example.origin:
            raise WorkflowError(
                f"{example.origin} examples cannot enter a {manifest.origin} dataset"
            )
    if path.exists():
        current = load_examples(path)
        for prior in current:
            if prior.example_id == example.example_id:
                if prior.model_dump() != example.model_dump():
                    raise WorkflowError(
                        f"example {example.example_id} already exists and the input differs"
                    )
                raise WorkflowError(f"duplicate example id {example.example_id}")
    _append(path, example)


def add_annotation(path: Path, event: AnnotationEvent, examples_path: Path) -> None:
    known = {example.example_id for example in load_examples(examples_path)}
    if event.example_id not in known:
        raise WorkflowError(f"example {event.example_id} is not in the input file")
    existing = load_annotations(path) if path.exists() else []
    ids = {item.event_id for item in existing}
    if event.event_id in ids:
        raise WorkflowError(f"duplicate event id {event.event_id}")
    missing = [target for target in superseded_targets(event) if target not in ids]
    if missing:
        raise WorkflowError(f"supersedes unknown event {missing[0]}")
    _append(path, event)


def _append(path: Path, model: Example | AnnotationEvent) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(dumps_model(model) + "\n")
