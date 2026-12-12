"""Synthetic pilot rows. None of these labels are ground truth."""

from __future__ import annotations

from pathlib import Path

from s1local.data.dataset import file_sha256, write_jsonl
from s1local.data.records import AnnotationEvent, DatasetManifest, Example

VERSION = "0.1.0"
SCHEMA_VERSIONS = {
    "support.is_refund": "1.0.0",
    "support.route": "1.0.0",
    "support.urgency": "1.0.0",
}
AUTHOR = "synthetic-draft"
AUTHOR_B = "synthetic-draft-b"


def build_pilot(directory: Path) -> DatasetManifest:
    examples, events = pilot_rows()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    examples_path = root / "examples.jsonl"
    annotations_path = root / "annotations.jsonl"
    write_jsonl(examples_path, examples)
    write_jsonl(annotations_path, events)
    manifest = DatasetManifest(
        dataset_version=VERSION,
        origin="synthetic",
        eligible_for_reported_score=False,
        eligible_for_training=False,
        schema_versions=SCHEMA_VERSIONS,
        example_count=len(examples),
        annotation_count=len(events),
        examples_sha256=file_sha256(examples_path),
        annotations_sha256=file_sha256(annotations_path),
        created_at="2026-12-01T15:30:00+00:00",
    )
    (root / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def pilot_rows() -> tuple[list[Example], list[AnnotationEvent]]:
    examples: list[Example] = []
    events: list[AnnotationEvent] = []

    def add(group: str, minute: int, subject: str, text: str, rows: list[tuple]) -> None:
        for task_id, spec in rows:
            example_id = f"{group}-{task_id.split('.')[-1]}"
            examples.append(
                _example(example_id, task_id, text, group, minute, subject)
            )
            for index, event in enumerate(spec, start=1):
                events.append(_event(f"{example_id}-e{index}", example_id, event))

    add(
        "syn-g01",
        0,
        "Charged twice",
        "I was charged twice for the same order. Please return the extra payment. No rush, it can wait.",
        [
            ("support.route", [_proposal("refund")]),
            ("support.is_refund", [_proposal("yes")]),
            ("support.urgency", [_proposal("low")]),
        ],
    )
    add(
        "syn-g02",
        1,
        "Wrong size",
        "I ordered the wrong size. Please ship a new lid.",
        [
            ("support.route", [_proposal("replacement")]),
            ("support.is_refund", [_proposal("no")]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    add(
        "syn-g03",
        2,
        "App closes",
        "The app closes when I open settings.",
        [
            ("support.route", [_proposal("technical_support")]),
            ("support.is_refund", [_proposal("no")]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    add(
        "syn-g04",
        3,
        "Either outcome",
        "The hinge broke. Send a replacement or refund the order. Either is fine.",
        [
            ("support.route", [_blocked(ambiguous=True)]),
            ("support.is_refund", [_blocked(ambiguous=True)]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    add(
        "syn-g05",
        4,
        "Contradicts itself",
        "Do not refund this order. Actually, please refund it.",
        [
            ("support.route", [_blocked(ambiguous=True)]),
            ("support.is_refund", [_blocked(ambiguous=True)]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    add(
        "syn-g06",
        5,
        "Not a ticket",
        "What is the weather in Chicago tomorrow?",
        [
            ("support.route", [_blocked(out_of_scope=True)]),
            ("support.is_refund", [_blocked(out_of_scope=True)]),
            ("support.urgency", [_blocked(out_of_scope=True)]),
        ],
    )
    add(
        "syn-g07",
        6,
        "Need a person",
        "The heater does not turn on. I need a person on this now.",
        [
            ("support.route", [_proposal("technical_support")]),
            ("support.is_refund", [_proposal("no")]),
            ("support.urgency", [_proposal("high")]),
        ],
    )
    add(
        "syn-g08",
        7,
        "One flicker",
        "The screen flickered once. Can you look this week?",
        [
            ("support.route", [_blocked(ambiguous=True)]),
            ("support.is_refund", [_proposal("no")]),
            (
                "support.urgency",
                [
                    _proposal("medium", author=AUTHOR, explanation="No clock is defined for this week."),
                    _proposal("low", author=AUTHOR_B, explanation="No clock is defined for this week."),
                ],
            ),
        ],
    )
    add(
        "syn-g09",
        8,
        "Money back",
        "Please return my money.",
        [
            (
                "support.route",
                [
                    _proposal("replacement", explanation="First pass. Not a ground-truth label."),
                    _proposal(
                        "refund",
                        supersedes="syn-g09-route-e1",
                        source="correction",
                        explanation="The text asks for money returned and does not ask for a new item.",
                    ),
                ],
            ),
            ("support.is_refund", [_proposal("yes")]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    add(
        "syn-g10",
        9,
        "Too vague",
        "Hello, I need help with my order.",
        [
            ("support.route", [_blocked(missing_information=True)]),
            ("support.is_refund", [_blocked(missing_information=True)]),
            ("support.urgency", [_blocked(missing_information=True)]),
        ],
    )
    return examples, events


def _example(
    example_id: str,
    task_id: str,
    text: str,
    group: str,
    minute: int,
    subject: str,
) -> Example:
    return Example(
        example_id=example_id,
        task_id=task_id,
        schema_version="1.0.0",
        dataset_version=VERSION,
        origin="synthetic",
        input_text=text,
        context={"subject": subject},
        source_group=group,
        created_at=f"2026-12-01T15:{minute:02d}:00+00:00",
    )


def _proposal(
    label: str,
    *,
    author: str = AUTHOR,
    source: str = "synthetic_author",
    explanation: str | None = "Synthetic proposal. Not ground truth.",
    supersedes: str | None = None,
) -> dict:
    return {
        "label": label,
        "annotation_status": "proposed",
        "annotation_source": source,
        "annotator_id": author,
        "explanation": explanation,
        "ambiguous": False,
        "missing_information": False,
        "out_of_scope": False,
        "requires_human_review": True,
        "supersedes": supersedes,
    }


def _blocked(
    *,
    ambiguous: bool = False,
    missing_information: bool = False,
    out_of_scope: bool = False,
) -> dict:
    return {
        "label": None,
        "annotation_status": "needs_human_confirmation",
        "annotation_source": "synthetic_author",
        "annotator_id": AUTHOR,
        "explanation": "Synthetic draft. No label is claimed.",
        "ambiguous": ambiguous,
        "missing_information": missing_information,
        "out_of_scope": out_of_scope,
        "requires_human_review": True,
        "supersedes": None,
    }


def _event(event_id: str, example_id: str, spec: dict) -> AnnotationEvent:
    minute = 20
    return AnnotationEvent(
        event_id=event_id,
        example_id=example_id,
        annotated_at=f"2026-12-01T15:{minute:02d}:00+00:00",
        reviewer_id=None,
        **spec,
    )
