import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from s1local.data.dataset import (
    assess,
    assess_directory,
    dumps_model,
    file_sha256,
    write_jsonl,
)
from s1local.data.pilot import VERSION, build_pilot
from s1local.data.records import AnnotationEvent, DatasetManifest, Example
from s1local.data.redact import redact_required
from s1local.data.splits import assign_splits, find_split_leaks
from s1local.data.workflow import WorkflowError, add_annotation, add_example
from s1local.schemas.registry import SchemaRegistry
from tests.test_registry import SCHEMAS

PILOT = Path(__file__).parents[1] / "datasets" / "pilot-synthetic" / "v0.1.0"


@pytest.fixture
def registry():
    loaded = SchemaRegistry()
    loaded.load_dir(SCHEMAS)
    return loaded


def test_roundtrip_keeps_field_order_out_of_the_hash():
    example = _example("ex-1", "support.route", "Please return the extra payment.")
    again = Example.model_validate(json.loads(dumps_model(example)))
    assert again == example
    assert dumps_model(example) == dumps_model(again)


def test_missing_input_and_forbidden_label_are_rejected():
    with pytest.raises(ValidationError):
        Example.model_validate(
            {
                "example_id": "ex-1",
                "task_id": "support.route",
                "schema_version": "1.0.0",
                "dataset_version": "0.1.0",
                "origin": "real",
                "source_group": "g01",
                "created_at": "2026-12-01T00:00:00+00:00",
            }
        )
    with pytest.raises(ValidationError, match="human_review"):
        _event("ev-1", "ex-1", "human_review", "proposed")


def test_invalid_label_duplicate_id_and_duplicate_state(registry):
    first = _example("ex-1", "support.route", "Please return the extra payment.")
    duplicate_id = _example("ex-1", "support.route", "A different message.")
    duplicate_state = _example("ex-2", "support.route", "  please   RETURN the extra payment. ")
    bad_label = _event("ev-9", "ex-3", "billing", "proposed")
    third = _example("ex-3", "support.route", "The app closes when I open settings.")
    manifest = _manifest([first, duplicate_id, duplicate_state, third], [bad_label], origin="real")
    report = assess(
        [first, duplicate_id, duplicate_state, third],
        [bad_label],
        manifest,
        registry,
    )
    codes = {issue.code for issue in report.issues}
    assert "duplicate_example_id" in codes
    assert "duplicate_state" in codes
    assert "invalid_label" in codes
    assert report.structurally_valid is False


def test_version_origin_and_synthetic_confirmation(registry):
    example = _example("ex-1", "support.route", "Please return the extra payment.", origin="real")
    event = _event("ev-1", "ex-1", "refund", "confirmed", review=False, source="human", reviewer="fixture-reviewer")
    manifest = _manifest([example], [event], origin="synthetic")
    report = assess([example], [event], manifest, registry)
    codes = {issue.code for issue in report.issues}
    assert "mixed_origin" in codes
    assert "synthetic_confirmed" not in codes

    synthetic = example.model_copy(update={"origin": "synthetic"})
    confirmed = _event(
        "ev-2", "ex-1", "refund", "confirmed", review=False, source="human", reviewer="fixture-reviewer"
    )
    synthetic_manifest = _manifest([synthetic], [confirmed], origin="synthetic")
    blocked = assess([synthetic], [confirmed], synthetic_manifest, registry)
    assert any(issue.code == "synthetic_confirmed" for issue in blocked.issues)
    payload = synthetic_manifest.model_dump()
    payload["eligible_for_training"] = True
    payload["eligible_for_reported_score"] = True
    with pytest.raises(ValidationError, match="synthetic"):
        DatasetManifest.model_validate(payload)


def test_redaction_removes_email_phone_and_card():
    cleaned = redact_required("Write a@b.co or 415-555-1212 card 4242424242424242")
    assert "a@b.co" not in cleaned
    assert "415-555-1212" not in cleaned
    assert "4242424242424242" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_NUMBER]" in cleaned


def test_unredacted_email_blocks_the_dataset(registry):
    example = _example("ex-1", "support.route", "Mail me at person@example.com")
    event = _event("ev-1", "ex-1", "refund", "proposed")
    report = assess([example], [event], _manifest([example], [event]), registry)
    assert any(issue.code == "unredacted_sensitive" for issue in report.issues)


def test_correction_keeps_history_and_the_original_text(tmp_path: Path):
    examples = tmp_path / "examples.jsonl"
    annotations = tmp_path / "annotations.jsonl"
    example = _example("ex-1", "support.route", "Please return my money.")
    add_example(examples, example)
    before = examples.read_bytes()
    first = _event("ev-1", "ex-1", "replacement", "proposed")
    second = _event("ev-2", "ex-1", "refund", "proposed", supersedes="ev-1", source="correction")
    add_annotation(annotations, first, examples)
    add_annotation(annotations, second, examples)
    assert examples.read_bytes() == before
    stored = annotations.read_text(encoding="utf-8").splitlines()
    assert len(stored) == 2
    assert "replacement" in stored[0]
    assert "refund" in stored[1]
    with pytest.raises(WorkflowError, match="input differs"):
        add_example(examples, example.model_copy(update={"input_text": "Changed."}))


def test_splits_keep_a_group_together_and_refuse_a_small_cut(registry):
    examples = []
    events = []
    for index in range(30):
        example, event = _confirmed(index)
        examples.append(example)
        events.append(event)
    pair_a, pair_event_a = _confirmed(100, group="pair", text="Alpha message.")
    pair_b, pair_event_b = _confirmed(101, group="pair", text="Beta message.", task="support.is_refund", label="no")
    held, held_event = _confirmed(102, group="held")
    held_event = held_event.model_copy(
        update={
            "annotation_status": "needs_human_confirmation",
            "label": None,
            "ambiguous": True,
            "requires_human_review": True,
        }
    )
    examples.extend([pair_a, pair_b, held])
    events.extend([pair_event_a, pair_event_b, held_event])
    by_example: dict[str, list] = {}
    for event in events:
        by_example.setdefault(event.example_id, []).append(event)
    assigned = assign_splits(examples, by_example, min_groups=30)
    assert find_split_leaks(examples, assigned) == []
    splits = {item.example_id: item.split for item in assigned}
    assert splits[pair_a.example_id] == splits[pair_b.example_id]
    assert splits[pair_a.example_id] in {"train", "validation", "test"}
    assert splits[held.example_id] == "held_out"
    small = assign_splits(examples[:5], {event.example_id: [event] for event in events[:5]}, min_groups=30)
    assert {item.split for item in small} == {"pool"}
    manifest = _manifest(examples, events, origin="real", training=False, score=False)
    report = assess(examples, events, manifest, registry)
    assert report.ready_for_training is False
    assert any(issue.code == "insufficient_examples" for issue in report.issues)


def test_pilot_is_synthetic_unconfirmed_and_matches_the_builder(tmp_path: Path, registry):
    rebuilt = tmp_path / "pilot"
    build_pilot(rebuilt)
    assert file_sha256(rebuilt / "examples.jsonl") == file_sha256(PILOT / "examples.jsonl")
    assert file_sha256(rebuilt / "annotations.jsonl") == file_sha256(PILOT / "annotations.jsonl")
    report = assess_directory(PILOT, registry)
    assert report.structurally_valid is True
    assert report.ready_for_training is False
    assert report.eligible_for_reported_score is False
    assert report.origin == "synthetic"
    assert report.dataset_version == VERSION
    assert report.confirmed_count == 0
    assert report.split_counts == {"held_out": report.example_count}
    assert any(issue.example_id == "syn-g08-urgency" and issue.code == "annotation_disagreement" for issue in report.issues)
    assert not any(issue.severity == "blocking" for issue in report.issues)


def _example(example_id, task, text, origin="synthetic", group="g01", minute="00"):
    return Example(
        example_id=example_id,
        task_id=task,
        schema_version="1.0.0",
        dataset_version="0.1.0",
        origin=origin,
        input_text=text,
        context={"subject": "Fixture"},
        source_group=group,
        created_at=f"2026-12-01T15:{minute}:00+00:00",
    )


def _event(
    event_id,
    example_id,
    label,
    status,
    review=True,
    supersedes=None,
    source="synthetic_author",
    reviewer=None,
):
    return AnnotationEvent(
        event_id=event_id,
        example_id=example_id,
        label=label,
        annotation_status=status,
        annotation_source=source,
        annotator_id="synthetic-draft",
        reviewer_id=reviewer,
        annotated_at="2026-12-01T16:00:00+00:00",
        explanation="fixture",
        ambiguous=False,
        missing_information=False,
        out_of_scope=False,
        requires_human_review=review,
        supersedes=supersedes,
    )


def _confirmed(index, group=None, text=None, task="support.route", label="refund"):
    example_id = f"ex-{index}"
    minute = f"{index:02d}" if index < 60 else "59"
    example = _example(
        example_id,
        task,
        text or f"Message number {index} asks for the extra payment back.",
        origin="real",
        group=group or f"g{index:03d}",
        minute=minute,
    )
    event = _event(
        f"ev-{index}",
        example_id,
        label,
        "confirmed",
        review=False,
        source="human",
        reviewer="fixture-reviewer",
    )
    return example, event


def _manifest(examples, events, origin="synthetic", training=False, score=False):
    write_root = None
    return DatasetManifest(
        dataset_version="0.1.0",
        origin=origin,
        eligible_for_reported_score=score,
        eligible_for_training=training,
        schema_versions={
            "support.is_refund": "1.0.0",
            "support.route": "1.0.0",
            "support.urgency": "1.0.0",
        },
        example_count=len(examples),
        annotation_count=len(events),
        examples_sha256="0" * 64,
        annotations_sha256="0" * 64,
        created_at="2026-12-01T15:30:00+00:00",
    )
