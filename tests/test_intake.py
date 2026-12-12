from pathlib import Path

import pytest
from pydantic import ValidationError

from s1local.data.dataset import active_events, load_annotations, load_examples
from s1local.data.intake import (
    confirm_label,
    import_conversation,
    init_real_dataset,
    leave_unresolved,
    mark_unlabeled,
    propose_label,
)
from s1local.data.progress import collection_progress
from s1local.data.records import AnnotationEvent
from s1local.data.workflow import WorkflowError, add_example
from s1local.schemas.registry import SchemaRegistry
from tests.test_dataset import _example
from tests.test_registry import SCHEMAS

ROOT = Path(__file__).parents[1]
REAL = ROOT / "datasets" / "real" / "v0.1.0"
SYNTHETIC = ROOT / "datasets" / "pilot-synthetic" / "v0.1.0"


@pytest.fixture
def registry():
    loaded = SchemaRegistry()
    loaded.load_dir(SCHEMAS)
    return loaded


def test_real_directory_starts_empty_and_stays_separate_from_synthetic(tmp_path: Path, registry):
    real = tmp_path / "real"
    init_real_dataset(real, created_at="2026-12-02T06:30:00+00:00")
    with pytest.raises(WorkflowError, match="synthetic"):
        add_example(real / "examples.jsonl", _example("syn-1", "support.route", "Please return the extra payment."))
    rows = import_conversation(
        real,
        source_group="thread-01",
        input_text="Write me at person@example.com. Please return the extra payment.",
        context={"subject": "Extra charge"},
        created_at="2026-12-02T06:31:00+00:00",
    )
    assert "person@example.com" not in rows[0].input_text
    assert "[REDACTED_EMAIL]" in rows[0].input_text
    assert [row.task_id for row in rows] == [
        "support.route",
        "support.is_refund",
        "support.urgency",
    ]
    assert load_annotations(real / "annotations.jsonl") == []
    assert {row.origin for row in rows} == {"real"}
    assert {row.source_group for row in rows} == {"thread-01"}
    with pytest.raises(WorkflowError, match="already imported"):
        import_conversation(
            real,
            source_group="thread-01",
            input_text="A second copy.",
            created_at="2026-12-02T06:32:00+00:00",
        )
    progress = collection_progress(registry, real_dir=REAL, synthetic_dir=SYNTHETIC)
    assert progress["real"]["examples"] == 0
    assert progress["real"]["confirmed_annotations"] == 0
    assert progress["synthetic"]["examples"] == 30
    assert progress["synthetic"]["confirmed_annotations"] == 0
    assert progress["three_way_split_threshold_met"] is False
    assert progress["initial_evaluation_threshold_met"] is False
    assert progress["production_ready"] is False
    for task, counts in progress["real"]["confirmed_per_class"].items():
        assert all(count == 0 for count in counts.values()), task


def test_two_annotators_stay_unresolved_until_a_human_reviewer(tmp_path: Path):
    real = tmp_path / "real"
    init_real_dataset(real, created_at="2026-12-02T06:30:00+00:00")
    import_conversation(
        real,
        source_group="thread-02",
        input_text="Please return the extra payment.",
        created_at="2026-12-02T06:40:00+00:00",
    )
    example_id = "thread-02-route"
    propose_label(
        real,
        example_id=example_id,
        event_id="thread-02-route-a",
        label="refund",
        annotator_id="person-a",
        annotated_at="2026-12-02T06:41:00+00:00",
    )
    propose_label(
        real,
        example_id=example_id,
        event_id="thread-02-route-b",
        label="replacement",
        annotator_id="person-b",
        annotated_at="2026-12-02T06:42:00+00:00",
    )
    stored = load_annotations(real / "annotations.jsonl")
    assert [event.label for event in active_events(stored)] == ["refund", "replacement"]
    with pytest.raises(ValidationError, match="human"):
        AnnotationEvent(
            event_id="thread-02-route-model",
            example_id=example_id,
            label="refund",
            annotation_status="confirmed",
            annotation_source="model",
            annotator_id="model-1",
            reviewer_id="person-c",
            annotated_at="2026-12-02T06:43:00+00:00",
        )
    with pytest.raises(ValidationError, match="label"):
        AnnotationEvent(
            event_id="thread-02-route-bad",
            example_id=example_id,
            label="refund",
            annotation_status="proposed",
            annotation_source="human",
            annotator_id="person-a",
            annotated_at="2026-12-02T06:43:00+00:00",
            missing_information=True,
            requires_human_review=True,
        )
    confirm_label(
        real,
        example_id=example_id,
        event_id="thread-02-route-ok",
        label="refund",
        reviewer_id="person-c",
        annotated_at="2026-12-02T06:44:00+00:00",
        explanation="The schema sentence matches money returned.",
    )
    final = load_annotations(real / "annotations.jsonl")
    assert len(final) == 3
    assert [event.label for event in active_events(final) if event.example_id == example_id] == ["refund"]
    assert active_events(final)[0].annotation_source == "human"
    assert "replacement" in final[1].label


def test_reviewer_can_leave_missing_information_null(tmp_path: Path):
    real = tmp_path / "real"
    init_real_dataset(real, created_at="2026-12-02T06:30:00+00:00")
    import_conversation(
        real,
        source_group="thread-03",
        input_text="The app closes when I open settings.",
        created_at="2026-12-02T06:50:00+00:00",
    )
    event = leave_unresolved(
        real,
        example_id="thread-03-urgency",
        event_id="thread-03-urgency-null",
        reviewer_id="person-c",
        annotated_at="2026-12-02T06:51:00+00:00",
        reason="missing_information",
        explanation="No time words. Silence is not a level.",
    )
    assert event.label is None
    assert event.missing_information is True
    marked = mark_unlabeled(
        real,
        example_id="thread-03-route",
        event_id="thread-03-route-scope",
        annotator_id="person-a",
        annotated_at="2026-12-02T06:52:00+00:00",
        reason="out_of_scope",
        explanation="Not used. Present so the flag stays label-free.",
    )
    assert marked.label is None
    texts = {row.example_id: row.input_text for row in load_examples(real / "examples.jsonl")}
    assert texts["thread-03-urgency"] == "The app closes when I open settings."
