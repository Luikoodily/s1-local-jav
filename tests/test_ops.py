import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s1local.data.intake import import_conversation, init_real_dataset
from s1local.data.ops import list_unannotated, preview_import, save_import
from s1local.data.workflow import WorkflowError
from scripts.collect import main


def test_preview_does_not_write_and_save_requires_both_flags(tmp_path: Path):
    real = tmp_path / "real"
    preview = preview_import(
        source_group="thread-01",
        input_text="Write me at person@example.com. Please return the extra payment.",
        subject="Extra charge",
    )
    assert preview["saved"] is False
    assert "person@example.com" not in preview["input_text"]
    assert "[REDACTED_EMAIL]" in preview["input_text"]
    assert "names" in preview["manual_review"]
    assert not real.exists()
    try:
        save_import(real, preview, created_at="2026-12-02T07:00:00+00:00", authorized=True, confirm_save=False)
    except WorkflowError as exc:
        assert "not saved" in str(exc)
    else:
        raise AssertionError("save without confirmation")
    code = main(
        [
            "--dataset",
            str(real),
            "import",
            "--source-group",
            "thread-01",
            "--message",
            "Please return the extra payment.",
        ]
    )
    assert code == 3
    assert not (real / "examples.jsonl").exists()
    code = main(
        [
            "--dataset",
            str(real),
            "import",
            "--source-group",
            "thread-01",
            "--message",
            "Please return the extra payment.",
            "--authorized",
            "--confirm-save",
            "--created-at",
            "2026-12-02T07:00:00+00:00",
        ]
    )
    assert code == 0
    assert list_unannotated(real) == [
        "thread-01-route",
        "thread-01-is_refund",
        "thread-01-urgency",
    ]
    again = main(
        [
            "--dataset",
            str(real),
            "import",
            "--source-group",
            "thread-01",
            "--message",
            "Please return the extra payment.",
            "--authorized",
            "--confirm-save",
            "--created-at",
            "2026-12-02T07:01:00+00:00",
        ]
    )
    assert again == 2


def test_missing_source_group_invalid_label_and_independent_tasks(tmp_path: Path):
    real = tmp_path / "real"
    assert main(["--dataset", str(real), "import", "--source-group", "", "--message", "Hello"]) == 2
    init_real_dataset(real, created_at="2026-12-02T07:00:00+00:00")
    try:
        import_conversation(
            real,
            source_group="thread-02",
            input_text="The app closes when I open settings.",
            created_at="2026-12-02T07:02:00+00:00",
            context={"subject": 12},
        )
    except WorkflowError as exc:
        assert "string" in str(exc)
    else:
        raise AssertionError("non-string context was accepted")
    import_conversation(
        real,
        source_group="thread-02",
        input_text="The app closes when I open settings.",
        created_at="2026-12-02T07:02:00+00:00",
    )
    assert main(
        [
            "--dataset",
            str(real),
            "propose",
            "--example-id",
            "thread-02-route",
            "--label",
            "billing",
            "--annotator",
            "person-a",
            "--event-id",
            "thread-02-route-a",
            "--annotated-at",
            "2026-12-02T07:03:00+00:00",
        ]
    ) == 2
    assert main(
        [
            "--dataset",
            str(real),
            "propose",
            "--example-id",
            "thread-02-route",
            "--label",
            "technical_support",
            "--annotator",
            "person-a",
            "--event-id",
            "thread-02-route-a",
            "--source",
            "model",
            "--annotated-at",
            "2026-12-02T07:03:00+00:00",
        ]
    ) == 0
    assert main(
        [
            "--dataset",
            str(real),
            "confirm",
            "--example-id",
            "thread-02-route",
            "--label",
            "technical_support",
            "--reviewer",
            "person-c",
            "--event-id",
            "thread-02-route-ok",
            "--explanation",
            "The product does not work.",
            "--annotated-at",
            "2026-12-02T07:04:00+00:00",
        ]
    ) == 0
    history = json.loads(
        _capture(
            [
                "--dataset",
                str(real),
                "history",
                "--example-id",
                "thread-02-route",
            ]
        )
    )
    assert [row["annotation_source"] for row in history] == ["model", "human"]
    assert history[0]["annotation_status"] == "proposed"
    assert history[1]["annotation_status"] == "confirmed"
    assert "input_text" not in history[0]
    assert list_unannotated(real) == ["thread-02-is_refund", "thread-02-urgency"]
    assert main(
        [
            "--dataset",
            str(real),
            "propose",
            "--example-id",
            "thread-02-is_refund",
            "--label",
            "yes",
            "--annotator",
            "person-a",
            "--event-id",
            "thread-02-is_refund-a",
            "--annotated-at",
            "2026-12-02T07:06:00+00:00",
        ]
    ) == 0
    assert main(
        [
            "--dataset",
            str(real),
            "propose",
            "--example-id",
            "thread-02-is_refund",
            "--label",
            "no",
            "--annotator",
            "person-b",
            "--event-id",
            "thread-02-is_refund-b",
            "--annotated-at",
            "2026-12-02T07:07:00+00:00",
        ]
    ) == 0
    text = _capture(["--dataset", str(real), "disagreements"])
    assert "thread-02-is_refund yes,no" in text
    assert main(
        [
            "--dataset",
            str(real),
            "mark",
            "--example-id",
            "thread-02-urgency",
            "--reason",
            "missing_information",
            "--annotator",
            "person-a",
            "--event-id",
            "thread-02-urgency-e1",
            "--explanation",
            "No time words.",
            "--annotated-at",
            "2026-12-02T07:05:00+00:00",
        ]
    ) == 0


def _capture(argv: list[str]) -> str:
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = main(argv)
    assert code == 0
    return buffer.getvalue()
