"""Operator commands for real intake. Does not save without both confirmation flags."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s1local.data.intake import init_real_dataset, mark_unlabeled
from s1local.data.ops import (
    annotation_history,
    confirm,
    list_disagreements,
    list_unannotated,
    preview_import,
    propose,
    save_import,
)
from s1local.data.progress import collection_progress, format_progress
from s1local.data.workflow import WorkflowError
from s1local.schemas.registry import SchemaRegistry

REAL = ROOT / "datasets" / "real" / "v0.1.0"
SYNTHETIC = ROOT / "datasets" / "pilot-synthetic" / "v0.1.0"
PROGRESS = ROOT / "reports" / "PHASE-2.2-COLLECTION-PROGRESS.json"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (WorkflowError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="collect.py")
    parser.add_argument("--dataset", type=Path, default=REAL)
    sub = parser.add_subparsers(dest="command", required=True)

    imp = sub.add_parser("import")
    imp.add_argument("--source-group")
    imp.add_argument("--message")
    imp.add_argument("--message-file", type=Path)
    imp.add_argument("--subject")
    imp.add_argument("--authorized", action="store_true")
    imp.add_argument("--confirm-save", action="store_true")
    imp.add_argument("--created-at")
    imp.set_defaults(func=_import)

    listing = sub.add_parser("list-unannotated")
    listing.set_defaults(func=_list_unannotated)

    prop = sub.add_parser("propose")
    prop.add_argument("--example-id", required=True)
    prop.add_argument("--label", required=True)
    prop.add_argument("--annotator", required=True)
    prop.add_argument("--event-id", required=True)
    prop.add_argument("--source", default="human", choices=("human", "model"))
    prop.add_argument("--explanation")
    prop.add_argument("--annotated-at")
    prop.set_defaults(func=_propose)

    mark = sub.add_parser("mark")
    mark.add_argument("--example-id", required=True)
    mark.add_argument("--reason", required=True, choices=("ambiguous", "missing_information", "out_of_scope"))
    mark.add_argument("--annotator", required=True)
    mark.add_argument("--event-id", required=True)
    mark.add_argument("--explanation", required=True)
    mark.add_argument("--annotated-at")
    mark.set_defaults(func=_mark)

    disagree = sub.add_parser("disagreements")
    disagree.set_defaults(func=_disagreements)

    conf = sub.add_parser("confirm")
    conf.add_argument("--example-id", required=True)
    conf.add_argument("--label", required=True)
    conf.add_argument("--reviewer", required=True)
    conf.add_argument("--event-id", required=True)
    conf.add_argument("--explanation", required=True)
    conf.add_argument("--annotated-at")
    conf.set_defaults(func=_confirm)

    hist = sub.add_parser("history")
    hist.add_argument("--example-id", required=True)
    hist.set_defaults(func=_history)

    prog = sub.add_parser("progress")
    prog.add_argument("--report", type=Path, default=PROGRESS)
    prog.set_defaults(func=_progress)
    return parser


def _import(args: argparse.Namespace) -> int:
    message = _message(args)
    preview = preview_import(source_group=args.source_group or "", input_text=message, subject=args.subject)
    _print_preview(preview)
    if not args.authorized or not args.confirm_save:
        print("not saved")
        return 3
    init_real_dataset(args.dataset, created_at=_now(args.created_at))
    saved = save_import(
        args.dataset,
        preview,
        created_at=_now(args.created_at),
        authorized=True,
        confirm_save=True,
    )
    print("saved")
    for example in saved:
        print(example.example_id)
    return 0


def _list_unannotated(args: argparse.Namespace) -> int:
    for example_id in list_unannotated(args.dataset):
        print(example_id)
    return 0


def _propose(args: argparse.Namespace) -> int:
    event = propose(
        args.dataset,
        _registry(),
        example_id=args.example_id,
        event_id=args.event_id,
        label=args.label,
        annotator_id=args.annotator,
        annotated_at=_now(args.annotated_at),
        annotation_source=args.source,
        explanation=args.explanation,
    )
    print(f"proposed {event.example_id} {event.label} {event.annotation_source}")
    return 0


def _mark(args: argparse.Namespace) -> int:
    event = mark_unlabeled(
        args.dataset,
        example_id=args.example_id,
        event_id=args.event_id,
        annotator_id=args.annotator,
        annotated_at=_now(args.annotated_at),
        reason=args.reason,
        explanation=args.explanation,
    )
    print(f"unlabeled {event.example_id} {args.reason}")
    return 0


def _disagreements(args: argparse.Namespace) -> int:
    for row in list_disagreements(args.dataset):
        labels = ",".join(label or "null" for label in row["labels"])
        print(f"{row['example_id']} {labels}")
    return 0


def _confirm(args: argparse.Namespace) -> int:
    event = confirm(
        args.dataset,
        _registry(),
        example_id=args.example_id,
        event_id=args.event_id,
        label=args.label,
        reviewer_id=args.reviewer,
        annotated_at=_now(args.annotated_at),
        explanation=args.explanation,
    )
    print(f"confirmed {event.example_id} {event.label} reviewer {event.reviewer_id}")
    return 0


def _history(args: argparse.Namespace) -> int:
    rows = annotation_history(args.dataset, args.example_id)
    print(json.dumps(rows, indent=2))
    return 0


def _progress(args: argparse.Namespace) -> int:
    payload = collection_progress(_registry(), real_dir=REAL, synthetic_dir=SYNTHETIC)
    text = json.dumps(payload, indent=2) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    legacy = ROOT / "reports" / "PHASE-2.1-COLLECTION-PROGRESS.json"
    legacy.write_text(text, encoding="utf-8")
    print(format_progress(payload))
    return 0


def _print_preview(preview: dict) -> None:
    print(f"source_group {preview['source_group']}")
    print("redacted_message")
    print(preview["input_text"])
    if preview["context"] is not None:
        print(f"redacted_subject {preview['context']['subject']}")
    if preview["auto_redactions"]:
        rendered = " ".join(f"{name}={count}" for name, count in preview["auto_redactions"].items())
        print(f"auto_redactions {rendered}")
    print("manual_review_still_required")
    for item in preview["manual_review"]:
        print(f"- {item}")
    print("would_create")
    for example_id in preview["example_ids"]:
        print(example_id)


def _message(args: argparse.Namespace) -> str:
    if args.message and args.message_file:
        raise WorkflowError("pass --message or --message-file, not both")
    if args.message_file is not None:
        return args.message_file.read_text(encoding="utf-8")
    if args.message is None:
        raise WorkflowError("message is required")
    return args.message


def _registry() -> SchemaRegistry:
    registry = SchemaRegistry()
    registry.load_dir(ROOT / "schemas")
    return registry


def _now(value: str | None) -> str:
    if value:
        return value
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


if __name__ == "__main__":
    sys.exit(main())
