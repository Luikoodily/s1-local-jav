"""Count real and synthetic rows separately. Does not score a model."""

from __future__ import annotations

from pathlib import Path

from s1local.data.dataset import active_events, assess_directory, load_annotations, load_examples
from s1local.data.records import Example
from s1local.schemas.registry import SchemaRegistry

SPLIT_GROUP_FLOOR = 30
CLASS_FLOOR = 50


def format_progress(payload: dict) -> str:
    """Counts only. Customer text is not part of this payload."""

    real = payload["real"]
    lines = [
        "real",
        f"source_groups {real['source_groups']}",
        f"confirmed_source_groups {real['confirmed_source_groups']}",
        f"examples {real['examples']}",
        f"proposed {real['proposed_annotations']}",
        f"confirmed {real['confirmed_annotations']}",
        f"disagreements {real['unresolved_disagreements']}",
        f"missing_information {real['missing_information_examples']}",
        f"ambiguous {real['ambiguous_examples']}",
        f"out_of_scope {real['out_of_scope_examples']}",
        f"three_way_split {payload['three_way_split_threshold_met']}",
        f"initial_evaluation {payload['initial_evaluation_threshold_met']}",
        "confirmed_per_class",
    ]
    for task, counts in real["confirmed_per_class"].items():
        rendered = " ".join(f"{key}={count}" for key, count in counts.items())
        lines.append(f"{task} {rendered}")
    synthetic = payload["synthetic"]
    lines.append(
        f"synthetic_examples {synthetic['examples']} synthetic_confirmed {synthetic['confirmed_annotations']}"
    )
    return "\n".join(lines)


def collection_progress(
    registry: SchemaRegistry,
    *,
    real_dir: Path,
    synthetic_dir: Path,
) -> dict:
    real = _side(registry, real_dir, "real")
    synthetic = _side(registry, synthetic_dir, "synthetic")
    per_class_ready = _classes_meet_floor(real["confirmed_per_class"])
    split_ready = (
        real["present"]
        and real["confirmed_source_groups"] >= SPLIT_GROUP_FLOOR
        and real["unresolved_disagreements"] == 0
        and real["blocking_issues"] == 0
    )
    return {
        "real": real,
        "synthetic": synthetic,
        "thresholds": {
            "confirmed_real_source_groups_before_three_way_split": SPLIT_GROUP_FLOOR,
            "confirmed_real_examples_per_class_before_initial_eval": CLASS_FLOOR,
        },
        "three_way_split_threshold_met": split_ready,
        "initial_evaluation_threshold_met": per_class_ready,
        "production_ready": False,
        "note": (
            "Floors come from the research notes. Meeting them is not production readiness. "
            "Synthetic rows are not real rows."
        ),
    }


def _side(registry: SchemaRegistry, directory: Path, expected_origin: str) -> dict:
    keys = {
        schema_id: list(registry.get(schema_id).option_keys) for schema_id in registry.ids()
    }
    confirmed_per_class = {schema_id: {key: 0 for key in options} for schema_id, options in keys.items()}
    empty = {
        "present": False,
        "origin": expected_origin,
        "source_groups": 0,
        "confirmed_source_groups": 0,
        "examples": 0,
        "proposed_annotations": 0,
        "confirmed_annotations": 0,
        "unresolved_disagreements": 0,
        "ambiguous_examples": 0,
        "missing_information_examples": 0,
        "out_of_scope_examples": 0,
        "confirmed_per_class": confirmed_per_class,
        "class_imbalance": False,
        "duplicate_failures": 0,
        "redaction_failures": 0,
        "blocking_issues": 0,
    }
    root = Path(directory)
    if not (root / "manifest.json").exists():
        return empty
    report = assess_directory(root, registry)
    examples = load_examples(root / "examples.jsonl")
    events = load_annotations(root / "annotations.jsonl")
    by_example: dict[str, list] = {}
    for event in events:
        by_example.setdefault(event.example_id, []).append(event)
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(example.source_group, []).append(example)
    confirmed_groups = 0
    proposed = 0
    confirmed = 0
    ambiguous = 0
    missing = 0
    out_of_scope = 0
    for group_rows in groups.values():
        group_ok = True
        for example in group_rows:
            active = active_events(by_example.get(example.example_id, []))
            if len(active) != 1 or active[0].annotation_status != "confirmed":
                group_ok = False
            for event in active:
                if event.annotation_status == "proposed":
                    proposed += 1
                if event.annotation_status == "confirmed" and event.label is not None:
                    confirmed += 1
                    bucket = confirmed_per_class.get(example.task_id, {})
                    if event.label in bucket:
                        bucket[event.label] += 1
                if event.ambiguous:
                    ambiguous += 1
                if event.missing_information:
                    missing += 1
                if event.out_of_scope:
                    out_of_scope += 1
        if group_ok and group_rows:
            confirmed_groups += 1
    disagreements = sum(1 for issue in report.issues if issue.code == "annotation_disagreement")
    duplicates = sum(
        1 for issue in report.issues if issue.code in {"duplicate_example_id", "duplicate_state"}
    )
    redaction = sum(1 for issue in report.issues if issue.code == "unredacted_sensitive")
    blocking = sum(1 for issue in report.issues if issue.severity == "blocking")
    return {
        "present": True,
        "origin": report.origin,
        "source_groups": len(groups),
        "confirmed_source_groups": confirmed_groups,
        "examples": len(examples),
        "proposed_annotations": proposed,
        "confirmed_annotations": confirmed,
        "unresolved_disagreements": disagreements,
        "ambiguous_examples": ambiguous,
        "missing_information_examples": missing,
        "out_of_scope_examples": out_of_scope,
        "confirmed_per_class": confirmed_per_class,
        "class_imbalance": _imbalanced(confirmed_per_class),
        "duplicate_failures": duplicates,
        "redaction_failures": redaction,
        "blocking_issues": blocking,
    }


def _imbalanced(counts: dict[str, dict[str, int]]) -> bool:
    values = [count for task in counts.values() for count in task.values()]
    if not values or max(values) == 0:
        return False
    return min(values) == 0 or max(values) > 3 * max(min(values), 1)


def _classes_meet_floor(counts: dict[str, dict[str, int]]) -> bool:
    values = [count for task in counts.values() for count in task.values()]
    return bool(values) and min(values) >= CLASS_FLOOR
