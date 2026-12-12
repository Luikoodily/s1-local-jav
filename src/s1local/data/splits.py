"""Split by source group and time. Related rows stay together."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from s1local.data.records import AnnotationEvent, Example, superseded_targets

HOLDOUT_MINIMUM_GROUPS = 30
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


class SplitError(ValueError):
    """Raised when a split would leak or is too small to cut."""


@dataclass(frozen=True)
class SplitAssignment:
    example_id: str
    source_group: str
    split: str
    reason: str


def assign_splits(
    examples: list[Example],
    events_by_example: dict[str, list[AnnotationEvent]],
    *,
    min_groups: int = HOLDOUT_MINIMUM_GROUPS,
) -> list[SplitAssignment]:
    """Assign whole source groups.

    A group is assignable only when every row is one confirmed label with no
    review flags. Below `min_groups`, those rows stay in `pool` and no test
    split is written. That is the small-pilot rule from the dataset notes.
    """

    if min_groups < 3:
        raise SplitError("min_groups must leave room for three splits")
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.source_group].append(example)

    held: list[SplitAssignment] = []
    assignable: list[tuple[str, str, list[Example]]] = []
    for group_id, members in groups.items():
        reason = _group_block_reason(members, events_by_example)
        if reason is not None:
            for member in members:
                held.append(
                    SplitAssignment(member.example_id, group_id, "held_out", reason)
                )
            continue
        earliest = min(member.created_at for member in members)
        assignable.append((earliest, group_id, members))

    assignable.sort(key=lambda item: (item[0], item[1]))
    if len(assignable) < min_groups:
        return held + [
            SplitAssignment(member.example_id, group_id, "pool", "below_holdout_minimum")
            for _earliest, group_id, members in assignable
            for member in members
        ]

    n_groups = len(assignable)
    n_train = int(n_groups * TRAIN_FRACTION)
    n_val = int(n_groups * VALIDATION_FRACTION)
    n_test = n_groups - n_train - n_val
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise SplitError("group count cannot fill train, validation, and test")
    cuts = (
        ("train", assignable[:n_train]),
        ("validation", assignable[n_train : n_train + n_val]),
        ("test", assignable[n_train + n_val :]),
    )
    assigned: list[SplitAssignment] = []
    for split, chunk in cuts:
        for _earliest, group_id, members in chunk:
            for member in members:
                assigned.append(
                    SplitAssignment(member.example_id, group_id, split, "time_group")
                )
    return held + assigned


def find_split_leaks(
    examples: list[Example],
    assignments: list[SplitAssignment],
) -> list[str]:
    """Return leak descriptions. Empty means the cut is isolated."""

    by_id = {item.example_id: item for item in assignments}
    if len(by_id) != len(assignments):
        return ["duplicate assignment"]
    leaks: list[str] = []
    groups: dict[str, set[str]] = defaultdict(set)
    texts: dict[tuple[str, str], set[str]] = defaultdict(set)
    scored = {"train", "validation", "test"}
    for example in examples:
        assignment = by_id.get(example.example_id)
        if assignment is None:
            leaks.append(f"{example.example_id} has no split")
            continue
        if assignment.split in scored:
            groups[example.source_group].add(assignment.split)
            key = (example.task_id, _fold(example.input_text))
            texts[key].add(assignment.split)
    for group_id, splits in groups.items():
        if len(splits) > 1:
            leaks.append(f"group {group_id} crosses {sorted(splits)}")
    for (task_id, text), splits in texts.items():
        if len(splits) > 1:
            leaks.append(f"task {task_id} repeats a text across {sorted(splits)}")
    return leaks


def _group_block_reason(
    members: list[Example],
    events_by_example: dict[str, list[AnnotationEvent]],
) -> str | None:
    for member in members:
        if member.origin != "real":
            return "not_real"
        active = _active(events_by_example.get(member.example_id, []))
        if len(active) != 1:
            return "not_a_single_annotation"
        event = active[0]
        if event.annotation_status != "confirmed" or event.label is None:
            return "not_confirmed"
        if (
            event.ambiguous
            or event.missing_information
            or event.out_of_scope
            or event.requires_human_review
        ):
            return "review_flag"
    return None


def _active(events: list[AnnotationEvent]) -> list[AnnotationEvent]:
    superseded = {target for event in events for target in superseded_targets(event)}
    return [event for event in events if event.event_id not in superseded]


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())
