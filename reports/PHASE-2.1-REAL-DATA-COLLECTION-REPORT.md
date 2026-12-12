# Phase 2.1 real-data collection

Date: 2026-12-02. No model was trained. No mailbox was connected. No real customer conversation was supplied, so none was invented.

`datasets/real/v0.1.0/` exists and is empty: 0 examples, 0 annotations. Counts are in `reports/PHASE-2.1-COLLECTION-PROGRESS.json`.

## What already worked

- Versioned examples, append-only events, schema checks, duplicate checks, and source-group splits from Phase 2.
- Synthetic origin cannot be confirmed, and the pilot stays out of a reported score.
- Known emails, separated phones, and 13–19 digit numbers are replaced before storage.
- The eleven business questions were already written down. They are now in the decision register and are still open.

## What changed

- A real example cannot be appended to a synthetic manifest, or the reverse.
- `confirmed` requires `annotation_source: human` and a `reviewer_id`. `model` may only `propose`. It cannot confirm or close a row.
- One reviewer event may supersede every open event. Until that happens, two different proposals stay active.
- `import_conversation` writes three real rows, one per existing task, with no label. The operator passes `source_group`. The code does not invent one and does not read a mailbox.
- `propose_label`, `mark_unlabeled`, `confirm_label`, and `leave_unresolved` append events. They do not edit the message.
- `scripts/report_collection_progress.py` writes the progress JSON. Real and synthetic counts are separate.
- The annotation guide now states the human-confirmation rule.

Assumption, recorded rather than treated as a policy: every authorized conversation is stored as three unlabeled task rows. Annotators mark `out_of_scope` or `missing_information` per task. That does not add a schema or a label.

## Operator workflow

1. Confirm the conversation may be stored. Do not connect a mailbox from this repository.
2. Assign `source_group` yourself. If the mailbox has no thread id, pick a local id that is not a name or an account number. Decision D-11 stays open for a future connector.
3. Delete names, addresses, account numbers, and government ids by hand. See the privacy review.
4. Run import. The function redacts email, phone, and long numbers, then appends three immutable examples.
5. Each annotator appends their own `proposed` event, or a null event with `ambiguous`, `missing_information`, or `out_of_scope`.
6. Compare active labels. More than one active label is an unresolved disagreement.
7. A reviewer either confirms one schema key and supersedes every open event, or leaves the label null.
8. Previous events remain in `annotations.jsonl`.

A model proposal is not a confirmation. Nobody, including this phase, confirms a label automatically.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\report_collection_progress.py
.\.venv\Scripts\python.exe -m pytest -q
```

Import is a function call, `s1local.data.intake.import_conversation`, aimed at `datasets/real/v0.1.0`. There is no UI and no API.

## Tests

`64 passed in 5.04s`, including Phase 0 and Phase 1. The new tests cover synthetic rejection, redaction before storage, three task rows, two annotators, an unresolved pair, human confirmation that keeps the old events, a null missing-information label, and a model event that cannot confirm.

## Current real labels

Confirmed real examples per class: all zero.

| Task | Keys | Confirmed |
| --- | --- | --- |
| `support.route` | refund, replacement, technical_support | 0, 0, 0 |
| `support.is_refund` | no, yes | 0, 0 |
| `support.urgency` | low, medium, high | 0, 0, 0 |

Research floors: 30 confirmed real source groups before a three-way split, and about 50 confirmed real rows per class before an initial evaluation. Both are unmet. `production_ready` is false. Meeting the floors later would still not be production readiness.

## Collection status

The intake path is operational for a person who already holds an authorized message. Collection has not started. The real dataset is empty.

Phase 3 was not started.
