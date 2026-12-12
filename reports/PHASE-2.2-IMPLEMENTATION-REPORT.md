# Phase 2.2 implementation report

Phase 2.2 adds the operator command for real intake and annotation. No model was trained. Schemas stayed at 1.0.0. Phase 0 and Phase 1 artifacts were not modified. No conversation was written into `datasets/real/v0.1.0/`.

## What already worked

Phase 2.1 intake already did the storage work:

- `import_conversation` requires an operator `source_group`, redacts text, rejects a non-string context, refuses a repeated source group, and writes three unlabeled examples.
- Examples are append-only. Annotations are append-only.
- `propose_label` can record a human or model proposal and always sets `requires_human_review`.
- `confirm_label` writes a new human event with `reviewer_id` and supersedes every active event. A model event cannot be confirmed.
- `mark_unlabeled` records `ambiguous`, `missing_information`, or `out_of_scope` with a null label.
- `collection_progress` counts the real directory and the synthetic pilot separately.
- Redaction replaces email addresses, separator phone numbers, and 13–19 digit numbers. Names, postal addresses, short account numbers, and government ids are not detected.
- The committed real dataset was already empty: 0 source groups, 0 examples, 0 annotations.

The missing piece was an operator command that shows the redacted text and refuses to write unless storage is authorized and the redaction is accepted.

## What this phase added

`scripts/collect.py` is the operator command. `src/s1local/data/ops.py` holds the preview and the annotation helpers. Preview does not touch disk.

Import writes only when both `--authorized` and `--confirm-save` are present. Otherwise it prints the redacted message, the automatic replacement counts, and the manual-review list, then exits 3.

`progress` prints the count dashboard and writes `reports/PHASE-2.2-COLLECTION-PROGRESS.json`. The same payload refreshes the Phase 2.1 progress file. Customer text is not in that payload.

Assumptions:

- Confirmation is two flags, not a terminal prompt. A prompt would hang a paste and cannot be tested.
- If `--created-at` or `--annotated-at` is omitted, the clock is UTC to the second.
- Duplicate protection is the source group id. Message text is not hashed. The same thread must keep the same id.
- `--dataset` exists so tests can use a temporary directory. The progress command ignores it and reads the project datasets.
- `progress` does not count a proposal as confirmed. A model proposal remains `proposed` after a later human confirmation; the confirmation is a separate event.

## Commands

Working directory:

```powershell
cd "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\s1-local"
```

Preview, then save:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py import `
  --source-group thread-01 `
  --subject "Extra charge" `
  --message-file .\inbox\thread-01.txt

.\.venv\Scripts\python.exe scripts\collect.py import `
  --source-group thread-01 `
  --subject "Extra charge" `
  --message-file .\inbox\thread-01.txt `
  --authorized `
  --confirm-save
```

Annotate and confirm one task:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py list-unannotated

.\.venv\Scripts\python.exe scripts\collect.py propose `
  --example-id thread-01-route `
  --label refund `
  --annotator person-a `
  --event-id thread-01-route-a `
  --explanation "The schema sentence matches money returned."

.\.venv\Scripts\python.exe scripts\collect.py confirm `
  --example-id thread-01-route `
  --label refund `
  --reviewer person-c `
  --event-id thread-01-route-ok `
  --explanation "The schema sentence matches money returned."
```

The other two tasks need their own example ids and event ids. Ambiguity, missing information, and out of scope use `mark`. Disagreements and history:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py mark `
  --example-id thread-01-urgency `
  --reason missing_information `
  --annotator person-a `
  --event-id thread-01-urgency-e1 `
  --explanation "No time words."

.\.venv\Scripts\python.exe scripts\collect.py disagreements
.\.venv\Scripts\python.exe scripts\collect.py history --example-id thread-01-route
.\.venv\Scripts\python.exe scripts\collect.py progress
```

## Current real dataset

No authorized customer conversation was supplied. None was invented.

Confirmed real examples per class, all zero:

| Task | Class | Confirmed |
| --- | --- | ---: |
| support.route | refund | 0 |
| support.route | replacement | 0 |
| support.route | technical_support | 0 |
| support.is_refund | no | 0 |
| support.is_refund | yes | 0 |
| support.urgency | low | 0 |
| support.urgency | medium | 0 |
| support.urgency | high | 0 |

Research floors: 30 confirmed real source groups before a three-way split, and 50 confirmed real examples per class before an initial evaluation. Both are unmet. `production_ready` is false. The synthetic pilot remains 30 examples and 0 confirmed, and it is not part of the real counts.

## Tests

Full suite: 66 passed in 6.35 seconds. Temp files used `D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp`.

New tests cover preview-without-save, both confirmation flags, a repeated source group, a missing source group, a non-string context, an invalid label, a model proposal that stays proposed, a human reviewer confirmation, annotation history without the message, independent task rows, missing information, and a disagreement listing. Earlier tests still cover synthetic isolation and residual unredacted email.

## Remaining blockers

- No authorized real conversation has been provided.
- Eleven business decisions in `reports/PHASE-2.1-DECISION-REGISTER.md` are still unresolved. Collection can start. Those decisions are not treated as settled policy.
- Split eligibility and initial-evaluation eligibility stay false until the floors above are met with human-confirmed real rows.

Phase 3 was not started.
