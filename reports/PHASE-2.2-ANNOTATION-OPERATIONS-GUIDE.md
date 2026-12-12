# Phase 2.2 annotation operations

Operator commands for one authorized support conversation. Run them from the project directory in Windows PowerShell. The importer does not connect to a mailbox, CRM, or any other service.

```powershell
cd "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\s1-local"
```

`datasets/real/v0.1.0/` is the real dataset. `datasets/pilot-synthetic/v0.1.0/` is the synthetic pilot. Do not import a real conversation into the pilot, and do not copy a pilot row into the real dataset.

## Import a conversation

Put the message in a text file. The file is read once for redaction. It is not the stored record.

Choose `source_group` yourself. Use the thread id you already have. The command does not invent one. The id must match `^[a-z0-9][a-z0-9._-]{0,80}$`. The same conversation keeps the same id. A second import of that id is refused. The importer does not compare message text, so a new id for the same thread would create a second group. Do not do that.

Preview first. This writes nothing.

```powershell
.\.venv\Scripts\python.exe scripts\collect.py import `
  --source-group thread-01 `
  --subject "Extra charge" `
  --message-file .\inbox\thread-01.txt
```

The preview prints the redacted message, the redacted subject, any automatic replacements, and the three example ids it would create: `thread-01-route`, `thread-01-is_refund`, and `thread-01-urgency`. Exit code 3 means not saved.

Automatic replacement covers an email address, a phone number that contains separators, and a 13–19 digit number. It does not cover names, postal addresses, short account or order numbers, or government ids. If any of those remain, edit the message file and preview again. Do not save a preview you would not show to another reviewer.

Save only after both checks:

- `--authorized` means you are allowed to store this conversation.
- `--confirm-save` means you reviewed the redacted text.

```powershell
.\.venv\Scripts\python.exe scripts\collect.py import `
  --source-group thread-01 `
  --subject "Extra charge" `
  --message-file .\inbox\thread-01.txt `
  --authorized `
  --confirm-save
```

The stored message is the redacted text. The three rows have no label. Examples are not rewritten later. Annotations are appended.

`--subject` is optional. If you pass it, it must be text. A non-text context value is rejected.

## Annotate the three tasks separately

Each example has its own event log. A route label does not label `support.is_refund` or `support.urgency`.

Legal labels:

- `thread-01-route`: `refund`, `replacement`, `technical_support`
- `thread-01-is_refund`: `no`, `yes`
- `thread-01-urgency`: `low`, `medium`, `high`

List rows that have no annotation yet:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py list-unannotated
```

Propose a label. A proposal is not a confirmation. `--source model` stays `proposed` and cannot become the confirming event.

```powershell
.\.venv\Scripts\python.exe scripts\collect.py propose `
  --example-id thread-01-route `
  --label refund `
  --annotator person-a `
  --event-id thread-01-route-a `
  --explanation "The schema sentence matches money returned."
```

Repeat with a different `--event-id` and `--example-id` for the other two tasks.

If the sentence does not pick one class, do not guess. Mark the example and leave the label empty:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py mark `
  --example-id thread-01-urgency `
  --reason missing_information `
  --annotator person-a `
  --event-id thread-01-urgency-e1 `
  --explanation "No time words."
```

`--reason` is one of `ambiguous`, `missing_information`, or `out_of_scope`.

Use `ambiguous` when more than one class matches. Use `missing_information` when the message is silent on the question. Use `out_of_scope` when the message is not a support decision for that task. Silence is not `low` urgency. Overlap is not a route class.

## Disagreement and confirmation

A second person proposes with their own event id. If the active labels differ, list them:

```powershell
.\.venv\Scripts\python.exe scripts\collect.py disagreements
```

Only a human reviewer confirms. The confirmation is a new event. It records `annotation_source=human` and `reviewer_id`. It supersedes every active event. Older events stay in the file.

```powershell
.\.venv\Scripts\python.exe scripts\collect.py confirm `
  --example-id thread-01-route `
  --label refund `
  --reviewer person-c `
  --event-id thread-01-route-ok `
  --explanation "The schema sentence matches money returned."
```

The reviewer id and the annotator id on that event are the same person. A model proposal is history after this event. It is not the confirmation.

Read the event log. This printout has no customer message.

```powershell
.\.venv\Scripts\python.exe scripts\collect.py history --example-id thread-01-route
```

## Collection progress

```powershell
.\.venv\Scripts\python.exe scripts\collect.py progress
```

This prints counts and writes `reports/PHASE-2.2-COLLECTION-PROGRESS.json`. It also refreshes `reports/PHASE-2.1-COLLECTION-PROGRESS.json` from the same payload. The report has no message text. Real counts and synthetic counts are separate fields.

`progress` reads the project datasets. `--dataset` does not redirect it.

A three-way split needs 30 confirmed real source groups, no unresolved disagreement, and no blocking quality issue. Initial evaluation needs 50 confirmed real examples for every class. `production_ready` stays false. The synthetic pilot does not count toward either floor.

## What this command will not do

It will not train, download a model, call an external LLM, or confirm a label by itself. It will not change the schema files. It will not fill `datasets/real/v0.1.0/` with an invented conversation.
