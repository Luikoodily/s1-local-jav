# Phase 2.3 collection session

Date: 2026-12-02. No model was trained. No mailbox, CRM, or external service was contacted. No customer message was invented.

This session verified the intake path and recorded the baseline. It did not collect a conversation. No authorized file was in the project, and none was attached to the session request.

## Baseline, measured this session

Command: `.\.venv\Scripts\python.exe scripts\collect.py progress`. Exit 0.

Real `datasets/real/v0.1.0/`:

| Item | Count |
| --- | ---: |
| Conversations supplied | 0 |
| Source groups | 0 |
| Examples | 0 |
| Proposed annotations | 0 |
| Confirmed annotations | 0 |
| Unresolved disagreements | 0 |
| Missing-information examples | 0 |
| Ambiguous examples | 0 |
| Out-of-scope examples | 0 |
| Duplicate failures | 0 |
| Redaction failures | 0 |
| Blocking issues | 0 |

Confirmed examples per class, all zero:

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

`class_imbalance` is false because every class is zero. That is an empty set, not a balanced set.

`three_way_split_threshold_met` is false. `initial_evaluation_threshold_met` is false. `production_ready` is false.

Manifest on disk: `origin` real, `example_count` 0, `annotation_count` 0, both file hashes `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (empty file), `created_at` `2026-12-02T06:30:00+00:00`. `examples.jsonl` and `annotations.jsonl` are empty. `eligible_for_reported_score` and `eligible_for_training` are false.

Synthetic pilot, counted separately: 10 source groups, 30 examples, 32 annotation events, 0 confirmed, 1 unresolved disagreement (`syn-g08-urgency`, low vs medium), all 30 rows `held_out`. It was not imported into the real directory.

## Validation

`scripts/validate_dataset.py datasets/real/v0.1.0` exited 0. `structurally_valid` true. `ready_for_training` false. `ready_for_real_collection` true means the files are well formed. It does not mean a conversation has been stored. The only issues are three `insufficient_examples` notes, severity `review`: each task is under the floor of 50 confirmed examples in its smallest class (current smallest class is 0).

`scripts/validate_dataset.py datasets/pilot-synthetic/v0.1.0` exited 0. `structurally_valid` true. `ready_for_training` false. Its review issues are unresolved proposals, one disagreement, and the same empty confirmed-class floor. Those issues stay in the pilot.

## What was checked against the code

The Phase 2.1 and Phase 2.2 reports match the functions that are loaded:

- `import_conversation` requires the operator's `source_group`, redacts the message, rejects a repeated source group, and writes three unlabeled rows: `support.route`, `support.is_refund`, `support.urgency`. It does not write an annotation.
- `preview_import` does not write. `save_import` writes only when `authorized` and `confirm_save` are both true. `scripts/collect.py import` exits 3 and prints `not saved` unless `--authorized` and `--confirm-save` are both present.
- Schemas are still `1.0.0`. Route keys are `refund`, `replacement`, `technical_support`. Refund keys are `no`, `yes`. Urgency keys are `low`, `medium`, `high`.
- `propose_label` can store `human` or `model` and always sets `requires_human_review`. `confirm_label` appends a new event with `annotation_source` `human` and `reviewer_id`. A model event cannot be that confirming event.
- `mark_unlabeled` stores a null label with `ambiguous`, `missing_information`, or `out_of_scope`.
- Annotation history is append-only. Import does not rewrite a stored message.

The annotation guide says: do not confirm your own proposal in the same pass. A second pass, or a second person, confirms. The code does not compare `reviewer_id` with the earlier `annotator_id`. This session did not add that check and did not confirm any row. When a file arrives, this project will not run `confirm`. A person runs it, in a later pass, with `--reviewer` set to that person.

## Decisions still open

D-01 through D-11 in `reports/PHASE-2.1-DECISION-REGISTER.md` are unchanged. No refund policy, queue precedence, urgency clock, cost matrix, escalation field, or product rule was added.

Until those are decided, a row that does not match one written schema sentence stays null: `ambiguous` when two sentences match, `missing_information` when the message is silent, `out_of_scope` when the three schemas cannot name the request. Silence is not `low`. The word "return" alone is not `refund` or `replacement`.

## External files supplied, not collected

The operator pointed at two files and asked to use them to test the system. Both were read. Neither was imported. `datasets/real/v0.1.0/` is still empty. No label was proposed or confirmed from either file. No model was trained.

`D:\Downloads\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`

- 26,872 rows. Columns: `flags`, `instruction`, `category`, `intent`, `response`.
- 11 categories, 27 intents. This is a generated training sample. 13,041 rows contain `{{...}}` slots. Those slots are not customer identifiers from this project.
- Instruction text: the redactor found a long number in 8 rows. No email and no phone in the instruction column.
- Response text: 55 emails and 1 phone. Responses are agent replies, not the customer message the three tasks label.
- Word overlap with the loaded schemas, instruction column only: `refund` 1,399; `money back` 209. No instruction contained `money returned`, `replacement`, `new item`, `does not work`, `not working`, `urgent`, or `asap`.
- Intent names such as `get_refund` (997), `track_refund` (998), and `check_refund_policy` (997) are not schema keys. Mapping them onto `support.route` or `support.is_refund` would invent D-04 and D-07. They were not mapped.

`D:\Downloads\sample.csv`

- 93 rows. Columns: `tweet_id`, `author_id`, `inbound`, `created_at`, `text`, `response_tweet_id`, `in_response_to_tweet_id`.
- 49 inbound, 44 outbound, 42 author ids. This is a bundle of public support posts, not one conversation, and not a mailbox export from this project.
- The redactor found 0 emails, 0 phones, and 0 long numbers. After redaction, 3 digit runs remain (lengths 7, 7, and 11). 92 texts contain `@`. 26 contain a URL. Handles, short numbers, and links are manual-review items. They were not copied into this report.
- No `source_group` was supplied. The importer will not invent one per post.

These files can exercise a later, separate synthetic or external corpus. They cannot fill the real dataset, and they cannot confirm a label.

## Operator tasks before the next session

Collection stops here until all of the following are true:

1. Put one conversation in a UTF-8 text file, for example `inbox\thread-01.txt`. One file, one conversation. If a file holds several threads, split them before import.
2. State that this conversation may be stored and used for this project. That statement is the authorization. A file drop alone is not authorization.
3. Supply `source_group` yourself. Pattern: `^[a-z0-9][a-z0-9._-]{0,80}$`. Do not use a name or an account number. One conversation keeps one id. Do not reuse an id for a different conversation.
4. Optional subject line, as text only.
5. Remove names, postal addresses, short account or order numbers, and government ids from the file before preview. The redactor does not detect those.

After that, the next session previews with `scripts/collect.py import` and does not pass `--confirm-save` until the redacted text has been shown and accepted. Save uses the existing command. It does not bypass validation. The three tasks are annotated separately. A model proposal, if any, stays `proposed`.

## Remaining blockers

- Zero authorized customer conversations. The Bitext sample and the 93-row public post file were inspected and left outside `datasets/real/`.
- Confirmed real source groups are 0. The three-way split floor is 30.
- Confirmed real examples per class are 0. The initial-evaluation floor is 50.
- D-01 through D-11 are open. Open rows cannot be treated as decided policy.

Phase 3 was not started.
