# Phase 2 dataset design

Date: 2026-12-01. No model was trained. Phase 1 metrics were not changed. Research files were not changed.

Frozen MiniLM plus logistic regression is a reasonable first encoder for a closed intent set. That was measured on CLINC150. It is not evidence about these three support tasks. The research note says the same: a public intent win does not validate this router.

## Contracts

The schema files stay at version `1.0.0`. Option text was not rewritten, because a text change is a version bump and the missing rules are not ours to invent.

### support.route

| Item | Contract |
| --- | --- |
| Task id | `support.route` |
| Purpose | Pick a queue. Research: a personal routing task. |
| Type | choice, head `fixed_label` |
| Input | Redacted message. Optional `context` object. The research sample context is `subject` and the body is the message. |
| Output | `refund`, `replacement`, or `technical_support`. Or no label. |
| Definitions | The three schema sentences only. See the annotation guide. |
| Boundaries | One sentence must match and the others must not. Overlap is unlabeled. |
| Ambiguous | Two queues match, the text contradicts itself, or a one-off fault does not say the product does not work. |
| Abstain | Model only, later: `decision: null`, `requires_review: true`. Not a class. |
| Human review | Every unconfirmed row, every flag, every disagreement. |
| Valid input | A non-empty redacted message and a real task id. |
| Invalid input | Empty text, `human_review`, a fourth queue, an unredacted email or card number. |

### support.is_refund

| Item | Contract |
| --- | --- |
| Task id | `support.is_refund` |
| Research name | `support.wants_refund`. Not renamed. |
| Purpose | Answer whether the sender is asking for money back. |
| Type | noul. Keys `no`, then `yes`. |
| Input | Same message and context as the route row. Same `source_group`. |
| Output | `no` or `yes`, or no label. |
| Definitions | Schema sentences. `no` is "not asking for money back," not "a negative route." |
| Boundaries | A replacement ask without a money ask matches `no`. A non-support message is out of scope, not an automatic `no`. |
| Ambiguous | Both a money ask and a refusal, or both a refund and a replacement. |
| Abstain | Same null-decision rule. Noul confidence, when a model exists, is `abs(2 * p_yes - 1)`. |
| Human review | Same as the route. |
| Valid / invalid | Same shape rules. `yes` then `no` is an illegal option order and the schema loader already rejects it. |

### support.urgency

| Item | Contract |
| --- | --- |
| Task id | `support.urgency` |
| Purpose | Grade how soon a person is needed. |
| Type | score. Levels `low`, `medium`, `high`. Range `[0, 1]`. |
| Input | Same message and group. |
| Output | One level key, or no label. The future numeric score is the expected level mapped into `[0, 1]`, not a number the annotator types. |
| Definitions | "Can wait." "Should be handled soon." "Needs a person now." |
| Boundaries | Explicit wait language, or an explicit ask for a person now. No clock is defined, so "soon" is not a default for "this week." |
| Ambiguous | Two annotators pick different levels and the schema sentence does not decide. |
| Missing | No time words. Silence is not `low`. |
| Abstain | Null decision on the level distribution. |
| Human review | Missing clock, disagreement, or any unconfirmed proposal. |
| Name conflict | Research levels are `low`, `normal`, `blocking`. Those keys are not loaded. |

Head `fixed_label` stays. The architecture example still says `cross_encoder` for the route. The final recommendation for v1 is a fixed head. This phase does not switch the head.

## Record format

Dataset version on the pilot: `0.1.0`. Origin: `synthetic`.

Two files, plus a manifest:

- `examples.jsonl` — immutable inputs.
- `annotations.jsonl` — append-only events.
- `manifest.json` — version, origin, schema versions, counts, sha256 of each JSONL.

Example fields: `example_id`, `task_id`, `schema_version`, `dataset_version`, `origin`, `input_text`, `context`, `source_group`, `created_at`.

Annotation fields: `event_id`, `example_id`, `label`, `annotation_status`, `annotation_source`, `annotator_id`, `reviewer_id`, `annotated_at`, `explanation`, `ambiguous`, `missing_information`, `out_of_scope`, `requires_human_review`, `supersedes`.

`source_group` is the thread, customer, or source id. Rows that share it stay in one split. The current label is the active event: an event not named by another event's `supersedes`. Two active labels that differ are a disagreement. The old event stays in the file.

Templates: `datasets/templates/example.template.json` and `datasets/templates/annotation.template.json`.

Real rows go in `datasets/real/` only. That directory has no rows.

## Collection workflow

1. Redact the message. Drop names and street addresses by hand.
2. Append one example per task. Reuse `source_group` for the thread. Never reuse `example_id`.
3. Append an annotation. `proposed` if a schema sentence fits. `needs_human_confirmation` with a null label if it does not.
4. A second person reviews. Agreement becomes `confirmed` in a new event that supersedes the proposal. Disagreement follows the guideline. The reviewer does not edit the example file.
5. `scripts/validate_dataset.py` checks the directory against the schema registry.

The validator rejects a bad label, a duplicate id, a duplicate state, a mixed origin, a hash or version mismatch, a leftover email or card number, a confirmed synthetic row, and a split that puts one group or one text on both sides of a cut. It reports, without rejecting the file, an unreviewed row, a disagreement, an unresolved flag, and a class below 50 confirmed rows.

## Splits and quality

Research split for a large personal set: by time, then drop near-duplicates across the cut, and keep a thread on one side. Fractions named there, for about 800 rows: 70% train, 15% calibration, 15% test. This code uses those fractions on **source groups**, and only when at least 30 groups are confirmed real rows. Below that, confirmed groups stay in `pool`. No test file is written. The research is explicit that 50 rows per class should not be cut into three fat splits.

Synthetic origin never enters `train`, `validation`, `test`, or `pool`. Those groups are `held_out` with reason `not_real`.

Ambiguous rows, missing rows, out-of-scope rows, and disagreements are `held_out` with the whole group, even when a sibling row in the thread looks clear.

Out-of-scope is a flag and a held-out bucket. It is not a trained class.

Quality floors, from the research planning table, not from a measurement:

- About 50 confirmed rows per class before a pilot is worth a look.
- About 200 per class before a fine-tune discussion.
- A few hundred calibration rows before an unattended action. Until then the research says ship review-only.

This repository does not claim the pilot measures real-world accuracy. Confirmed count is zero.

Near-duplicate wording across a future cut is not fully automated. Exact normalized text plus context is rejected as `duplicate_state`. Paraphrase leakage still needs a person.

## Pilot

Built by `scripts/build_pilot_synthetic.py` into `datasets/pilot-synthetic/v0.1.0/`. Ten synthetic threads, three tasks each. Counts and the disagreement are in the quality report. None of the proposals are ground truth.

## Unresolved decisions

These block a real label policy. They do not block collecting redacted text.

1. Urgency keys: keep `low` / `medium` / `high`, or adopt `low` / `normal` / `blocking`?
2. Rename `support.is_refund` to `support.wants_refund`, or keep the loaded id?
3. When two route sentences match, which key wins? No priority is written.
4. Is an exchange that uses the word "return" but not "money" a replacement?
5. Is a message with no time words `low`, or unlabeled? The guide leaves it unlabeled.
6. What durations separate "can wait," "soon," and "now"?
7. Refund window, partial refund, store credit, amount limits. Explicitly out of the model in the architecture note, and no numbers were given.
8. The policy-escalate field: id, ticket types, and labels are unwritten.
9. Cost matrix and `review_cost` are unwritten. The probability threshold remains the only implemented fallback.
10. Product, company, channel, and language are unwritten. The sample sentences are English.
11. Names and postal addresses are not covered by the redactor.
12. Which id is `source_group` when the mailbox has no thread id?
13. Are billing, shipping status, and login in scope? No option exists. The guide marks them out of scope rather than inventing a queue.
14. The research says to add the yes/no and urgency fields only after the route has a test report. The files for all three exist because this phase required them. That is not permission to train them.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\build_pilot_synthetic.py
.\.venv\Scripts\python.exe scripts\validate_dataset.py datasets\pilot-synthetic\v0.1.0 --report reports\phase-2-pilot-quality.json
.\.venv\Scripts\python.exe -m pytest -q
```

Phase 3 was not started.
