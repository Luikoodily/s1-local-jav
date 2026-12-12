# Phase 2 annotation guidelines

Date: 2026-12-01. These rules quote the loaded schemas and the research notes. They do not add a refund policy, a queue priority, or a clock.

Every example in `datasets/pilot-synthetic/` is synthetic. It is not a customer ticket and it is not ground truth. A row becomes ground truth only when a person appends an annotation with `annotation_status: confirmed` on a `real` example.

`human_review` is not a label. Do not type it. Abstain, for a model, is `decision: null`. For a person, the same situation is a null label plus a flag.

## Shared rules

The input is the customer message after redaction, plus an optional `context` object. The research example of context is a subject line. Do not put the label word into the message to make the task easier.

Label the schema that is on the row. One row, one task. The same message may appear in three rows, one per task, with the same `source_group`.

A label must be a key in schema `1.0.0` for that task. Unknown keys, including `human_review` and `oos`, are rejected.

Statuses:

| Status | Label | Meaning |
| --- | --- | --- |
| `proposed` | required | A guess. Not ground truth. |
| `needs_human_confirmation` | must be null | The definition does not pick a class. |
| `confirmed` | required, and no review flag | A human reviewer accepts the label. `annotation_source` must be `human` and `reviewer_id` must be set. Illegal for `model`, `synthetic_author`, and `correction`. Illegal on synthetic rows. |
| `rejected` | must be null | The attempt was withdrawn. An explanation is required. |

Flags, any of which block confirmation:

- `ambiguous` — the text matches more than one written definition, or matches none cleanly, and no written rule breaks the tie.
- `missing_information` — the message does not contain the fact the definition asks about.
- `out_of_scope` — the message is not a support request these three schemas can name.
- `requires_human_review` — a person still has to accept or write the label.

Use `needs_human_confirmation` when you will not offer a class. Use `proposed` only when you are offering a class and you know it still needs a person. Do not confirm your own proposal in the same pass. A second pass, or a second person, confirms.

### Disagreements

1. Label blind to the other person.
2. If the labels differ, do not average them and do not pick the "safer" queue.
3. A named reviewer may append one human event that supersedes every disagreeing event, with `reviewer_id` set and an explanation that quotes the schema sentence. A `model` proposal cannot confirm itself. If the reviewer does not supersede every open event, the disagreement stays open.
4. If the reviewer cannot apply a written sentence, the label stays null. The guideline is the defect. Record that in the explanation.
5. About 10% of confirmed rows should be relabeled a week later, blind. That agreement is the ceiling. This pilot has no confirmed rows, so that measurement does not exist yet.

Corrections append a new event with `supersedes` set to the old event id. Do not edit the old line. Do not edit `input_text`. A changed message is a new example id.

### Redaction

Run the text through `redact_required` before it is stored. The stored text is the original wording for later review. Secrets are not kept beside it.

The function replaces an email, a phone number written with separators, and a 13–19 digit number. It does not detect names or postal addresses. Remove those by hand. Do not paste them into `explanation`.

Do not collect an account number, a full card number, or a government id to label these three tasks. The schema does not ask for them.

## support.route

Task id: `support.route`. Type: choice. Schema version: `1.0.0`.

Business purpose, as written: choose the queue for the message. The research goal is a personal router. No company, product line, or channel is named.

Instruction: "Which queue should handle this message?"

| Key | Schema sentence |
| --- | --- |
| `refund` | The sender wants money returned. |
| `replacement` | The sender wants a new item shipped. |
| `technical_support` | The product does not work. |

Input: redacted message body. Optional context subject. Output: one of the three keys, or a null label with a flag.

### Clear cases

Positive `refund`: "I was charged twice for the same order. Please return the extra payment." Money returned. No statement that a product failed. No request for a new item.

Positive `replacement`: "I ordered the wrong size. Please ship a new lid." A new item shipped. Wrong size is not "the product does not work."

Positive `technical_support`: "The app closes when I open settings." The product does not work. No money and no new item.

Negative for all three: "What is the weather in Chicago tomorrow?" `out_of_scope`, label null. Do not force it into `technical_support`.

### Edge cases

- "Please return my money." Matches `refund`. It does not match `replacement`. A first guess of `replacement` is a wrong proposal, not a second legal label. Correct it with a new event. Synthetic row `syn-g09-route` is that pattern and is still not confirmed.
- "The screen flickered once." Does not clearly say the product does not work. Label null, `ambiguous`. Synthetic row `syn-g08-route`.
- "Hello, I need help with my order." No queue fact. Label null, `missing_information`. Synthetic row `syn-g10-route`.

### Not decided

These stay null and `ambiguous` until a written rule exists. Do not invent the rule while labeling.

- The product does not work and the sender wants money.
- The product does not work and the sender wants a new item.
- The sender accepts either a refund or a replacement. Synthetic text: "The hinge broke. Send a replacement or refund the order. Either is fine."
- The message contradicts itself. Synthetic text: "Do not refund this order. Actually, please refund it."
- Billing, shipping status, and account access. No key exists. Do not file them under `technical_support`.
- A policy that always escalates some ticket type. The research says that is a separate field. The field is not defined. Do not use `human_review` as that field.

### When the model should abstain

Not a label. After a model exists: top probability under the calibrated threshold, or a kNN distance past the cutoff. The Phase 1 CLINC150 run showed a 10% error budget does not force abstention when the in-scope error is already lower. That fact is about CLINC150, not about these queues.

### When a person must review

- Any of the flags above.
- Any `proposed` row.
- Any disagreement.
- Any real row before it is `confirmed`.
- Every synthetic row. The validator rejects `confirmed` on `origin: synthetic`.

## support.is_refund

Task id: `support.is_refund`. Type: noul. Options, in order: `no`, then `yes`.

The research name for this question is `support.wants_refund`. The file id was not renamed. Treat them as the same question until a rename is approved. Do not create a second dataset.

Instruction: "Is the sender asking for a refund?"

| Key | Schema sentence |
| --- | --- |
| `no` | The sender is not asking for money back. |
| `yes` | The sender wants money returned. |

This is not the route. A replacement request is `no` when it does not ask for money. A route label is not copied in from this answer, and this answer is not inferred by a priority rule.

### Clear cases

Positive `yes`: "Please return my money."

Positive `no`: "I ordered the wrong size. Please ship a new lid." They ask for an item, not for money.

Negative / not a yes: "The app closes when I open settings." They do not ask for money. `no` matches the schema sentence. It is still only a proposal until a person confirms it.

Out of scope: the weather question. Label null, `out_of_scope`. Do not answer `no` just because money was not mentioned in a non-support message. The question assumes a sender of a support message.

### Edge cases

- "Send a replacement or refund the order." Both a money ask and a non-money ask. `ambiguous`, label null.
- "Do not refund this order. Actually, please refund it." `ambiguous`, label null.
- "Please return my money" after an earlier wrong proposal. Supersede the wrong event. Do not delete it.

### Not decided

- Partial refund, store credit, and "refund the shipping only." The schema says "money returned" and does not define these.
- A refund window or a maximum amount. The architecture note lists those as business rules this model does not own. No numbers exist. Do not encode one in the label.
- Whether a return shipment without the word money is `yes`. "Return" is not defined.

### Abstain and review

Same as the route. `yes` and `no` are the only labels. Uncertainty is a null label or, later, a null model decision. A person reviews every unconfirmed row.

## support.urgency

Task id: `support.urgency`. Type: score. `numeric_range` is `[0, 1]`. The stored label is a level key, not a free number. The score a model reports later is the expected level mapped into that range.

Loaded keys and sentences:

| Key | Schema sentence | Position |
| --- | --- | --- |
| `low` | Can wait. | first |
| `medium` | Should be handled soon. | middle |
| `high` | Needs a person now. | last |

The dataset note instead says `low`, `normal`, `blocking`. Those strings are not in the schema. Do not write them into the file. Whether to rename is an open decision.

### Clear cases

Positive `low`: "No rush, it can wait." The words match "Can wait."

Positive `high`: "I need a person on this now." The words match "Needs a person now."

The middle sentence "Should be handled soon" has no clock. Do not treat "this week" as `medium` by default.

### Edge cases

- No time words. "The app closes when I open settings." Label null, `missing_information`. Silence is not defined as `low`.
- "Can you look this week?" One draft said `medium`, another said `low`. Both are guesses. Synthetic row `syn-g08-urgency` keeps both events. Neither is confirmed.
- Urgency does not change the route. A message can be `high` and `technical_support`, or `low` and `refund`, only when each schema sentence matches on its own.

### Not decided

- The boundary between "can wait," "soon," and "now" in hours.
- Safety, legal, or outage escalations. No such class is written. Do not invent one and do not hide it inside `high`.
- What to do when the route itself is unlabeled. Leave urgency null when the time words are also absent. Do not invent a bundle rule.

### Abstain and review

A model abstains on the distribution over the three levels. It does not emit `human_review`. A person reviews when the clock is missing, when two people pick different levels, or when the row is still `proposed`.

## Invalid inputs

Reject or send back, do not store as confirmed:

- Empty text.
- A label outside the schema, including `human_review`.
- A second example id.
- The same task, the same redacted text, and the same context as an existing row.
- An email, a separated phone number, or a 13–19 digit number left in the text.
- `confirmed` on a synthetic row.
- `confirmed` together with `ambiguous`, `missing_information`, `out_of_scope`, or `requires_human_review`.
- A `proposed` label on a row marked ambiguous, missing, or out of scope. Offer no class in that case.
- An edit that changes `input_text` in place.

## Synthetic versus real

| | Synthetic pilot | Real tickets |
| --- | --- | --- |
| Directory | `datasets/pilot-synthetic/v0.1.0/` | `datasets/real/` |
| `origin` | `synthetic` | `real` |
| Who may confirm | nobody | a person |
| Reported test score | never | only after the split rules pass |
| Mixing in one file | rejected | rejected |

The pilot sentences in this guide are synthetic. They are marked in the dataset with `origin: synthetic` and `annotator_id: synthetic-draft` or `synthetic-draft-b`.
