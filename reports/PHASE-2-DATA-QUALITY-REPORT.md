# Phase 2 data quality

Date: 2026-12-01. Measured by `scripts/validate_dataset.py` on `datasets/pilot-synthetic/v0.1.0/`. Machine-readable copy: `reports/phase-2-pilot-quality.json`.

This pilot is synthetic. It is not a sample of customers. Confirmed labels: 0. It does not estimate real-world accuracy.

## Files

| File | Check |
| --- | --- |
| `examples.jsonl` | 30 rows. sha256 `98799b8525c9039be897d25b49ad1750509dcdd10c8e0c9ac9297c11bca031aa` |
| `annotations.jsonl` | 32 events. sha256 `3288f5c29bbe253ef55f6d70fb0adf663848a0076f38bd7c8d54e2a8ab93d799` |
| `manifest.json` | version `0.1.0`, origin `synthetic`, both score flags false |

`structurally_valid`: true. No blocking issue. `ready_for_training`: false. `eligible_for_reported_score`: false.

`ready_for_real_collection` is true because the files parse, the hashes match, and no label or origin rule is broken. `datasets/real/` has no tickets. The flag does not mean a real corpus exists.

## What the 30 rows contain

Ten synthetic threads, three tasks each. Every row has `requires_human_review: true`. None are `confirmed`.

Active proposed labels (a superseded guess is not counted):

| Task | Active proposals |
| --- | --- |
| `support.route` | refund 2, replacement 1, technical_support 2 |
| `support.is_refund` | no 4, yes 2 |
| `support.urgency` | low 2, medium 1, high 1 |

The other rows have a null label: ambiguous, missing time or queue facts, or out of scope. The weather thread is the out-of-scope set. It is not a class.

One disagreement is open: `syn-g08-urgency`, labels `low` and `medium`, neither superseded. The schema has no clock for "this week."

One correction is stored, not deleted: `syn-g09-route` proposed `replacement`, then a later event superseded it with `refund`. Both lines are in the log. The active proposal is `refund`. It is still not confirmed.

## Checks

| Check | Result |
| --- | --- |
| Invalid label, forbidden `human_review`, duplicate id, duplicate state | none in the pilot |
| Mixed origin, schema version drift, hash mismatch | none |
| Unredacted email, phone, or long card number | none |
| Synthetic row marked confirmed | none, and the validator rejects that case |
| Annotation disagreement | 1 review issue |
| Unresolved review flag | 31 review issues, one per active event |
| Confirmed rows per class | 0. Floor used for a later look is 50. Three `insufficient_examples` issues. |
| Split | 30 `held_out`. Reason: origin is synthetic, so the group cannot enter train, validation, test, or pool. |

No train, validation, or test file was written. A cut of those three requires at least 30 source groups of confirmed real rows. The tests build that situation in memory. The pilot is below the floor on purpose.

## Tests

`61 passed in 3.33s`. The Phase 0 and Phase 1 tests are in that run. The new tests cover serialization, missing fields, invalid and forbidden labels, duplicate ids, duplicate states, origin mixing, synthetic confirmation, redaction, append-only corrections, split isolation, the small-split refusal, and the pilot hash.

## Before any training

- A person confirms real rows. Proposals in this pilot do not count.
- Resolve or keep null the open disagreement. Do not average `low` and `medium`.
- Answer the unresolved rules in the design report, or keep leaving those messages unlabeled.
- Reach the written floors before a three-way split or an unattended action.
- Keep synthetic files out of `datasets/real/` and out of any reported score.
