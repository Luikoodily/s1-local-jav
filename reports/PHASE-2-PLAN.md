# Phase 2 plan

Date: 2026-12-01. Dataset design only. No training, no new model, no Phase 3.

## What the research already fixes

- `support.route` is a choice. Keys: `refund`, `replacement`, `technical_support`. `human_review` is not a key. Abstain is `decision: null`.
- A yes/no refund question and a three-level urgency question are separate fields on the same state. Research names the yes/no field `support.wants_refund`. The loaded schema id is `support.is_refund`. This phase does not rename it.
- Urgency in `08-dataset-and-training-strategy.md` is `low`, `normal`, `blocking`. The loaded schema is `low`, `medium`, `high` on `[0, 1]`. This phase does not change those keys. The conflict is recorded for a decision.
- Option text is the definition that exists today. Refund windows, amount limits, and queue priority are not written. This phase does not invent them.
- Real rows are split by time and by thread. Synthetic rows never enter a reported test score.
- A pilot that is not about 50 hand labels per class does not get a three-way split. The floor used here is 30 source groups of confirmed real rows before train, validation, and test are cut.
- Confirmed labels are the only training candidates. A proposal is not ground truth.

## What this phase builds

- Versioned example file plus an append-only annotation log.
- Validation against the existing schemas.
- Duplicate, conflict, redaction, and split checks.
- A synthetic pilot, origin `synthetic`, none of it `confirmed`.
- Guidelines and the two other Phase 2 reports.

## What this phase does not change

- Schema JSON files.
- Phase 0 and Phase 1 reports and `exp0-clinc150-metrics.json`.
- Research documents.
- Encoder weights. No fit, no download.
