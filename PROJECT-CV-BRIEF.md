# Project brief for a CV-writing agent

Use this file as the source of truth when adding this project to a CV, resume, portfolio, or LinkedIn project entry.

Write from the facts below. Do not invent users, employers, production traffic, revenue, latency SLAs, or a deployed support product. If a claim is not listed here, leave it out.

## What this project is

**Name:** S1 Local (System One decision engine)

**Path:** `D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\s1-local`

**Kind:** Personal R&D project. A local machine-learning system that turns a piece of text into a typed decision, with calibrated probabilities and an explicit refusal when the model should not act.

**Purpose:** Build a small decision model that does not only predict a class. Given an input state and a schema of legal answers, it returns probabilities, a confidence score, and either an action or an abstention that sends the case to a person.

The intended later use is support routing. Three tasks are defined:

- `support.route` — which queue should handle the message: `refund`, `replacement`, or `technical_support`
- `support.is_refund` — whether the sender is asking for money back: `no` or `yes`
- `support.urgency` — how urgent the message is: `low`, `medium`, or `high`

Those three tasks are designed and ready for human labeling. They are not a trained support model yet. No real customer conversation has been stored, and no support model has been trained.

## What was actually built

- A typed schema registry for three answer kinds: `choice`, `noul` (yes/no), and `score`.
- Deterministic state serialization and label validation.
- Decision math: stable softmax, choice confidence, yes/no confidence, and an expected ordinal score.
- Temperature scaling so probabilities can be calibrated on held-out or out-of-fold logits.
- A threshold policy that can abstain. Abstention sets the decision to null and marks the case for human review. `human_review` is an action, not a class.
- A statistical threshold path using a Clopper-Pearson bound. A point estimate is not treated as a guarantee.
- Experiment 0: a frozen `sentence-transformers/all-MiniLM-L6-v2` encoder plus logistic regression, compared with TF-IDF plus logistic regression and a majority baseline, on CLINC150.
- Out-of-scope detection with cosine k-nearest neighbors on the frozen embeddings.
- A versioned decision-dataset format, annotation rules, split rules, and a synthetic pilot that is marked synthetic and is not training data.
- A real-data intake path: redaction, operator authorization, preview before save, three unlabeled task rows per conversation, append-only annotations, and a rule that only a human reviewer can confirm a label.
- A Windows command-line collection workflow in `scripts/collect.py`.
- An automated pytest suite. At the Phase 2.2 checkpoint, 66 tests passed.

## Measured result that may be quoted

Quote these only as Experiment 0 on the public CLINC150 intent dataset. Do not present them as support-routing accuracy.

Dataset: CLINC150, 150 intents, CC BY 3.0, Larson et al., EMNLP-IJCNLP 2019. Official splits: 15,000 train, 3,000 validation, 4,500 test, plus out-of-scope splits.

Frozen MiniLM plus logistic regression, official in-scope test split, after temperature scaling:

| Model | Test accuracy | Test macro F1 | Test NLL after temperature | Test ECE after temperature |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0.0067 | 0.0001 | 5.0106 | 0.0124 |
| TF-IDF + logistic regression | 0.9067 | 0.9059 | 0.3811 | 0.0163 |
| Frozen MiniLM + logistic regression | 0.9411 | 0.9408 | 0.2051 | 0.0124 |

Other measured figures for the MiniLM model:

- Test NLL before temperature: 0.5386. After temperature: 0.2051.
- Test ECE before temperature: 0.2721. After temperature: 0.0124.
- Test Brier after temperature: 0.0879.
- Temperature: 0.3835, fit on train out-of-fold logits only.
- Out-of-scope AUROC: 0.9635, using cosine distance to 10 nearest in-scope training embeddings.
- At the frozen distance cutoff, 806 of 1,000 official test out-of-scope rows were flagged, and 192 of 4,500 in-scope test rows were flagged.
- The encoder was frozen. It was not fine-tuned.
- The official rerun took 72.109 seconds.

Source of these numbers: `reports/PHASE-1-EXPERIMENT-0-REPORT.md` and `reports/exp0-clinc150-metrics.json`.

## Stack

- Python 3.12.10
- PyTorch 2.9.1 with CUDA 12.8
- transformers 5.24.1
- scikit-learn 1.9.1
- NumPy, Pydantic, PyYAML, pytest
- Local GPU used for the environment check: NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB
- No web API, no ONNX export, no external LLM, no fine-tuning

## Current status

Phases 0, 1, 2, 2.1, 2.2, and 2.3 are complete as research steps. Phase 3 has not started.

The real dataset at `datasets/real/v0.1.0/` is empty: 0 conversations, 0 examples, 0 confirmed labels. The synthetic pilot has 30 examples and 0 confirmed labels. It must not be described as real customer data or as a reported model score.

Eleven business questions for the support tasks are still open, including urgency naming, queue precedence, and refund policy. They were left unresolved on purpose.

## Skills this project can support on a CV

Use these only as skills demonstrated by the work above:

- Python machine-learning implementation
- Frozen sentence embeddings and linear classifiers
- Probability calibration and temperature scaling
- Selective prediction and abstention
- Out-of-distribution detection
- Evaluation discipline: validation for model choice, test split read after choices were frozen
- Dataset schema design, annotation workflow, and leakage-aware splits
- Privacy handling: redaction before storage, and a refusal to store unauthorized or public sample text as real customer data
- Tested local tooling on Windows

## Suggested CV wording

The agent may adapt length, but must keep the limits in the next section.

**One line**

Built a local calibrated decision engine that scores typed answers and abstains to human review, with a frozen MiniLM probe reaching 0.941 macro F1 on CLINC150.

**Short entry**

S1 Local — personal R&D. Designed a local decision system that maps text to a typed schema, returns calibrated probabilities, and refuses to act when confidence or scope is insufficient. Implemented schema validation, temperature scaling, and a review policy, then evaluated a frozen MiniLM encoder plus logistic regression on CLINC150: test accuracy 0.941, macro F1 0.941, out-of-scope AUROC 0.964. Also designed the support-decision dataset, annotation rules, and a human-confirmed intake workflow. The support model itself has not been trained, because authorized real labels are not collected yet.

**Bullets**

- Implemented a local decision engine with typed schemas, calibrated probabilities, and abstention to human review.
- Trained and evaluated a frozen MiniLM embedding plus logistic regression on CLINC150, reaching 0.9411 test accuracy and 0.9408 macro F1, versus 0.9059 macro F1 for TF-IDF.
- Reduced MiniLM test negative log-likelihood from 0.5386 to 0.2051 and ECE from 0.2721 to 0.0124 with temperature scaling fit only on out-of-fold training logits.
- Added out-of-scope detection with embedding k-nearest neighbors, scoring 0.9635 AUROC on the CLINC150 out-of-scope test split.
- Designed a versioned annotation format for three support decisions, with human confirmation required before a label can count as ground truth.

## Claims the CV must not make

Do not write any of the following:

- That this is a production system, a shipped product, or a company project.
- That it routes live customer tickets or has users.
- That a support model was trained, fine-tuned, or scored on real tickets.
- That CLINC150 accuracy is support-routing accuracy.
- That the synthetic pilot is real data or a model result.
- That the real dataset contains customer conversations.
- That the system has an API, a UI, or an LLM backend.
- That the encoder was fine-tuned.
- Latency, throughput, cost savings, or business impact numbers. None were measured for a deployed system.
- A job title, employer, or team size. This is a personal lab project unless the person supplies that context separately.

## How the agent should use this

1. Ask which CV section this belongs in if that is unknown. A projects section is the default.
2. Prefer the short entry, then 3 to 5 bullets if the CV has room.
3. Keep numbers rounded only if the rest of the CV rounds metrics. If rounding, use 0.941 accuracy, 0.941 macro F1, and 0.964 AUROC, and say they are CLINC150 test results.
4. If the person later collects real labeled support data and trains the support model, this brief is out of date. Do not update the claims from memory.
