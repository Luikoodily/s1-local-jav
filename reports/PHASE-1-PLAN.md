# Phase 1 plan

Experiment 0 only. No fine-tune, no API, no ONNX, no Phase 2.

## License

Official source: https://github.com/clinc/oos-eval
File: `data/data_full.json` (the "Full" columns in the paper's Table 1).
License file: CC BY 3.0. Research reproduction is allowed. Attribution stays in the Phase 1 report.
If the downloaded file does not match the published split sizes, stop.

## What is reused

Phase 0 `fit_temperature`, `apply_temperature`, `stable_softmax`, `choice_confidence`, and `select_threshold`.
The 16-option schema cap stays. CLINC150 has 150 intents, so the probe calls the math functions directly and does not register a 150-way serving schema.
`human_review` is not a label. Abstention sets `requires_review`.

## Protocol

Seed 0.

1. Load official train, val, test, and the three out-of-scope lists. Do not append test or val to train.
2. In-scope labels only. Out-of-scope rows are an OOD set, not a class.
3. Choose logistic regression `C` on the official validation split. Model fit on train only.
4. Fit one temperature on out-of-fold train logits at that `C`. Five stratified folds. Test labels are not used.
5. Refit the classifier on train. Apply the frozen `T`.
6. Touch test once.

Models: majority class, TF-IDF (1–2 grams) plus logistic regression, frozen MiniLM mean-pool L2 embedding plus logistic regression.
MiniLM weights go to `HF_HOME` on D:. Encoder stays in `eval` under `no_grad`.

OOD: cosine distance to the k nearest in-scope training embeddings. Choose k on validation AUROC from {5, 10, 20}. Freeze it. Score test once.
Probability threshold: validation only, risk budget 0.10, Clopper-Pearson guarantee when the bound fits. Risk-coverage curve is reported separately from that operating point.

## Outputs

`reports/exp0-clinc150-metrics.json`
`reports/PHASE-1-EXPERIMENT-0-REPORT.md`
Embeddings, if saved, stay under `artifacts/` on D:.
