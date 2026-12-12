# Phase 1 — Experiment 0 report

Frozen `sentence-transformers/all-MiniLM-L6-v2` plus logistic regression is worth keeping as the first decision model.

On the official CLINC150 in-scope test split it reaches accuracy 0.9411 and macro F1 0.9408. TF-IDF plus logistic regression reaches 0.9067 and 0.9059. The majority baseline reaches 0.0067 and 0.0001. Temperature scaling lowers MiniLM test NLL from 0.5386 to 0.2051 and ECE from 0.2721 to 0.0124. A cosine kNN on the frozen embeddings scores test OOD AUROC 0.9635.

The 10% risk budget does not make MiniLM abstain on in-scope text. Its full-coverage error is already 5.9%, so the probability rule sends 1 of 4,500 test rows to review. The kNN distance rule is what catches out-of-scope text: 806 of 1,000 official test OOS rows, at a cost of flagging 192 in-scope rows.

Phase 2 was not started.

Exact figures are in `reports/exp0-clinc150-metrics.json`. Tables below are rounded from that file. Validation and test are separate. The test split was not used to choose `C`, temperature, `k`, the distance cutoff, or the probability threshold.

## Dataset and license

Source: [clinc/oos-eval](https://github.com/clinc/oos-eval), file `data/data_full.json`, the "Full" split in the repository README.

- Commit: `828f8093932c8fe6ca7936c3d2e52903b1c523de` (master at download, 2021-06-01).
- License: Creative Commons Attribution 3.0 Unported (CC BY 3.0). Research use is allowed with attribution. The license text is stored at `cache/data/clinc150/LICENSE`.
- sha256 of `data_full.json`: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- Citation: Stefan Larson, Anish Mahendran, Joseph J. Peper, Christopher Clarke, Andrew Lee, Parker Hill, Jonathan K. Kummerfeld, Kevin Leach, Michael A. Laurenzano, Lingjia Tang, and Jason Mars. An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. EMNLP-IJCNLP 2019.

Local copies, all on D:: `cache/data/clinc150/data_full.json`, `LICENSE`, `README.md`, `commit.json`.

| Split | Rows | Role |
| --- | ---: | --- |
| train | 15,000 | Fit the vectorizer, the logistic regression, and the OOD index. Out-of-fold temperature uses this split only. |
| val | 3,000 | Choose `C`, choose `k`, set the distance cutoff, set the probability threshold. |
| test | 4,500 | Final in-scope scores. Read after those choices were frozen. |
| oos_train | 100 | Loaded and checked. Not a class. Not in the OOD index. |
| oos_val | 100 | Choose `k` by AUROC. Not a class. |
| oos_test | 1,000 | Final OOD AUROC and flag rate. |

Each in-scope intent has 100 train, 20 validation, and 30 test rows. There are 150 intents. The label string `oos` appears only in the three OOS splits. `human_review` does not appear. Validation and test labels are a subset of the train labels.

Identical strings across splits, counted after download: train/val 3, train/test 2, val/test 0. These are duplicates in the official file. The splits were not merged, and test rows were not added to training.

## Architecture and configuration

Config: `configs/exp0_clinc150_probe.yaml`. Seed 0.

Three probes:

1. Majority class. Log class frequency on train. Train is balanced, so every row gets probability `1/150` and the predicted class is class 0.
2. TF-IDF (word n-grams 1–2, `min_df=2`, `max_features=30000`, float32) plus logistic regression. Solver `saga`, `tol=1e-3`, `max_iter=120`. The vectorizer is fit on train only.
3. Frozen MiniLM plus logistic regression. Encoder `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Weights: `cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/model.safetensors` (90,868,376 bytes). `eval()` and `requires_grad_(False)`. Mean pool of the last hidden state with the attention mask, then L2 normalize. `max_length=256`, batch 64, fp32. Solver `lbfgs`, `tol=1e-3`, `max_iter=200`. No fine-tune.

`C` grid `{0.25, 1.0, 4.0}`, chosen by validation macro F1. Tie-break is the smaller `C`. Winner: TF-IDF `C=4.0` (val macro F1 0.8400, 0.8810, 0.9000). MiniLM `C=1.0` (0.9281, 0.9463, 0.9325).

Temperature is one scalar. It is fit by the Phase 0 grid on train out-of-fold logits only (5 stratified folds, seed 0). The official search range is `[0.05, 5.0]`. It was `[0.5, 5.0]` on the first run. Both models landed on 0.5, so that run's calibration is censored and is not the result below. The floor was lowered, the experiment was rerun, and both temperatures are now interior: TF-IDF `T=0.4835` (OOF NLL 0.2536), MiniLM `T=0.3835` (OOF NLL 0.1435). The final classifier is refit on all of train. Test logits are scaled with that frozen `T`. `T>0` does not change the argmax.

Embeddings are cached at `artifacts/exp0/minilm_embeddings.npz`, keyed by the dataset sha256. The OOD index is the in-scope train embeddings only. Distance is the mean cosine distance to `k` neighbors. `k` is chosen from `{5, 10, 20}` by validation AUROC. The cutoff is the 0.95 quantile of validation in-scope distances. That quantile was not swept on test.

The probability threshold is chosen on validation after temperature by Phase 0 `select_threshold`, risk budget 0.10, Clopper-Pearson 95% bound, `require_guarantee=True`. A point-estimate threshold is stored beside it and is marked `statistical_guarantee=false`. The risk-coverage curve is 21 thresholds from 0 to 1 in steps of 0.05. It is reported. It is not used to pick the operating point.

`human_review` is the abstain action. The decision is null and `requires_review` is true. It is not a classification label. `oos` is not a classification label. The Phase 0 `DecisionSchema` still caps a schema at 16 options, so this 150-way probe calls `fit_temperature`, `select_threshold`, and the metric functions directly. It does not register a 150-way serving schema.

No API, no ONNX, no UI, no external LLM.

## Commands

From `s1-local`, with the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_exp0.py
```

`scripts/run_exp0.py` sets `PIP_CACHE_DIR`, `HF_HOME`, `TRANSFORMERS_CACHE`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TMP`, and `TEMP` under `D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\` and sets `PYTHONNOUSERSITE=1`. It exits if any of those cache paths is not on D:. No new package was installed. Global Python and the installed PyTorch were not changed.

The official rerun finished in 72.109 seconds. An earlier run finished in 97.798 seconds, downloaded the encoder, and stopped at `T=0.5` for both logistic models. Same `C` values. Its NLL, Brier, ECE, and thresholds are discarded.

## Baseline comparison

`C` and the validation scores below were computed before the test split was scored. Validation macro F1 for the winning `C` is the selection score, so it is a slightly optimistic look at that `C`.

### Validation, after temperature

| Model | Accuracy | Macro F1 | NLL | Brier | ECE (95% bootstrap) |
| --- | ---: | ---: | ---: | ---: | --- |
| Majority | 0.0067 | 0.0001 | 5.0106 | 0.9933 | 0.0124 [0.0031, 0.0063] |
| TF-IDF + LR, C=4 | 0.9003 | 0.9000 | 0.3943 | 0.1447 | 0.0209 [0.0126, 0.0292] |
| MiniLM + LR, C=1 | 0.9467 | 0.9463 | 0.2067 | 0.0806 | 0.0081 [0.0047, 0.0161] |

### Official test, after temperature

| Model | Accuracy | Macro F1 | NLL | Brier | ECE (95% bootstrap) |
| --- | ---: | ---: | ---: | ---: | --- |
| Majority | 0.0067 | 0.0001 | 5.0106 | 0.9933 | 0.0124 [0.0022, 0.0051] |
| TF-IDF + LR, C=4 | 0.9067 | 0.9059 | 0.3811 | 0.1392 | 0.0163 [0.0122, 0.0243] |
| MiniLM + LR, C=1 | 0.9411 | 0.9408 | 0.2051 | 0.0879 | 0.0124 [0.0076, 0.0184] |

Test counts: majority is correct on 30 of 4,500 rows (the class-0 slice). TF-IDF is correct on 4,080. MiniLM is correct on 4,235 and wrong on 265.

MiniLM test macro F1 is 0.0349 above TF-IDF and 0.9407 above majority. Test NLL is 0.176 below TF-IDF. Accuracy did not drop from validation to test by a meaningful margin (0.9467 to 0.9411).

TF-IDF validation macro F1 was still rising at `C=4`, the top of the precommitted grid (0.8400, 0.8810, 0.9000). The grid was not extended after the test comparison. A larger `C` might improve this baseline. MiniLM peaked inside the grid.

Majority ECE is not evidence of calibration. Every row has the same probability, so equal-count bins follow file order. The bootstrap resamples order, and its interval does not contain the point. See the calibration section.

## Calibration

Temperature was fit on 15,000 out-of-fold train rows. It was not fit on validation or test.

| Model | T | OOF NLL | Test NLL before | Test NLL after | Test ECE before | Test ECE after |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Majority | 1.0, not fit | — | 5.0106 | 5.0106 | 0.0124 [0.0022, 0.0051] | same |
| TF-IDF + LR | 0.4835 | 0.2536 | 0.6870 | 0.3811 | 0.2353 [0.2267, 0.2440] | 0.0163 [0.0122, 0.0243] |
| MiniLM + LR | 0.3835 | 0.1435 | 0.5386 | 0.2051 | 0.2721 [0.2648, 0.2785] | 0.0124 [0.0076, 0.0184] |

`T<1` means the raw logistic probabilities were too flat. Sharpening them cut test NLL and ECE for both trained models. Accuracy and macro F1 did not change. Test Brier moved from 0.2296 to 0.1392 for TF-IDF and from 0.1887 to 0.0879 for MiniLM.

ECE uses 15 equal-count bins. Every test bin has 300 rows and every validation bin has 200. The unstable flag (any bin under 20) is false for every reported ECE. Bootstrap is 1,000 resamples, seed 0, percentiles 2.5 and 97.5. For both trained models the test ECE point sits inside its interval.

Validation ECE after temperature: TF-IDF 0.0209 [0.0126, 0.0292], MiniLM 0.0081 [0.0047, 0.0161]. Neither point is outside its interval.

The TF-IDF temperature is fit on fold-wise vectorizers, then applied to a classifier whose vectorizer saw all of train. That is a small feature-space mismatch. It does not leak validation or test. MiniLM embeddings do not have this mismatch: the encoder is frozen, and each fold only refits the linear head.

## OOD

Index: 15,000 in-scope train embeddings. Score: mean cosine distance to `k` neighbors. Higher means more out of scope. `oos_train` is not in the index and is not a class.

`k` chosen on validation AUROC:

| k | Validation AUROC |
| ---: | ---: |
| 5 | 0.9753 |
| 10 | 0.9767 |
| 20 | 0.9760 |

Frozen choice: `k=10`. Test AUROC on 4,500 in-scope plus 1,000 OOS rows: 0.9635.

Cutoff: 0.5130, the 0.95 quantile of validation in-scope distances.

| Set | Mean distance | Flagged at the cutoff |
| --- | ---: | ---: |
| Test in-scope | 0.2739 | 0.0427 (192 / 4,500) |
| Test OOS | 0.5910 | 0.806 (806 / 1,000) |

The in-scope flag rate on test is close to the 5% the quantile implies. 194 OOS rows stay under the cutoff. Their mean distance is 0.441, against 0.627 for the caught OOS rows.

## Risk-coverage

The curve is the top-label probability after temperature. Coverage is the fraction of rows answered. Selective error is the error among answered rows. The operating point was frozen on validation. The curve did not choose it.

### Frozen operating point

| Model | Rule | Threshold | Where it was set | Test coverage | Test selective error | Review rows |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Majority | probability, guarantee | none fits | val, budget 0.10 | 0.0000 | — | 4,500 |
| TF-IDF | probability, guarantee | 0.2063 | val, 2,962 answered, 269 errors, bound 0.1000 | 0.9896 | 0.0860 | 47 |
| TF-IDF | probability, point estimate | 0.0482 | val, full coverage, error 0.0997, no guarantee | not applied to test | — | — |
| MiniLM | probability, guarantee | 0.1592 | val, 3,000 answered, 160 errors, bound 0.0606 | 0.9998 | 0.0587 | 1 |
| MiniLM | probability plus kNN | 0.1592 and distance 0.5130 | both frozen on val | 0.9571 | 0.0534 | 193 |

Majority cannot meet a 10% error budget at any threshold. Uniform confidence is `1/150`, and the error rate is 0.9933. All 4,500 test decisions are null, with review action `human_review`. That is the floor.

TF-IDF's guaranteed threshold transfers: validation selective error 0.0908 with bound 0.1000, test selective error 0.0860 at coverage 0.9896. The point-estimate threshold answers every validation row and is labeled as having no statistical guarantee. It was not the test operating point.

MiniLM's guaranteed threshold also answers every validation row, because the validation error 0.0533 already has a bound of 0.0606 under the 0.10 budget. On test it abstains once. The combined rule answers 4,307 rows with 230 errors (selective error 0.0534) and sends 193 rows to review. Of the 192 distance flags, a later look at the same predictions found 34 wrong and 158 correct. The probability rule removed one additional in-scope error that the distance rule did not flag. 231 wrong in-scope rows were inside the distance cutoff; 230 of those remain in the answered set.

`label_set_contains_human_review` is false for every model.

### Official test curve, TF-IDF after temperature

| Threshold | Coverage | Selective error | Answered |
| ---: | ---: | ---: | ---: |
| 0.00 | 1.0000 | 0.0933 | 4500 |
| 0.05 | 1.0000 | 0.0933 | 4500 |
| 0.10 | 0.9973 | 0.0911 | 4488 |
| 0.15 | 0.9942 | 0.0887 | 4474 |
| 0.20 | 0.9900 | 0.0860 | 4455 |
| 0.25 | 0.9856 | 0.0839 | 4435 |
| 0.30 | 0.9800 | 0.0807 | 4410 |
| 0.35 | 0.9731 | 0.0763 | 4379 |
| 0.40 | 0.9653 | 0.0711 | 4344 |
| 0.45 | 0.9567 | 0.0671 | 4305 |
| 0.50 | 0.9467 | 0.0634 | 4260 |
| 0.55 | 0.9324 | 0.0562 | 4196 |
| 0.60 | 0.9184 | 0.0503 | 4133 |
| 0.65 | 0.9047 | 0.0452 | 4071 |
| 0.70 | 0.8884 | 0.0403 | 3998 |
| 0.75 | 0.8762 | 0.0380 | 3943 |
| 0.80 | 0.8587 | 0.0326 | 3864 |
| 0.85 | 0.8364 | 0.0284 | 3764 |
| 0.90 | 0.8073 | 0.0231 | 3633 |
| 0.95 | 0.7593 | 0.0184 | 3417 |
| 1.00 | 0.0000 | — | 0 |

### Official test curve, MiniLM after temperature

| Threshold | Coverage | Selective error | Answered |
| ---: | ---: | ---: | ---: |
| 0.00 | 1.0000 | 0.0589 | 4500 |
| 0.05 | 1.0000 | 0.0589 | 4500 |
| 0.10 | 1.0000 | 0.0589 | 4500 |
| 0.15 | 0.9998 | 0.0587 | 4499 |
| 0.20 | 0.9996 | 0.0585 | 4498 |
| 0.25 | 0.9984 | 0.0576 | 4493 |
| 0.30 | 0.9969 | 0.0568 | 4486 |
| 0.35 | 0.9942 | 0.0552 | 4474 |
| 0.40 | 0.9909 | 0.0536 | 4459 |
| 0.45 | 0.9862 | 0.0505 | 4438 |
| 0.50 | 0.9800 | 0.0478 | 4410 |
| 0.55 | 0.9720 | 0.0441 | 4374 |
| 0.60 | 0.9622 | 0.0386 | 4330 |
| 0.65 | 0.9538 | 0.0345 | 4292 |
| 0.70 | 0.9431 | 0.0304 | 4244 |
| 0.75 | 0.9316 | 0.0262 | 4192 |
| 0.80 | 0.9180 | 0.0223 | 4131 |
| 0.85 | 0.9004 | 0.0190 | 4052 |
| 0.90 | 0.8758 | 0.0145 | 3941 |
| 0.95 | 0.8276 | 0.0102 | 3724 |
| 1.00 | 0.0000 | — | 0 |

Validation curves are in the metrics JSON under each model. They were not used to shop for a test threshold. At test threshold 0.90, MiniLM still answers 87.6% of in-scope rows with selective error 0.0145. That point was not selected. The selected budget is 0.10, and MiniLM already beats it at full coverage.

## GPU and RAM

Machine: NVIDIA RTX 3050 Laptop GPU, 6,144 MiB, 16 GB RAM, Windows 11, Python 3.12.10, torch 2.9.1+cu128. Measurements are from the official rerun. The first memory pass returned working set 0 because `GetProcessMemoryInfo` was called without a declared argument signature. Those zeros are discarded.

| Stage | Process working set | Process peak | nvidia-smi used / total | GPU util | Torch allocated | Torch peak allocated |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Start | 594 MiB | 598 MiB | 773 / 6144 MiB | 11% | 0 | 0 |
| After TF-IDF | 633 MiB | 702 MiB | 794 / 6144 MiB | 21% | 0 | 0 |
| After MiniLM encode | 1,341 MiB | 1,341 MiB | 1,062 / 6144 MiB | 75% | 95.8 MiB | 131.7 MiB |
| After MiniLM logistic fit | 1,335 MiB | 2,705 MiB | 1,061 / 6144 MiB | 10% | 9.1 MiB | 131.7 MiB |

Torch peak allocated is 138,128,896 bytes. nvidia-smi memory includes other GPU clients; the process started with torch at 0 and the counter already at 773 MiB. Batch 64 stayed far under 6 GB. Process peak RAM was 2.64 GiB.

`C:\Users\lko64\.cache\huggingface` gained no files after 2026-12-01 11:50 UTC. The user torch cache is absent. Weights and data stayed on D:.

## Tests

`52 passed in 4.43s` after the temperature-floor change. The 44 Phase 0 tests still pass. The eight Experiment 0 tests cover:

- Official split sizes, no `human_review` or `oos` in the label set, and a refusal to fit TF-IDF on a split named `test`.
- Rejection of a JSON file whose split size is wrong.
- A TF-IDF vectorizer that does not learn a token seen only in test text.
- Mean pooling that ignores padding.
- Out-of-fold logits that cover every train row once.
- Temperature changing NLL without changing the argmax.
- Below-threshold abstention with decision null, review action `human_review`, and a refusal to accept `human_review` as a label.
- kNN distance ranking a far point as more OOD than a near point, with AUROC 1 on that toy pair.

## Limitations and failure cases

- The probability rule is not an abstention policy for this MiniLM probe. Under a 10% budget it reviews 1 test row. Out-of-scope detection comes from the kNN distance, which still misses 194 of 1,000 test OOS rows and flags 158 correct in-scope rows.
- The 265 MiniLM test errors were recounted by refitting the same seed and `C=1.0` on the cached embeddings. That refit reproduced 265 errors. It was not used to change any choice. Worst test recall, 30 rows per intent: `change_ai_name` 0.50, `change_user_name` 0.50, `shopping_list` 0.57, `user_name` 0.73, `calendar` 0.77, `who_do_you_work_for` 0.77. The largest confusions are `change_user_name` predicted as `change_ai_name` (10), `shopping_list` as `shopping_list_update` (9), and `change_ai_name` as `change_user_name` (8). 68 of 150 intents have perfect test recall.
- TF-IDF `C` sits on the top of the precommitted grid. The baseline may be short of its best `C`.
- TF-IDF temperature is transferred across a refit vectorizer.
- Two train strings also appear in test, and three appear in validation. They were left as published.
- Majority ECE must not be quoted as a calibration win. The bootstrap interval does not cover the point because every confidence is identical.
- The 150-way probe is outside the 16-option serving schema. Nothing here registers those intents as a Phase 0 schema.
- Scalar temperature does not fix class-wise miscalibration. The name-change confusions above are a likely place that shows up.
- `k` was chosen on 100 validation OOS rows. The three AUROCs differ only in the third digit.
- No latency percentiles were measured. The run wall time is 72.109 seconds, most of it encoding plus the TF-IDF out-of-fold fits.
- The first Hub load printed an unauthenticated-request warning. The weights still loaded, 103 of 103. The rerun used the D: cache. PyTorch printed `Redirects are currently not supported in Windows or MacOs` from `torch.distributed`. That line is a platform notice, not a failed encode.

## Verdict

Keep the frozen MiniLM as the first model. It is the best of the three probes on test accuracy, macro F1, NLL, Brier, and ECE, and the embedding space separates official out-of-scope text at AUROC 0.9635. Keep the encoder frozen. Keep temperature on train out-of-fold logits. Keep `human_review` as an action.

Do not treat the 10% probability threshold as the abstention mechanism. On this dataset the in-scope error is already under that budget, so a distance check has to sit beside the probability. A tighter budget would move along the risk-coverage curve; that choice was not made here.

Phase 2 was not started.
