# Phase 0 implementation report

Date: 2026-12-01. Phase 0 only. No dataset, no MiniLM weights, no training, no API.

## Decisions kept

These conflicts were resolved before any install. Research files were not edited.

- Experiment 0 is CLINC150, including the out-of-scope split. `11-greenfield-project-structure.md` still names `configs/exp0_sst2_probe.yaml`. That name is stale. This tree has `configs/exp0_clinc150_probe.yaml` only.
- v1 is a frozen MiniLM embedding plus logistic regression. The encoder and the trainer are not in Phase 0. The head field on the example schemas is `fixed_label`.
- `human_review` is not a class. Schemas, labels, and `decide` reject it. Abstention sets `decision` to null and `requires_review` to true.
- Temperature is fit by NLL on the logits the caller passes. The fitter cannot see whether those rows also trained the model. Callers must pass held-out or out-of-fold rows.
- FastAPI is not in Phase 0. `FINAL-ARCHITECTURE-RECOMMENDATION.md` still calls the service a small FastAPI app. The roadmap puts the API at a later step, and only if a second program needs it.
- OOD is not implemented. The later default is k nearest training embeddings. The centroid sentence in the final recommendation is not the default.

PyTorch choice: the get-started page (fetched 2026-12-01, page text last updated 2026-10-28) lists Windows, pip, and CUDA 11.8, 12.6, and 12.8. Its static selector shows CUDA 11.8 and stable 2.7.0. This machine already runs `torch 2.9.1+cu128` on driver 616.92. Phase 0 installed that same build: `torch-2.9.1+cu128-cp312-cp312-win_amd64.whl` from `https://download.pytorch.org/whl/cu128/`. The Malayalam project's `cu130` pin was not copied. `torch==2.9.1` was not installed from PyPI, because that specifier does not match `2.9.1+cu128` and can replace the CUDA wheel with a CPU build.

The first `pip install` from the cu128 index stalled after printing the 2862 MB wheel name and wrote no large file. That process was stopped. The same wheel was then downloaded with curl to D: and installed from the local file. No package was upgraded to chase the failure.

## What was created

`D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\s1-local`

- Python 3.12.10 virtual environment at `.venv`. New. No other lab environment was used.
- Foundation modules: schema models and registry, state serialization, label checks, decision math, temperature scaling, threshold policy.
- Example schemas: `support.route` (choice), `support.is_refund` (noul), `support.urgency` (score).
- Pytest suite. 44 passed.
- `scripts/verify_environment.py` and `reports/phase-0-environment.json`.
- Cache and temp directories for later phases, all on D:.

Not created: encoder, trainer, eval, API, checkpoints, dataset files, MiniLM weights.

## Project tree

```text
s1-local/
  .gitignore
  README.md
  pyproject.toml
  .venv/                          Python 3.12.10, on D:
  artifacts/.gitkeep
  configs/exp0_clinc150_probe.yaml
  reports/phase-0-environment.json
  reports/PHASE-0-IMPLEMENTATION-REPORT.md
  schemas/support.route.json
  schemas/support.is_refund.json
  schemas/support.urgency.json
  scripts/verify_environment.py
  src/s1local/__init__.py
  src/s1local/schemas/models.py
  src/s1local/schemas/registry.py
  src/s1local/data/serialize.py
  src/s1local/data/validate.py
  src/s1local/model/decision.py
  src/s1local/calibration/temperature.py
  src/s1local/calibration/thresholds.py
  tests/test_serialize.py
  tests/test_registry.py
  tests/test_validate.py
  tests/test_decision_math.py
  tests/test_temperature.py
  tests/test_thresholds.py
```

Parent caches, also on D:, outside the package:

```text
02-Automation/jev model ai/cache/pip
02-Automation/jev model ai/cache/huggingface
02-Automation/jev model ai/cache/torch
02-Automation/jev model ai/cache/wheels/torch-2.9.1+cu128-cp312-cp312-win_amd64.whl
02-Automation/jev model ai/tmp
```

## Python and PyTorch

- Executable: `D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\s1-local\.venv\Scripts\python.exe`
- Python: 3.12.10 (tags/v3.12.10:0cc8128, Apr 8 2025, MSC v.1943 64 bit AMD64)
- torch: `2.9.1+cu128`
- torch CUDA build: 12.8
- Wheel size: 2862033275 bytes
- Wheel sha256, from the download response and from `pip freeze`: `3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0`

## CUDA and GPU

`nvidia-smi`: NVIDIA GeForce RTX 3050 6GB Laptop GPU, driver 616.92, 6144 MiB.

`scripts/verify_environment.py` wrote `reports/phase-0-environment.json`. `ok` is true.

| Check | Result |
|---|---|
| CUDA available | true |
| GPU name | NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| PyTorch total memory | 6441926656 bytes |
| BF16 | true |
| CUDA tensor | `cuda:0`, shape `[2, 3]`, sum 6.0 |
| CUDA matmul `[[1,2],[3,4]] @ itself` | `[[7, 10], [15, 22]]` |
| CPU tensor sum | 6.0 |

No benchmark and no training run.

## Dependencies

Installed only inside `.venv`.

Direct:

| Package | Version |
|---|---|
| torch | 2.9.1+cu128 |
| transformers | 5.24.1 |
| safetensors | 0.8.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.5 |
| pydantic | 2.14.4 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |

Transitive, required by those packages: scipy 1.18.1, huggingface-hub 2.5.0, tokenizers 0.23.3, plus their own smaller dependencies (`filelock`, `sympy`, `networkx`, `jinja2`, `typer`, `httpx2`, and the pytest plugins). `sentence-transformers`, FastAPI, uvicorn, and ONNX Runtime are not installed.

Import check: `torch`, `transformers`, `safetensors`, `sklearn`, `numpy`, `pydantic`, `yaml`, `pytest` all import. No weights were downloaded.

## Tests

```text
.\.venv\Scripts\python.exe -m pytest -q
44 passed in 0.34s
```

Covered:

- `{"b": 1, "a": 1}` and `{"a": 1, "b": 1}` serialize to the same string.
- Nested objects sort keys. Array order is kept.
- Empty dict, blank string, `None`, a top-level list, and non-finite numbers are rejected.
- Invalid schema version, id, task type, option key, empty text, and a noul schema that is not `no` then `yes` are rejected.
- Duplicate option keys are rejected. `human_review` as an option is rejected.
- Duplicate schema ids are rejected and nothing is registered.
- A label outside the schema is rejected. `human_review` as a label is rejected. Duplicate row ids are rejected.
- Stable softmax on logits `[1000, 0, -1000]` stays finite.
- Choice confidence of `[0.75, 0.25]` is 0.5.
- Choice confidence of `[0.04, 0.06, 0.90]` is 0.85.
- Expected score maps `[0, 0, 1]` to 1 and `[0.5, 0.5, 0]` to 0.25 on range `[0, 1]`.
- Top probability below the cutoff returns `decision` null, `requires_review` true, `abstain_reason` `below_threshold`.
- A fitted temperature does not change argmax. NLL on an over-confident held-out sample can fall.
- A point-estimate threshold sets `statistical_guarantee` false.
- A zero-error Clopper-Pearson upper bound is `1 - alpha ** (1 / n)`. For 59 correct rows at 95% the bound is under 0.05, so a guarantee is allowed. For 10 rows the bound misses a 0.10 budget, so no guarantee is claimed.

## Disk space compliance

Environment variables for the install and the verification session:

```text
PIP_CACHE_DIR=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\pip
HF_HOME=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface
TRANSFORMERS_CACHE=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface\transformers
HUGGINGFACE_HUB_CACHE=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface\hub
TORCH_HOME=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\torch
TMP=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp
TEMP=D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp
PYTHONNOUSERSITE=1
```

`setx` was not used. `pip install --user` was not used. No global install.

```text
pip cache dir
d:\luis-world\learnings\luis lab\02-automation\jev model ai\cache\pip

python -c "import torch; print(torch.hub.get_dir())"
D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\torch\hub

python -c "import tempfile; print(tempfile.gettempdir())"
D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp
```

D: free space (`Get-PSDrive D`):

| When | Free bytes | Used bytes |
|---|---:|---:|
| After `.venv` creation, before pip, 2026-12-01T15:19:07+05:30 | 615960731648 | 384242356224 |
| Before installing the local wheel, 2026-12-01T15:39:20+05:30 | 610361905152 | |
| After pip finished | 605081616384 | |
| After pytest and GPU verification | 605080629248 | 395122458624 |

Free space stayed far above 10 GB. The CUDA wheel on disk is 2862033275 bytes under `cache\wheels`.

C: paths checked for files with `LastWriteTime >= 2026-12-01T15:19:00` (venv creation, before any pip):

| Path | State | Files already there | New files since 15:19 |
|---|---|---:|---:|
| `C:\Users\lko64\AppData\Local\pip\Cache` | present | 1489 | 0 |
| `C:\Users\lko64\.cache\huggingface` | present | 126 | 0 |
| `C:\Users\lko64\.cache\torch` | absent | 0 | 0 |

No new files in those three trees. Pre-existing C: caches were not deleted. That includes a 2747 MB file already in the user pip cache, dated 2026-11-10, which belongs to earlier work.

## Existing AI Lab projects

Untouched. Writes stayed under `02-Automation\jev model ai` (`s1-local`, `cache`, `tmp`). No edits to mempalace, VoiceStudio, chatterbox, malayalam-book-translator, AudioeditLuis, or the research documents in `08-Documentation\system-one-decision-model`.

## Remaining issues

- Phase 0 has no encoder, so nothing here has been calibrated on data. `calibrated: true` only means the caller says a fitted temperature was applied.
- Temperature search is a grid on `[0.5, 5.0]`, not a free optimizer.
- Action cost is `(1 - p_action) * cost[action]`. Review wins only when that expected cost is strictly worse than `review_cost`.
- `11-greenfield-project-structure.md` and one FastAPI sentence in the final recommendation still disagree with this tree. The code follows the Phase 0 brief. The research files were left as they are.
- The first index install hung. The local-wheel install is the one that completed. Reinstall from the wheel file on D: if pip is ever pointed at PyPI for torch.

## Phase 1, after approval

Do not start these until Phase 1 is approved.

1. Keep the same D: environment variables. Interpreter stays `.venv\Scripts\python.exe`.
2. Read the CLINC150 license. Download the dataset only to a D: path. If the license blocks it, stop and use the Banking77 fallback only after the same license check.
3. Fit majority, TF-IDF plus logistic regression, and frozen `sentence-transformers/all-MiniLM-L6-v2` plus logistic regression. Download MiniLM into `HF_HOME` on D:. Do not reuse MemPalace's ONNX cache.
4. Fit `C` and one temperature on out-of-fold training predictions. Touch the official test split once.
5. Report macro F1, Brier, NLL before and after `T`, adaptive-bin ECE with a bootstrap interval, a risk-coverage curve, and kNN OOD AUROC on the out-of-scope split.
6. No fine-tune, no FastAPI, no ONNX, no `human_review` class.
