# S1 Local

Local System One decision engine. Phase 0 is the isolated environment and the decision math. No model weights, no dataset, no training, no API.

## What this is

A state goes in. A typed schema says which answers are legal. Probabilities come out. A policy may refuse to act.

Phase 0 implements:

- schema registry for `choice`, `noul`, and `score`
- deterministic state serialization
- stable softmax, TypeSafe choice confidence, expected ordinal score
- temperature scaling on held-out logits
- a threshold policy that does not call a point estimate a guarantee

`human_review` is not a class. Abstention sets `decision` to null and `requires_review` to true.

## Install

Python 3.12.10. The virtual environment lives in this folder. Do not install into a global interpreter and do not use `pip install --user`.

C: has no room. Set these in the same PowerShell session before any install or model load. Do not use `setx`.

```powershell
$env:PIP_CACHE_DIR         = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\pip"
$env:HF_HOME               = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface"
$env:TRANSFORMERS_CACHE    = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface\transformers"
$env:HUGGINGFACE_HUB_CACHE = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\huggingface\hub"
$env:TORCH_HOME            = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\cache\torch"
$env:TMP                   = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp"
$env:TEMP                  = "D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai\tmp"
$env:PYTHONNOUSERSITE      = "1"
```

Create the environment and install. Torch comes from the CUDA 12.8 index, not from PyPI. `torch==2.9.1` on PyPI does not match `2.9.1+cu128` and can replace the CUDA build with a CPU wheel.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy pydantic pyyaml safetensors scikit-learn transformers pytest
.\.venv\Scripts\python.exe -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu128
```

The second torch install puts the CUDA wheel back if the PyPI install moved it. Confirm:

```powershell
.\.venv\Scripts\python.exe -m pip cache dir
.\.venv\Scripts\python.exe -c "import torch, tempfile; print(torch.__version__); print(torch.hub.get_dir()); print(tempfile.gettempdir())"
```

All three paths must be on `D:`. `torch.__version__` must contain `cu128`.

Versions installed in this environment:

| Package | Version |
|---|---|
| Python | 3.12.10 |
| torch | 2.9.1+cu128 (CUDA 12.8 wheel, not the PyPI CPU build) |
| transformers | 5.24.1 |
| safetensors | 0.8.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.5 |
| pydantic | 2.14.4 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |

`scikit-learn` also installed `scipy`. `transformers` also installed `huggingface-hub` and `tokenizers`. Those are their dependencies. `sentence-transformers`, FastAPI, and ONNX Runtime are not installed. The full freeze is in `reports/PHASE-0-IMPLEMENTATION-REPORT.md`.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

`verify_environment.py` writes `reports/phase-0-environment.json`. It allocates one CUDA tensor, multiplies a 2x2 matrix, and checks a CPU tensor. It does not benchmark and it does not train.

## Layout

```text
s1-local/
  configs/exp0_clinc150_probe.yaml
  schemas/                  choice, noul, score examples
  src/s1local/
    schemas/                models.py, registry.py
    data/                   serialize.py, validate.py
    model/decision.py
    calibration/            temperature.py, thresholds.py
  scripts/verify_environment.py
  tests/
  artifacts/                empty in Phase 0
  reports/
```

Not in Phase 0: encoder, trainer, dataset download, MiniLM weights, FastAPI, ONNX, sentence-transformers.

## Architecture choices already fixed

- Experiment 0 dataset is CLINC150, including the out-of-scope split. Not SST-2.
- First model is a frozen MiniLM embedding plus logistic regression. Not a fine-tune.
- Temperature is fit on held-out or out-of-fold logits. The fitter cannot detect leakage. The caller must.
- Dividing logits by a positive temperature does not change argmax.
- Choice confidence is `(p_max - 1/n) / (1 - 1/n)`. For `[0.75, 0.25]` that is `0.5`.
- Noul confidence is `|2 p_yes - 1|`.
- A score is the expected level mapped into `numeric_range`.
- If a cost matrix and a review cost are both set, the policy abstains when every action's expected cost `(1 - p_action) * cost` is worse than review. Otherwise it abstains when the top probability is below `default_min_prob`.
- A threshold from a point estimate has `statistical_guarantee: false`. A guarantee is set only when the Clopper-Pearson upper bound is inside the risk budget.
- OOD, when it is built, uses k nearest training embeddings. Phase 0 does not implement OOD. A centroid is not the default.

## Experiment 0

Set the D: cache variables from the install section, then:

```powershell
.\.venv\Scripts\python.exe scripts\run_exp0.py
```

The script sets those variables itself if the process starts without them, and it refuses a cache path that is not on D:. It reads `configs/exp0_clinc150_probe.yaml`, fits on the CLINC150 train split, selects `C` on the official validation split, fits temperature on train out-of-fold logits, and reads the official test split once. Metrics land in `reports/exp0-clinc150-metrics.json`.

## Status

Phase 0 is the foundation. Experiment 0 is the CLINC150 probe in `scripts/run_exp0.py`. Phase 2 is the decision-dataset format and the synthetic pilot under `datasets/pilot-synthetic/v0.1.0/`. Phase 2.1 prepares `datasets/real/v0.1.0/` for human intake. Phase 2.2 adds `scripts/collect.py` for preview, authorized save, and reviewer confirmation. Phase 2.3 verified that path and recorded a baseline. No authorized conversation was supplied, so the directory is still empty. No API, no fine-tune, no ONNX. The pilot is not training data.

## Known limitations

- Phase 0 `decide` still consumes probabilities the caller already has. Experiment 0 trains the linear head outside that function.
- Temperature search is a grid on `[0.05, 5.0]`, not an unconstrained optimizer. The first run sat on the old `0.5` floor, so the floor was lowered.
- The cost of an action is `(1 - p_action) * cost[action]`. That treats `cost[action]` as the cost of taking that action when it is wrong.
- `calibrated: true` means a fitted temperature was applied. It does not mean the row is correct.
- FastAPI is not part of this phase. `11-greenfield-project-structure.md` still names `exp0_sst2_probe.yaml` and lists FastAPI in the initial dependency set. Those lines are stale. This tree follows the final recommendation and the Phase 0 brief.
- Research docs were not modified.
