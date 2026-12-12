"""Experiment 0. Fit on the CLINC150 train split. Read test once."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

LAB = Path(r"D:\Luis-world\Learnings\Luis lab\02-Automation\jev model ai")
os.environ["PIP_CACHE_DIR"] = str(LAB / "cache" / "pip")
os.environ["HF_HOME"] = str(LAB / "cache" / "huggingface")
os.environ["TRANSFORMERS_CACHE"] = str(LAB / "cache" / "huggingface" / "transformers")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(LAB / "cache" / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(LAB / "cache" / "torch")
os.environ["TMP"] = str(LAB / "tmp")
os.environ["TEMP"] = str(LAB / "tmp")
os.environ["PYTHONNOUSERSITE"] = "1"

import sys

import numpy as np
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s1local.calibration.temperature import TEMPERATURE_MAX, TEMPERATURE_MIN, fit_temperature
from s1local.calibration.thresholds import select_threshold
from s1local.data.clinc150 import encode_labels, load_clinc150, overlap_count
from s1local.eval.metrics import macro_f1, risk_coverage, score_predictions, selective_actions, softmax_rows
from s1local.eval.ood import mean_knn_distance, ood_auroc
from s1local.model.baselines import (
    class_logits,
    fit_tfidf,
    make_classifier,
    majority_logits,
    oof_logits,
    oof_tfidf_logits,
    repeat_logits,
    select_c,
)
from s1local.model.embed import embed_texts

CONFIG_PATH = ROOT / "configs" / "exp0_clinc150_probe.yaml"
REPORT_JSON = ROOT / "reports" / "exp0-clinc150-metrics.json"
EMBED_PATH = ROOT / "artifacts" / "exp0" / "minilm_embeddings.npz"
CURVE = np.round(np.linspace(0.0, 1.0, 21), 2)


def main() -> None:
    started = time.perf_counter()
    _require_d_caches()
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data = load_clinc150(Path(config["dataset_path"]))
    labels = data.label_names
    n_classes = len(labels)
    y_train = np.asarray(encode_labels(data.train.labels, labels))
    y_val = np.asarray(encode_labels(data.val.labels, labels))
    y_test = np.asarray(encode_labels(data.test.labels, labels))
    metrics: dict = {
        "experiment": "exp0-clinc150-probe",
        "seed": int(config["seed"]),
        "temperature_grid": {"min": TEMPERATURE_MIN, "max": TEMPERATURE_MAX},
        "dataset": _dataset_block(data, config, n_classes),
        "models": {},
        "resources": {"samples": []},
    }
    _sample(metrics, "start")
    print("majority", flush=True)
    metrics["models"]["majority"] = _probability_model(
        repeat_logits(majority_logits(y_train, n_classes), len(y_val)),
        y_val,
        repeat_logits(majority_logits(y_train, n_classes), len(y_test)),
        y_test,
        labels,
        config,
        temperature=1.0,
    )
    metrics["models"]["majority"]["C"] = None
    _save(metrics)

    print("tfidf", flush=True)
    metrics["models"]["tfidf_lr"] = _tfidf(data, y_train, y_val, y_test, labels, config)
    _save(metrics)
    _sample(metrics, "after_tfidf")

    print("minilm", flush=True)
    embeddings, commit = _embeddings(data, config, metrics)
    metrics["minilm_commit"] = commit
    metrics["models"]["minilm_lr"] = _minilm(embeddings, y_train, y_val, y_test, labels, config)
    _sample(metrics, "after_minilm")
    metrics["elapsed_sec"] = round(time.perf_counter() - started, 3)
    _save(metrics)
    print(json.dumps({"elapsed_sec": metrics["elapsed_sec"], "report": str(REPORT_JSON)}))


def _tfidf(data, y_train, y_val, y_test, labels, config) -> dict:
    seed = int(config["seed"])
    n_classes = len(labels)
    max_features = int(config["tfidf"]["max_features"])
    min_df = int(config["tfidf"]["min_df"])
    max_iter = int(config["tfidf"]["max_iter"])
    _, x_train, x_rest = fit_tfidf(
        list(data.train.texts),
        list(data.val.texts) + list(data.test.texts),
        split_name="train",
        max_features=max_features,
        min_df=min_df,
    )
    x_val = x_rest[: len(data.val.texts)]
    x_test = x_rest[len(data.val.texts) :]
    choice = select_c(
        x_train, y_train, x_val, y_val, list(config["c_grid"]),
        seed=seed, n_classes=n_classes, dense=False, max_iter=max_iter, macro_f1=macro_f1,
    )
    print(f"tfidf C={choice.C}", flush=True)
    oof = oof_tfidf_logits(
        list(data.train.texts), y_train, C=choice.C, seed=seed, n_classes=n_classes,
        n_splits=int(config["oof_splits"]), max_features=max_features, min_df=min_df, max_iter=max_iter,
    )
    if len(oof) != len(y_train):
        raise RuntimeError("temperature saw a row count other than the train split")
    fitted = fit_temperature(oof, y_train)
    classifier = make_classifier(choice.C, seed, dense=False, max_iter=max_iter)
    classifier.fit(x_train, y_train)
    packed = _probability_model(
        class_logits(classifier, x_val, n_classes), y_val,
        class_logits(classifier, x_test, n_classes), y_test,
        labels, config, temperature=fitted.temperature,
    )
    packed["C"] = choice.C
    packed["C_grid"] = list(choice.rows)
    packed["temperature_fit"] = _temperature_block(fitted)
    packed["n_iter_max"] = int(np.max(classifier.n_iter_))
    return packed


def _minilm(embeddings, y_train, y_val, y_test, labels, config) -> dict:
    seed = int(config["seed"])
    n_classes = len(labels)
    max_iter = int(config["minilm"]["max_iter"])
    choice = select_c(
        embeddings["train"], y_train, embeddings["val"], y_val, list(config["c_grid"]),
        seed=seed, n_classes=n_classes, dense=True, max_iter=max_iter, macro_f1=macro_f1,
    )
    print(f"minilm C={choice.C}", flush=True)
    oof = oof_logits(
        embeddings["train"], y_train, C=choice.C, seed=seed, n_classes=n_classes,
        n_splits=int(config["oof_splits"]), dense=True, max_iter=max_iter,
    )
    if len(oof) != len(y_train):
        raise RuntimeError("temperature saw a row count other than the train split")
    fitted = fit_temperature(oof, y_train)
    classifier = make_classifier(choice.C, seed, dense=True, max_iter=max_iter)
    classifier.fit(embeddings["train"], y_train)
    val_logits = class_logits(classifier, embeddings["val"], n_classes)
    test_logits = class_logits(classifier, embeddings["test"], n_classes)
    packed = _probability_model(
        val_logits, y_val, test_logits, y_test, labels, config, temperature=fitted.temperature,
    )
    packed["C"] = choice.C
    packed["C_grid"] = list(choice.rows)
    packed["temperature_fit"] = _temperature_block(fitted)
    packed["ood"] = _ood(embeddings, test_logits, y_test, labels, packed, config, fitted.temperature)
    return packed


def _probability_model(val_logits, y_val, test_logits, y_test, labels, config, temperature) -> dict:
    n_classes = len(labels)
    n_bins = int(config["ece_bins"])
    n_boot = int(config["bootstrap"])
    seed = int(config["seed"])
    val_before = softmax_rows(val_logits, 1.0)
    val_after = softmax_rows(val_logits, temperature)
    test_before = softmax_rows(test_logits, 1.0)
    test_after = softmax_rows(test_logits, temperature)
    val_top = val_after.max(axis=1)
    val_correct = val_after.argmax(axis=1) == y_val
    guaranteed = select_threshold(
        val_top, val_correct, risk_budget=float(config["risk_budget"]),
        require_guarantee=True, confidence=0.95,
    )
    point = select_threshold(
        val_top, val_correct, risk_budget=float(config["risk_budget"]),
        require_guarantee=False, confidence=0.95,
    )
    test_correct = test_after.argmax(axis=1) == y_test
    actions = selective_actions(labels, test_after, guaranteed.threshold)
    return {
        "temperature": float(temperature),
        "validation": {
            "before_temperature": score_predictions(val_before, y_val, n_classes, n_bins, n_boot, seed),
            "after_temperature": score_predictions(val_after, y_val, n_classes, n_bins, n_boot, seed),
            "risk_coverage": risk_coverage(val_top, val_correct, CURVE),
        },
        "test": {
            "before_temperature": score_predictions(test_before, y_test, n_classes, n_bins, n_boot, seed),
            "after_temperature": score_predictions(test_after, y_test, n_classes, n_bins, n_boot, seed),
            "risk_coverage": risk_coverage(test_after.max(axis=1), test_correct, CURVE),
            "frozen_threshold": _action_summary(actions, test_correct, guaranteed.threshold),
        },
        "threshold": {
            "guarantee": _threshold_dict(guaranteed),
            "point_estimate": _threshold_dict(point),
            "selected_on": "validation_after_temperature",
        },
    }


def _ood(embeddings, test_logits, y_test, labels, packed, config, temperature) -> dict:
    grid = []
    best_k = None
    best_auroc = -1.0
    for k in config["knn_grid"]:
        val_in = mean_knn_distance(embeddings["train"], embeddings["val"], int(k))
        val_out = mean_knn_distance(embeddings["train"], embeddings["oos_val"], int(k))
        score = ood_auroc(val_in, val_out)
        grid.append({"k": int(k), "validation_auroc": float(score)})
        if score > best_auroc:
            best_auroc = score
            best_k = int(k)
    val_in = mean_knn_distance(embeddings["train"], embeddings["val"], best_k)
    test_in = mean_knn_distance(embeddings["train"], embeddings["test"], best_k)
    test_out = mean_knn_distance(embeddings["train"], embeddings["oos_test"], best_k)
    cutoff = float(np.quantile(val_in, float(config["ood_quantile"])))
    flag = test_in > cutoff
    actions = selective_actions(
        labels,
        softmax_rows(test_logits, temperature),
        packed["threshold"]["guarantee"]["threshold"],
        flag,
    )
    correct = softmax_rows(test_logits, temperature).argmax(axis=1) == y_test
    return {
        "k_grid": grid,
        "k": best_k,
        "k_selected_on": "validation_auroc",
        "validation_auroc": float(best_auroc),
        "test_auroc": float(ood_auroc(test_in, test_out)),
        "distance_cutoff": cutoff,
        "cutoff_rule": "validation_in_scope_quantile",
        "quantile": float(config["ood_quantile"]),
        "test_in_scope_flagged": float(np.mean(flag)),
        "test_oos_flagged": float(np.mean(test_out > cutoff)),
        "test_in_distances_mean": float(test_in.mean()),
        "test_oos_distances_mean": float(test_out.mean()),
        "test_combined_policy": _action_summary(actions, correct, packed["threshold"]["guarantee"]["threshold"]),
    }


def _action_summary(actions: dict, correct: np.ndarray, threshold: float) -> dict:
    review = np.asarray(actions["requires_review"], dtype=bool)
    answered = ~review
    return {
        "threshold": float(threshold),
        "coverage": float(answered.mean()),
        "selective_error": None if int(answered.sum()) == 0 else float(1.0 - correct[answered].mean()),
        "answered": int(answered.sum()),
        "human_review_count": int(np.sum(np.asarray(actions["review_action"]) == "human_review")),
        "decision_null_count": int(sum(item is None for item in actions["decision"])),
        "label_set_contains_human_review": False,
    }


def _temperature_block(fitted) -> dict:
    return {
        "T": float(fitted.temperature),
        "oof_nll": float(fitted.nll),
        "oof_rows": int(fitted.held_out_rows),
        "source": "train_out_of_fold",
    }


def _threshold_dict(choice) -> dict:
    return {
        "threshold": float(choice.threshold),
        "coverage": float(choice.coverage),
        "selective_error": None if choice.selective_error is None else float(choice.selective_error),
        "error_upper_bound": None if choice.error_upper_bound is None else float(choice.error_upper_bound),
        "statistical_guarantee": bool(choice.statistical_guarantee),
        "risk_budget": float(choice.risk_budget),
        "answered": int(choice.answered),
        "errors": int(choice.errors),
        "reason": choice.reason,
    }


def _embeddings(data, config, metrics) -> tuple[dict[str, np.ndarray], str | None]:
    EMBED_PATH.parent.mkdir(parents=True, exist_ok=True)
    if EMBED_PATH.exists():
        stored = np.load(EMBED_PATH, allow_pickle=False)
        stored_commit = str(stored["commit"].item())
        if str(stored["sha256"].item()) == data.sha256 and stored_commit:
            print("embeddings cache hit", flush=True)
            return _embed_dict(stored), stored_commit
    _sample(metrics, "before_encode")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = config["encoder"]["id"]
    cache = os.environ["HUGGINGFACE_HUB_CACHE"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache)
    model = AutoModel.from_pretrained(model_id, cache_dir=cache)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    commit = getattr(model.config, "_commit_hash", None) or _hub_revision(cache, model_id)
    encoded = {}
    for name in ("train", "val", "test", "oos_val", "oos_test"):
        texts = getattr(data, name).texts
        print(f"encode {name} {len(texts)}", flush=True)
        vectors = embed_texts(
            texts, tokenizer, model,
            batch_size=int(config["minilm"]["batch_size"]),
            max_length=int(config["encoder"]["max_length"]),
            device=device,
        )
        encoded[name] = vectors.numpy().astype(np.float32)
    _sample(metrics, "after_encode")
    np.savez_compressed(
        EMBED_PATH,
        sha256=np.array(data.sha256),
        commit=np.array(commit or ""),
        **encoded,
    )
    return encoded, commit


def _hub_revision(cache: str, model_id: str) -> str | None:
    ref = Path(cache) / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    if not ref.is_file():
        return None
    text = ref.read_text(encoding="utf-8").strip()
    return text or None


def _embed_dict(stored) -> dict[str, np.ndarray]:
    return {name: stored[name] for name in ("train", "val", "test", "oos_val", "oos_test")}


def _dataset_block(data, config, n_classes) -> dict:
    return {
        "source": "https://github.com/clinc/oos-eval",
        "file": "data/data_full.json",
        "commit": config["dataset_commit"],
        "license": "CC BY 3.0",
        "citation": "Larson et al., EMNLP-IJCNLP 2019",
        "sha256": data.sha256,
        "counts": {
            "train": len(data.train.texts),
            "val": len(data.val.texts),
            "test": len(data.test.texts),
            "oos_train": len(data.oos_train.texts),
            "oos_val": len(data.oos_val.texts),
            "oos_test": len(data.oos_test.texts),
        },
        "n_labels": n_classes,
        "human_review_is_class": False,
        "text_overlap": {
            "train_val": overlap_count(data.train.texts, data.val.texts),
            "train_test": overlap_count(data.train.texts, data.test.texts),
            "val_test": overlap_count(data.val.texts, data.test.texts),
        },
    }


def _sample(metrics: dict, name: str) -> None:
    rss, peak = _working_set()
    gpu = _gpu_query()
    if torch.cuda.is_available():
        gpu["torch_peak_allocated"] = int(torch.cuda.max_memory_allocated())
        gpu["torch_allocated"] = int(torch.cuda.memory_allocated())
    metrics["resources"]["samples"].append(
        {"name": name, "working_set": rss, "peak_working_set": peak, "gpu": gpu}
    )


def _working_set() -> tuple[int, int]:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not get_info(handle, ctypes.byref(counters), counters.cb):
        return 0, 0
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def _gpu_query() -> dict:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=30,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        return {"error": str(exc)}
    used, total, util = [part.strip() for part in output.split(",")]
    return {"memory_used_mib": int(used), "memory_total_mib": int(total), "utilization_gpu": int(util)}


def _require_d_caches() -> None:
    for name in ("HF_HOME", "TORCH_HOME", "TMP", "TEMP", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(name, "")
        if not value.upper().startswith("D:"):
            raise RuntimeError(f"{name} must point at D:, got {value!r}")


def _save(metrics: dict) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
