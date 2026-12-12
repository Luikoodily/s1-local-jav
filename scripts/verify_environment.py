"""Record the Phase 0 interpreter and GPU checks. No benchmark and no training."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase-0-environment.json"


def main() -> int:
    report: dict[str, object] = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "ok": False,
    }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - the report must name the import failure
        report["error"] = f"torch import failed: {exc}"
        _write(report)
        return 1

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    gpu_memory_bytes = None
    bf16 = None
    cuda_tensor = {"ok": False}
    cuda_matmul = {"ok": False}
    cpu_tensor = {"ok": False}
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_bytes = int(torch.cuda.get_device_properties(0).total_memory)
        bf16 = bool(torch.cuda.is_bf16_supported())
        try:
            sample = torch.ones(2, 3, device="cuda")
            cuda_tensor = {
                "ok": True,
                "shape": list(sample.shape),
                "device": str(sample.device),
                "sum": float(sample.sum().item()),
            }
        except Exception as exc:  # noqa: BLE001
            cuda_tensor = {"ok": False, "error": str(exc)}
        try:
            left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
            product = left @ left
            cuda_matmul = {
                "ok": bool(torch.isfinite(product).all().item()),
                "result": product.detach().cpu().tolist(),
            }
        except Exception as exc:  # noqa: BLE001
            cuda_matmul = {"ok": False, "error": str(exc)}
    try:
        cpu = torch.tensor([1.0, 2.0, 3.0])
        cpu_tensor = {"ok": True, "sum": float(cpu.sum().item()), "device": str(cpu.device)}
    except Exception as exc:  # noqa: BLE001
        cpu_tensor = {"ok": False, "error": str(exc)}

    temp_dir = tempfile.gettempdir()
    hub_dir = torch.hub.get_dir()
    pip_cache = os.environ.get("PIP_CACHE_DIR")
    disk = {
        "temp_dir": temp_dir,
        "torch_hub_dir": hub_dir,
        "pip_cache_dir": pip_cache,
        "hf_home": os.environ.get("HF_HOME"),
        "transformers_cache": os.environ.get("TRANSFORMERS_CACHE"),
        "huggingface_hub_cache": os.environ.get("HUGGINGFACE_HUB_CACHE"),
        "torch_home": os.environ.get("TORCH_HOME"),
        "all_on_d": all(_on_d(path) for path in (temp_dir, hub_dir, pip_cache)),
    }
    report.update(
        {
            "torch_version": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "gpu_memory_bytes": gpu_memory_bytes,
            "bf16_supported": bf16,
            "cuda_tensor_allocation": cuda_tensor,
            "cuda_matmul": cuda_matmul,
            "cpu_tensor": cpu_tensor,
            "disk": disk,
        }
    )
    executable = Path(sys.executable).as_posix().lower()
    on_venv = "s1-local" in executable and ".venv" in executable
    report["ok"] = bool(
        cuda_ok
        and cuda_tensor["ok"]
        and cuda_matmul["ok"]
        and cpu_tensor["ok"]
        and disk["all_on_d"]
        and on_venv
    )
    _write(report)
    return 0 if report["ok"] else 1


def _on_d(path: str | None) -> bool:
    if not path:
        return False
    return Path(path).drive.upper() == "D:" or str(path).upper().startswith("D:")


def _write(report: dict[str, object]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "report": str(REPORT)}))


if __name__ == "__main__":
    sys.exit(main())
