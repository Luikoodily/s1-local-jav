"""Write the real/synthetic collection counts. Does not import a mailbox."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s1local.data.intake import init_real_dataset
from s1local.data.progress import collection_progress
from s1local.schemas.registry import SchemaRegistry

REAL = ROOT / "datasets" / "real" / "v0.1.0"
SYNTHETIC = ROOT / "datasets" / "pilot-synthetic" / "v0.1.0"
REPORT = ROOT / "reports" / "PHASE-2.1-COLLECTION-PROGRESS.json"


def main() -> None:
    init_real_dataset(REAL, created_at="2026-12-02T06:30:00+00:00")
    registry = SchemaRegistry()
    registry.load_dir(ROOT / "schemas")
    payload = collection_progress(registry, real_dir=REAL, synthetic_dir=SYNTHETIC)
    REPORT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"real_examples": payload["real"]["examples"], "report": str(REPORT)}))


if __name__ == "__main__":
    main()
