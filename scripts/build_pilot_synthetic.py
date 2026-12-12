"""Write the synthetic pilot. Does not label it as real."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s1local.data.pilot import build_pilot

DEST = ROOT / "datasets" / "pilot-synthetic" / "v0.1.0"


def main() -> None:
    manifest = build_pilot(DEST)
    print(manifest.model_dump_json())


if __name__ == "__main__":
    main()
