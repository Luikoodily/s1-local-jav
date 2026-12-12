"""Validate a dataset directory. Exit 0 when the files are well formed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s1local.data.dataset import assess_directory
from s1local.schemas.registry import SchemaRegistry

SCHEMAS = ROOT / "schemas"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    registry = SchemaRegistry()
    registry.load_dir(SCHEMAS)
    report = assess_directory(args.directory, registry)
    text = report.to_json()
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.structurally_valid else 2


if __name__ == "__main__":
    sys.exit(main())
