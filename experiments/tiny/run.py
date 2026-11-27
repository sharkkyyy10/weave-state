"""Tiny experiment entry point (filled in during phase P5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("site/public/data"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "status.json").write_text(json.dumps({"phase": "bootstrap", "quick": args.quick}) + "\n")


if __name__ == "__main__":
    main()
