#!/usr/bin/env python3
"""Record a real `weave` session on the tiny experiment's adapters for the site's walkthrough.

    python experiments/tiny/run.py && python scripts/walkthrough.py

Writes site/public/data/walkthrough.txt. Every line is actual CLI output.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiments" / "tiny" / ".cache"
WEAVE = [sys.executable, "-m", "weave.cli"]
OUT = ROOT / "site" / "public" / "data" / "walkthrough.txt"


def main() -> int:
    if not (CACHE / "reverse.safetensors").exists():
        print("run `python experiments/tiny/run.py` first", file=sys.stderr)
        return 1
    env = {
        **os.environ,
        "COLUMNS": "96",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "SOURCE_DATE_EPOCH": "1764201600",
        "PYTHONPATH": str(ROOT / "experiments" / "tiny"),
    }
    transcript: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(ROOT / "experiments" / "tiny" / "suite.yaml", work / "suite.yaml")
        shutil.copy(ROOT / "experiments" / "tiny" / "suite_val.yaml", work / "suite_val.yaml")
        for name in ("reverse", "arith"):
            shutil.copy(CACHE / f"{name}.safetensors", work / f"{name}.safetensors")
            shutil.copy(CACHE / f"{name}.json", work / f"{name}.json")

        def run(*args: str, show: bool = True) -> None:
            res = subprocess.run([*WEAVE, *args], cwd=work, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                raise SystemExit(f"weave {' '.join(args)} failed:\n{res.stdout}{res.stderr}")
            if show:
                transcript.append(f"$ weave {shlex.join(args)}")
                transcript.extend(line.rstrip() for line in res.stdout.rstrip().splitlines())
                transcript.append("")

        run("init", show=False)
        run("config", "set", "user.name", "team", show=False)
        subprocess.run(
            [sys.executable, "-c", "from weave.store import Repo; Repo.find().commit('empty root', tree={})"],
            cwd=work,
            env=env,
            check=True,
        )
        run("branch", "arith", show=False)
        run("add", "reverse.safetensors", "--config", "reverse.json")
        run("commit", "-m", "reverse adapter", "--eval", "suite.yaml")
        run("checkout", "arith")
        run("add", "arith.safetensors", "--config", "arith.json", show=False)
        run("commit", "-m", "arith adapter", "--eval", "suite.yaml")
        run("profile", "arith", "--probe", "tasks:profile_arith")
        run("checkout", "main", show=False)
        run("profile", "main", "--probe", "tasks:profile_reverse")
        calibrate = ["--balance", "auto", "--balance-suite", "suite_val.yaml"]
        run("merge", "arith", "--strategy", "regmean", *calibrate)
        run("replay")
    text = "\n".join(transcript).rstrip() + "\n"
    text = text.replace(str(ROOT), ".")
    OUT.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
