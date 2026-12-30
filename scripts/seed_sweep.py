"""Run the tiny experiment over several seeds and write site/public/data/seeds.json.

    python scripts/seed_sweep.py                   # seeds 1-7, two runs at a time
    python scripts/seed_sweep.py --seeds 1 2 3     # chosen seeds
    python scripts/seed_sweep.py --collect DIR     # summarise runs already in DIR/seed-<n>/

One seed is one draw. The README quotes the semantic-conflict numbers as the range over the
seeds in seeds.json, never as the number from a single seed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments" / "tiny" / "run.py"
OUT = ROOT / "site" / "public" / "data" / "seeds.json"
TASKS = ("reverse", "arith")
ROWS = ("sum", "ties", "leased", "regmean", "auto+profiles")


def run_seed(seed: int, root: Path, workers: int) -> Path:
    out = root / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(RUN), "--seed", str(seed), "--out", str(out), "--workers", str(workers)]
    with (out / "log.txt").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return out


def summarise_run(path: Path) -> dict[str, Any]:
    exp = json.loads((path / "experiment.json").read_text())
    sem = exp["semantic"]
    rows = {r["name"]: r for r in exp["strategies"]}
    return {
        "seed": exp["seeds"]["base"],
        "single_acc": {t: exp["single"][t][t]["acc"] for t in TASKS},
        "spearman_crosstalk_vs_damage": sem["spearman_crosstalk_vs_damage"],
        "spearman_omega_vs_damage": sem["spearman_omega_vs_damage"],
        "flagged": sem["flagged"],
        "flagged_damage_share": sem["flagged_damage_share"],
        "balance": sem["balance"]["chosen"],
        "acc": {name: rows[name]["acc"] for name in ROWS if name in rows},
        "platform": exp["platform"],
    }


def spread(values: list[float]) -> dict[str, float]:
    return {
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.fmean(values), 4),
    }


def collect(root: Path) -> dict[str, Any]:
    runs = sorted(
        (summarise_run(p) for p in root.glob("seed-*") if (p / "experiment.json").exists()),
        key=lambda r: r["seed"],
    )
    if not runs:
        raise SystemExit(f"no finished runs under {root}")
    keys = ("spearman_crosstalk_vs_damage", "spearman_omega_vs_damage", "flagged_damage_share")
    summary: dict[str, Any] = {k: spread([r[k] for r in runs]) for k in keys}
    summary["single_acc"] = {t: spread([r["single_acc"][t] for r in runs]) for t in TASKS}
    summary["acc"] = {
        name: {t: spread([r["acc"][name][t] for r in runs if name in r["acc"]]) for t in TASKS}
        for name in ROWS
    }
    summary["regmean_beats_leased_worst_task"] = sum(
        min(r["acc"]["regmean"].values()) > min(r["acc"]["leased"].values()) for r in runs
    )
    summary["regmean_at_least_auto_profiles_worst_task"] = sum(
        min(r["acc"]["regmean"].values()) >= min(r["acc"]["auto+profiles"].values()) for r in runs
    )
    return {"schema": 1, "seeds": [r["seed"] for r in runs], "summary": summary, "runs": runs}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 8)))
    p.add_argument("--parallel", type=int, default=2, help="runs at a time")
    p.add_argument("--workers", type=int, default=4, help="training processes per run")
    p.add_argument("--collect", type=Path, help="only summarise runs already in this folder")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    if args.collect:
        root = args.collect
    else:
        root = Path(tempfile.mkdtemp(prefix="weave-seeds-"))
        with ThreadPoolExecutor(args.parallel) as pool:
            list(pool.map(lambda s: run_seed(s, root, args.workers), args.seeds))
    result = collect(root)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"runs in {root}, summary in {args.out}")


if __name__ == "__main__":
    main()
