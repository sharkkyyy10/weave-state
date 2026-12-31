"""How many probe examples does crosstalk need, and how long does it take?

    python experiments/real/probe.py --size 1b --examples 16 --tasks code maths ...   # first
    python experiments/real/efficiency.py --size 1b

For each probe size N with profiles under profiles_n<N>/ (and the full profile), recompute the
crosstalk score of every measured ordered pair and its within-pair Spearman with the measured
damage. Writes results/<size>/r<rank>/efficiency.json with the mean per N, the profiling time per
task, and the time to score one pair from stored profiles.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
from common import RECIPE, RESULTS, WORK, write_json
from scipy.stats import spearmanr


def crosstalk(prof: dict, other: str) -> dict[str, float]:
    k, r = prof["bank"].index(other), prof["rank"]
    sl = slice(k * r, (k + 1) * r)
    return {n: 0.5 * float((lay["G"][sl, sl] * lay["A"][sl, sl]).sum()) for n, lay in prof["layers"].items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    args = p.parse_args()
    res_dir = RESULTS / args.size / f"r{args.rank}"
    work = WORK / args.size / f"r{args.rank}"
    damage = {f.stem: json.loads(f.read_text()) for f in sorted((res_dir / "damage").glob("*.json"))}
    variants = {"full": work / "profiles"} | {
        d.name.removeprefix("profiles_n"): d for d in sorted(work.glob("profiles_n*"))
    }
    out: dict[str, dict] = {}
    for label, folder in variants.items():
        rhos, examples, seconds = [], set(), []
        for key, d in damage.items():
            t, o = key.split("__")
            path = folder / f"{t}.pt"
            if not path.exists():
                continue
            prof = torch.load(path)
            t0 = time.perf_counter()
            score = crosstalk(prof, o)
            seconds.append(time.perf_counter() - t0)
            mods = sorted(d["damage"])
            rhos.append(float(spearmanr([score[m] for m in mods], [d["damage"][m] for m in mods]).statistic))
            examples.add(prof["batches"])
        if rhos:
            out[label] = {
                "ordered_pairs": len(rhos),
                "mean_spearman": round(statistics.fmean(rhos), 4),
                "min_spearman": round(min(rhos), 4),
                "score_seconds_per_pair": round(statistics.fmean(seconds), 4),
            }
    timing = {}
    for name in ["profile.json", *sorted(p.name for p in res_dir.glob("profile_n*.json"))]:
        f = res_dir / name
        if f.exists():
            rows = json.loads(f.read_text())
            timing[name.removesuffix(".json")] = {
                "examples": rows[0]["examples"] if rows and "examples" in rows[0] else None,
                "mean_seconds_per_task": round(statistics.fmean(r["seconds"] for r in rows), 1),
            }
    write_json(res_dir / "efficiency.json", {"by_probe_size": out, "profiling_time": timing})
    print(json.dumps({"by_probe_size": out, "profiling_time": timing}, indent=1))


if __name__ == "__main__":
    main()
