"""How much of the weak ranking is sampling noise in the measured damage?

    python experiments/real/reliability.py --size 1b

Reads the per-example losses of retest.py and features.json. For each ordered pair:

* ``split_64`` and ``split_128``: Spearman between the module damages measured on two disjoint
  random sets of 64 or 128 examples, mean over 200 seeded splits;
* ``reliability_256``: split_128 stepped up to all 256 examples with Spearman-Brown, 2r / (1 + r);
* ``crosstalk``: its Spearman with damage on all 256 examples, and ``corrected``, that value
  divided by sqrt(reliability_256), the usual correction for noise in the target.

An unordered pair is the mean of its two directions.

How the result will be read, fixed before any retest data existed:

* INCONCLUSIVE if the mean reliability_256 is below 0.2: the damage is then mostly noise, the
  correction is unstable, and the study cannot say whether the scores work.
* NOISE HID IT if the mean corrected correlation is at least 0.5, the bar of the go/stop rule: the
  claim that the score fails is withdrawn.
* SCORE FAILS otherwise: noise does not explain the weak ranking.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics

from common import RECIPE, RESULTS, write_json
from scipy.stats import spearmanr

SPLITS = 200
MIN_RELIABILITY = 0.2
BAR = 0.5
NOT_MODULES = ("target", "other", "gap_first_64", "alone", "tokens", "all")


def verdict(reliability: float, corrected: float) -> str:
    if reliability < MIN_RELIABILITY:
        return "INCONCLUSIVE"
    return "NOISE HID IT" if corrected >= BAR else "SCORE FAILS"


def main() -> None:
    import numpy as np

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    args = p.parse_args()
    base = RESULTS / args.size / f"r{args.rank}"
    feats = json.loads((base / "features.json").read_text())
    rows = {}
    for f in sorted((base / "retest").glob("*.json")):
        d = json.loads(f.read_text())
        mods = sorted(k for k in d if k not in NOT_MODULES)
        delta, tokens = np.array([d[m] for m in mods]), np.array(d["tokens"])
        n = len(tokens)
        rng = random.Random(7)

        def damage(idx: list[int], delta=delta, tokens=tokens):  # type: ignore[no-untyped-def]
            return delta[:, idx].sum(1) / tokens[idx].sum()

        split = {}
        for size in (64, 128):
            rhos = []
            for _ in range(SPLITS):
                pick = rng.sample(range(n), 2 * size)
                rhos.append(float(spearmanr(damage(pick[:size]), damage(pick[size:])).statistic))
            split[size] = statistics.fmean(rhos)
        full = damage(list(range(n)))
        rel = max(2 * split[128] / (1 + split[128]), 0.0)
        rho = {
            s: float(spearmanr([feats[f.stem][m][s] for m in mods], full).statistic)
            for s in ("crosstalk", "size")
        }
        rows[f.stem] = {
            "examples": n,
            "split_64": split[64],
            "split_128": split[128],
            "reliability_256": rel,
            "crosstalk": rho["crosstalk"],
            "size": rho["size"],
            "corrected": rho["crosstalk"] / math.sqrt(rel) if rel > 0 else 0.0,
            "negative_share": float((full < 0).mean()),
            "all_over_sum": float(sum(d["all"]) / delta.sum()),
        }
    pairs: dict[str, dict[str, float]] = {}
    for key, r in rows.items():
        a, b = key.split("__")
        if a < b and f"{b}__{a}" in rows:
            pairs[key] = {k: (r[k] + rows[f"{b}__{a}"][k]) / 2 for k in r}
    mean = {k: round(statistics.fmean(r[k] for r in pairs.values()), 4) for k in next(iter(pairs.values()))}
    result = {
        "verdict": verdict(mean["reliability_256"], mean["corrected"]),
        "mean": mean,
        "pairs": pairs,
        "ordered": rows,
    }
    write_json(base / "reliability.json", result)
    print(json.dumps({"verdict": result["verdict"], "mean": mean}, indent=1))


if __name__ == "__main__":
    main()
