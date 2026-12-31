"""Score every predictor against measured per-module damage, within each pair.

    python experiments/real/analyze.py --size 1b

For each ordered pair (t, o) the Spearman correlation between a score and the measured damage is
taken over the modules of that pair only, never pooled across pairs. An unordered pair's value is
the mean of its two directions. Means come with 95% intervals from resampling unordered pairs
(2000 resamples, seeded). Written to results/<size>/r<rank>/analysis.json.

Go/stop rule, fixed before any real result was seen: GO needs the mean within-pair Spearman of
``crosstalk`` to be at least 0.5, and crosstalk to beat update size alone, with the 95% interval
of the paired difference (crosstalk minus size) above zero. Otherwise STOP.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from typing import Any

import numpy as np
from common import RECIPE, RESULTS, TARGETS, block_of, write_json
from scipy.stats import spearmanr

# score -> sign, chosen before looking at results (higher signed value = more damage predicted)
SINGLE = {
    "crosstalk": 1,
    "first_order": 1,  # secondary, added before any 1.5B result: probe-gradient linear term
    "taylor2": 1,  # secondary: first_order + crosstalk
    "act_energy": 1,
    "fisher_damage": 1,
    "size": 1,
    "omega": 1,
    "abs_update_cos": 1,
    "omega_h": 1,
    "fisher_cos_abs": 1,
    "grad_conflict": 1,  # minus the gradient cosine: opposed gradients predict damage
    "act_shift": 1,  # needs the merged model (see damage.py); listed for completeness
}
MERGEPROBE = [
    "update_cos",
    "abs_update_cos",
    "omega_in",
    "omega_out",
    "fisher_cos",
    "grad_cos",
    "omega_h",
    "size",
    "norm_target",
    "eff_rank_other",
    "eff_rank_target",
]
GO_MIN = 0.5
N_BOOT = 2000


def derived(f: dict[str, float]) -> dict[str, float]:
    return f | {"fisher_cos_abs": abs(f["fisher_cos"]), "grad_conflict": -f["grad_cos"]}


def boot(values: dict[str, float], rng: random.Random) -> tuple[float, float, float]:
    keys = sorted(values)
    vals = [values[k] for k in keys]
    means = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(N_BOOT))
    return statistics.fmean(vals), means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def learned(rows: dict[str, list[dict[str, Any]]], cols: list[str]) -> dict[str, float]:
    """Gradient-boosted trees on per-module features, trained on all other unordered pairs
    (leave one pair out), predicting the within-pair rank of damage. Returns Spearman per ordered pair."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    def x_of(r: dict[str, Any]) -> list[float]:
        return [r["f"][c] for c in cols] + [r["depth"], float(r["kind"])]

    groups = sorted({k.split("|")[0] for k in rows})
    out: dict[str, float] = {}
    for g in groups:
        train = [r for k, rs in rows.items() if k.split("|")[0] != g for r in rs]
        if not train:
            return {}
        model = HistGradientBoostingRegressor(max_iter=300, max_depth=6, random_state=7)
        model.fit(np.array([x_of(r) for r in train]), np.array([r["y_rank"] for r in train]))
        for k, rs in rows.items():
            if k.split("|")[0] == g:
                pred = model.predict(np.array([x_of(r) for r in rs]))
                out[k.split("|")[1]] = float(spearmanr(pred, [r["damage"] for r in rs]).statistic)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    args = p.parse_args()
    base = RESULTS / args.size / f"r{args.rank}"
    feats = json.loads((base / "features.json").read_text())
    damage = {f.stem: json.loads(f.read_text()) for f in sorted((base / "damage").glob("*.json"))}
    ordered = sorted(k for k in damage if k in feats)
    unordered = sorted({"__".join(sorted(k.split("__"))) for k in ordered})
    complete = [u for u in unordered if all(k in damage for k in (u, "__".join(reversed(u.split("__")))))]

    per_ordered: dict[str, dict[str, float]] = {s: {} for s in SINGLE}
    rows: dict[str, list[dict[str, Any]]] = {}
    for k in ordered:
        d = damage[k]
        mods = sorted(d["damage"])
        dmg = [d["damage"][m] for m in mods]
        ranks = np.argsort(np.argsort(dmg)) / max(len(dmg) - 1, 1)
        n_blocks = 1 + max(block_of(m) for m in mods)
        f = {m: derived(feats[k][m]) | {"act_shift": d["activation_shift"][block_of(m)]} for m in mods}
        for s, sign in SINGLE.items():
            per_ordered[s][k] = float(spearmanr([sign * f[m][s] for m in mods], dmg).statistic)
        u = "__".join(sorted(k.split("__")))
        rows[f"{u}|{k}"] = [
            {
                "f": f[m],
                "depth": block_of(m) / max(n_blocks - 1, 1),
                "kind": TARGETS.index(m.split(".")[1]),
                "y_rank": float(ranks[i]),
                "damage": dmg[i],
            }
            for i, m in enumerate(mods)
        ]
    for name, cols in (
        ("mergeprobe_learned", MERGEPROBE),
        ("mergeprobe_plus_crosstalk", [*MERGEPROBE, "crosstalk"]),
    ):
        if len(complete) >= 2:
            per_ordered[name] = learned({k: v for k, v in rows.items() if k.split("|")[0] in complete}, cols)

    def per_pair(score: str) -> dict[str, float]:
        vals = per_ordered[score]
        return {
            u: statistics.fmean([vals[u], vals["__".join(reversed(u.split("__")))]])
            for u in complete
            if u in vals and "__".join(reversed(u.split("__"))) in vals
        }

    rng = random.Random(7)
    scores = {}
    for s in per_ordered:
        pp = per_pair(s)
        if pp:
            mean, lo, hi = boot(pp, rng)
            scores[s] = {
                "mean": round(mean, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "pairs": {k: round(v, 4) for k, v in pp.items()},
            }
    ct, sz = per_pair("crosstalk"), per_pair("size")
    diff = {u: ct[u] - sz[u] for u in ct}
    d_mean, d_lo, d_hi = boot(diff, rng) if diff else (0.0, 0.0, 0.0)
    go = bool(scores) and scores["crosstalk"]["mean"] >= GO_MIN and d_lo > 0
    add = [
        {"pair": k, "all": damage[k]["damage_all"], "sum_of_modules": damage[k]["damage_sum_of_modules"]}
        for k in ordered
    ]
    ratios = [a["all"] / a["sum_of_modules"] for a in add if a["sum_of_modules"] > 0]
    result = {
        "size": args.size,
        "rank": args.rank,
        "pairs": complete,
        "ordered_pairs": len(ordered),
        "modules_per_pair": len(next(iter(damage.values()))["damage"]) if damage else 0,
        "scores": scores,
        "crosstalk_minus_size": {"mean": round(d_mean, 4), "ci95": [round(d_lo, 4), round(d_hi, 4)]},
        "rule": (
            f"GO if mean within-pair Spearman of crosstalk >= {GO_MIN} "
            "and the 95% interval of crosstalk minus size is above 0"
        ),
        "verdict": "GO" if go else "STOP",
        "additivity": {
            "median_ratio_all_over_sum": round(statistics.median(ratios), 4) if ratios else None,
            "spearman_all_vs_sum": round(
                float(spearmanr([a["all"] for a in add], [a["sum_of_modules"] for a in add]).statistic), 4
            )
            if len(add) > 2
            else None,
            "rows": add,
        },
    }
    write_json(base / "analysis.json", result)
    for s, v in sorted(scores.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"{s:28s} {v['mean']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print("crosstalk - size", result["crosstalk_minus_size"], "verdict", result["verdict"])
    print("additivity", {k: v for k, v in result["additivity"].items() if k != "rows"})


if __name__ == "__main__":
    main()
