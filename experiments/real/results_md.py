"""Write experiments/real/RESULTS.md from the committed JSON results (no number is typed by hand).

python experiments/real/results_md.py           # write
python experiments/real/results_md.py --check   # exit 1 if RESULTS.md is out of date
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "RESULTS.md"

LABELS = {
    "crosstalk": "crosstalk (K-FAC, weave.semantic)",
    "taylor2": "taylor2 = first-order + crosstalk (secondary)",
    "first_order": "first-order <ḡ_t, δW_o> (secondary)",
    "size": "update size alone ‖δW_o‖",
    "omega": "weight overlap ω",
    "abs_update_cos": "absolute update cosine",
    "fisher_damage": "diagonal-Fisher damage",
    "act_energy": "activation energy E‖δW_o x‖²",
    "omega_h": "activation-subspace overlap Ω_H (MergeProbe)",
    "fisher_cos_abs": "absolute Fisher-weighted cosine (MergeProbe)",
    "grad_conflict": "negative gradient cosine (MergeProbe)",
    "act_shift": "activation shift (MergeProbe; needs the merged model)",
    "mergeprobe_learned": "MergeProbe features, learned head (leave-one-pair-out)",
    "mergeprobe_plus_crosstalk": "MergeProbe features + crosstalk, learned head",
}
REPAIR = [
    ("sum", "`sum` everywhere"),
    ("ties", "TIES everywhere"),
    ("regmean", "RegMean everywhere"),
    ("repair_crosstalk_k3", "RegMean at the 3 modules with highest crosstalk"),
    ("repair_crosstalk_k10", "RegMean at the 10 modules with highest crosstalk"),
    ("repair_size_k3", "RegMean at the 3 largest updates"),
    ("repair_random_k3", "RegMean at 3 random modules (mean of 5 draws)"),
    (
        "repair_measured_k3",
        "RegMean at the 3 largest measured single-module damages (reference; uses test data)",
    ),
]


def load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def render_size(size: str, rank: int) -> list[str]:
    base = RESULTS / size / f"r{rank}"
    if not base.exists():
        return []
    lines = [f"## {size}, rank {rank}", ""]
    gain = load(base / "gain.json")
    if gain:
        lines += ["Each adapter on its own task (test loss, response tokens):", ""]
        lines += ["| task | base | with adapter | gain |", "|---|---:|---:|---:|"]
        for t, g in sorted(gain.items()):
            lines.append(f"| {t} | {g['base']:.3f} | {g['adapter']:.3f} | {100 * g['gain']:.1f}% |")
        lines.append("")
    noise_bf16 = load(base / "noise_bf16.json")
    if noise_bf16:
        nb = noise_bf16
        lines += [
            f"In bf16 arithmetic, single-module damage is not measurable: median |damage| "
            f"{nb['median_abs_full']:.2e} at full size vs {nb['median_abs_tiny']:.2e} at 1/1000 of it "
            f"(signal-to-noise {nb['signal_to_noise_median']:.2f}, {nb['modules_above_10x_noise']} of 24 "
            "modules above 10x the floor). Everything below is evaluated in float32.",
            "",
        ]
    noise = load(base / "noise.json")
    if noise:
        t, o = noise["pair"]
        lines += [
            f"Noise floor in float32 ({t} ← {o}, 24 modules): median |damage| {noise['median_abs_full']:.2e} "
            f"at full size vs {noise['median_abs_tiny']:.2e} at 1/1000 of it (an upper bound on the noise); "
            f"{noise['modules_above_10x_noise']} of 24 modules sit above 10x the floor. "
            f"Evaluation is {'deterministic' if noise['deterministic'] else 'NOT deterministic'}.",
            "",
        ]
    an = load(base / "analysis.json")
    if an:
        n = len(an["pairs"])
        lines += [
            f"**Go/stop on {n} pairs x {an['modules_per_pair']} modules: {an['verdict']}.** "
            f"Rule: {an['rule']}. "
            f"Crosstalk minus size: {an['crosstalk_minus_size']['mean']:+.3f} "
            f"[{an['crosstalk_minus_size']['ci95'][0]:+.3f}, {an['crosstalk_minus_size']['ci95'][1]:+.3f}].",
            "",
            "Within-pair Spearman with measured single-module damage (mean over pairs, 95% interval "
            "from resampling pairs):",
            "",
            "| score | mean | 95% interval |",
            "|---|---:|---:|",
        ]
        for s, v in sorted(an["scores"].items(), key=lambda kv: -kv[1]["mean"]):
            lines.append(
                f"| {LABELS.get(s, s)} | {v['mean']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |"
            )
        lines += ["", "Per pair (crosstalk / size):", ""]
        ct, sz = an["scores"]["crosstalk"]["pairs"], an["scores"]["size"]["pairs"]
        lines += [", ".join(f"{p.replace('__', ':')} {ct[p]:+.2f} / {sz[p]:+.2f}" for p in sorted(ct)), ""]
        add = an["additivity"]
        if add["median_ratio_all_over_sum"] is not None:
            n_pos = sum(r["sum_of_modules"] > 0 for r in add["rows"])
            lines += [
                "Additivity: the damage of merging every module at once is "
                f"{add['median_ratio_all_over_sum']:.2f}x the sum of single-module damages (median over the "
                f"{n_pos} of {len(add['rows'])} ordered pairs whose sum is positive; the ratio is undefined "
                f"for the rest). Spearman between the two over all {len(add['rows'])}: "
                f"{add['spearman_all_vs_sum']:+.2f}.",
                "",
            ]
    rel = load(base / "reliability.json")
    if rel:
        r = rel["mean"]
        lines += [
            f"**Reliability retest on {r['examples']:.0f} test examples: {rel['verdict']}.** "
            "The rule is in [README.md](README.md) and was pushed before the retest ran.",
            "",
            "| pair | halves of 128 agree (Spearman) | reliability at 256 | crosstalk | size "
            "| crosstalk, corrected for noise |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        named = [(p.replace("__", ":"), v) for p, v in sorted(rel["pairs"].items())]
        for name, v in [*named, ("**mean**", r)]:
            cols = ("split_128", "reliability_256", "crosstalk", "size", "corrected")
            lines.append(f"| {name} | " + " | ".join(f"{v[c]:+.3f}" for c in cols) + " |")
        lines += [
            "",
            f"Two disjoint sets of 64 examples, the size of the first run, agree at {r['split_64']:+.3f}, "
            f"so even a perfect score would be expected to reach only about {r['split_64'] ** 0.5:.2f} there "
            f"({r['reliability_256'] ** 0.5:.2f} on {r['examples']:.0f} examples). The go/stop bar of 0.5 "
            "was out of reach, and the table of scores above does not show that the scores fail.",
            "",
        ]
    reps = [load(f) for f in sorted((base / "repair").glob("*.json"))]
    if reps:
        lines += [
            f"Repair, {len(reps)} pairs. Cost = rise in test loss over each adapter alone, mean of both "
            "tasks; share = how much of `sum`'s cost is removed:",
            "",
            "| merge | mean cost | worst-task cost | share of sum's cost removed |",
            "|---|---:|---:|---:|",
        ]
        for key, label in REPAIR:
            mean = statistics.fmean(r["mean_cost"][key] for r in reps)
            worst = statistics.fmean(r["worst_cost"][key] for r in reps)
            shares = [
                1 - r["mean_cost"][key] / r["mean_cost"]["sum"] for r in reps if r["mean_cost"]["sum"] > 0
            ]
            share = f"{100 * statistics.fmean(shares):.1f}%" if shares else "n/a"
            lines.append(f"| {label} | {mean:.4f} | {worst:.4f} | {share} |")
        lines.append("")
    eff = load(base / "efficiency.json")
    if eff and eff["by_probe_size"]:
        lines += ["Probe size needed by crosstalk (mean within-ordered-pair Spearman):", ""]
        lines += ["| probe examples | mean Spearman | worst pair |", "|---|---:|---:|"]
        order = sorted(eff["by_probe_size"], key=lambda k: 10**9 if k == "full" else int(k))
        for k in order:
            v = eff["by_probe_size"][k]
            label = "256 (full profile)" if k == "full" else k
            lines.append(f"| {label} | {v['mean_spearman']:+.3f} | {v['min_spearman']:+.3f} |")
        lines.append("")
        for k, v in sorted(eff["profiling_time"].items(), key=lambda kv: kv[1]["examples"]):
            what = (
                "full profile: crosstalk plus every baseline (Fisher, gradients, PCA)"
                if k == "profile"
                else "crosstalk only"
            )
            lines.append(
                f"- {v['examples']} examples, {what}: {v['mean_seconds_per_task']} s per task on the GPU"
            )
        lines.append("")
    return lines


def render() -> str:
    lines = [
        "# Results: which layer breaks?",
        "",
        "Generated by `python experiments/real/results_md.py` from `experiments/real/results/`. Setup and "
        "the go/stop rule are in [README.md](README.md).",
        "",
    ]
    for size_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir() and p.name != "smoke"):
        for rank_dir in sorted(size_dir.iterdir(), key=lambda p: int(p.name[1:])):
            lines += render_size(size_dir.name, int(rank_dir.name[1:]))
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("RESULTS.md is out of date: run python experiments/real/results_md.py")
            sys.exit(1)
        return
    OUT.write_text(text)


if __name__ == "__main__":
    main()
