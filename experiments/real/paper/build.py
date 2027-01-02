"""Write every number, table and plot point of the paper from the committed JSON results.

    python experiments/real/paper/build.py           # write generated.tex
    python experiments/real/paper/build.py --check   # exit 1 if generated.tex is out of date

Then, in this folder: pdflatex paper && pdflatex paper

``generated.tex`` only defines LaTeX macros, so paper.tex holds no measured number typed by hand.
Statistics that are not in analysis.json are post hoc, and the paper labels them so.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REAL = HERE.parent
BASE = REAL / "results" / "1b" / "r16"
SEEDS = REAL.parents[1] / "site" / "public" / "data" / "seeds.json"
OUT = HERE / "generated.tex"

SCORES = {
    "crosstalk": "K-FAC crosstalk",
    "fisher_damage": "diagonal-Fisher damage",
    "fisher_cos_abs": "abs. Fisher-weighted cosine$^\\dagger$",
    "omega_h": "activation-subspace overlap$^\\dagger$",
    "size": "update size",
    "mergeprobe_learned": "learned head$^\\dagger$",
    "abs_update_cos": "abs. update cosine$^\\dagger$",
    "act_energy": "activation energy",
    "taylor2": "first-order + crosstalk",
    "first_order": "first-order",
    "mergeprobe_plus_crosstalk": "learned head$^\\dagger$ + crosstalk",
    "omega": "weight overlap",
    "grad_conflict": "negative gradient cosine$^\\dagger$",
    "act_shift": "activation shift$^\\dagger$",
}
REPAIR = [
    ("sum", "Sum, all modules"),
    ("ties", "TIES, all modules"),
    ("regmean", "RegMean, all modules"),
    ("repair_random_k3", "RegMean at 3 random modules"),
    ("repair_size_k3", "RegMean at 3 largest updates"),
    ("repair_crosstalk_k3", "RegMean at top 3 by crosstalk"),
    ("repair_crosstalk_k10", "RegMean at top 10 by crosstalk"),
    ("repair_measured_k3", "RegMean at top 3 by measured damage$^\\ddagger$"),
]


NOT_MODULES = ("target", "other", "gap_first_64", "alone", "tokens", "all")
PLOT_CI = "\\addplot[only marks,mark=*,mark size=1.6pt,error bars/.cd,x dir=both,x explicit] "


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float:
    return statistics.correlation(ranks(a), ranks(b))


def sci(x: float) -> str:
    mantissa, exp = f"{x:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exp)}}}$"


def num(x: float, digits: int = 3) -> str:
    return f"${x:+.{digits}f}$"


def interval(ci: list[float]) -> str:
    return f"$[{ci[0]:+.3f}, {ci[1]:+.3f}]$"


def rate(total: list[float], tokens: list[int]) -> tuple[float, float]:
    """Loss change per token over all examples, and its standard error over examples."""
    n, all_tokens = len(tokens), sum(tokens)
    r = sum(total) / all_tokens
    var = sum((x - r * t) ** 2 for x, t in zip(total, tokens, strict=True)) * n / (n - 1)
    return r, math.sqrt(var) / all_tokens


def retest(m: dict[str, str]) -> None:
    """Macros of the 256-example retest. Everything not read from reliability.json is post hoc."""
    rel = load(BASE / "reliability.json")
    r = rel["mean"]
    m["relVerdict"] = rel["verdict"].lower()
    m["relExamples"] = f"{r['examples']:.0f}"
    m["relSmall"], m["relHalf"], m["relFull"] = (
        num(r[k], 2) for k in ("split_64", "split_128", "reliability_256")
    )
    m["relFullThree"] = f"{r['reliability_256']:.3f}"
    m["relCt"], m["relSize"], m["relCorrected"] = (num(r[k]) for k in ("crosstalk", "size", "corrected"))
    m["ceilSmall"] = f"{math.sqrt(r['split_64']):.2f}"
    m["ceilFull"] = f"{math.sqrt(r['reliability_256']):.2f}"
    need = r["examples"] * 4 * (1 - r["reliability_256"]) / r["reliability_256"]
    m["relNeed"] = f"{round(need, -2):,.0f}".replace(",", "{,}")
    fields = ("split_128", "reliability_256", "crosstalk", "size", "corrected")
    m["relRows"] = "\n".join(
        f"{p.replace('__', ' / ')} & " + " & ".join(num(v[k], 2) for k in fields) + r" \\"
        for p, v in sorted(rel["pairs"].items())
    )
    m["relMeanRow"] = " & ".join(num(r[k], 2) for k in fields) + r" \\"
    beyond, gaps, harmful, ratios = [], [], [], []
    for f in sorted((BASE / "retest").glob("*.json")):
        d = load(f)
        tokens, mods = d["tokens"], sorted(k for k in d if k not in NOT_MODULES)
        each = [rate(d[x], tokens) for x in mods]
        beyond.append(sum(abs(v) > 1.96 * se for v, se in each))
        gap = [a - sum(d[x][i] for x in mods) for i, a in enumerate(d["all"])]
        value, se = rate(gap, tokens)
        gaps.append(value / se)
        full, total = rate(d["all"], tokens)[0], sum(v for v, _ in each)
        harmful.append(full / sum(v for v, _ in each if v > 0))
        if total > 0:
            ratios.append(full / total)
    m["relBeyond"], m["relChance"] = f"{statistics.fmean(beyond):.0f}", f"{0.05 * len(mods):.0f}"
    m["relGapMin"] = f"{min(gaps):.1f}"
    m["relGapPositive"] = str(sum(g > 2 for g in gaps))
    m["relPosRatio"] = f"{statistics.median(harmful):.1f}"
    m["relPosAbove"] = str(sum(h > 1 for h in harmful))
    m["relAddRatio"], m["relAddPositive"] = f"{statistics.median(ratios):.1f}", str(len(ratios))


def render() -> str:
    an = load(BASE / "analysis.json")
    feats = load(BASE / "features.json")
    damage = {f.stem: load(f) for f in sorted((BASE / "damage").glob("*.json"))}
    reps = [load(f) for f in sorted((BASE / "repair").glob("*.json"))]
    n16, n32 = load(BASE / "noise_bf16.json"), load(BASE / "noise.json")
    eff, gain, seeds = load(BASE / "efficiency.json"), load(BASE / "gain.json"), load(SEEDS)["summary"]
    m: dict[str, str] = {}
    styles: list[str] = []

    def style(name: str, labels: list[str]) -> None:
        ticks = ",".join(str(i) for i in range(len(labels)))
        names = ",".join("{" + x + "}" for x in labels)
        styles.append(f"\\pgfplotsset{{{name}/.style={{ytick={{{ticks}}},yticklabels={{{names}}}}}}}\n")

    scores = an["scores"]
    assert set(scores) == set(SCORES)
    m["nScores"] = str(len(scores))
    m["ctMean"], m["ctCI"] = num(scores["crosstalk"]["mean"]), interval(scores["crosstalk"]["ci95"])
    m["sizeMean"], m["sizeCI"] = num(scores["size"]["mean"]), interval(scores["size"]["ci95"])
    m["omegaMean"] = num(scores["omega"]["mean"])
    m["headMean"] = num(scores["mergeprobe_learned"]["mean"])
    m["firstMean"] = num(scores["first_order"]["mean"])
    m["diffMean"] = num(an["crosstalk_minus_size"]["mean"])
    m["diffCI"] = interval(an["crosstalk_minus_size"]["ci95"])
    pairs = scores["crosstalk"]["pairs"]
    m["ctPairMin"], m["ctPairMax"] = num(min(pairs.values()), 2), num(max(pairs.values()), 2)
    m["ctBeatsSize"] = str(sum(pairs[p] > scores["size"]["pairs"][p] for p in pairs))
    order = sorted(scores, key=lambda s: -scores[s]["mean"])
    points = "".join(
        f"({scores[s]['mean']},{i}) += ({scores[s]['ci95'][1] - scores[s]['mean']:.4f},0) "
        f"-= ({scores[s]['mean'] - scores[s]['ci95'][0]:.4f},0) "
        for i, s in enumerate(order)
    )
    style("scoreaxis", [SCORES[s] for s in order])
    m["scorePlot"] = PLOT_CI + "coordinates {" + points + "};"

    toy = seeds["spearman_crosstalk_vs_damage"]
    m["toyMean"], m["toyMin"], m["toyMax"] = (f"{toy[k]:.2f}" for k in ("mean", "min", "max"))

    # additivity
    rows = {r["pair"]: r for r in an["additivity"]["rows"]}
    positive = [r for r in rows.values() if r["sum_of_modules"] > 0]
    m["addRatio"] = f"{an['additivity']['median_ratio_all_over_sum']:.1f}"
    m["addPositive"], m["addOrdered"] = str(len(positive)), str(len(rows))
    m["addNegative"] = str(len(rows) - len(positive))
    m["addRho"] = num(an["additivity"]["spearman_all_vs_sum"], 2)
    all_over_pos = [d["damage_all"] / sum(v for v in d["damage"].values() if v > 0) for d in damage.values()]
    m["addPosRatio"] = f"{statistics.median(all_over_pos):.1f}"
    m["addPosAbove"] = str(sum(r > 1 for r in all_over_pos))
    by_size = sorted(rows, key=lambda k: rows[k]["all"])
    style("addaxis", [k.replace("__", r" $\leftarrow$ ") for k in by_size])
    bars = (("addAllPlot", "all", "fill=black!75"), ("addSumPlot", "sum_of_modules", "fill=black!20"))
    for name, field, look in bars:
        points = "".join(f"({rows[k][field]:.5f},{i}) " for i, k in enumerate(by_size))
        m[name] = f"\\addplot[{look}] coordinates {{{points}}};"

    # post hoc: sign against magnitude, tails, test tokens
    neg, r_abs, r_abs_size, top3 = [], [], [], []
    for key, d in damage.items():
        mods = sorted(d["damage"])
        y = [d["damage"][x] for x in mods]
        mag = [abs(v) for v in y]
        neg.append(sum(v < 0 for v in y) / len(y))
        r_abs.append(spearman([feats[key][x]["crosstalk"] for x in mods], mag))
        r_abs_size.append(spearman([feats[key][x]["size"] for x in mods], mag))
        top3.append(sum(sorted(mag)[-3:]) / sum(mag))
    m["negShare"] = f"{100 * statistics.fmean(neg):.0f}\\%"
    m["negMin"], m["negMax"] = f"{100 * min(neg):.0f}\\%", f"{100 * max(neg):.0f}\\%"
    m["absRho"], m["absMin"], m["absMax"] = (
        num(v, 2) for v in (statistics.fmean(r_abs), min(r_abs), max(r_abs))
    )
    m["absSizeRho"] = num(statistics.fmean(r_abs_size), 2)
    m["topShareMin"], m["topShareMax"] = f"{100 * min(top3):.0f}\\%", f"{100 * max(top3):.0f}\\%"
    medians = [statistics.median(abs(v) for v in d["damage"].values()) for d in damage.values()]
    m["medMin"], m["medMax"] = sci(min(medians)), sci(max(medians))
    tokens = [d["test_tokens"] for d in damage.values()]
    m["tokMin"], m["tokMax"] = str(min(tokens)), f"{max(tokens):,}".replace(",", "{,}")

    # arithmetic precision, same 24 modules in both files
    a, b = {r["module"]: r for r in n16["rows"]}, {r["module"]: r for r in n32["rows"]}
    assert set(a) == set(b)
    mods = sorted(a)
    m["noiseModules"] = str(len(mods))
    m["bfFull"], m["bfTiny"] = sci(n16["median_abs_full"]), sci(n16["median_abs_tiny"])
    m["fpFull"], m["fpTiny"] = sci(n32["median_abs_full"]), sci(n32["median_abs_tiny"])
    m["fpAbove"] = str(n32["modules_above_10x_noise"])
    m["bfSd"] = sci(statistics.pstdev(a[x]["full"] for x in mods))
    m["fpSd"] = sci(statistics.pstdev(b[x]["full"] for x in mods))
    m["bfRho"] = num(spearman([a[x]["full"] for x in mods], [b[x]["full"] for x in mods]), 2)

    # repair
    lines = []
    for key, label in REPAIR:
        mean = statistics.fmean(r["mean_cost"][key] for r in reps)
        worst = statistics.fmean(r["worst_cost"][key] for r in reps)
        share = 100 * statistics.fmean(1 - r["mean_cost"][key] / r["mean_cost"]["sum"] for r in reps)
        lines.append(f"{label} & {mean:.4f} & {worst:.4f} & {share:.1f}\\% \\\\")
        words = key.replace("k10", "ten").replace("k3", "three").split("_")
        m["share" + "".join(w.title() for w in words)] = f"{share:.1f}\\%"
    m["repairRows"] = "\n".join(lines)
    m["regWins"] = str(sum(r["mean_cost"]["regmean"] < r["mean_cost"]["ties"] for r in reps))
    m["ctBeatsRandom"] = str(
        sum(r["mean_cost"]["repair_crosstalk_k3"] < r["mean_cost"]["repair_random_k3"] for r in reps)
    )

    # cost of the score, adapters
    sizes, timing = eff["by_probe_size"], eff["profiling_time"]
    m["probeSmall"], m["probeLarge"] = (num(sizes[k]["mean_spearman"]) for k in ("16", "256"))
    m["probeSmallSec"] = f"{timing['profile_n16']['mean_seconds_per_task']:.1f}"
    m["probeLargeSec"] = f"{timing['profile_n256']['mean_seconds_per_task']:.1f}"
    gains = [g["gain"] for g in gain.values()]
    m["gainMin"], m["gainMax"] = f"{100 * min(gains):.1f}\\%", f"{100 * max(gains):.1f}\\%"
    m["gainRows"] = "\n".join(
        f"{t} & {g['base']:.3f} & {g['adapter']:.3f} & {100 * g['gain']:.1f}\\% \\\\"
        for t, g in sorted(gain.items())
    )
    m["pairRows"] = "\n".join(
        f"{p.replace('__', ' / ')} & "
        + " & ".join(num(scores[s]["pairs"][p]) for s in ("crosstalk", "fisher_damage", "size", "omega"))
        + r" \\"
        for p in sorted(pairs)
    )
    retest(m)
    head = "% Written by build.py from the committed results. Do not edit.\n"
    return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()) + "".join(styles)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("generated.tex is out of date: run python experiments/real/paper/build.py")
            sys.exit(1)
        return
    OUT.write_text(text)


if __name__ == "__main__":
    main()
