#!/usr/bin/env python3
"""Fill the README's results block from site/public/data/experiment.json.

    python scripts/readme_numbers.py          # rewrite the block in README.md
    python scripts/readme_numbers.py --check  # exit 1 if README.md is out of date

Every number between the markers comes from the committed result file; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
LABELS = {
    "sum": "`sum` (naive)",
    "ties": "`ties`",
    "orthogonal": "`orthogonal`",
    "auto": "`auto` (default)",
    "leased": "`leased` (subspace leases + `auto`)",
    "oracle": "`oracle` (per-layer predicted choice)",
    "regmean": "`regmean` (profiles, balance chosen on probe data)",
    "auto+profiles": "`auto` with profiles (RegMean on SEMANTIC layers)",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def render(exp: dict) -> str:
    rows = {r["name"]: r for r in exp["strategies"]}
    single = {t: exp["single"][t][t]["acc"] for t in ("reverse", "arith")}
    n_eval = exp["config"]["eval_batches"] * exp["config"]["eval_batch_size"]
    auto, naive = rows["auto"]["retained"], rows["sum"]["retained"]
    lines = [
        START,
        f"**Merged reverse + arith: retained {pct(auto['reverse'])} / {pct(auto['arith'])} of single-task "
        f"accuracy with `auto` vs {pct(naive['reverse'])} / {pct(naive['arith'])} with naive `sum`.**",
        "",
        f"Single-task accuracy: reverse {pct(single['reverse'])}, arith {pct(single['arith'])} "
        f"(exact match on {n_eval} held-out examples each).",
        "",
        "| strategy | reverse acc | arith acc | retained (reverse / arith) | conflicting layers |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        if name == "oracle" and not exp.get("oracle", {}).get("flag_on", False):
            continue  # experimental; reported below until it meets its acceptance checks
        lines.append(
            f"| {LABELS.get(name, name)} | {pct(row['acc']['reverse'])} | {pct(row['acc']['arith'])} | "
            f"{pct(row['retained']['reverse'])} / {pct(row['retained']['arith'])} | {row['conflicts']} |"
        )
    sem = exp.get("semantic")
    if sem:
        n_pairs = len(sem["points"])
        rho_ct, rho_om = sem["spearman_crosstalk_vs_damage"], sem["spearman_omega_vs_damage"]
        n_flag, share = len(sem["flagged"]), pct(sem["flagged_damage_share"])
        lines += [
            "",
            f"Semantic conflicts: predicted crosstalk ranks the measured single-layer damage with "
            f"Spearman {rho_ct:.2f} over {n_pairs} (layer, task) pairs, against {rho_om:.2f} for "
            f"weight-space overlap ω. "
            f"The {n_flag} layers flagged SEMANTIC carry {share} of the measured damage. RegMean's balance "
            f"({sem['balance']['chosen']:.1f}) was chosen on probe batches, not on the test batches above.",
        ]
    lease = exp.get("leases")
    if lease:
        verdict = "met" if lease["target_met"] else "not met"
        s_rev, s_ari = pct(lease["single"]["reverse"]), pct(lease["single"]["arith"])
        cross, omega = f"{lease['max_cross_gram']:.0e}", f"{lease['max_merged_omega']:.0e}"
        target = pct(lease["target_retention"], 0)
        lines += [
            "",
            f"Leased rows are relative to the leased single adapters (reverse {s_rev}, arith {s_ari}). "
            f"Leases are disjoint to {cross} and the leased merge's largest overlap is ω = {omega}, "
            f"but the plan's {target} retention target is **{verdict}**.",
        ]
    orc = exp.get("oracle")
    if orc:
        state = "on" if orc["flag_on"] else "off"
        verdict = "met" if orc["acceptance_met"] else "not met"
        lines += [
            "",
            f"Merge oracle (moonshot, {state} by default): runtime {orc['runtime_s']:.1f} s (target < 30 s); "
            f"its chosen merge's loss is {orc['gap_vs_best_uniform']:+.1%} vs the best uniform strategy "
            f"(`{orc['best_uniform']['name']}`; target within 2%); Spearman of predicted vs actual loss "
            f"{orc['spearman']:.2f} (target 0.7). Acceptance **{verdict}**.",
        ]
    lines += [
        "",
        f"Source: `site/public/data/experiment.json` ({exp['command']}, seed {exp['seeds']['base']}, "
        f"torch {exp['platform']['torch']}, full run {exp['timing_s']['total']:.0f} s on CPU).",
        END,
    ]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--readme", type=Path, default=ROOT / "README.md")
    p.add_argument("--data", type=Path, default=ROOT / "site" / "public" / "data" / "experiment.json")
    args = p.parse_args()
    exp = json.loads(args.data.read_text())
    if exp.get("quick"):
        print("refusing to publish numbers from a --quick run", file=sys.stderr)
        return 1
    text = args.readme.read_text()
    if START not in text or END not in text:
        print(f"{args.readme} has no results markers", file=sys.stderr)
        return 1
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = head + render(exp) + tail
    if args.check:
        if new != text:
            print("README.md results are out of date: run python scripts/readme_numbers.py", file=sys.stderr)
            return 1
        return 0
    args.readme.write_text(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
