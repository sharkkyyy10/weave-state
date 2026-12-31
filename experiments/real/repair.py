"""Is the per-module map useful? Repair only the modules predicted to break, and compare.

    python experiments/real/repair.py --size 1b --pairs code:maths medicine:sql

For each pair both adapters are merged with ``sum`` everywhere except a few repaired modules,
where balanced RegMean (weave.strategies.merge_regmean, balance 0.5, never tuned) is used:

* ``repair_crosstalk_k3`` / ``k10``: the modules with the largest predicted crosstalk, both ways
* ``repair_size_k3``: the modules with the largest incoming updates (the cheap baseline)
* ``repair_random_k3``: three random modules, five seeded draws (mean reported)
* ``repair_measured_k3``: the three modules with the largest measured single-module damage (a
  reference that uses the test split, so not a method; not a ceiling either, because
  single-module damage need not add up)

and against whole-model merges: ``sum``, ``ties`` (weave's TIES, density 0.2) and ``regmean``
everywhere. Each task's cost is its test loss with the merge minus its loss with its own adapter
alone. Results: results/<size>/r<rank>/repair/<a>__<b>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Any

import torch
from common import (
    DEVICE,
    RECIPE,
    RESULTS,
    TASKS,
    adapter_path,
    batches,
    block_of,
    exact_mode,
    load_adapter,
    load_model,
    load_task,
    wrap,
    write_json,
)
from damage import Evaluator, out_path

from weave.profile import LayerProfile
from weave.strategies import LayerContext, merge_regmean, ties_dense
from weave.subspace import Factored

KIND = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "gate_proj": "mlp", "up_proj": "mlp"}
BLOCKS_PER_PASS = 7


def input_key(name: str) -> str:
    block, mod = name.split(".")
    return f"{block}.{KIND.get(mod, mod)}"


@torch.no_grad()
def input_moments(model: Any, layers: dict, tok: Any, task: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Full ``A = E[x xᵀ]`` (per token, probe split, task's own adapter on) for each input of ``names``,
    collected a few blocks at a time so the moments of wide layers fit in GPU memory."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    data = load_task(task, tok)["probe"]
    for w in layers.values():
        for k in w.on:
            w.on[k] = 1.0 if k == task else 0.0
    keys = sorted({input_key(n) for n in names}, key=lambda k: (int(k.split(".")[0][1:]), k))
    blocks = sorted({int(k.split(".")[0][1:]) for k in keys})
    out: dict[str, torch.Tensor] = {}
    for start in range(0, len(blocks), BLOCKS_PER_PASS):
        group = set(blocks[start : start + BLOCKS_PER_PASS])
        moments = _Moments()
        handles = [layers[n].register_forward_hook(moments.hook(n)) for n in names if block_of(n) in group]
        try:
            for b in batches(data, 8, pad):
                moments.start_batch(b["attention_mask"].bool().to(DEVICE))
                model.model(
                    input_ids=b["input_ids"].to(DEVICE), attention_mask=b["attention_mask"].to(DEVICE)
                )
        finally:
            for h in handles:
                h.remove()
        out.update(moments.result())
        del moments
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return out


class _Moments:
    """Sums of x xᵀ per module input; q/k/v (and gate/up) share one input, counted once a batch."""

    def __init__(self) -> None:
        self.acc: dict[str, torch.Tensor] = {}
        self.rows: dict[str, int] = {}
        self.seen: set[str] = set()
        self.mask: torch.Tensor | None = None

    def start_batch(self, mask: torch.Tensor) -> None:
        self.mask, self.seen = mask, set()

    def hook(self, name: str):  # type: ignore[no-untyped-def]
        key = input_key(name)

        def fn(_m: Any, inputs: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            if key in self.seen:
                return
            self.seen.add(key)
            x = inputs[0][self.mask].float()
            self.acc[key] = self.acc[key] + x.T @ x if key in self.acc else x.T @ x
            self.rows[key] = self.rows.get(key, 0) + int(x.shape[0])

        return fn

    def result(self) -> dict[str, torch.Tensor]:
        return {k: (v / self.rows[k]).double().cpu() for k, v in self.acc.items()}


def regmean_delta(fa: Factored, fb: Factored, moment_a: torch.Tensor, moment_b: torch.Tensor) -> Factored:
    """weave's balanced RegMean at balance 0.5 (only the input moments A are used)."""
    zero = torch.zeros(1, 1, dtype=torch.float64)
    ctx = LayerContext(LayerProfile(moment_a, zero), LayerProfile(moment_b, zero), 0.5)
    return merge_regmean(fa, fb, ctx).delta


def top(names: list[str], score: dict[str, float], k: int) -> list[str]:
    return sorted(names, key=lambda n: (-score[n], n))[:k]


def install(layers: dict, merged: dict[str, Any]) -> None:
    """Make ``merged[name]`` (a Factored, or a dense tensor) the only active delta of each module."""
    for name, w in layers.items():
        for k in list(w.on):
            w.on[k] = 0.0
        w.L.pop("_merged", None)
        w.R.pop("_merged", None)
        w.dense = None
        d = merged[name]
        if isinstance(d, Factored):
            w.add("_merged", d.L.float(), d.R.float(), on=1.0)
        else:
            w.dense = d.to(DEVICE, torch.bfloat16)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--pairs", nargs="+", required=True, help="a:b")
    args = p.parse_args()
    bank = sorted(t for t in TASKS if adapter_path(args.size, t, args.rank).exists())
    feats = json.loads((RESULTS / args.size / f"r{args.rank}" / "features.json").read_text())
    model, tok = load_model(args.size)
    exact_mode(model)
    layers = wrap(model)
    ad = {t: load_adapter(adapter_path(args.size, t, args.rank)) for t in bank}
    for t in bank:
        for n, (left, right) in ad[t].items():
            layers[n].add(t, left, right)
    names = list(layers)
    for spec in args.pairs:
        a, b = sorted(spec.split(":"))
        out = RESULTS / args.size / f"r{args.rank}" / "repair" / f"{a}__{b}.json"
        if out.exists():
            continue
        t0 = time.perf_counter()
        f_ab, f_ba = feats[f"{a}__{b}"], feats[f"{b}__{a}"]
        d_ab = json.loads(out_path(args.size, args.rank, a, b).read_text())
        d_ba = json.loads(out_path(args.size, args.rank, b, a).read_text())

        crosstalk = {n: f_ab[n]["crosstalk"] + f_ba[n]["crosstalk"] for n in names}
        size = {n: f_ab[n]["size"] + f_ba[n]["size"] for n in names}
        measured = {n: d_ab["damage"][n] + d_ba["damage"][n] for n in names}
        chosen = {
            "repair_crosstalk_k3": top(names, crosstalk, 3),
            "repair_crosstalk_k10": top(names, crosstalk, 10),
            "repair_size_k3": top(names, size, 3),
            "repair_measured_k3": top(names, measured, 3),
        }
        rng = random.Random(7)
        randoms = [rng.sample(names, 3) for _ in range(5)]
        fa = {n: Factored(*(x.double() for x in ad[a][n])) for n in names}
        fb = {n: Factored(*(x.double() for x in ad[b][n])) for n in names}
        summed = {n: fa[n] + fb[n] for n in names}
        need_regmean = names  # regmean everywhere is one of the comparisons
        mom_a = input_moments(model, layers, tok, a, need_regmean)
        mom_b = input_moments(model, layers, tok, b, need_regmean)

        rm = {n: regmean_delta(fa[n], fb[n], mom_a[input_key(n)], mom_b[input_key(n)]) for n in names}
        configs: dict[str, dict[str, Any]] = {
            "sum": summed,
            "regmean": rm,
            "ties": {n: ties_dense([fa[n].dense(), fb[n].dense()]).float() for n in names},
        }
        for label, mods in chosen.items():
            configs[label] = {n: (rm[n] if n in mods else summed[n]) for n in names}
        for i, mods in enumerate(randoms):
            configs[f"repair_random_k3_{i}"] = {n: (rm[n] if n in mods else summed[n]) for n in names}
        ev = {t: Evaluator(model, tok, t) for t in (a, b)}
        alone = {a: d_ab["loss_alone"], b: d_ba["loss_alone"]}
        cost: dict[str, dict[str, float]] = {}
        for label, merged in configs.items():
            install(layers, merged)
            cost[label] = {t: ev[t].loss() - alone[t] for t in (a, b)}
        for w in layers.values():
            w.dense = None
            w.L.pop("_merged", None)
            w.R.pop("_merged", None)
        rand = [cost[f"repair_random_k3_{i}"] for i in range(len(randoms))]
        cost["repair_random_k3"] = {t: statistics.fmean(r[t] for r in rand) for t in (a, b)}
        row = {
            "pair": [a, b],
            "chosen": chosen,
            "random": randoms,
            "cost": cost,
            "mean_cost": {k: statistics.fmean(v.values()) for k, v in cost.items()},
            "worst_cost": {k: max(v.values()) for k, v in cost.items()},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        write_json(out, row)
        print(
            json.dumps(
                {
                    "pair": row["pair"],
                    "mean_cost": {
                        k: round(v, 4) for k, v in row["mean_cost"].items() if "random_k3_" not in k
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
