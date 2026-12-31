"""Measure merge damage layer by layer: the ground truth the predictors are scored against.

    python experiments/real/damage.py --size 1b --pairs code:maths medicine:sql
    python experiments/real/damage.py --size 1b --all          # every pair in the bank

For an ordered pair (target t, other o): with t's adapter on everywhere, add o's delta to one
module at a time and record the increase in t's test loss (response tokens). Then add o's delta
to every module at once, to check whether single-module damage adds up, and record how far that
full merge moves t's residual stream at each block (MergeProbe's "activation shift", which needs
the merged model and so is not a cheap predictor). Both directions of every pair are measured.
Results: results/<size>/r<rank>/damage/<t>__<o>.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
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
    exact_mode,
    load_adapter,
    load_model,
    load_task,
    response_nll,
    wrap,
    write_json,
)

EVAL_BATCH = 8


def out_path(size: str, rank: int, target: str, other: str) -> Any:
    return RESULTS / size / f"r{rank}" / "damage" / f"{target}__{other}.json"


class Evaluator:
    """Test-split loss for one task, summed over response tokens, on fixed padded batches."""

    def __init__(self, model: Any, tok: Any, task: str) -> None:
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.model = model
        self.batches = [
            {k: v.to(DEVICE) for k, v in b.items()}
            for b in batches(load_task(task, tok)["test"], EVAL_BATCH, pad)
        ]
        self.tokens = sum(int((b["labels"][:, 1:] != -100).sum()) for b in self.batches)

    @torch.no_grad()
    def loss(self) -> float:
        total = torch.zeros((), device=DEVICE, dtype=torch.float64)
        for b in self.batches:
            total += self._nll(b)
        return float(total) / self.tokens

    def _nll(self, b: dict[str, torch.Tensor], hidden: bool = False) -> Any:
        res = response_nll(self.model, b, reduction="sum", hidden=hidden)
        return (res[0].double(), res[1]) if hidden else res.double()

    @torch.no_grad()
    def shift(self, alone: Any, merged: Any) -> list[float]:
        """Per block, ‖h_merged - h_alone‖ / ‖h_alone‖ over the test tokens (block outputs)."""
        num: torch.Tensor | None = None
        den: torch.Tensor | None = None
        for b in self.batches:
            m = b["attention_mask"].bool()
            alone()
            ha = torch.stack([h[m].float() for h in self._nll(b, hidden=True)[1][1:]])
            merged()
            hm = torch.stack([h[m].float() for h in self._nll(b, hidden=True)[1][1:]])
            n_b = ((hm - ha) ** 2).sum(dim=(1, 2)).double()
            d_b = (ha**2).sum(dim=(1, 2)).double()
            num = n_b if num is None else num + n_b
            den = d_b if den is None else den + d_b
        assert num is not None and den is not None
        return [round(float(x), 6) for x in (num / den).sqrt()]


def claim(out: Any) -> bool:
    """Atomically claim one ordered pair, so GPU and CPU workers can share a run. A stale claim
    (its worker died) is a ``.claim`` file next to a missing result: delete it to retry."""
    import os

    lock = out.with_suffix(".claim")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    return True


def set_on(layers: dict, task: str, other: str | None = None, only: str | None = None) -> None:
    for name, w in layers.items():
        for k in w.on:
            w.on[k] = 0.0
        w.on[task] = 1.0
        if other is not None and (only is None or only == name):
            w.on[other] = 1.0


def measure(model: Any, layers: dict, ev: Evaluator, target: str, other: str) -> dict:
    t0 = time.perf_counter()
    set_on(layers, target)
    base = ev.loss()
    per_module = {}
    for name in layers:
        set_on(layers, target, other, only=name)
        per_module[name] = ev.loss() - base
    set_on(layers, target, other)
    merged = ev.loss()
    shift = ev.shift(lambda: set_on(layers, target), lambda: set_on(layers, target, other))
    set_on(layers, target)
    return {
        "target": target,
        "other": other,
        "test_tokens": ev.tokens,
        "loss_alone": base,
        "loss_merged": merged,
        "damage_all": merged - base,
        "damage_sum_of_modules": sum(per_module.values()),
        "damage": per_module,
        "activation_shift": shift,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--pairs", nargs="*", default=[], help="a:b, both directions are measured")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    bank = sorted(t for t in TASKS if adapter_path(args.size, t, args.rank).exists())
    pairs = list(itertools.combinations(bank, 2)) if args.all else [tuple(x.split(":")) for x in args.pairs]
    model, tok = load_model(args.size)
    exact_mode(model)
    layers = wrap(model)
    for t in bank:
        for n, (left, right) in load_adapter(adapter_path(args.size, t, args.rank)).items():
            layers[n].add(t, left, right)
    evals: dict[str, Evaluator] = {}
    for a, b in pairs:
        for target, other in ((a, b), (b, a)):
            out = out_path(args.size, args.rank, target, other)
            if out.exists() or not claim(out):
                continue
            ev = evals.setdefault(target, Evaluator(model, tok, target))
            row = measure(model, layers, ev, target, other)
            write_json(out, row)
            out.with_suffix(".claim").unlink(missing_ok=True)
            print(
                json.dumps(
                    {k: row[k] for k in ("target", "other", "damage_all", "damage_sum_of_modules", "seconds")}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
