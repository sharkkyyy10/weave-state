"""Train one LoRA adapter per task with one fixed recipe.

    python experiments/real/train.py --size 1b                 # all ten tasks
    python experiments/real/train.py --size 1b --tasks code sql --rank 4

Adapters are written to ~/.cache/weave-real/<size>/r<rank>/adapters/<task>.safetensors with the
scale folded into L, so ``δW = L @ R``. A JSON line per adapter (losses, time) goes to
results/<size>/r<rank>/train.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from common import (
    RECIPE,
    RESULTS,
    SEED,
    TASKS,
    adapter_path,
    batches,
    load_model,
    load_task,
    token_loss,
    wrap,
)
from safetensors.torch import save_file


@torch.no_grad()
def eval_loss(model, examples, pad: int, size: int = 8) -> float:  # type: ignore[no-untyped-def]
    total, count = 0.0, 0
    for b in batches(examples, size, pad):
        n = int((b["labels"][:, 1:] != -100).sum())
        total += float(token_loss(model, b)) * n
        count += n
    return total / count


def train_one(model, layers, tok, task: str, rank: int, out: Path) -> dict:  # type: ignore[no-untyped-def]
    cfg = dict(RECIPE, rank=rank, alpha=2 * rank)
    gen = torch.Generator().manual_seed(SEED * 1000 + sorted(TASKS).index(task))
    for w in layers.values():
        w.make_trainable(cfg["rank"], cfg["alpha"], gen)
    data = load_task(task, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for w in layers.values() for p in w.trainable.parameters()]  # type: ignore[union-attr]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    train = list(data["train"])
    random.Random(SEED).shuffle(train)
    steps, micro, per = cfg["steps"], cfg["micro"], cfg["batch"]
    acc = per // micro
    t0, losses, pos = time.perf_counter(), [], 0
    model.train()
    for step in range(steps):
        lr = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"]) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(acc):
            chunk = [train[(pos + i) % len(train)] for i in range(micro)]
            pos += micro
            b = next(batches(chunk, micro, pad))
            loss = token_loss(model, b) / acc
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(tot)
    model.eval()
    flat = {}
    for name, w in layers.items():
        left, right = w.trained_delta()
        flat[name + ".L"], flat[name + ".R"] = left.contiguous(), right.contiguous()
        w.trainable = None
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(out), metadata={"task": task, "recipe": json.dumps(cfg)})
    return {
        "task": task,
        "rank": rank,
        "seconds": round(time.perf_counter() - t0, 1),
        "first_loss": round(sum(losses[:20]) / 20, 4),
        "last_loss": round(sum(losses[-20:]) / 20, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--tasks", nargs="+", default=sorted(TASKS))
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--steps", type=int, default=RECIPE["steps"], help="change only for smoke tests")
    args = p.parse_args()
    RECIPE["steps"] = args.steps
    torch.manual_seed(SEED)
    model, tok = load_model(args.size)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = wrap(model)
    log = RESULTS / args.size / f"r{args.rank}" / "train.json"
    rows = json.loads(log.read_text()) if log.exists() else []
    for task in args.tasks:
        out = adapter_path(args.size, task, args.rank)
        if out.exists():
            print(f"{task}: exists, skipped", flush=True)
            continue
        row = train_one(model, layers, tok, task, args.rank, out)
        rows = [r for r in rows if r["task"] != task] + [row]
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(sorted(rows, key=lambda r: r["task"]), indent=1) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
