"""Measure single-module damage again on 256 test examples, keeping every example's loss.

    python experiments/real/retest.py --size 1b --pairs code:maths medicine:science

damage.py used 64 test examples and stored only their total, so it cannot say how far the ranking
of modules depends on which examples were drawn. Here the test split is those 64 examples followed
by 192 new ones: the next usable rows of the same seeded shuffle, skipping exact copies of any
example already used. reliability.py turns the per-example losses into a reliability estimate.

Adding an update to a module of block k leaves blocks before k unchanged, so their output is kept
from the unmodified run and only blocks k and later are recomputed. The first 64 examples are
batched as in damage.py, and the run stops if they do not reproduce its committed values.

Results: results/<size>/r<rank>/retest/<t>__<o>.json. Finished batches are kept in WORK, so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import torch
from common import (
    DEVICE,
    MAX_LEN,
    RECIPE,
    RESULTS,
    SEED,
    SPLITS,
    TASKS,
    WORK,
    adapter_path,
    batches,
    block_of,
    exact_mode,
    exact_token_nll,
    load_adapter,
    load_model,
    load_task,
    prompt_text,
    wrap,
)
from damage import EVAL_BATCH, out_path, set_on

EXTRA = 192
TOLERANCE = 1e-6  # nats per token, against damage.py on the first 64 examples


def key_of(e: dict[str, torch.Tensor]) -> tuple[int, ...]:
    return tuple(e["ids"].tolist())


def extended_test(task: str, tok: Any) -> list[dict[str, torch.Tensor]]:
    """The 64 test examples of damage.py, then EXTRA new ones, sorted by length to save padding."""
    cache = WORK / "data" / f"{task}.extra{EXTRA}.pt"
    old = load_task(task, tok)
    if not cache.exists():
        import datasets  # heavy import, only when building the cache

        spec = TASKS[task]
        ds = datasets.load_dataset(spec.dataset, spec.config, split="train")
        order = list(range(len(ds)))
        random.Random(SEED).shuffle(order)
        known = [e for split in SPLITS for e in old[split]]
        seen = {key_of(e) for e in known}
        extra: list[dict[str, torch.Tensor]] = []
        position = 0
        for i in order:
            pair = spec.fmt(ds[i])
            if pair is None or not pair[0].strip() or not pair[1].strip():
                continue
            p_ids = tok(prompt_text(task, pair[0]), add_special_tokens=False)["input_ids"]
            r_ids = tok(pair[1].strip(), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            p_ids = p_ids[-(MAX_LEN - 16) :]
            e = {
                "ids": torch.tensor((p_ids + r_ids)[:MAX_LEN]),
                "labels": torch.tensor(([-100] * len(p_ids) + r_ids)[:MAX_LEN]),
            }
            if position < len(known):  # the original splits, in order: must match exactly
                if key_of(e) != key_of(known[position]):
                    raise RuntimeError(f"{task}: example {position} differs from the cached split")
                position += 1
                continue
            if key_of(e) in seen:
                continue
            seen.add(key_of(e))
            extra.append(e)
            if len(extra) == EXTRA:
                break
        if len(extra) < EXTRA:
            raise RuntimeError(f"{task}: only {len(extra)} new examples")
        extra.sort(key=lambda e: len(e["ids"]))
        torch.save(extra, cache)
    return old["test"] + torch.load(cache)


class Suffix:
    """Per-example losses of one batch, recomputing only the blocks a change can reach."""

    def __init__(self, model: Any, batch: dict[str, torch.Tensor]) -> None:
        self.model = model
        labels = batch["labels"][:, 1:].to(DEVICE)
        self.keep = labels != -100
        self.targets = labels[self.keep]
        self.rows = self.keep.nonzero()[:, 0]
        self.size = labels.shape[0]
        self.inputs: list[torch.Tensor] = []
        self.kwargs: list[dict[str, Any]] = []

        def record(_m: Any, args: tuple[torch.Tensor, ...], kwargs: dict[str, Any]) -> None:
            self.inputs.append(args[0])
            self.kwargs.append(kwargs)

        hooks = [b.register_forward_pre_hook(record, with_kwargs=True) for b in model.model.layers]
        try:
            out = model.model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                use_cache=False,
            )
        finally:
            for h in hooks:
                h.remove()
        self.base = self._losses(out.last_hidden_state)

    def _losses(self, hidden: torch.Tensor) -> torch.Tensor:
        nll = exact_token_nll(hidden[:, :-1][self.keep], self.targets, self.model.lm_head.weight)
        total = torch.zeros(self.size, dtype=torch.float64, device=nll.device)
        return total.index_add_(0, self.rows, nll.double())

    def from_block(self, k: int) -> torch.Tensor:
        h = self.inputs[k]
        for block, kwargs in zip(self.model.model.layers[k:], self.kwargs[k:], strict=True):
            h = block(h, **kwargs)
        return self._losses(self.model.model.norm(h))


@torch.no_grad()
def batch_losses(model: Any, layers: dict, batch: dict, target: str, other: str) -> dict[str, list[float]]:
    """Summed loss per example: alone, with one module changed (as a difference), with all changed."""
    set_on(layers, target)
    run = Suffix(model, batch)
    out = {"alone": run.base.tolist(), "tokens": run.keep.sum(1).tolist()}
    for name in layers:
        layers[name].on[other] = 1.0
        out[name] = (run.from_block(block_of(name)) - run.base).tolist()
        layers[name].on[other] = 0.0
    set_on(layers, target, other)
    out["all"] = (run.from_block(0) - run.base).tolist()
    set_on(layers, target)
    return out


def check_first_64(result: dict[str, list[float]], old: dict[str, Any]) -> float:
    """Largest difference from damage.py on the examples both runs share."""
    n = SPLITS["test"]
    tokens = sum(result["tokens"][:n])
    if tokens != old["test_tokens"]:
        raise RuntimeError(f"token counts differ: {tokens} against {old['test_tokens']}")
    gaps = [abs(sum(result[m][:n]) / tokens - v) for m, v in old["damage"].items()]
    gaps.append(abs(sum(result["all"][:n]) / tokens - old["damage_all"]))
    if max(gaps) > TOLERANCE:
        raise RuntimeError(f"does not reproduce damage.py: largest gap {max(gaps):.2e}")
    return max(gaps)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--pairs", nargs="+", required=True, help="a:b, both directions are measured")
    args = p.parse_args()
    out_dir = RESULTS / args.size / f"r{args.rank}" / "retest"
    parts = WORK / args.size / f"r{args.rank}" / "retest"
    todo = [d for x in args.pairs for d in (tuple(x.split(":")), tuple(reversed(x.split(":"))))]
    todo = [(t, o) for t, o in todo if not (out_dir / f"{t}__{o}.json").exists()]
    if not todo:
        return
    model, tok = load_model(args.size)
    exact_mode(model)
    layers = wrap(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for t in sorted({x for d in todo for x in d}):
        for n, (left, right) in load_adapter(adapter_path(args.size, t, args.rank)).items():
            layers[n].add(t, left, right)
    parts.mkdir(parents=True, exist_ok=True)
    for target, other in todo:
        old = json.loads(out_path(args.size, args.rank, target, other).read_text())
        result: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        for i, batch in enumerate(batches(extended_test(target, tok), EVAL_BATCH, pad)):
            part = parts / f"{target}__{other}.{i:02d}.json"
            if not part.exists():
                tmp = part.with_suffix(".tmp")
                tmp.write_text(json.dumps(batch_losses(model, layers, batch, target, other)))
                tmp.rename(part)
            for k, v in json.loads(part.read_text()).items():
                result.setdefault(k, []).extend(v)
            if (i + 1) * EVAL_BATCH == SPLITS["test"]:
                gap = check_first_64(result, old)
                print(f"{target} <- {other}: first 64 match, largest gap {gap:.1e}", flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        rounded = {k: v if k == "tokens" else [float(f"{x:.6g}") for x in v] for k, v in result.items()}
        body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in rounded.items())
        meta = f'"target": "{target}",\n"other": "{other}",\n"gap_first_64": {gap:.3e},\n'
        (out_dir / f"{target}__{other}.json").write_text("{" + meta + body + "}\n")
        print(f"{target} <- {other}: done, {(time.perf_counter() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
