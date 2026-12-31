"""Did each adapter learn its task? Test loss of the base model and of base + adapter.

    python experiments/real/gain.py --size 1b

Writes results/<size>/r<rank>/gain.json: per task, base loss, adapter loss and the relative gain.
"""

from __future__ import annotations

import argparse

from common import (
    RECIPE,
    RESULTS,
    TASKS,
    adapter_path,
    exact_mode,
    load_adapter,
    load_model,
    wrap,
    write_json,
)
from damage import Evaluator


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    args = p.parse_args()
    bank = sorted(t for t in TASKS if adapter_path(args.size, t, args.rank).exists())
    model, tok = load_model(args.size)
    exact_mode(model)
    layers = wrap(model)
    for t in bank:
        for n, (left, right) in load_adapter(adapter_path(args.size, t, args.rank)).items():
            layers[n].add(t, left, right)
    rows = {}
    for t in bank:
        ev = Evaluator(model, tok, t)
        for w in layers.values():
            for k in w.on:
                w.on[k] = 0.0
        base = ev.loss()
        for w in layers.values():
            w.on[t] = 1.0
        tuned = ev.loss()
        rows[t] = {"base": round(base, 4), "adapter": round(tuned, 4), "gain": round(1 - tuned / base, 4)}
        print(t, rows[t], flush=True)
    write_json(RESULTS / args.size / f"r{args.rank}" / "gain.json", rows)


if __name__ == "__main__":
    main()
