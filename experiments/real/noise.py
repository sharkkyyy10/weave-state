"""Is single-module damage above the numerical noise floor?

    python experiments/real/noise.py --size 1b --pair code:maths

For 24 seeded modules, measure t's test-loss change when o's delta is added at full size and at
1/1000 of it. The tiny version's true effect is about 1000x smaller, so what it measures is mostly
bf16 rounding: the noise floor. Also repeats one evaluation to check it is deterministic.
Writes results/<size>/r<rank>/noise.json.
"""

from __future__ import annotations

import argparse
import random
import statistics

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
from damage import Evaluator, set_on


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--pair", default="code:maths")
    args = p.parse_args()
    t, o = args.pair.split(":")
    bank = sorted(x for x in TASKS if adapter_path(args.size, x, args.rank).exists())
    model, tok = load_model(args.size)
    exact_mode(model)
    layers = wrap(model)
    for x in bank:
        for n, (left, right) in load_adapter(adapter_path(args.size, x, args.rank)).items():
            layers[n].add(x, left, right)
    ev = Evaluator(model, tok, t)
    set_on(layers, t)
    base = ev.loss()
    repeat = ev.loss()
    mods = random.Random(7).sample(sorted(layers), 24)
    rows = []
    for m in mods:
        vals = {}
        for scale in (1.0, 1e-3):
            set_on(layers, t)
            layers[m].on[o] = scale
            vals[scale] = ev.loss() - base
        rows.append({"module": m, "full": vals[1.0], "tiny": vals[1e-3]})
    set_on(layers, t)
    full = [abs(r["full"]) for r in rows]
    tiny = [abs(r["tiny"]) for r in rows]
    out = {
        "pair": [t, o],
        "deterministic": base == repeat,
        "median_abs_full": statistics.median(full),
        "median_abs_tiny": statistics.median(tiny),
        "signal_to_noise_median": statistics.median(full) / max(statistics.median(tiny), 1e-30),
        "modules_above_10x_noise": sum(f > 10 * statistics.median(tiny) for f in full),
        "rows": rows,
    }
    write_json(RESULTS / args.size / f"r{args.rank}" / "noise.json", out)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
