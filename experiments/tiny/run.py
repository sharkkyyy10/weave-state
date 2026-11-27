"""The tiny experiment: train a base model and two adapters, merge them every way, write JSON.

    python experiments/tiny/run.py            # full run (writes site/public/data/*.json)
    python experiments/tiny/run.py --quick    # smoke run: 200 pretraining steps

Results are bit-for-bit reproducible on the same platform: every random draw is seeded through
weave.rng, torch runs with deterministic algorithms and one intra-op thread per process.
Independent trainings run in separate processes so the full run fits in three minutes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

from weave.experiment import (
    SEED_DEFAULT,
    TASKS,
    AdapterJob,
    adapter_from_payload,
    deterministic,
    evaluate,
    pretrain,
    run_adapter_job,
    task_batches,
    validate_results,
)
from weave.merge import merge_adapters

SEED = SEED_DEFAULT
FULL = {"pretrain_steps": 2000, "adapter_steps": 400, "eval_batches": 8, "eval_batch_size": 64}
QUICK = {"pretrain_steps": 200, "adapter_steps": 40, "eval_batches": 2, "eval_batch_size": 64}
STRATEGIES = ("sum", "ties", "orthogonal", "auto")
THRESHOLD = 0.5
SWEEP = (0.5, 0.25, 0.1, 0.05)
CACHE = Path(__file__).resolve().parent / ".cache"
ROOT = Path(__file__).resolve().parents[2]


def r4(x: float) -> float:
    return round(float(x), 4)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="200-step smoke run")
    p.add_argument("--out", type=Path, default=ROOT / "site" / "public" / "data")
    p.add_argument("--workers", type=int, default=4, help="parallel single-threaded training processes")
    args = p.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    deterministic(1)
    timing: dict[str, float] = {}
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    model = pretrain(SEED, cfg["pretrain_steps"])
    timing["pretrain"] = time.perf_counter() - t0
    probes = {k: task_batches(k, 2, 64, SEED, "test") for k in ("copy", "pred", "succ", "dsum")}
    base_skills = {k: r4(evaluate(model, None, b)["acc"]) for k, b in probes.items()}
    log(f"base model trained: {base_skills}")

    t = time.perf_counter()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    jobs = [AdapterJob(task, task, SEED, cfg["adapter_steps"], state) for task in TASKS]
    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=mp.get_context("spawn")) as pool:
        adapters = {name: adapter_from_payload(payload) for name, payload in pool.map(run_adapter_job, jobs)}
    timing["adapters"] = time.perf_counter() - t
    log("adapters trained")

    t = time.perf_counter()
    evals = {
        task: task_batches(task, cfg["eval_batches"], cfg["eval_batch_size"], SEED, "test") for task in TASKS
    }

    def score(adapter: Any) -> dict[str, dict[str, float]]:
        return {task: {k: r4(v) for k, v in evaluate(model, adapter, evals[task]).items()} for task in TASKS}

    single = {task: score(adapters[task]) for task in TASKS}
    own = {task: single[task][task]["acc"] for task in TASKS}

    def retained(acc: dict[str, float]) -> dict[str, float]:
        return {task: r4(acc[task] / own[task]) if own[task] > 0 else 0.0 for task in TASKS}

    rows = []
    merges = {}
    for name in STRATEGIES:
        res = merge_adapters(adapters["reverse"], adapters["arith"], strategy=name, threshold=THRESHOLD)
        merges[name] = res
        s = score(res.adapter)
        acc = {task: s[task]["acc"] for task in TASKS}
        rows.append(
            {
                "name": name,
                "acc": acc,
                "loss": {task: s[task]["loss"] for task in TASKS},
                "retained": retained(acc),
                "delta": {task: r4(acc[task] - own[task]) for task in TASKS},
                "conflicts": res.conflict_count,
            }
        )
    sweep = []
    for th in SWEEP:
        res = merge_adapters(adapters["reverse"], adapters["arith"], strategy="auto", threshold=th)
        s = score(res.adapter)
        acc = {task: s[task]["acc"] for task in TASKS}
        sweep.append(
            {"threshold": th, "conflicts": res.conflict_count, "acc": acc, "retained": retained(acc)}
        )
    timing["merge_and_eval"] = time.perf_counter() - t

    auto = merges["auto"]
    by_layer = {r.layer: r for r in auto.rows}
    # Energy the orthogonal strategy discards in each layer (shown on the site).
    ortho_lost = {r.layer: r.energy_lost for r in merges["orthogonal"].rows}
    layers = []
    for c in auto.conflicts:
        cmp = c.comparison
        row = by_layer.get(c.layer)
        layers.append(
            {
                "layer": c.layer,
                "omega": r4(c.overlap),
                "omega_out": r4(cmp.omega_out) if cmp else 0.0,
                "omega_in": r4(cmp.omega_in) if cmp else 0.0,
                "iota": r4(c.interference),
                "vec_cos": r4(cmp.vec_cos) if cmp else 0.0,
                "cos_out": [r4(x) for x in cmp.cos_out] if cmp else [],
                "cos_in": [r4(x) for x in cmp.cos_in] if cmp else [],
                "status": str(c.status),
                "strategy": row.strategy if row else "—",
                "energy_lost": r4(ortho_lost.get(c.layer, 0.0)),
                "norm_reverse": r4(c.norm_ours),
                "norm_arith": r4(c.norm_theirs),
            }
        )
    timing["total"] = time.perf_counter() - t0

    experiment = {
        "schema": 1,
        "command": "python experiments/tiny/run.py" + (" --quick" if args.quick else ""),
        "quick": args.quick,
        "seeds": {"base": SEED, "adapters": SEED, "data": SEED},
        "config": {
            **cfg,
            "model": {"layers": 4, "d_model": 128, "heads": 4, "mlp_ratio": 4, "positions": "rotary"},
            "adapter": {"rank": 8, "alpha": 16, "targets": ["attn.q", "attn.v", "mlp.up"], "replay": 0.25},
            "conflict_threshold": THRESHOLD,
        },
        "platform": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "timing_s": {k: round(v, 1) for k, v in timing.items()},
        "base": {
            "skills_acc": base_skills,
            "tasks_acc": {t: r4(evaluate(model, None, evals[t])["acc"]) for t in TASKS},
        },
        "single": single,
        "strategies": rows,
        "threshold_sweep": sweep,
    }
    conflicts = {"threshold": THRESHOLD, "pair": ["reverse", "arith"], "layers": layers}
    problems = validate_results(experiment, conflicts)
    if problems:
        raise SystemExit("invalid results: " + "; ".join(problems))
    if not args.quick:
        # Artifacts for trying the CLI on real adapters (see experiments/tiny/README.md).
        from weave.adapter import save_adapter

        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(state, CACHE / "base.pt")
        for task in TASKS:
            save_adapter(adapters[task], CACHE / f"{task}.safetensors", CACHE / f"{task}.json")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    (args.out / "conflicts.json").write_text(json.dumps(conflicts, indent=2) + "\n")
    log(f"single: { {t: own[t] for t in TASKS} }")
    for row in rows:
        log(f"{row['name']:<11} acc {row['acc']}  retained {row['retained']}  conflicts {row['conflicts']}")
    log(f"wrote {args.out / 'experiment.json'} and {args.out / 'conflicts.json'}")
    return experiment


if __name__ == "__main__":
    main(sys.argv[1:])
