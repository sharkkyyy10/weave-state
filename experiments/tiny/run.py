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
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

from weave.adapter import Adapter
from weave.experiment import (
    SEED_DEFAULT,
    TASKS,
    AdapterJob,
    adapter_from_payload,
    capture_inputs,
    deterministic,
    evaluate,
    pretrain,
    probe_gradients,
    profile_task,
    run_adapter_job,
    task_batches,
    validate_results,
)
from weave.forecast import forecast, gradient_subspaces
from weave.lease import LeaseRegistry, max_cross_gram
from weave.merge import calibrate_balance, merge_adapters
from weave.oracle import CANDIDATES, MOONSHOT_DEFAULT, curvature, oracle
from weave.semantic import crosstalk as crosstalk_rows
from weave.subspace import Factored

SEED = SEED_DEFAULT
FULL = {
    "pretrain_steps": 2000,
    "adapter_steps": 400,
    "eval_batches": 8,
    "eval_batch_size": 64,
    "probe_batches": 32,
    "profile_batches": 16,
    "calibration_batches": 8,
}
QUICK = {
    "pretrain_steps": 200,
    "adapter_steps": 40,
    "eval_batches": 2,
    "eval_batch_size": 64,
    "probe_batches": 4,
    "profile_batches": 4,
    "calibration_batches": 1,
}
STRATEGIES = ("sum", "ties", "orthogonal", "auto")
THRESHOLD = 0.5
SWEEP = (0.5, 0.25, 0.1, 0.05)
# Lease order and size per branch. arith's adapter fits in 8 read directions per layer; reverse
# needs many more (see experiments/tiny/README.md), so it leases 64 of the 120 left.
LEASES = (("arith", 8), ("reverse", 64))
LEASE_TARGET = 0.95
CACHE = Path(__file__).resolve().parent / ".cache"
ROOT = Path(__file__).resolve().parents[2]


def r4(x: float) -> float:
    return round(float(x), 4)


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va > 0 and vb > 0 else 0.0


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="200-step smoke run")
    p.add_argument("--out", type=Path, default=ROOT / "site" / "public" / "data")
    p.add_argument("--workers", type=int, default=4, help="parallel single-threaded training processes")
    p.add_argument("--seed", type=int, default=SEED_DEFAULT, help="seed for the base, adapters and data")
    args = p.parse_args(argv)
    global SEED
    SEED = args.seed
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

    # Forecast before any adapter is trained: gradient subspaces on 32 probe batches per task.
    t = time.perf_counter()
    grad_subs = {
        task: gradient_subspaces(probe_gradients(model, None, task, n_batches=cfg["probe_batches"]), 8)
        for task in TASKS
    }
    fc_rows = forecast(grad_subs["reverse"], grad_subs["arith"])
    timing["forecast"] = time.perf_counter() - t

    # Data-driven leases from the base model's activations on each task's probe batches.
    t = time.perf_counter()
    samples = {task: capture_inputs(model, task_batches(task, 8, 16, SEED, "probe")) for task in TASKS}
    layer_dims = {n: m.base.in_features for n, m in model.targets().items()}
    with tempfile.TemporaryDirectory() as lease_dir:
        registry = LeaseRegistry.load(lease_dir, seed=SEED)
        bases = {branch: registry.lease(branch, rank, layer_dims, samples) for branch, rank in LEASES}
    cross = max_cross_gram(bases)
    timing["leases"] = time.perf_counter() - t

    t = time.perf_counter()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    jobs = [AdapterJob(task, task, SEED, cfg["adapter_steps"], state) for task in TASKS]
    jobs += [
        AdapterJob(
            f"leased-{task}",
            task,
            SEED,
            cfg["adapter_steps"],
            state,
            {k: v.float() for k, v in bases[task].items()},
        )
        for task in TASKS
    ]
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
    # Leased adapters, merged with the default strategy.
    leased_single = {task: score(adapters[f"leased-{task}"])[task]["acc"] for task in TASKS}
    leased = merge_adapters(
        adapters["leased-reverse"], adapters["leased-arith"], strategy="auto", threshold=THRESHOLD
    )
    s = score(leased.adapter)
    acc = {task: s[task]["acc"] for task in TASKS}
    leased_retained = {
        task: r4(acc[task] / leased_single[task]) if leased_single[task] > 0 else 0.0 for task in TASKS
    }
    max_leased_omega = max((r.overlap for r in leased.rows), default=0.0)
    rows.append(
        {
            "name": "leased",
            "acc": acc,
            "loss": {task: s[task]["loss"] for task in TASKS},
            "retained": leased_retained,
            "delta": {task: r4(acc[task] - leased_single[task]) for task in TASKS},
            "conflicts": leased.conflict_count,
            "single": leased_single,
            "retained_vs_unleased": retained(acc),
            "max_omega": max_leased_omega,
        }
    )
    # Merge oracle (moonshot): Taylor expansion around the naive sum merge.
    t_or = time.perf_counter()
    reference = merges["sum"].adapter
    probe_sets = {task: task_batches(task, cfg["calibration_batches"], 64, SEED, "probe") for task in TASKS}

    def probe_total(adapter: Any) -> float:
        return sum(evaluate(model, adapter, probe_sets[task])["loss"] for task in TASKS)

    curv = {
        task: curvature(probe_gradients(model, reference, task, n_batches=cfg["probe_batches"]), 16)
        for task in TASKS
    }
    orc = oracle(
        adapters["reverse"], adapters["arith"], curv, reference, threshold=THRESHOLD, confirm=probe_total
    )
    choice_score = score(orc.choice)
    oracle_runtime = time.perf_counter() - t_or
    ref_test = {task: rows[0]["loss"][task] for task in TASKS}  # rows[0] is "sum", the reference
    actual_uniform: dict[str, float] = {}
    for name in CANDIDATES:
        res = merges.get(name) or merge_adapters(
            adapters["reverse"], adapters["arith"], strategy=name, threshold=THRESHOLD
        )
        sc = score(res.adapter)
        actual_uniform[name] = sum(sc[task]["loss"] for task in TASKS)
    actual_uniform["auto"] = sum(score(merges["auto"].adapter)[task]["loss"] for task in TASKS)
    predicted_uniform = {
        name: sum(ref_test[task] + orc.predicted_uniform[name][task] for task in TASKS) for name in CANDIDATES
    }
    choice_actual = sum(choice_score[task]["loss"] for task in TASKS)
    choice_pred = sum(ref_test[task] + orc.predicted_choice[task] for task in TASKS)
    best_name = min(actual_uniform, key=lambda k: actual_uniform[k])
    rho = spearman([predicted_uniform[n] for n in CANDIDATES], [actual_uniform[n] for n in CANDIDATES])
    within = choice_actual <= 1.02 * actual_uniform[best_name]
    acc = {task: choice_score[task]["acc"] for task in TASKS}
    rows.append(
        {
            "name": "oracle",
            "acc": acc,
            "loss": {task: choice_score[task]["loss"] for task in TASKS},
            "retained": retained(acc),
            "delta": {task: r4(acc[task] - own[task]) for task in TASKS},
            "conflicts": 0,
        }
    )
    oracle_block = {
        "expansion_point": "sum",
        "probe_batches": cfg["probe_batches"],
        "candidates": list(CANDIDATES),
        "points": [
            {"strategy": n, "predicted": r4(predicted_uniform[n]), "actual": r4(actual_uniform[n])}
            for n in CANDIDATES
        ],
        "assignment": orc.assignment,
        "choice": {"predicted": r4(choice_pred), "actual": r4(choice_actual), "acc": acc},
        "confirmation": {
            "on": "probe batches",
            "choice_loss": r4(orc.confirmed_loss or 0.0),
            "reference_loss": r4(orc.reference_loss or 0.0),
            "fell_back_to_reference": orc.fell_back,
        },
        "best_uniform": {"name": best_name, "actual": r4(actual_uniform[best_name])},
        "gap_vs_best_uniform": r4(choice_actual / actual_uniform[best_name] - 1.0),
        "within_2pct": within,
        "spearman": r4(rho),
        "runtime_s": round(oracle_runtime, 1),
        "acceptance_met": bool(within and rho >= 0.7 and oracle_runtime < 30),
        "flag_on": MOONSHOT_DEFAULT,
    }
    # Semantic conflicts: behavior profiles (K-FAC factors) of each adapter on its own task.
    t_sem = time.perf_counter()
    profiles = {
        task: profile_task(model, adapters[task], task, n_batches=cfg["profile_batches"], seed=SEED)
        for task in TASKS
    }
    fac = {
        task: {n: Factored.from_layer(adapters[task][n]) for n in adapters[task].names()} for task in TASKS
    }
    talk = crosstalk_rows(fac["reverse"], fac["arith"], profiles["reverse"], profiles["arith"])
    # Ground truth for the predictor: the loss each task loses when the other adapter's change is
    # added in one layer only (measured on the test batches; nothing is selected with it).
    own_loss = {task: single[task][task]["loss"] for task in TASKS}
    other_of = {"reverse": "arith", "arith": "reverse"}
    damage: dict[str, dict[str, float]] = {}
    for name in adapters["reverse"].names():
        damage[name] = {}
        for task in TASKS:
            one = merge_adapters(
                Adapter({name: adapters[task][name]}),
                Adapter({name: adapters[other_of[task]][name]}),
                strategy="sum",
            ).adapter
            probe_ad = Adapter({**adapters[task].layers, name: one[name]})
            damage[name][task] = evaluate(model, probe_ad, evals[task])["loss"] - own_loss[task]
    pred_pairs = [talk[n].on_ours for n in damage] + [talk[n].on_theirs for n in damage]
    dmg_pairs = [damage[n]["reverse"] for n in damage] + [damage[n]["arith"] for n in damage]
    omega_by_layer = {c.layer: c.overlap for c in merges["auto"].conflicts}
    omega_pairs = [omega_by_layer[n] for n in damage] * 2
    with_profiles = merge_adapters(
        adapters["reverse"],
        adapters["arith"],
        threshold=THRESHOLD,
        profiles=(profiles["reverse"], profiles["arith"]),
    )
    flagged = sorted(r.layer for r in with_profiles.rows if r.status == "SEMANTIC")
    total_damage = sum(max(0.0, v) for d in damage.values() for v in d.values())
    flagged_damage = sum(max(0.0, v) for n in flagged for v in damage[n].values())

    # Balanced RegMean: the balance is chosen on probe batches only, never on the test batches.
    def probe_acc(adapter: Any) -> dict[str, float]:
        return {f"{task}/acc": evaluate(model, adapter, probe_sets[task])["acc"] for task in TASKS}

    probe_single = {f"{task}/acc": probe_acc(adapters[task])[f"{task}/acc"] for task in TASKS}
    pair = (profiles["reverse"], profiles["arith"])

    def regmean_at(b: float, strategy: str = "regmean") -> Any:
        return merge_adapters(
            adapters["reverse"],
            adapters["arith"],
            strategy=strategy,
            threshold=THRESHOLD,
            profiles=pair,
            balance=b,
        )

    best_b, trials = calibrate_balance(lambda b: probe_acc(regmean_at(b).adapter), probe_single)
    for label, res in (("regmean", regmean_at(best_b)), ("auto+profiles", regmean_at(best_b, "auto"))):
        sc = score(res.adapter)
        acc = {task: sc[task]["acc"] for task in TASKS}
        rows.append(
            {
                "name": label,
                "acc": acc,
                "loss": {task: sc[task]["loss"] for task in TASKS},
                "retained": retained(acc),
                "delta": {task: r4(acc[task] - own[task]) for task in TASKS},
                "conflicts": res.conflict_count,
                "semantic": res.semantic_count,
                "balance": best_b,
            }
        )
    semantic_block = {
        "profile_batches": cfg["profile_batches"],
        "spearman_crosstalk_vs_damage": r4(spearman(pred_pairs, dmg_pairs)),
        "spearman_omega_vs_damage": r4(spearman(omega_pairs, dmg_pairs)),
        "flagged": flagged,
        "flagged_damage_share": r4(flagged_damage / total_damage) if total_damage > 0 else 0.0,
        "share_threshold": 0.8,
        "points": [
            {
                "layer": n,
                "task": task,
                "predicted": talk[n].on_ours if task == "reverse" else talk[n].on_theirs,
                "damage": r4(damage[n][task]),
            }
            for n in damage
            for task in TASKS
        ],
        "balance": {
            "chosen": best_b,
            "on": "probe batches",
            "trials": [{"balance": tr.balance, "worst_retention": r4(tr.score)} for tr in trials],
        },
        "runtime_s": round(time.perf_counter() - t_sem, 1),
    }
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
    fc_by_layer = {r.layer: r for r in fc_rows}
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
                "forecast_omega": r4(fc_by_layer[c.layer].omega) if c.layer in fc_by_layer else 0.0,
                "forecast_score": r4(fc_by_layer[c.layer].score) if c.layer in fc_by_layer else 0.0,
                "crosstalk_on_reverse": talk[c.layer].on_ours if c.layer in talk else 0.0,
                "crosstalk_on_arith": talk[c.layer].on_theirs if c.layer in talk else 0.0,
                "damage_reverse": r4(damage[c.layer]["reverse"]) if c.layer in damage else 0.0,
                "damage_arith": r4(damage[c.layer]["arith"]) if c.layer in damage else 0.0,
                "semantic": c.layer in flagged,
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
        "leases": {
            "order": [b for b, _ in LEASES],
            "ranks": dict(LEASES),
            "data_driven": True,
            "max_cross_gram": cross,
            "max_merged_omega": max_leased_omega,
            "single": leased_single,
            "retained": leased_retained,
            "target_retention": LEASE_TARGET,
            "target_met": all(v >= LEASE_TARGET for v in leased_retained.values()),
        },
        "oracle": oracle_block,
        "semantic": semantic_block,
        "forecast": {
            "probe_batches": cfg["probe_batches"],
            "rank": 8,
            "spearman_vs_measured_omega": r4(
                spearman(
                    [r.omega for r in sorted(fc_rows, key=lambda r: r.layer)],
                    [c.overlap for c in sorted(auto.conflicts, key=lambda c: c.layer)],
                )
            ),
            "top_layer": fc_rows[0].layer,
        },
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
        for name, adapter in adapters.items():
            save_adapter(adapter, CACHE / f"{name}.safetensors", CACHE / f"{name}.json")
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
