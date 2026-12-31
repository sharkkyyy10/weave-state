"""Profile each task with its own adapter on, against every adapter in the bank, in one pass.

    python experiments/real/probe.py --size 1b                  # every task in the bank
    python experiments/real/probe.py --size 1b --tasks code sql

For task ``t`` and module ``m`` this collects, over the probe split (never the test split):

* K-FAC factors ``A = E[x xᵀ]`` (per token) and ``G = E_batch[Σ_tok g gᵀ]``, exactly as
  ``weave.profile.collect`` defines them, but stored projected onto the stacked factors of all
  adapters: ``R_all A R_allᵀ`` and ``L_allᵀ G L_all``. That projection is exact for the crosstalk
  ``½ tr(G δW_o A δW_oᵀ)`` of any adapter ``o`` in the bank and stays small for wide layers.
* Diagonal-Fisher terms with ``F = E_batch[(∂L/∂W)²]``: ``Σ F ⊙ δW_o²`` and ``Σ F ⊙ δW_t ⊙ δW_o``
  for every ``o`` (the Fisher-predicted damage and the Fisher-weighted update inner product).
* The mean weight gradient ``E_batch[∂L/∂W]`` (saved to disk, for gradient cosines).
* Per block, the top-32 principal directions of the residual stream entering the block.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch
from common import (
    DEVICE,
    RECIPE,
    RESULTS,
    TASKS,
    WORK,
    adapter_path,
    batches,
    load_adapter,
    load_model,
    load_task,
    response_nll,
    wrap,
    write_json,
)
from safetensors.torch import save_file

PCA_Q = 32
PROBE_BATCH = 4


def profile_path(size: str, task: str, rank: int, examples: int | None = None) -> Any:
    sub = "profiles" if examples is None else f"profiles_n{examples}"
    return WORK / size / f"r{rank}" / sub / f"{task}.pt"


def grad_path(size: str, task: str, rank: int) -> Any:
    return WORK / size / f"r{rank}" / "grads" / f"{task}.safetensors"


def profile_task(
    model: Any,
    layers: dict,
    tok: Any,
    task: str,
    bank: list[str],
    rank: int,
    batch: int = PROBE_BATCH,
    examples: int | None = None,
    crosstalk_only: bool = False,
) -> dict:
    data = load_task(task, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    own = bank.index(task)
    for w in layers.values():
        for k in w.on:
            w.on[k] = 1.0 if k == task else 0.0
    r_all = {n: torch.cat([w.R[k] for k in bank], 0) for n, w in layers.items()}  # (K r) x in
    l_all = {n: torch.cat([w.L[k] for k in bank], 1) for n, w in layers.items()}  # out x (K r)
    acc: dict[str, dict[str, Any]] = {
        n: {
            "A": torch.zeros(r_all[n].shape[0], r_all[n].shape[0], device=DEVICE, dtype=torch.float64),
            "G": torch.zeros(l_all[n].shape[1], l_all[n].shape[1], device=DEVICE, dtype=torch.float64),
            "rows": 0,
            "fisher_dmg": torch.zeros(len(bank), dtype=torch.float64),
            "fisher_dot": torch.zeros(len(bank), dtype=torch.float64),
            "grad": torch.zeros(w.out_features, w.in_features, dtype=torch.float32),
        }
        for n, w in layers.items()
    }
    n_blocks = len({n.split(".")[0] for n in layers})
    hidden = model.config.hidden_size
    h2 = torch.zeros(n_blocks, hidden, hidden, device=DEVICE, dtype=torch.float32)
    h_rows = 0
    saved: dict[str, torch.Tensor] = {}
    shared: dict[str, torch.Tensor] = {}
    mask_state: dict[str, torch.Tensor] = {}

    def fwd(name: str):  # type: ignore[no-untyped-def]
        def fn(_m: Any, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            block, mod = name.split(".")
            kind = {
                "q_proj": "attn",
                "k_proj": "attn",
                "v_proj": "attn",
                "gate_proj": "mlp",
                "up_proj": "mlp",
            }
            key = f"{block}.{kind.get(mod, mod)}"  # q/k/v (and gate/up) read the same tensor: keep one copy
            if key not in shared:
                shared[key] = inputs[0].detach()[mask_state["m"]].to(torch.bfloat16)
            saved[name] = shared[key]
            x = saved[name].float()
            xr = (x @ r_all[name].T).double()
            acc[name]["A"] += xr.T @ xr
            acc[name]["rows"] += int(x.shape[0])
            y = out if out.requires_grad else out.requires_grad_(True)

            def on_grad(g: torch.Tensor) -> None:
                gm = g[mask_state["m"]].float()
                gl = (gm @ l_all[name]).double()
                acc[name]["G"] += gl.T @ gl
                if crosstalk_only:
                    saved.pop(name)
                    return
                gw = gm.T @ saved.pop(name).float()  # ∂L/∂W for this batch
                f = gw * gw
                w = layers[name]
                d_own = w.L[task] @ w.R[task]
                for k, o in enumerate(bank):
                    d = d_own if k == own else w.L[o] @ w.R[o]
                    fd = f * d
                    acc[name]["fisher_dmg"][k] += float((fd * d).sum())
                    acc[name]["fisher_dot"][k] += float((fd * d_own).sum())
                acc[name]["grad"] += gw.cpu()

            y.register_hook(on_grad)
            return y

        return fn

    handles = [w.register_forward_hook(fwd(n)) for n, w in layers.items()]
    n_batches = 0
    t0 = time.perf_counter()
    try:
        with torch.enable_grad():
            for b in batches(data["probe"][:examples], batch, pad):
                m = b["attention_mask"].bool().to(DEVICE)
                mask_state["m"] = m
                shared.clear()
                loss, hidden_states = response_nll(model, b, hidden=True)
                with torch.no_grad():
                    for i in range(n_blocks):
                        h = hidden_states[i].detach()[m].float()
                        h2[i] += h.T @ h
                    h_rows += int(m.sum())
                loss.backward()
                n_batches += 1
    finally:
        for h in handles:
            h.remove()
    pca = []
    for i in range(n_blocks):
        _evals, evecs = torch.linalg.eigh((h2[i] / h_rows).double())
        pca.append(evecs[:, -PCA_Q:].flip(1).float().cpu())
    prof = {
        "task": task,
        "bank": bank,
        "rank": rank,
        "batches": n_batches,
        "seconds": round(time.perf_counter() - t0, 1),
        "pca": torch.stack(pca),
        "layers": {
            n: {
                "A": (a["A"] / max(a["rows"], 1)).cpu(),
                "G": (a["G"] / n_batches).cpu(),
                "fisher_dmg": a["fisher_dmg"] / n_batches,
                "fisher_dot": a["fisher_dot"] / n_batches,
            }
            for n, a in acc.items()
        },
    }
    grads = {n: (a["grad"] / n_batches).to(torch.bfloat16).contiguous() for n, a in acc.items()}
    return {"profile": prof, "grads": grads}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--batch", type=int, default=PROBE_BATCH, help="examples per backward pass")
    p.add_argument(
        "--examples", type=int, help="use only the first N probe examples (sample-efficiency runs)"
    )
    p.add_argument(
        "--crosstalk-only", action="store_true", help="skip the baselines' statistics (timing runs)"
    )
    args = p.parse_args()
    if args.crosstalk_only and args.examples is None:
        p.error("--crosstalk-only writes reduced profiles: pass --examples N (256 for the full probe split)")
    bank = sorted(t for t in TASKS if adapter_path(args.size, t, args.rank).exists())
    model, tok = load_model(args.size)
    if args.size == "7b":
        model.gradient_checkpointing_enable()
    layers = wrap(model)
    for t in bank:
        for n, (left, right) in load_adapter(adapter_path(args.size, t, args.rank)).items():
            layers[n].add(t, left, right)
    log = []
    for task in args.tasks or bank:
        out = profile_path(args.size, task, args.rank, args.examples)
        if out.exists():
            print(f"{task}: exists, skipped", flush=True)
            continue
        res = profile_task(
            model, layers, tok, task, bank, args.rank, args.batch, args.examples, args.crosstalk_only
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res["profile"], out)
        if (
            args.examples is None and not args.crosstalk_only
        ):  # gradients only for the full profile (MergeProbe's gradient cosine)
            gp = grad_path(args.size, task, args.rank)
            gp.parent.mkdir(parents=True, exist_ok=True)
            save_file(res["grads"], str(gp))
        row = {
            "task": task,
            "examples": args.examples or len(load_task(task, tok)["probe"]),
            "batches": res["profile"]["batches"],
            "seconds": res["profile"]["seconds"],
            "crosstalk_only": args.crosstalk_only,
        }
        log.append(row)
        print(row, flush=True)
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    if log:
        name = "profile.json" if args.examples is None else f"profile_n{args.examples}.json"
        path = RESULTS / args.size / f"r{args.rank}" / name
        import json

        old = json.loads(path.read_text()) if path.exists() else []
        keep = {r["task"]: r for r in old} | {r["task"]: r for r in log}
        write_json(path, sorted(keep.values(), key=lambda r: r["task"]))


if __name__ == "__main__":
    main()
