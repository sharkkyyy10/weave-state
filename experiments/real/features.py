"""Per-module predictor scores for every ordered pair (target t, other o) in the bank.

    python experiments/real/features.py --size 1b

Each score predicts how much adding o's delta at one module raises t's loss. Only probe data
and weights are used. Written to results/<size>/r<rank>/features.json as
{"<t>__<o>": {"<module>": {score: value}}}.

Scores (higher = more damage predicted):

* ``crosstalk``      ½ tr(G_t δW_o A_t δW_oᵀ), the K-FAC quadratic of weave.semantic.
* ``first_order``    <ḡ_t, δW_o>_F with the mean probe gradient ḡ_t (secondary, added before results).
* ``taylor2``        first_order + crosstalk: the second-order Taylor estimate (secondary).
* ``act_energy``     E_t‖δW_o x‖², the same without the gradient factor (activation overlap).
* ``fisher_damage``  ½ Σ F_t ⊙ δW_o², the diagonal-Fisher counterpart of crosstalk.
* ``size``           ‖δW_o‖_F, the size of the incoming update alone.
* ``omega``          weave's weight-space overlap min(ω_out, ω_in) of δW_t and δW_o.
* ``abs_update_cos`` |cos(vec δW_t, vec δW_o)|.
* MergeProbe-style per-layer features (arXiv 2606.19549, Sec. 2-3), kept for the learned head:
  signed update cosine, factor-subspace overlaps Ω_A (input side) and Ω_B (output side),
  Fisher-weighted cosine, gradient cosine, activation-subspace overlap Ω_H (top-32 PCA of the
  residual stream at the module's block), norms and effective rank of both deltas.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import torch
from common import RECIPE, RESULTS, TASKS, adapter_path, block_of, load_adapter, write_json
from probe import grad_path, profile_path
from safetensors import safe_open

from weave.subspace import Factored, compare


def eff_rank(s: torch.Tensor) -> float:
    p = s / s.sum() if float(s.sum()) > 0 else s
    p = p[p > 0]
    return float(math.exp(-(p * p.log()).sum()))


def pair_features(t: str, o: str, ad: dict, prof: dict, grads: dict[str, Any]) -> dict[str, dict[str, float]]:
    bank = prof[t]["bank"]
    r = prof[t]["rank"]
    ko, kt = bank.index(o), bank.index(t)
    sl_o, sl_t = slice(ko * r, (ko + 1) * r), slice(kt * r, (kt + 1) * r)
    out: dict[str, dict[str, float]] = {}
    for name, (lt, rt) in ad[t].items():
        lo, ro = ad[o][name]
        lay = prof[t]["layers"][name]
        a_blk = lay["A"][sl_o, sl_o]
        g_blk = lay["G"][sl_o, sl_o]
        lo64, ro64, lt64, rt64 = (x.double() for x in (lo, ro, lt, rt))
        crosstalk = 0.5 * float((g_blk * a_blk).sum())
        act_energy = float((a_blk * (lo64.T @ lo64)).sum())
        fd_o, fd_t, fdot = (
            float(lay["fisher_dmg"][ko]),
            float(lay["fisher_dmg"][kt]),
            float(lay["fisher_dot"][ko]),
        )
        cmp = compare(Factored(lt64, rt64), Factored(lo64, ro64))
        sa, so = Factored(lt64, rt64).spectrum, Factored(lo64, ro64).spectrum
        gt_mat = grads[t].get_tensor(name).double()
        ga, gb = gt_mat.flatten(), grads[o].get_tensor(name).double().flatten()
        gcos = float(ga @ gb / (ga.norm() * gb.norm() + 1e-30))
        first_order = float((lo64.T @ gt_mat @ ro64.T).trace())  # <ḡ_t, δW_o>_F
        b = block_of(name)
        pt, po = prof[t]["pca"][b].double(), prof[o]["pca"][b].double()
        omega_h = float((pt.T @ po).square().sum() / pt.shape[1])
        out[name] = {
            "crosstalk": crosstalk,
            "first_order": first_order,
            "taylor2": first_order + crosstalk,
            "act_energy": act_energy,
            "fisher_damage": 0.5 * fd_o,
            "size": float(so.norm),
            "omega": cmp.omega,
            "abs_update_cos": abs(cmp.vec_cos),
            "update_cos": cmp.vec_cos,
            "omega_in": cmp.omega_in,
            "omega_out": cmp.omega_out,
            "fisher_cos": fdot / math.sqrt(max(fd_o * fd_t, 1e-300)),
            "grad_cos": gcos,
            "omega_h": omega_h,
            "norm_target": float(sa.norm),
            "eff_rank_other": eff_rank(so.S),
            "eff_rank_target": eff_rank(sa.S),
            "own_crosstalk": 0.5 * float((lay["G"][sl_t, sl_t] * lay["A"][sl_t, sl_t]).sum()),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1b")
    p.add_argument("--rank", type=int, default=RECIPE["rank"])
    args = p.parse_args()
    bank = sorted(t for t in TASKS if profile_path(args.size, t, args.rank).exists())
    ad = {t: load_adapter(adapter_path(args.size, t, args.rank)) for t in bank}
    prof: dict[str, Any] = {t: torch.load(profile_path(args.size, t, args.rank)) for t in bank}
    grads = {t: safe_open(str(grad_path(args.size, t, args.rank)), "pt") for t in bank}
    feats = {}
    for t in bank:
        for o in bank:
            if t != o:
                feats[f"{t}__{o}"] = pair_features(t, o, ad, prof, grads)
        print(t, flush=True)
    write_json(RESULTS / args.size / f"r{args.rank}" / "features.json", feats)


if __name__ == "__main__":
    main()
