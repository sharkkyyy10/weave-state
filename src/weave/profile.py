"""Behavior profiles: what a commit's adapter *does*, compressed to two small matrices per layer.

For every adapter-target linear layer a profile stores the Kronecker factors of its curvature
(K-FAC, Martens & Grosse 2015), measured on a handful of probe batches with the adapter applied:

* ``A = E[x xᵀ]``: second moment of the layer's inputs, per token (``in x in``);
* ``G = E_batch[Σ_t g_t g_tᵀ]``: second moment of the loss gradient with respect to the layer's
  outputs (``out x out``).

Together they approximate how much the task's loss rises when the layer's weights move by
``δW``: ``ΔL ≈ ½ tr(G δW A δWᵀ)``. A merge can then ask, for every layer, how much the *other*
branch's change hurts this branch's behavior, before evaluating anything. Profiles hold
second moments only, no examples, but like any statistic of data they can reveal something about
it: treat them like the probe data they came from.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

DTYPE = torch.float64


@dataclass(frozen=True)
class LayerProfile:
    A: torch.Tensor  # in x in
    G: torch.Tensor  # out x out


@dataclass
class Profile:
    layers: dict[str, LayerProfile]
    batches: int
    tokens: int
    meta: dict[str, str] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        tensors: dict[str, torch.Tensor] = {}
        for name, lp in self.layers.items():
            tensors[f"{name}::A"] = lp.A.contiguous()
            tensors[f"{name}::G"] = lp.G.contiguous()
        meta = {"batches": str(self.batches), "tokens": str(self.tokens), "meta": json.dumps(self.meta)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=meta)

    @staticmethod
    def load(path: str | Path) -> Profile:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
        tensors = load_file(str(path))
        names = sorted({k.rsplit("::", 1)[0] for k in tensors})
        layers = {}
        for n in names:
            a, g = tensors[f"{n}::A"].to(DTYPE), tensors[f"{n}::G"].to(DTYPE)
            if a.ndim != 2 or g.ndim != 2 or a.shape[0] != a.shape[1] or g.shape[0] != g.shape[1]:
                raise ValueError(f"{path}: layer {n!r} has malformed profile matrices")
            if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(g).all())):
                raise ValueError(f"{path}: layer {n!r} has non-finite profile values")
            layers[n] = LayerProfile(a, g)
        return Profile(
            layers=layers,
            batches=int(meta.get("batches", 0)),
            tokens=int(meta.get("tokens", 0)),
            meta=json.loads(meta.get("meta", "{}")),
        )


def collect(
    modules: Mapping[str, nn.Module],
    batches: Iterable[Any],
    loss_fn: Callable[[Any], torch.Tensor],
    mask_fn: Callable[[Any], torch.Tensor | None] | None = None,
) -> Profile:
    """Collect ``A`` and ``G`` for each named module over ``batches``.

    ``loss_fn(batch)`` runs the model (with the adapter applied) and returns a scalar loss.
    ``mask_fn(batch)`` optionally selects the token positions to count (e.g. non-padding),
    as a boolean tensor over the leading dimensions of the module inputs.
    """
    a_sum: dict[str, torch.Tensor] = {}
    g_sum: dict[str, torch.Tensor] = {}
    rows = dict.fromkeys(modules, 0)
    state: dict[str, torch.Tensor | None] = {"mask": None}
    n_batches = 0

    def select(t: torch.Tensor) -> torch.Tensor:
        mask = state["mask"]
        flat = t.reshape(-1, t.shape[-1]) if mask is None else t[mask]
        return flat.to(DTYPE)

    def add(acc: dict[str, torch.Tensor], name: str, m: torch.Tensor) -> None:
        acc[name] = acc[name] + m if name in acc else m

    def hook(name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], torch.Tensor]:
        def fn(_m: nn.Module, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            x = select(inputs[0].detach())
            add(a_sum, name, x.T @ x)
            rows[name] += int(x.shape[0])
            # With every parameter frozen the first profiled outputs have no autograd history.
            # Marking such a history-free output as requiring grad makes it a leaf without cutting
            # anything (there is nothing upstream to cut), and every later layer then sits on a
            # connected graph, so each G is the true gradient moment. Outputs that already have
            # history are left alone: detaching them would hide the paths through this layer.
            y = out if out.requires_grad else out.requires_grad_(True)

            def on_grad(g: torch.Tensor) -> None:
                d = select(g)
                add(g_sum, name, d.T @ d)

            y.register_hook(on_grad)  # type: ignore[no-untyped-call]
            return y

        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in modules.items()]
    try:
        with torch.enable_grad():
            for batch in batches:
                state["mask"] = mask_fn(batch) if mask_fn is not None else None
                loss = loss_fn(batch)
                if not loss.requires_grad:
                    raise ValueError("the loss does not depend on any profiled layer")
                loss.backward()  # type: ignore[no-untyped-call]
                n_batches += 1
    finally:
        for h in handles:
            h.remove()
    if n_batches == 0:
        raise ValueError("no probe batches")
    layers = {}
    for n in modules:
        if n not in a_sum or n not in g_sum:
            raise ValueError(f"layer {n!r} was not reached by the loss")
        layers[n] = LayerProfile(A=a_sum[n] / max(rows[n], 1), G=g_sum[n] / n_batches)
    return Profile(layers=layers, batches=n_batches, tokens=max(rows.values(), default=0))
