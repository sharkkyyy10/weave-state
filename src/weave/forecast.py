"""``weave forecast``: predict per-layer conflict before (or early in) training.

For each branch's task, gradients of the loss with respect to every adapter-target weight are
collected on a handful of probe batches (32 by default). Their dominant column space (where
training will write) and row space (which inputs it will read) form the task's gradient
subspace for that layer. Two tasks are forecast to conflict in a layer when those subspaces
overlap, ``omega = min(omega_out, omega_in)`` as in :mod:`weave.conflict`, weighted by how much
both tasks want to change the layer. Teams learn about collisions before spending compute.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from weave.subspace import DTYPE, overlap

DEFAULT_PROBES = 32


@dataclass(frozen=True)
class GradientSubspace:
    U: torch.Tensor  # out x k: directions the task wants to write
    V: torch.Tensor  # in x k: directions the task wants to read
    norm: float  # RMS gradient Frobenius norm over the probe batches


@dataclass(frozen=True)
class ForecastRow:
    layer: str
    omega: float
    omega_out: float
    omega_in: float
    pressure: float  # min of the two tasks' relative gradient norms in this layer
    score: float  # omega * pressure: the ranking key

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def collect_gradients(
    weights: Mapping[str, nn.Parameter | torch.Tensor],
    batches: Iterable[Any],
    loss_fn: Callable[[Any], torch.Tensor],
) -> dict[str, list[torch.Tensor]]:
    """Per-batch gradients of ``loss_fn(batch)`` with respect to each named weight."""
    params = {k: v for k, v in weights.items()}
    saved = {k: v.requires_grad for k, v in params.items()}
    for v in params.values():
        v.requires_grad_(True)
    out: dict[str, list[torch.Tensor]] = {k: [] for k in params}
    try:
        for batch in batches:
            loss = loss_fn(batch)
            grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
            for (name, p), g in zip(params.items(), grads, strict=True):
                out[name].append((g if g is not None else torch.zeros_like(p)).detach().to(DTYPE))
    finally:
        for k, v in params.items():
            v.requires_grad_(saved[k])
    return out


def _top(matrix: torch.Tensor, k: int) -> torch.Tensor:
    w, vecs = torch.linalg.eigh((matrix + matrix.T) / 2)
    keep = int(min(k, int((w > w.max() * 1e-10).sum()) if w.numel() else 0))
    out: torch.Tensor = vecs[:, -keep:].flip(1) if keep else vecs[:, :0]
    return out


def gradient_subspaces(grads: Mapping[str, list[torch.Tensor]], rank: int) -> dict[str, GradientSubspace]:
    out: dict[str, GradientSubspace] = {}
    for name, gs in grads.items():
        left = sum((g @ g.T for g in gs), torch.zeros(gs[0].shape[0], gs[0].shape[0], dtype=DTYPE))
        right = sum((g.T @ g for g in gs), torch.zeros(gs[0].shape[1], gs[0].shape[1], dtype=DTYPE))
        norm = (sum(float(g.square().sum()) for g in gs) / len(gs)) ** 0.5
        out[name] = GradientSubspace(U=_top(left, rank), V=_top(right, rank), norm=norm)
    return out


def forecast(a: Mapping[str, GradientSubspace], b: Mapping[str, GradientSubspace]) -> list[ForecastRow]:
    """Rank shared layers by forecast conflict, most conflicting first."""
    top_a = max((s.norm for s in a.values()), default=0.0) or 1.0
    top_b = max((s.norm for s in b.values()), default=0.0) or 1.0
    rows = []
    for layer in sorted(a.keys() & b.keys()):
        sa, sb = a[layer], b[layer]
        w_out, w_in = overlap(sa.U, sb.U), overlap(sa.V, sb.V)
        omega = min(w_out, w_in)
        pressure = min(sa.norm / top_a, sb.norm / top_b)
        rows.append(ForecastRow(layer, omega, w_out, w_in, pressure, omega * pressure))
    rows.sort(key=lambda r: (-r.score, r.layer))
    return rows
