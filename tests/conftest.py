from __future__ import annotations

import torch

from weave import torch_generator
from weave.adapter import Adapter, LoraLayer


def make_adapter(seed: int, layers: dict[str, tuple[int, int]] | None = None, rank: int = 4) -> Adapter:
    """A random adapter; ``layers`` maps name -> (out, in)."""
    layers = layers or {"model.layers.0.attn.q": (16, 12), "model.layers.1.mlp.up": (24, 12)}
    out = {}
    for name, (o, i) in layers.items():
        g = torch_generator(seed, name)
        out[name] = LoraLayer(
            A=torch.randn(rank, i, generator=g), B=torch.randn(o, rank, generator=g), alpha=float(2 * rank)
        )
    return Adapter(out)
