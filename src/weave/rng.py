"""The single source of randomness. Every random draw in Weave-State goes through here."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def derive_seed(seed: int, *labels: str) -> int:
    """Derive a stable 63-bit child seed from a parent seed and string labels."""
    h = hashlib.sha256(str(seed).encode())
    for label in labels:
        h.update(b"\x00")
        h.update(label.encode())
    return int.from_bytes(h.digest()[:8], "big") & ((1 << 63) - 1)


def rng(seed: int, *labels: str) -> np.random.Generator:
    """Return a seeded NumPy generator, optionally namespaced by labels."""
    return np.random.default_rng(derive_seed(seed, *labels) if labels else seed)


def torch_generator(seed: int, *labels: str) -> torch.Generator:
    """Return a seeded CPU torch generator, optionally namespaced by labels."""
    g = torch.Generator(device="cpu")
    g.manual_seed(derive_seed(seed, *labels) if labels else seed)
    return g
