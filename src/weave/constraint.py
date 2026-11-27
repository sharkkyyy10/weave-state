"""Lease-constrained LoRA training.

:class:`LeaseConstraint` is a PyTorch parametrisation for a LoRA ``A`` matrix (``r x in``) that
keeps every row inside a leased orthonormal basis ``Q`` (``in x k``): the effective matrix is
``A = Ã · Q Qᵀ``, so whatever the optimiser does to the raw parameter ``Ã``, the row space of
``A`` never leaves ``span(Q)``. Two branches holding disjoint leases therefore produce deltas
whose input (row) spaces are orthogonal by construction.

Usage::

    from torch.nn.utils import parametrize
    from weave.train import LeaseConstraint

    parametrize.register_parametrization(lora_module, "lora_A", LeaseConstraint(Q))
"""

from __future__ import annotations

import torch
from torch import nn


class LeaseConstraint(nn.Module):
    """Project the rows of a LoRA ``A`` matrix onto ``span(basis)``."""

    projector: torch.Tensor

    def __init__(self, basis: torch.Tensor) -> None:
        super().__init__()
        if basis.ndim != 2:
            raise ValueError("basis must be an (in_features x k) matrix")
        q = basis.to(torch.float64)
        gram = q.T @ q
        if not torch.allclose(gram, torch.eye(q.shape[1], dtype=torch.float64), atol=1e-6):
            raise ValueError("basis columns must be orthonormal")
        self.register_buffer(
            "projector", (q @ q.T).to(basis.dtype if basis.is_floating_point() else torch.float32)
        )

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return a @ self.projector.to(a.dtype)

    def right_inverse(self, a: torch.Tensor) -> torch.Tensor:
        # Storing the projected value keeps the raw parameter inside the lease as well.
        return self.forward(a)
