"""Training-time helpers for lease-constrained LoRA."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import parametrize

from weave.constraint import LeaseConstraint

__all__ = ["LeaseConstraint", "constrain"]


def constrain(module: nn.Module, basis: torch.Tensor, name: str = "lora_A") -> nn.Module:
    """Register a :class:`LeaseConstraint` on ``module.<name>`` (default ``lora_A``)."""
    parametrize.register_parametrization(module, name, LeaseConstraint(basis))
    return module
