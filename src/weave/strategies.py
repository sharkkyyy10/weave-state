"""Per-layer merge strategies on factored deltas.

Every strategy takes the two side deltas of one layer (relative to the merge base) and returns
the merged delta. ``sum``, ``ours``, ``theirs`` and ``orthogonal`` stay in factored form;
``ties`` works entry-wise on the dense matrices.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from weave.subspace import DTYPE, Factored

STRATEGIES = ("sum", "ours", "theirs", "orthogonal", "ties")
CHOICES = (*STRATEGIES, "auto")
TIES_DENSITY = 0.2


@dataclass(frozen=True)
class StrategyOutcome:
    delta: Factored
    energy_lost: float = 0.0  # fraction of the projected side's energy removed (orthogonal)
    projected: str | None = None  # which side was projected: "ours" or "theirs"


def merge_sum(ours: Factored, theirs: Factored) -> StrategyOutcome:
    return StrategyOutcome(ours + theirs)


def merge_ours(ours: Factored, theirs: Factored) -> StrategyOutcome:
    return StrategyOutcome(ours)


def merge_theirs(ours: Factored, theirs: Factored) -> StrategyOutcome:
    return StrategyOutcome(theirs)


def project_out(keep: Factored, other: Factored) -> Factored:
    """``(I - U U^T) other (I - V V^T)`` with U, V spanning ``keep``'s column and row spaces."""
    s = keep.spectrum
    left = other.L - s.U @ (s.U.T @ other.L)
    right = other.R - (other.R @ s.V) @ s.V.T
    return Factored(left, right)


def merge_orthogonal(ours: Factored, theirs: Factored) -> StrategyOutcome:
    """Keep the larger delta intact; add the smaller one projected off its subspaces."""
    if theirs.norm > ours.norm:
        keep, small, side = theirs, ours, "ours"
    else:
        keep, small, side = ours, theirs, "theirs"
    projected = project_out(keep, small)
    before = small.norm**2
    lost = 1.0 - projected.norm**2 / before if before > 0 else 0.0
    return StrategyOutcome(keep + projected, energy_lost=max(0.0, min(1.0, lost)), projected=side)


def ties_dense(deltas: list[torch.Tensor], density: float = TIES_DENSITY) -> torch.Tensor:
    """TIES-merging: trim each delta to its top ``density`` magnitudes, elect a sign per entry
    by summed magnitude, and average the entries that agree with the elected sign."""
    trimmed = []
    for d in deltas:
        flat = d.reshape(-1).to(DTYPE)
        k = math.ceil(density * flat.numel())
        order = torch.sort(flat.abs(), descending=True, stable=True).indices[:k]
        keep = torch.zeros_like(flat)
        keep[order] = flat[order]
        trimmed.append(keep.reshape(d.shape))
    stack = torch.stack(trimmed)
    sign = torch.sign(stack.sum(0))
    agree = (torch.sign(stack) == sign) & (stack != 0)
    count = agree.sum(0)
    total = (stack * agree).sum(0)
    return torch.where(count > 0, total / count.clamp(min=1), torch.zeros_like(total))


def merge_ties(ours: Factored, theirs: Factored) -> StrategyOutcome:
    return StrategyOutcome(Factored.from_dense(ties_dense([ours.dense(), theirs.dense()])))


REGISTRY: dict[str, Callable[[Factored, Factored], StrategyOutcome]] = {
    "sum": merge_sum,
    "ours": merge_ours,
    "theirs": merge_theirs,
    "orthogonal": merge_orthogonal,
    "ties": merge_ties,
}


def apply(name: str, ours: Factored, theirs: Factored) -> StrategyOutcome:
    try:
        fn = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r} (choose from {', '.join(CHOICES)})") from None
    return fn(ours, theirs)
