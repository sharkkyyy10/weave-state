"""``weave oracle``: predict post-merge loss for every (layer, strategy) pair, then choose.

For each task ``t`` the loss is expanded around a reference merge (by default the naive ``sum``
of both adapters) with a second-order Taylor estimate

    dL_t ~= g_t . delta + 1/2 delta . F_t . delta

where ``g_t`` is the loss gradient and ``F_t`` a diagonal Fisher, both with respect to each
adapter-target weight and collected on probe batches (32 by default) with the reference applied.
``delta`` is the change a strategy would make to that layer relative to the reference:
``merged - reference``. Expanding at the reference rather than at each task's own optimum matters:
at a confident optimum gradients and Fisher are near zero and cannot see how fast the loss rises a
few steps away, while at the naive merge both tasks are uncertain and the curvature is informative.
The estimate
is separable across layers, so a greedy per-layer choice minimises the predicted sum of task
losses exactly under the model. The chosen merge is then evaluated once to confirm, and predicted
and actual losses are reported side by side so the oracle's calibration stays visible.

Builds on Fisher-weighted merging (Matena & Raffel, 2022), TIES, DARE and OSRM.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from weave.adapter import Adapter
from weave.merge import merge_adapters
from weave.subspace import DTYPE

CANDIDATES = ("sum", "ties", "orthogonal", "ours", "theirs")


@dataclass(frozen=True)
class Curvature:
    """Gradient and diagonal Fisher of one task's loss, per adapter-target weight."""

    grad: dict[str, torch.Tensor]
    fisher: dict[str, torch.Tensor]


def curvature(per_batch: Mapping[str, Sequence[torch.Tensor]], batch_size: int) -> Curvature:
    """Estimate ``g`` and a per-example diagonal Fisher from per-batch mean-loss gradients.

    With batch gradients ``g_b`` (means over ``batch_size`` examples),
    ``E[g_b^2] = gbar^2 + Var_example / batch_size``, so the per-example second moment is
    ``gbar^2 + batch_size * (mean(g_b^2) - gbar^2)``.
    """
    grad: dict[str, torch.Tensor] = {}
    fisher: dict[str, torch.Tensor] = {}
    for name, gs in per_batch.items():
        stack = torch.stack([g.to(DTYPE) for g in gs])
        mean = stack.mean(0)
        second = stack.square().mean(0)
        grad[name] = mean
        fisher[name] = (mean.square() + batch_size * (second - mean.square())).clamp(min=0.0)
    return Curvature(grad, fisher)


@dataclass
class OracleResult:
    table: dict[str, dict[str, dict[str, float]]]  # layer -> strategy -> task -> predicted dL
    assignment: dict[str, str]
    predicted_uniform: dict[str, dict[str, float]]  # strategy -> task -> predicted dL (all layers)
    predicted_choice: dict[str, float]  # task -> predicted dL of the chosen assignment
    choice: Adapter  # the merge the predictions chose
    adapter: Adapter  # the merge to use: the choice, or the reference if confirmation rejected it
    confirmed_loss: float | None = None  # measured total loss of the choice (when confirmed)
    reference_loss: float | None = None
    fell_back: bool = False
    candidates: tuple[str, ...] = field(default=CANDIDATES)


def merged_delta(merged: Adapter, name: str, shape: tuple[int, int]) -> torch.Tensor:
    return merged[name].delta(DTYPE) if name in merged else torch.zeros(shape, dtype=DTYPE)


def oracle(
    ours: Adapter,
    theirs: Adapter,
    curv: Mapping[str, Curvature],
    reference: Adapter,
    base: Adapter | None = None,
    candidates: Sequence[str] = CANDIDATES,
    threshold: float = 0.5,
    max_rank: int = 64,
    confirm: Callable[[Adapter], float] | None = None,
    reference_loss: float | None = None,
) -> OracleResult:
    """Predict every (layer, strategy) pair and pick the best strategy per layer.

    ``curv`` maps task name to its :class:`Curvature`, measured with ``reference`` applied (by
    default the naive ``sum`` merge). Each strategy's ``delta`` is its change relative to it.
    With ``confirm`` (total task loss of an adapter, ideally on probe data) the choice is
    evaluated once; if it is worse than ``reference_loss`` the reference is used instead.
    """
    shared = [set(c.grad) for c in curv.values()]
    layers = sorted((set(ours.names()) | set(theirs.names())).intersection(*shared))
    merges = {
        s: merge_adapters(ours, theirs, base, strategy=s, threshold=threshold, max_rank=max_rank).adapter
        for s in candidates
    }
    table: dict[str, dict[str, dict[str, float]]] = {}
    for name in layers:
        g0 = next(iter(curv.values())).grad[name]
        shape = (int(g0.shape[0]), int(g0.shape[1]))
        ref = merged_delta(reference, name, shape)
        table[name] = {}
        for s in candidates:
            d = merged_delta(merges[s], name, shape) - ref
            table[name][s] = {
                task: float((c.grad[name] * d).sum() + 0.5 * (c.fisher[name] * d.square()).sum())
                for task, c in curv.items()
            }
    order = list(candidates)
    assignment: dict[str, str] = {}
    for name in layers:
        totals = {s: sum(table[name][s].values()) for s in order}
        assignment[name] = min(order, key=lambda s: (totals[s], order.index(s)))
    predicted_uniform = {s: {t: sum(table[n][s][t] for n in layers) for t in curv} for s in candidates}
    predicted_choice = {t: sum(table[n][assignment[n]][t] for n in layers) for t in curv}
    choice = merge_adapters(
        ours,
        theirs,
        base,
        strategy="sum",
        layer_strategies=sorted(assignment.items()),
        threshold=threshold,
        max_rank=max_rank,
    ).adapter
    result = OracleResult(table, assignment, predicted_uniform, predicted_choice, choice, choice)
    result.candidates = tuple(candidates)
    if confirm is not None:
        result.confirmed_loss = confirm(choice)
        result.reference_loss = reference_loss if reference_loss is not None else confirm(reference)
        if result.confirmed_loss > result.reference_loss:
            result.adapter, result.fell_back = reference, True
    return result


# Flipped to True only when the oracle meets its acceptance checks on the tiny experiment
# (see experiments/tiny/README.md). Until then it is built and tested but not surfaced by default.
MOONSHOT_DEFAULT = False


def moonshot_enabled(config: Mapping[str, object] | None = None) -> bool:
    """``MOONSHOT=1`` in the environment, else ``moonshot = true`` in repo config, else the default."""
    import os

    env = os.environ.get("MOONSHOT")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    if config is not None and "moonshot" in config:
        return str(config["moonshot"]).strip().lower() in ("1", "true", "yes", "on")
    return MOONSHOT_DEFAULT
