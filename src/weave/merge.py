"""Three-way adapter merges with per-layer conflict detection and strategies.

Side deltas are taken relative to the merge base (an empty adapter when the histories share no
ancestor). Layers changed on only one side are taken from that side unchanged, exactly as git
takes a file changed on one side. Layers changed on both sides are classified by
:mod:`weave.conflict` and combined with a strategy; the result is refactored into rank
``min(r_ours + r_theirs, max_rank)`` LoRA factors via SVD.
"""

from __future__ import annotations

import dataclasses
import fnmatch
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from weave.adapter import Adapter, LoraLayer
from weave.conflict import DEFAULT_SIGNIFICANCE, DEFAULT_THRESHOLD, LayerConflict, Status, analyze
from weave.profile import Profile
from weave.semantic import DEFAULT_SHARE, Crosstalk, crosstalk, semantic_layers
from weave.strategies import CHOICES, LayerContext, apply
from weave.subspace import Factored

DEFAULT_MAX_RANK = 64


@dataclass(frozen=True)
class MergeRow:
    layer: str
    status: str
    overlap: float
    interference: float
    strategy: str
    energy_lost: float
    truncation_error: float
    rank: int
    crosstalk: float = 0.0  # predicted loss increase across both tasks (needs profiles)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MergeResult:
    adapter: Adapter
    rows: list[MergeRow]
    conflicts: list[LayerConflict]
    crosstalk: dict[str, Crosstalk] = dataclasses.field(default_factory=dict)

    @property
    def conflict_count(self) -> int:
        return sum(r.status == Status.CONFLICT for r in self.rows)

    @property
    def semantic_count(self) -> int:
        return sum(r.status == Status.SEMANTIC for r in self.rows)


def parse_layer_strategies(specs: Sequence[str]) -> list[tuple[str, str]]:
    """Parse ``PATTERN:strategy`` items; patterns are fnmatch globs over layer names."""
    out = []
    for spec in specs:
        pattern, sep, name = spec.rpartition(":")
        if not sep or not pattern:
            raise ValueError(f"--layer-strategy {spec!r} must look like LAYER:strategy")
        if name not in CHOICES:
            raise ValueError(f"unknown strategy {name!r} in {spec!r} (choose from {', '.join(CHOICES)})")
        out.append((pattern, name))
    return out


def choose_strategy(layer: str, status: Status, default: str, overrides: Sequence[tuple[str, str]]) -> str:
    name = default
    for pattern, strategy in overrides:
        if fnmatch.fnmatchcase(layer, pattern):
            name = strategy
            break
    if name == "auto":
        if status is Status.CONFLICT:
            return "orthogonal"
        return "regmean" if status is Status.SEMANTIC else "sum"
    return name


def refactor(delta: Factored, rank: int, dtype: torch.dtype) -> tuple[LoraLayer, float]:
    """Factor ``delta`` into LoRA ``(A, B)`` of rank <= ``rank``; returns the relative truncation error."""
    s = delta.spectrum
    out_f, in_f = delta.shape
    if s.rank == 0:
        return LoraLayer(
            A=torch.zeros(1, in_f, dtype=dtype), B=torch.zeros(out_f, 1, dtype=dtype), alpha=1.0
        ), 0.0
    k = min(rank, s.rank)
    root = s.S[:k].sqrt()
    b = s.U[:, :k] * root
    a = root[:, None] * s.V[:, :k].T
    total = float(s.S.square().sum())
    err = float(s.S[k:].square().sum() / total) ** 0.5 if total > 0 else 0.0
    return LoraLayer(A=a.to(dtype).contiguous(), B=b.to(dtype).contiguous(), alpha=float(k)), err


def side_deltas(adapter: Adapter, base: Adapter) -> dict[str, Factored]:
    out: dict[str, Factored] = {}
    for name in sorted(set(adapter.names()) | set(base.names())):
        mine, ref = adapter.layers.get(name), base.layers.get(name)
        if mine is not None and ref is not None and mine is ref:
            continue
        if mine is not None and ref is not None:
            if _same(mine, ref):
                continue
            if (mine.out_features, mine.in_features) != (ref.out_features, ref.in_features):
                raise ValueError(f"layer {name!r} changed shape between base and side")
        fm = Factored.from_layer(mine) if mine is not None else None
        fr = Factored.from_layer(ref) if ref is not None else None
        if fm is not None and fr is not None:
            out[name] = fm - fr
        elif fm is not None:
            out[name] = fm
        elif fr is not None:
            out[name] = Factored.zeros(*fr.shape) - fr
    return out


def merge_adapters(
    ours: Adapter,
    theirs: Adapter,
    base: Adapter | None = None,
    strategy: str = "auto",
    layer_strategies: Sequence[tuple[str, str]] = (),
    threshold: float = DEFAULT_THRESHOLD,
    significance: float = DEFAULT_SIGNIFICANCE,
    max_rank: int = DEFAULT_MAX_RANK,
    profiles: tuple[Profile, Profile] | None = None,
    balance: float = 0.5,
    semantic_share: float = DEFAULT_SHARE,
) -> MergeResult:
    """Merge ``theirs`` into ``ours``. With ``profiles`` (ours', theirs'), layers that merge cleanly
    in weight space but carry most of the predicted behavioral damage are marked SEMANTIC, and
    ``auto`` resolves them with ``regmean`` at ``balance`` (the weight of ours)."""
    if strategy not in CHOICES:
        raise ValueError(f"unknown strategy {strategy!r} (choose from {', '.join(CHOICES)})")
    base = base or Adapter()
    d_ours, d_theirs = side_deltas(ours, base), side_deltas(theirs, base)
    conflicts = analyze(d_ours, d_theirs, threshold=threshold, significance=significance)
    talk: dict[str, Crosstalk] = {}
    if profiles is not None:
        talk = crosstalk(d_ours, d_theirs, profiles[0], profiles[1])
        clean = {c.layer for c in conflicts if c.status is Status.AUTO}
        flagged = semantic_layers(talk, clean, share=semantic_share)
        conflicts = [
            dataclasses.replace(c, status=Status.SEMANTIC) if c.layer in flagged else c for c in conflicts
        ]
    layers: dict[str, LoraLayer] = {n: base[n] for n in base.names()}
    rows: list[MergeRow] = []
    for c in conflicts:
        name = c.layer
        if c.status in (Status.OURS_ONLY, Status.UNCHANGED):
            if name in ours:
                layers[name] = ours[name]
            else:
                layers.pop(name, None)
            if c.status is Status.OURS_ONLY:
                rows.append(MergeRow(name, str(c.status), 0.0, 0.0, "ours", 0.0, 0.0, _rank(ours, name)))
            continue
        if c.status is Status.THEIRS_ONLY:
            if name in theirs:
                layers[name] = theirs[name]
            else:
                layers.pop(name, None)
            rows.append(MergeRow(name, str(c.status), 0.0, 0.0, "theirs", 0.0, 0.0, _rank(theirs, name)))
            continue
        lo, lt = ours.layers.get(name), theirs.layers.get(name)
        if lo is None and lt is None:
            layers.pop(name, None)  # deleted on both sides
            continue
        if lo is not None and lt is not None and _same(lo, lt):
            layers[name] = lo  # identical change on both sides
            rows.append(MergeRow(name, str(Status.AUTO), 1.0, 0.0, "identical", 0.0, 0.0, lo.rank))
            continue
        chosen = choose_strategy(name, c.status, strategy, layer_strategies)
        if chosen in ("ours", "theirs"):
            src = ours if chosen == "ours" else theirs
            if name in src:
                layers[name] = src[name]
            else:
                layers.pop(name, None)
            rows.append(
                MergeRow(name, str(c.status), c.overlap, c.interference, chosen, 0.0, 0.0, _rank(src, name))
            )
            continue
        ctx = LayerContext(
            ours=profiles[0].layers.get(name) if profiles else None,
            theirs=profiles[1].layers.get(name) if profiles else None,
            balance=balance,
        )
        outcome = apply(chosen, d_ours[name], d_theirs[name], ctx)
        merged = outcome.delta
        if name in base:
            merged = merged + Factored.from_layer(base[name])
        ref = ours.layers.get(name) or theirs.layers[name]
        rank_cap = min(_rank(ours, name) + _rank(theirs, name), max_rank)
        layer, err = refactor(merged, max(1, rank_cap), ref.A.dtype)
        layers[name] = layer
        rows.append(
            MergeRow(
                name,
                str(c.status),
                c.overlap,
                c.interference,
                chosen,
                outcome.energy_lost,
                err,
                layer.rank,
                talk[name].total if name in talk else 0.0,
            )
        )
    rows = [dataclasses.replace(r, crosstalk=talk[r.layer].total) if r.layer in talk else r for r in rows]
    return MergeResult(
        adapter=Adapter(dict(sorted(layers.items()))), rows=rows, conflicts=conflicts, crosstalk=talk
    )


def _rank(adapter: Adapter, name: str) -> int:
    layer = adapter.layers.get(name)
    return layer.rank if layer is not None else 0


def _same(a: LoraLayer, b: LoraLayer) -> bool:
    return (
        a.alpha == b.alpha
        and a.A.shape == b.A.shape
        and a.B.shape == b.B.shape
        and torch.equal(a.A, b.A)
        and torch.equal(a.B, b.B)
    )


BALANCE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class BalanceTrial:
    balance: float
    metrics: dict[str, float]
    score: float  # the worst ratio of a metric to its target


def calibrate_balance(
    evaluate: Callable[[float], Mapping[str, float]],
    targets: Mapping[str, float],
    grid: Sequence[float] = BALANCE_GRID,
) -> tuple[float, list[BalanceTrial]]:
    """Pick the balance whose merge keeps the most of the worst-off task.

    ``evaluate(b)`` returns metrics (higher is better) of the merge at balance ``b``; ``targets``
    maps each metric to the value it should keep (each parent's own number). The score of a
    balance is ``min_k metrics[k] / targets[k]``; ties go to the balance nearest 0.5. Evaluate on
    validation data, never on the data the result will be reported on.
    """
    if not targets:
        raise ValueError("no target metrics to calibrate against")
    trials = []
    for b in grid:
        if not 0.0 < b < 1.0:
            raise ValueError(f"balance must be strictly between 0 and 1, got {b}")
        m = dict(evaluate(b))
        ratios = [m[k] / t if t > 0 else (1.0 if m[k] >= t else 0.0) for k, t in targets.items()]
        trials.append(BalanceTrial(b, m, min(ratios)))
    best = max(trials, key=lambda tr: (tr.score, -abs(tr.balance - 0.5)))
    return best.balance, trials
