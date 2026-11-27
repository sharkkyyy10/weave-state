"""``weave diff``: per-layer change between two adapter snapshots."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from weave.adapter import Adapter
from weave.subspace import DEFAULT_ENERGY, Factored, principal_cosines


@dataclass(frozen=True)
class LayerDiff:
    layer: str
    change: str  # added | removed | modified | unchanged
    norm_a: float
    norm_b: float
    norm_change: float
    rel_change: float | None  # None when the layer is new
    rank_a: int
    rank_b: int
    energy_rank_a: int
    energy_rank_b: int
    angles_out_deg: list[float]
    angles_in_deg: list[float]
    change_singular_values: list[float]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _degrees(cos: list[float]) -> list[float]:
    return [round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 4) for c in cos]


def diff_adapters(a: Adapter, b: Adapter, top_k: int = 3, energy: float = DEFAULT_ENERGY) -> list[LayerDiff]:
    """Compare every layer present in either adapter.

    ``angles_*_deg`` are the ``top_k`` largest principal angles between the energy-truncated
    subspaces of the two versions: the directions that changed the most.
    """
    rows: list[LayerDiff] = []
    for layer in sorted(set(a.names()) | set(b.names())):
        la, lb = a.layers.get(layer), b.layers.get(layer)
        fa = Factored.from_layer(la) if la is not None else None
        fb = Factored.from_layer(lb) if lb is not None else None
        ref = fa if fa is not None else fb
        assert ref is not None
        zero = Factored.zeros(*ref.shape)
        fa_, fb_ = fa or zero, fb or zero
        change = fb_ - fa_
        cs = change.spectrum
        na, nb = fa_.norm, fb_.norm
        if fa is None:
            kind = "added"
        elif fb is None:
            kind = "removed"
        else:
            kind = "unchanged" if cs.norm <= 1e-12 * max(na, nb, 1.0) else "modified"
        sa, sb = fa_.spectrum, fb_.spectrum
        ka, kb = sa.energy_rank(energy), sb.energy_rank(energy)
        ang_out: list[float] = []
        ang_in: list[float] = []
        if ka and kb:
            co = principal_cosines(sa.U[:, :ka], sb.U[:, :kb]).flip(0)[:top_k]
            ci = principal_cosines(sa.V[:, :ka], sb.V[:, :kb]).flip(0)[:top_k]
            ang_out, ang_in = _degrees([float(x) for x in co]), _degrees([float(x) for x in ci])
        rows.append(
            LayerDiff(
                layer=layer,
                change=kind,
                norm_a=na,
                norm_b=nb,
                norm_change=cs.norm,
                rel_change=cs.norm / na if na > 0 else None,
                rank_a=la.rank if la is not None else 0,
                rank_b=lb.rank if lb is not None else 0,
                energy_rank_a=ka,
                energy_rank_b=kb,
                angles_out_deg=ang_out,
                angles_in_deg=ang_in,
                change_singular_values=[float(x) for x in cs.S[:top_k]],
            )
        )
    return rows
