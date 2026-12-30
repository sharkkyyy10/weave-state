"""Semantic conflicts: layers that merge cleanly in weight space but are predicted to break
behavior.

Git separates *textual* conflicts (both sides edited the same lines) from *semantic* ones (the
edits merge cleanly but the program no longer works). Weight-space overlap ``omega`` is the
textual check. This module is the semantic one: with a behavior profile for each side
(:mod:`weave.profile`), the predicted loss increase that the other side's change causes to this
side's task in one layer is the K-FAC quadratic

    crosstalk(theirs -> ours) = ½ tr(G_ours δW_theirs A_ours δW_theirsᵀ),

computed in factored form. Layers that auto-merged textually but together carry most of the
predicted damage are reported as SEMANTIC.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from weave.profile import LayerProfile, Profile
from weave.subspace import Factored

DEFAULT_SHARE = 0.8  # flag the layers that together carry this share of predicted damage
DEFAULT_FLOOR = 0.01  # ...unless total crosstalk is below this fraction of the sides' own effect


def quadratic(delta: Factored, prof: LayerProfile) -> float:
    """½ tr(G δW A δWᵀ) for ``δW = L R`` without forming δW: ½ Σ (LᵀGL) ∘ (RARᵀ)."""
    left, right = delta.L, delta.R
    if left.shape[1] == 0:
        return 0.0
    if prof.A.shape[0] != right.shape[1] or prof.G.shape[0] != left.shape[0]:
        raise ValueError("profile shape does not match the layer")
    return float(0.5 * ((left.T @ prof.G @ left) * (right @ prof.A @ right.T)).sum())


@dataclass(frozen=True)
class Crosstalk:
    layer: str
    on_ours: float  # predicted loss increase for ours' task from theirs' change
    on_theirs: float  # ... and for theirs' task from ours' change
    own_ours: float  # ours' change measured on ours' own profile (its importance)
    own_theirs: float

    @property
    def total(self) -> float:
        return self.on_ours + self.on_theirs


def crosstalk(
    d_ours: Mapping[str, Factored], d_theirs: Mapping[str, Factored], ours: Profile, theirs: Profile
) -> dict[str, Crosstalk]:
    out: dict[str, Crosstalk] = {}
    for layer in sorted(d_ours.keys() & d_theirs.keys() & ours.layers.keys() & theirs.layers.keys()):
        po, pt = ours.layers[layer], theirs.layers[layer]
        out[layer] = Crosstalk(
            layer,
            on_ours=quadratic(d_theirs[layer], po),
            on_theirs=quadratic(d_ours[layer], pt),
            own_ours=quadratic(d_ours[layer], po),
            own_theirs=quadratic(d_theirs[layer], pt),
        )
    return out


def semantic_layers(
    rows: Mapping[str, Crosstalk],
    candidates: set[str],
    share: float = DEFAULT_SHARE,
    floor: float = DEFAULT_FLOOR,
) -> set[str]:
    """The smallest set of ``candidates`` (largest crosstalk first) carrying ``share`` of the total,
    or nothing when total crosstalk is negligible next to both sides' own effect."""
    if not rows:
        return set()
    total = sum(r.total for r in rows.values())
    own = sum(r.own_ours for r in rows.values()) + sum(r.own_theirs for r in rows.values())
    if total <= 0.0 or (own > 0 and total < floor * own):
        return set()
    flagged: set[str] = set()
    acc = 0.0
    for r in sorted(rows.values(), key=lambda r: (-r.total, r.layer)):
        if acc >= share * total:
            break
        acc += r.total
        if r.layer in candidates:
            flagged.add(r.layer)
    return flagged
