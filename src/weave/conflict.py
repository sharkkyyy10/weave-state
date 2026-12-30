"""Per-layer merge-conflict detection, reported the way git reports conflicting lines."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from weave.subspace import DEFAULT_ENERGY, Factored, SubspaceComparison, compare

DEFAULT_THRESHOLD = 0.5
DEFAULT_SIGNIFICANCE = 0.05
# Overlaps are floating-point estimates; an exact 0.5 must not land at 0.4999999999999996.
TOLERANCE = 1e-9


class Status(StrEnum):
    CONFLICT = "CONFLICT"
    SEMANTIC = "SEMANTIC"  # merges cleanly in weight space, predicted to break behavior
    AUTO = "auto"
    OURS_ONLY = "ours-only"
    THEIRS_ONLY = "theirs-only"
    UNCHANGED = "unchanged"


@dataclass(frozen=True)
class LayerConflict:
    layer: str
    status: Status
    overlap: float
    interference: float
    norm_ours: float
    norm_theirs: float
    significant_ours: bool
    significant_theirs: bool
    comparison: SubspaceComparison | None

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"] = str(self.status)
        return out


def significant_layers(deltas: Mapping[str, Factored], significance: float) -> dict[str, bool]:
    """A layer is significant when its ``|dW|_F`` is at least ``significance`` x the side's largest."""
    norms = {k: v.norm for k, v in deltas.items()}
    top = max(norms.values(), default=0.0)
    return {k: top > 0 and n >= significance * top for k, n in norms.items()}


def analyze(
    ours: Mapping[str, Factored],
    theirs: Mapping[str, Factored],
    threshold: float = DEFAULT_THRESHOLD,
    significance: float = DEFAULT_SIGNIFICANCE,
    energy: float = DEFAULT_ENERGY,
) -> list[LayerConflict]:
    """Classify every layer touched by either side.

    CONFLICT when ``overlap >= threshold`` and both sides' deltas are significant; otherwise the
    layer merges automatically.
    """
    sig_o = significant_layers(ours, significance)
    sig_t = significant_layers(theirs, significance)
    rows: list[LayerConflict] = []
    for layer in sorted(ours.keys() | theirs.keys()):
        a, b = ours.get(layer), theirs.get(layer)
        na = a.norm if a is not None else 0.0
        nb = b.norm if b is not None else 0.0
        if a is None or na == 0.0 or b is None or nb == 0.0:
            status = (
                Status.UNCHANGED
                if na == 0.0 and nb == 0.0
                else Status.OURS_ONLY
                if nb == 0.0
                else Status.THEIRS_ONLY
            )
            rows.append(
                LayerConflict(
                    layer, status, 0.0, 0.0, na, nb, sig_o.get(layer, False), sig_t.get(layer, False), None
                )
            )
            continue
        cmp = compare(a, b, energy)
        both = sig_o[layer] and sig_t[layer]
        status = Status.CONFLICT if cmp.omega >= threshold - TOLERANCE and both else Status.AUTO
        rows.append(
            LayerConflict(layer, status, cmp.omega, cmp.interference, na, nb, sig_o[layer], sig_t[layer], cmp)
        )
    return rows
