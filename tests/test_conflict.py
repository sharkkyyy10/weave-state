from __future__ import annotations

import torch
from conftest import make_adapter
from test_subspace import orthonormal

from weave.adapter import Adapter
from weave.conflict import Status, analyze
from weave.diff import diff_adapters
from weave.subspace import Factored


def test_conflict_classification() -> None:
    q_out, q_in = orthonormal(64, 16, 9, "o"), orthonormal(64, 16, 9, "i")
    shared = Factored(q_out[:, :4], q_in[:, :4].T)
    ours = {
        "l.clash": shared,
        "l.disjoint": Factored(q_out[:, :4], q_in[:, :4].T),
        "l.tiny": Factored(q_out[:, :4] * 1e-3, q_in[:, :4].T),
        "l.mine": shared,
    }
    theirs = {
        "l.clash": Factored(q_out[:, :4] * 0.8, q_in[:, :4].T),
        "l.disjoint": Factored(q_out[:, 4:8], q_in[:, 4:8].T),
        "l.tiny": Factored(q_out[:, :4], q_in[:, :4].T),
        "l.theirs": shared,
    }
    rows = {r.layer: r for r in analyze(ours, theirs)}
    assert rows["l.clash"].status is Status.CONFLICT and rows["l.clash"].overlap > 0.99
    assert rows["l.disjoint"].status is Status.AUTO and rows["l.disjoint"].overlap < 1e-9
    # Identical directions but our side is below 5% of our largest layer: not significant.
    assert rows["l.tiny"].status is Status.AUTO and not rows["l.tiny"].significant_ours
    assert rows["l.mine"].status is Status.OURS_ONLY
    assert rows["l.theirs"].status is Status.THEIRS_ONLY
    assert set(rows["l.clash"].to_json()) >= {"layer", "status", "overlap", "interference"}


def test_threshold_is_respected() -> None:
    q_out, q_in = orthonormal(32, 8, 1, "o"), orthonormal(32, 8, 1, "i")
    # Half the directions shared: omega = 0.5 on both sides.
    a = Factored(q_out[:, :4], q_in[:, :4].T)
    b = Factored(q_out[:, 2:6], q_in[:, 2:6].T)
    row = analyze({"x": a}, {"x": b}, threshold=0.6)[0]
    assert abs(row.overlap - 0.5) < 1e-9 and row.status is Status.AUTO
    assert analyze({"x": a}, {"x": b}, threshold=0.5)[0].status is Status.CONFLICT


def test_diff_reports_changes() -> None:
    a = make_adapter(1)
    b = Adapter(dict(a.layers))
    b.layers["model.layers.1.mlp.up"] = make_adapter(2)["model.layers.1.mlp.up"]
    b.layers["new.layer"] = make_adapter(3, {"new.layer": (4, 4)})["new.layer"]
    del b.layers["model.layers.0.attn.q"]
    rows = {r.layer: r for r in diff_adapters(a, b)}
    assert rows["model.layers.0.attn.q"].change == "removed"
    assert rows["new.layer"].change == "added" and rows["new.layer"].rel_change is None
    mod = rows["model.layers.1.mlp.up"]
    assert mod.change == "modified" and mod.norm_change > 0 and len(mod.angles_out_deg) == 3
    same = {r.layer: r for r in diff_adapters(a, a)}
    assert all(r.change == "unchanged" and r.norm_change < 1e-6 for r in same.values())
    assert torch.isfinite(torch.tensor(mod.rel_change or 0.0))
