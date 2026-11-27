from __future__ import annotations

import torch
from test_subspace import orthonormal

from weave import torch_generator
from weave.adapter import Adapter, LoraLayer
from weave.merge import merge_adapters, parse_layer_strategies, refactor
from weave.strategies import apply, merge_orthogonal, ties_dense
from weave.subspace import Factored


def rand_factored(out_f: int, in_f: int, r: int, seed: int, scale: float = 1.0) -> Factored:
    g = torch_generator(seed)
    return Factored(
        scale * torch.randn(out_f, r, generator=g, dtype=torch.float64),
        torch.randn(r, in_f, generator=g, dtype=torch.float64),
    )


def test_orthogonal_output_is_orthogonal_to_the_kept_side() -> None:
    a = rand_factored(48, 40, 6, 1, scale=2.0)  # larger: kept intact
    b = rand_factored(48, 40, 6, 2)
    outcome = merge_orthogonal(a, b)
    assert outcome.projected == "theirs"
    b_proj = outcome.delta - a  # what was added on top of a
    dense = b_proj.dense()
    s = a.spectrum
    assert float(torch.linalg.norm(s.U.T @ dense)) < 1e-5
    assert float(torch.linalg.norm(dense @ s.V)) < 1e-5
    assert 0.0 < outcome.energy_lost < 1.0
    # Symmetric by magnitude: swapping the arguments keeps the larger side again.
    assert merge_orthogonal(b, a).projected == "ours"


def test_orthogonal_on_disjoint_deltas_loses_nothing() -> None:
    q_out, q_in = orthonormal(32, 8, 3, "o"), orthonormal(32, 8, 3, "i")
    a = Factored(q_out[:, :4], q_in[:, :4].T)
    b = Factored(q_out[:, 4:], q_in[:, 4:].T)
    outcome = merge_orthogonal(a, b)
    assert outcome.energy_lost < 1e-12
    assert torch.allclose(outcome.delta.dense(), a.dense() + b.dense(), atol=1e-12)


def test_ties_matches_hand_computed_example() -> None:
    da = torch.tensor([[5, -1, 0, 2], [-4, 0, 1, 0], [0, 3, 0, -1], [1, 0, -6, 0]], dtype=torch.float64)
    db = torch.tensor([[-2, 0, 0, 7], [3, 0, 0, 0], [0, -1, 1.5, 0], [0, 0, -4, 1]], dtype=torch.float64)
    # Top 20% of 16 entries = 4 per delta.
    #   a keeps 5@(0,0) -4@(1,0) 3@(2,1) -6@(3,2); b keeps 7@(0,3) -4@(3,2) 3@(1,0) -2@(0,0).
    # Elected signs: (0,0)=+ (5-2), (1,0)=- (-4+3), (3,2)=- ; agreeing entries are averaged.
    expected = torch.tensor([[5, 0, 0, 7], [-4, 0, 0, 0], [0, 3, 0, 0], [0, 0, -5, 0]], dtype=torch.float64)
    assert torch.equal(ties_dense([da, db]), expected)


def test_sum_ours_theirs() -> None:
    a, b = rand_factored(8, 6, 2, 4), rand_factored(8, 6, 2, 5)
    assert torch.allclose(apply("sum", a, b).delta.dense(), a.dense() + b.dense())
    assert torch.equal(apply("ours", a, b).delta.dense(), a.dense())
    assert torch.equal(apply("theirs", a, b).delta.dense(), b.dense())


def test_refactor_preserves_delta_up_to_reported_error() -> None:
    d = rand_factored(30, 20, 5, 6) + rand_factored(30, 20, 5, 7)
    exact, err = refactor(d, 10, torch.float64)
    assert err < 1e-12 and exact.rank == 10
    assert torch.allclose(exact.delta(), d.dense(), atol=1e-9)
    trunc, err2 = refactor(d, 4, torch.float64)
    rel = float(torch.linalg.norm(trunc.delta() - d.dense()) / torch.linalg.norm(d.dense()))
    assert 0 < err2 < 1 and abs(rel - err2) < 1e-9


def _layer(f: Factored) -> LoraLayer:
    return LoraLayer(A=f.R.to(torch.float32), B=f.L.to(torch.float32), alpha=float(f.L.shape[1]))


def test_three_way_merge_semantics() -> None:
    base = Adapter({"x": _layer(rand_factored(16, 12, 4, 10)), "y": _layer(rand_factored(16, 12, 4, 11))})
    ours = Adapter(dict(base.layers))
    theirs = Adapter(dict(base.layers))
    ours.layers["x"] = _layer(rand_factored(16, 12, 4, 12))  # only ours touches x
    theirs.layers["z"] = _layer(rand_factored(16, 12, 4, 13))  # only theirs adds z
    res = merge_adapters(ours, theirs, base)
    assert res.adapter["x"] is ours["x"] and res.adapter["y"] is base["y"] and res.adapter["z"] is theirs["z"]
    assert {r.layer: r.status for r in res.rows} == {"x": "ours-only", "z": "theirs-only"}
    # Both sides change y in the same directions -> conflict resolved by auto = orthogonal.
    q_out, q_in = orthonormal(16, 4, 14, "o"), orthonormal(12, 4, 14, "i")
    ours.layers["y"] = _layer(Factored.from_layer(base["y"]) + Factored(20 * q_out, q_in.T))
    theirs.layers["y"] = _layer(Factored.from_layer(base["y"]) + Factored(10 * q_out, q_in.T))
    res = merge_adapters(ours, theirs, base)
    row = next(r for r in res.rows if r.layer == "y")
    assert row.status == "CONFLICT" and row.strategy == "orthogonal" and row.energy_lost > 0.99
    want = Factored.from_layer(base["y"]).dense() + 20 * q_out @ q_in.T
    assert torch.allclose(res.adapter["y"].delta(), want, atol=1e-3)
    # A per-layer override wins over auto.
    res = merge_adapters(ours, theirs, base, layer_strategies=parse_layer_strategies(["y:sum"]))
    want = Factored.from_layer(base["y"]).dense() + 30 * q_out @ q_in.T
    assert torch.allclose(res.adapter["y"].delta(), want, atol=1e-3)


def test_identical_change_and_bad_specs() -> None:
    base = Adapter({"x": _layer(rand_factored(8, 8, 2, 20))})
    same = Adapter({"x": _layer(rand_factored(8, 8, 2, 21))})
    res = merge_adapters(same, Adapter(dict(same.layers)), base)
    assert res.rows[0].strategy == "identical" and res.adapter["x"] is same["x"]
    for bad in (["nocolon"], ["x:wat"], [":sum"]):
        try:
            parse_layer_strategies(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
