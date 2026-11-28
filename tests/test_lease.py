from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

from weave import torch_generator
from weave.forecast import collect_gradients, forecast, gradient_subspaces
from weave.lease import LeaseError, LeaseRegistry, data_directions, gram_schmidt, max_cross_gram
from weave.train import LeaseConstraint, constrain

LAYERS = {"model.layers.0.attn.q": 32, "model.layers.0.mlp.up": 48}


def test_gram_schmidt_is_orthonormal_and_respects_against() -> None:
    g = torch_generator(0)
    q = gram_schmidt(torch.randn(20, 5, generator=g, dtype=torch.float64))
    assert torch.allclose(q.T @ q, torch.eye(5, dtype=torch.float64), atol=1e-12)
    r = gram_schmidt(torch.randn(20, 5, generator=g, dtype=torch.float64), q)
    assert float((q.T @ r).abs().max()) < 1e-12
    assert gram_schmidt(q, q).shape[1] == 0  # nothing left once q is removed


def test_seeded_leases_are_disjoint(tmp_path: Path) -> None:
    reg = LeaseRegistry.load(tmp_path, seed=3)
    bases = {b: reg.lease(b, 8, LAYERS) for b in ("alpha", "beta", "gamma")}
    assert max_cross_gram(bases) < 1e-6
    for b in bases.values():
        for q in b.values():
            assert torch.allclose(q.T @ q, torch.eye(8, dtype=torch.float64), atol=1e-10)
    # Persisted exactly: reloading returns identical bases.
    again = LeaseRegistry.load(tmp_path)
    assert all(torch.equal(again.basis("beta")[k], bases["beta"][k]) for k in LAYERS)
    assert again.leases["gamma"]["order"] == 2


def test_lease_errors_and_release(tmp_path: Path) -> None:
    reg = LeaseRegistry.load(tmp_path)
    reg.lease("a", 24, LAYERS)
    with pytest.raises(LeaseError, match="already holds"):
        reg.lease("a", 4, LAYERS)
    with pytest.raises(LeaseError, match="cannot add"):
        reg.lease("b", 16, LAYERS)  # 24 + 16 > 32 directions in attn.q
    with pytest.raises(LeaseError, match="width"):
        reg.lease("c", 2, {"model.layers.0.attn.q": 64})
    reg.release("a")
    assert reg.lease("b", 16, LAYERS)
    with pytest.raises(LeaseError):
        reg.release("nope")


def test_data_driven_leases_follow_the_data_and_stay_disjoint(tmp_path: Path) -> None:
    g = torch_generator(5)
    dim = 32
    basis = gram_schmidt(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    # Task x lives in the first 6 directions, task y in the next 6 (plus a little shared noise).
    xs = torch.randn(400, 6, generator=g, dtype=torch.float64) @ basis[:, :6].T
    ys = torch.randn(400, 6, generator=g, dtype=torch.float64) @ basis[:, 6:12].T
    noise = 0.01 * torch.randn(400, dim, generator=g, dtype=torch.float64)
    samples = {"x": {"l": xs + noise}, "y": {"l": ys + noise}}
    reg = LeaseRegistry.load(tmp_path)
    qx = reg.lease("x", 6, {"l": dim}, samples)["l"]
    qy = reg.lease("y", 6, {"l": dim}, samples)["l"]
    assert float((qx.T @ qy).abs().max()) < 1e-6
    # Each lease captures its own task's energy and almost none of the other's.
    own = float((xs @ qx).square().sum() / xs.square().sum())
    leak = float((ys @ qx).square().sum() / ys.square().sum())
    assert own > 0.99 and leak < 1e-3
    assert reg.leases["x"]["data_driven"] is True
    d = data_directions(xs, [ys], 3, None)
    assert d.shape == (dim, 3)


def test_constrained_training_never_leaves_the_lease() -> None:
    g = torch_generator(7)
    q = gram_schmidt(torch.randn(16, 4, generator=g, dtype=torch.float64))
    module = nn.Module()
    module.lora_A = nn.Parameter(torch.randn(3, 16, generator=g, dtype=torch.float64))
    constrain(module, q)
    raw = module.parametrizations["lora_A"].original
    outside = torch.eye(16, dtype=torch.float64) - q @ q.T
    assert float((module.lora_A.detach() @ outside).abs().max()) < 1e-12  # projected at registration
    opt = torch.optim.Adam([raw], lr=0.1)
    x = torch.randn(64, 16, generator=g, dtype=torch.float64)
    target = torch.randn(64, 3, generator=g, dtype=torch.float64)
    for _ in range(25):
        loss = ((x @ module.lora_A.T - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert float((module.lora_A.detach() @ outside).abs().max()) < 1e-10
    assert parametrize.is_parametrized(module, "lora_A")
    with pytest.raises(ValueError):
        LeaseConstraint(torch.randn(16, 4, dtype=torch.float64))  # not orthonormal


def test_leased_adapters_merge_conflict_free(tmp_path: Path) -> None:
    from weave.experiment import capture_inputs, deterministic, pretrain, task_batches, train_adapter
    from weave.merge import merge_adapters

    deterministic(1)
    model = pretrain(7, 20, batch_size=8)
    layers = {n: m.base.in_features for n, m in model.targets().items()}
    samples = {t: capture_inputs(model, task_batches(t, 4, 8, 7, "probe")) for t in ("arith", "reverse")}
    reg = LeaseRegistry.load(tmp_path)
    bases = {t: reg.lease(t, 8, layers, samples) for t in ("arith", "reverse")}
    assert max_cross_gram(bases) < 1e-6
    ads = {
        t: train_adapter(model, t, 7, 10, batch_size=8, leases={k: v.float() for k, v in bases[t].items()})
        for t in ("reverse", "arith")
    }
    merged = merge_adapters(ads["reverse"], ads["arith"], strategy="auto")
    assert max(r.overlap for r in merged.rows) < 1e-4
    assert merged.conflict_count == 0


def test_forecast_ranks_the_truly_conflicting_layer_first() -> None:
    g = torch_generator(11)
    dim = 40
    q = gram_schmidt(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    layers = ("first", "clash", "last")
    weights = {n: nn.Parameter(torch.zeros(dim, dim, dtype=torch.float64)) for n in layers}

    def task_batches(task: str) -> list[dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        out = []
        for _ in range(32):
            batch = {}
            for i, name in enumerate(layers):
                if name == "clash":
                    cols = slice(0, 4)  # both tasks read and write the same directions here
                else:
                    cols = slice(4 + 8 * i, 8 + 8 * i) if task == "a" else slice(8 + 8 * i, 12 + 8 * i)
                basis = q[:, cols]
                x = torch.randn(16, 4, generator=g, dtype=torch.float64) @ basis.T
                y = torch.randn(16, 4, generator=g, dtype=torch.float64) @ basis.T
                batch[name] = (x, y)
            out.append(batch)
        return out

    def loss_fn(batch: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return sum(((x @ weights[n].T - y) ** 2).mean() for n, (x, y) in batch.items())  # type: ignore[return-value]

    sub = {
        t: gradient_subspaces(collect_gradients(weights, task_batches(t), loss_fn), rank=4)
        for t in ("a", "b")
    }
    rows = forecast(sub["a"], sub["b"])
    assert rows[0].layer == "clash" and rows[0].omega > 0.9
    assert all(r.omega < 0.05 for r in rows[1:])
    assert rows[0].to_json()["layer"] == "clash"
