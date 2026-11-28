from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import make_adapter

from weave import torch_generator
from weave.adapter import Adapter
from weave.merge import merge_adapters
from weave.oracle import CANDIDATES, MOONSHOT_DEFAULT, Curvature, curvature, moonshot_enabled, oracle

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {f"model.layers.{i}.attn.q": (12, 10) for i in range(4)}
Table = dict[str, dict[str, torch.Tensor]]


def quadratic_world(
    seed: int,
) -> tuple[Adapter, Adapter, dict[str, dict[str, torch.Tensor]], dict[str, dict[str, torch.Tensor]]]:
    """Two adapters and, per task, a diagonal-quadratic loss L_t = 1/2 sum F (dW - target)^2."""
    ours, theirs = make_adapter(seed, LAYERS), make_adapter(seed + 1, LAYERS)
    fisher: Table = {"t1": {}, "t2": {}}
    target: Table = {"t1": {}, "t2": {}}
    for name, (o, i) in LAYERS.items():
        g = torch_generator(seed, name)
        for task, side in (("t1", ours), ("t2", theirs)):
            fisher[task][name] = torch.rand(o, i, generator=g, dtype=torch.float64)
            target[task][name] = side[name].delta() + 0.1 * torch.randn(
                o, i, generator=g, dtype=torch.float64
            )
    return ours, theirs, fisher, target


def loss(adapter: Adapter, fisher: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> float:
    return sum(float(0.5 * (fisher[n] * (adapter[n].delta() - target[n]).square()).sum()) for n in fisher)


def test_oracle_is_exact_when_the_loss_is_a_diagonal_quadratic() -> None:
    ours, theirs, fisher, target = quadratic_world(3)
    reference = merge_adapters(ours, theirs, strategy="sum").adapter
    curv = {
        t: Curvature(
            grad={n: fisher[t][n] * (reference[n].delta() - target[t][n]) for n in LAYERS},
            fisher=dict(fisher[t]),
        )
        for t in ("t1", "t2")
    }
    res = oracle(ours, theirs, curv, reference)
    ref_loss = {t: loss(reference, fisher[t], target[t]) for t in curv}
    for s in CANDIDATES:
        merged = merge_adapters(ours, theirs, strategy=s).adapter
        for t in curv:
            predicted = ref_loss[t] + res.predicted_uniform[s][t]
            assert abs(predicted - loss(merged, fisher[t], target[t])) < 1e-4 * max(1.0, abs(predicted))
    # The per-layer greedy choice is the true optimum, and it is at least as good as every uniform strategy.
    chosen = sum(loss(res.choice, fisher[t], target[t]) for t in curv)
    for s in CANDIDATES:
        merged = merge_adapters(ours, theirs, strategy=s).adapter
        assert chosen <= sum(loss(merged, fisher[t], target[t]) for t in curv) + 1e-6
    assert set(res.assignment) == set(LAYERS)


def test_confirmation_falls_back_when_the_choice_is_worse() -> None:
    ours, theirs, _, _ = quadratic_world(5)
    reference = merge_adapters(ours, theirs, strategy="sum").adapter
    zero = {n: torch.zeros(12, 10, dtype=torch.float64) for n in LAYERS}
    curv = {"t1": Curvature(grad=dict(zero), fisher=dict(zero))}
    res = oracle(ours, theirs, curv, reference, confirm=lambda a: 1.0 if a is reference else 2.0)
    assert res.fell_back and res.adapter is reference and res.confirmed_loss == 2.0
    res2 = oracle(ours, theirs, curv, reference, confirm=lambda a: 0.5, reference_loss=1.0)
    assert not res2.fell_back and res2.adapter is res2.choice


def test_curvature_estimates_per_example_fisher_from_batch_means() -> None:
    g = torch_generator(1)
    mu, sigma, batch = 0.3, 2.0, 16
    # per-example gradients ~ N(mu, sigma^2): per-example second moment = mu^2 + sigma^2
    batches = [
        (mu + sigma * torch.randn(batch, 1, 1, generator=g, dtype=torch.float64)).mean(0) for _ in range(4000)
    ]
    c = curvature({"w": batches}, batch)
    assert abs(float(c.grad["w"]) - mu) < 0.05
    assert abs(float(c.fisher["w"]) - (mu**2 + sigma**2)) < 0.4


def test_moonshot_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOONSHOT", "1")
    assert moonshot_enabled()
    monkeypatch.setenv("MOONSHOT", "0")
    assert not moonshot_enabled({"moonshot": "true"})
    monkeypatch.delenv("MOONSHOT")
    assert moonshot_enabled({"moonshot": "true"})
    assert moonshot_enabled({}) is MOONSHOT_DEFAULT


def test_committed_oracle_results_and_flag_agree() -> None:
    exp = json.loads((ROOT / "site" / "public" / "data" / "experiment.json").read_text())
    o = exp["oracle"]
    assert o["runtime_s"] < 30, "oracle must run in under 30 s on CPU"
    assert o["within_2pct"] == (o["gap_vs_best_uniform"] <= 0.02)
    assert o["acceptance_met"] == (o["within_2pct"] and o["spearman"] >= 0.7 and o["runtime_s"] < 30)
    # The plan: surface the oracle by default only once its acceptance checks pass.
    assert MOONSHOT_DEFAULT == o["acceptance_met"] == o["flag_on"]
    print(f"oracle gap vs best uniform: {o['gap_vs_best_uniform']:+.1%}, spearman {o['spearman']:.2f}")
