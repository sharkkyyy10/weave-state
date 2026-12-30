from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import torch
from conftest import make_adapter
from test_subspace import orthonormal
from torch import nn
from typer.testing import CliRunner

from weave import torch_generator
from weave.adapter import Adapter, save_adapter
from weave.cli import app
from weave.merge import calibrate_balance, merge_adapters
from weave.profile import LayerProfile, Profile, collect
from weave.semantic import Crosstalk, quadratic, semantic_layers
from weave.store import Repo, WeaveError
from weave.strategies import LayerContext, merge_regmean
from weave.subspace import Factored


def test_profile_gradients_match_autograd_through_every_layer() -> None:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 5), nn.Tanh(), nn.Linear(5, 3))
    for p in net.parameters():
        p.requires_grad_(False)
    g = torch_generator(1)
    xs = [torch.randn(4, 7, 6, generator=g) for _ in range(3)]
    ys = [torch.randn(4, 7, 3, generator=g) for _ in range(3)]
    batches = list(zip(xs, ys, strict=True))
    mods = {"l0": net[0], "l2": net[2], "l4": net[4]}
    prof = collect(mods, batches, lambda b: ((net(b[0]) - b[1]) ** 2).mean())
    # Reference: run the same model with trainable copies and read dL/dY by retain_grad.
    ref_g = {n: torch.zeros(m.out_features, m.out_features, dtype=torch.float64) for n, m in mods.items()}
    ref_a = {n: torch.zeros(m.in_features, m.in_features, dtype=torch.float64) for n, m in mods.items()}
    for x, y in batches:
        h0 = x.clone().requires_grad_(True)
        z0 = net[0](h0)
        z0.retain_grad()
        z2 = net[2](net[1](z0))
        z2.retain_grad()
        z4 = net[4](net[3](z2))
        z4.retain_grad()
        ((z4 - y) ** 2).mean().backward()
        for n, z, inp in (("l0", z0, h0), ("l2", z2, net[1](z0)), ("l4", z4, net[3](z2))):
            d = z.grad.reshape(-1, z.shape[-1]).double()
            ref_g[n] += d.T @ d
            a = inp.detach().reshape(-1, inp.shape[-1]).double()
            ref_a[n] += a.T @ a
    for n in mods:
        assert torch.allclose(prof.layers[n].G, ref_g[n] / 3, atol=1e-12, rtol=1e-6), n
        assert torch.allclose(prof.layers[n].A, ref_a[n] / (3 * 4 * 7), atol=1e-12, rtol=1e-6), n
    assert prof.batches == 3 and prof.tokens == 84


def test_profile_save_load_round_trip_and_validation(tmp_path: Path) -> None:
    prof = Profile(
        {"x": LayerProfile(torch.eye(3, dtype=torch.float64), 2 * torch.eye(2, dtype=torch.float64))}, 4, 9
    )
    prof.meta["probe"] = "m:f"
    prof.save(tmp_path / "p.safetensors")
    back = Profile.load(tmp_path / "p.safetensors")
    assert (
        torch.equal(back.layers["x"].G, prof.layers["x"].G)
        and back.batches == 4
        and back.meta == {"probe": "m:f"}
    )
    bad = Profile(
        {"x": LayerProfile(torch.full((2, 2), float("nan"), dtype=torch.float64), torch.eye(2))}, 1, 1
    )
    bad.save(tmp_path / "bad.safetensors")
    with pytest.raises(ValueError, match="non-finite"):
        Profile.load(tmp_path / "bad.safetensors")


def test_quadratic_matches_the_dense_kfac_formula() -> None:
    g = torch_generator(2)
    left, right = (
        torch.randn(7, 3, generator=g, dtype=torch.float64),
        torch.randn(3, 5, generator=g, dtype=torch.float64),
    )
    a = torch.randn(5, 5, generator=g, dtype=torch.float64)
    gm = torch.randn(7, 7, generator=g, dtype=torch.float64)
    lp = LayerProfile(a @ a.T, gm @ gm.T)
    dw = left @ right
    assert quadratic(Factored(left, right), lp) == pytest.approx(
        float(0.5 * torch.trace(lp.G @ dw @ lp.A @ dw.T))
    )
    with pytest.raises(ValueError):
        quadratic(Factored(left, right), LayerProfile(torch.eye(4), torch.eye(7)))


def test_semantic_layers_pareto_and_floor() -> None:
    rows = {
        n: Crosstalk(n, on_ours=v, on_theirs=0.0, own_ours=1.0, own_theirs=1.0)
        for n, v in {"a": 5.0, "b": 3.0, "c": 1.0, "d": 1.0}.items()
    }
    assert semantic_layers(rows, set(rows), share=0.8) == {"a", "b"}  # 8 of 10
    assert semantic_layers(rows, {"b", "c"}, share=0.8) == {"b"}  # only textually clean candidates
    tiny = {n: Crosstalk(n, 1e-6, 0.0, 1.0, 1.0) for n in "ab"}
    assert semantic_layers(tiny, {"a", "b"}) == set()  # negligible next to the sides' own effect


def test_regmean_keeps_disjoint_deltas_and_balances_shared_inputs() -> None:
    dim = 12
    q = orthonormal(dim, dim, 3)
    a_ours = q[:, :4] @ q[:, :4].T * 3
    a_theirs = q[:, 4:8] @ q[:, 4:8].T * 3
    d_ours = Factored(torch.randn(5, 2, dtype=torch.float64), (q[:, :2]).T.contiguous())
    d_theirs = Factored(torch.randn(5, 2, dtype=torch.float64), (q[:, 4:6]).T.contiguous())
    ctx = LayerContext(LayerProfile(a_ours, torch.eye(5)), LayerProfile(a_theirs, torch.eye(5)), 0.5)
    merged = merge_regmean(d_ours, d_theirs, ctx).delta.dense()
    # Inputs never overlap: each side keeps its delta on its own inputs (up to the small ridge).
    for d, a in ((d_ours, a_ours), (d_theirs, a_theirs)):
        rel = torch.linalg.norm((merged - d.dense()) @ a) / torch.linalg.norm(d.dense() @ a)
        assert float(rel) < 0.05
    shared = LayerContext(LayerProfile(a_ours, torch.eye(5)), LayerProfile(a_ours, torch.eye(5)), 0.8)
    m2 = merge_regmean(d_ours, d_theirs, shared).delta.dense()
    want = 0.8 * d_ours.dense() + 0.2 * d_theirs.dense()
    assert float(torch.linalg.norm((m2 - want) @ a_ours) / torch.linalg.norm(want @ a_ours)) < 0.05
    with pytest.raises(ValueError, match="profiles"):
        merge_regmean(d_ours, d_theirs, None)
    with pytest.raises(ValueError, match="balance"):
        merge_regmean(d_ours, d_theirs, LayerContext(ctx.ours, ctx.theirs, 1.0))


def _two_task_world() -> tuple[Adapter, Adapter, tuple[Profile, Profile]]:
    layers = {f"model.layers.{i}.attn.q": (16, 16) for i in range(4)}
    ours, theirs = make_adapter(1, layers), make_adapter(2, layers)
    g = torch_generator(4)
    profs = []
    for _ in range(2):
        p = {}
        for i, n in enumerate(layers):
            a = torch.randn(16, 16, generator=g, dtype=torch.float64)
            p[n] = LayerProfile(a @ a.T / 16, torch.eye(16, dtype=torch.float64) * (10.0 if i == 0 else 0.01))
        profs.append(Profile(p, 4, 64))
    return ours, theirs, (profs[0], profs[1])


def test_merge_marks_semantic_conflicts_and_auto_uses_regmean() -> None:
    ours, theirs, profiles = _two_task_world()
    plain = merge_adapters(ours, theirs)
    assert plain.semantic_count == 0 and all(r.crosstalk == 0.0 for r in plain.rows)
    res = merge_adapters(ours, theirs, profiles=profiles, balance=0.6)
    sem = {r.layer for r in res.rows if r.status == "SEMANTIC"}
    assert sem == {"model.layers.0.attn.q"}  # carries almost all predicted damage (G is 1000x)
    row = next(r for r in res.rows if r.layer == "model.layers.0.attn.q")
    assert row.strategy == "regmean" and row.crosstalk > 0
    assert all(r.strategy == "sum" for r in res.rows if r.layer not in sem)
    with pytest.raises(ValueError, match="profiles"):
        merge_adapters(ours, theirs, strategy="regmean")


def test_calibrate_balance_maximises_the_worst_task() -> None:
    def evaluate(b: float) -> dict[str, float]:
        return {"x/acc": b, "y/acc": 1.0 - b**2}

    best, trials = calibrate_balance(evaluate, {"x/acc": 1.0, "y/acc": 1.0})
    assert best == 0.6 and len(trials) == 9  # min(b, 1-b²) peaks near 0.618
    tie, _ = calibrate_balance(lambda b: {"x/acc": 1.0}, {"x/acc": 1.0})
    assert tie == 0.5
    with pytest.raises(ValueError):
        calibrate_balance(evaluate, {})


PROBE = """
import torch
from weave.profile import LayerProfile, Profile

def probe(adapter, device, batches):
    seed = int(adapter[adapter.names()[0]].A.sum().abs() * 1000) % 97
    g = torch.Generator().manual_seed(seed)
    layers = {}
    for i, n in enumerate(adapter.names()):
        a = torch.randn(adapter[n].in_features, adapter[n].in_features, generator=g, dtype=torch.float64)
        scale = 10.0 if i == 0 else 0.01
        layers[n] = LayerProfile(a @ a.T, torch.eye(adapter[n].out_features, dtype=torch.float64) * scale)
    return Profile(layers, batches, 8 * batches)

def score(adapter, device):
    return {"acc": float(1.0 / (1.0 + adapter[adapter.names()[0]].delta().norm()))}
"""


def test_cli_profile_semantic_merge_and_auto_balance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "probemod.py").write_text(PROBE)
    (tmp_path / "suite.yaml").write_text(textwrap.dedent("tasks:\n  - name: t\n    entry: probemod:score\n"))
    layers = {f"model.layers.{i}.attn.q": (12, 12) for i in range(3)}
    save_adapter(make_adapter(1, layers), tmp_path / "a.safetensors")
    save_adapter(make_adapter(2, layers), tmp_path / "b.safetensors")
    run = CliRunner().invoke
    assert run(app, ["init"]).exit_code == 0
    repo = Repo.find()
    repo.commit("root", tree={}, timestamp=0)
    assert run(app, ["branch", "other"]).exit_code == 0
    assert run(app, ["add", "a.safetensors"]).exit_code == 0
    assert run(app, ["commit", "-m", "a", "--eval", "suite.yaml"]).exit_code == 0
    assert run(app, ["checkout", "other"]).exit_code == 0
    assert run(app, ["add", "b.safetensors"]).exit_code == 0
    assert run(app, ["commit", "-m", "b", "--eval", "suite.yaml"]).exit_code == 0
    assert run(app, ["checkout", "main"]).exit_code == 0
    no_prof = run(app, ["merge", "other", "--strategy", "regmean", "--no-commit"])
    assert no_prof.exit_code == 1 and "profiles" in no_prof.output
    for rev in ("main", "other"):
        out = run(app, ["profile", rev, "--probe", "probemod:probe", "--batches", "2"])
        assert out.exit_code == 0, out.output
    out = run(app, ["merge", "other", "--no-commit"])
    assert out.exit_code == 0, out.output
    assert "SEMANTIC" in out.output and "crosstalk" in out.output
    out = run(app, ["merge", "other", "--strategy", "regmean", "--balance", "auto", "--no-commit"])
    assert out.exit_code == 0, out.output
    assert "balance calibrated to" in out.output
    for bad in ("1.5", "x"):
        r = run(app, ["merge", "other", "--balance", bad, "--no-commit"])
        assert r.exit_code == 1 and "balance" in r.output
    from weave.fsck import fsck

    assert fsck(repo).ok
    with pytest.raises(WeaveError):
        repo.profile_path("../x")
