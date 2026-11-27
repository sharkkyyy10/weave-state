from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from weave import torch_generator
from weave.adapter import Adapter, LoraLayer
from weave.bisect import bisect
from weave.blame import blame, block_group, make_grouper
from weave.store import Repo, WeaveError

BLOCKS = 4
LAYERS = [f"model.layers.{b}.{m}" for b in range(BLOCKS) for m in ("attn.q", "mlp.up")]


def clean_adapter() -> Adapter:
    out = {}
    for name in LAYERS:
        g = torch_generator(0, name)
        out[name] = LoraLayer(A=torch.randn(4, 16, generator=g), B=torch.randn(16, 4, generator=g), alpha=4.0)
    return Adapter(out)


CLEAN = clean_adapter()


def nudge(adapter: Adapter, layers: list[str], seed: int, scale: float) -> Adapter:
    out = dict(adapter.layers)
    for name in layers:
        g = torch_generator(seed, name)
        old = out[name]
        out[name] = LoraLayer(
            A=old.A, B=old.B + scale * torch.randn(old.B.shape, generator=g), alpha=old.alpha
        )
    return Adapter(out)


def score(adapter: Adapter) -> float:
    """Higher is better: closeness of every layer to the clean adapter."""
    err = sum(float(torch.linalg.norm(adapter[n].delta() - CLEAN[n].delta())) for n in adapter.names())
    return math.exp(-err / 50.0)


def build_history(tmp_path: Path, bad_at: int, n: int = 12) -> tuple[Repo, list[str]]:
    """``n`` commits; commit ``bad_at`` (1-based) injects a harmful delta into block 2."""
    repo = Repo.init(tmp_path)
    ad = CLEAN
    ids = []
    for i in range(1, n + 1):
        others = [x for x in LAYERS if ".2." not in x]
        ad = nudge(ad, [others[i % len(others)]], seed=i, scale=0.01)
        if i == bad_at:
            ad = nudge(ad, [x for x in LAYERS if ".2." in x], seed=100 + i, scale=3.0)
        repo.stage(ad)
        ids.append(repo.commit(f"commit {i}", timestamp=i))
    return repo, ids


@pytest.mark.parametrize("bad_at", range(2, 13))
def test_bisect_finds_injected_regression(tmp_path: Path, bad_at: int) -> None:
    repo, ids = build_history(tmp_path, bad_at)
    calls: list[str] = []

    def measure(cid: str) -> tuple[float, bool]:
        calls.append(cid)
        v = score(repo.adapter_at(cid))
        return v, v >= 0.8

    res = bisect(repo, ids[0], ids[-1], measure)
    assert res.first_bad == ids[bad_at - 1]
    assert res.evaluations == len(calls) <= 4  # 11 candidates -> ceil(log2 11) = 4


def test_bisect_commit_6_of_12_in_at_most_4_evaluations(tmp_path: Path) -> None:
    repo, ids = build_history(tmp_path, 6)
    res = bisect(
        repo, ids[0], ids[-1], lambda c: (score(repo.adapter_at(c)), score(repo.adapter_at(c)) >= 0.8)
    )
    assert res.first_bad == ids[5] and res.evaluations <= 4 and res.last_good == ids[4]


def test_bisect_validation(tmp_path: Path) -> None:
    repo, ids = build_history(tmp_path, 6, n=4)
    with pytest.raises(WeaveError):
        bisect(repo, ids[1], ids[1], lambda c: (0.0, True))
    with pytest.raises(WeaveError):
        bisect(repo, ids[3], ids[0], lambda c: (0.0, True))  # good after bad
    with pytest.raises(WeaveError, match="does not pass"):
        bisect(repo, ids[0], ids[3], lambda c: (0.0, False), verify_endpoints=True)


def test_blame_ranks_injected_block_first(tmp_path: Path) -> None:
    repo, ids = build_history(tmp_path, bad_at=12)
    # The target commit nudges one other layer slightly and wrecks block 2.
    res = blame(repo, "HEAD", score)
    assert res.groups[0].group == "block 2"
    assert res.groups[0].drop > 10 * max(g.drop for g in res.groups[1:])
    assert res.origin == ids[11]


def test_blame_walks_back_to_origin(tmp_path: Path) -> None:
    repo, ids = build_history(tmp_path, bad_at=5)
    # Ablating against the first commit sees every change; block 2 dominates and the
    # walk back through history lands on commit 5, where the drop first appears.
    res = blame(repo, "HEAD", score, against=ids[0])
    assert res.groups[0].group == "block 2"
    assert res.origin == ids[4]
    assert [h.commit for h in res.history] == [ids[4]]


def test_blame_lower_is_better_and_groupers() -> None:
    assert block_group("model.layers.12.mlp.up") == "block 12"
    assert block_group("transformer.h.3.attn.c_attn") == "block 3"
    assert block_group("lm_head") == "lm_head"
    assert make_grouper("layer")("x.y") == "x.y"
    assert make_grouper(r"(attn|mlp)")("model.layers.0.mlp.up") == "mlp"


def test_blame_loss_metric(tmp_path: Path) -> None:
    repo, _ = build_history(tmp_path, bad_at=12)
    res = blame(repo, "HEAD", lambda a: -math.log(score(a)), higher_is_better=False)
    assert res.groups[0].group == "block 2" and res.groups[0].drop > 0
