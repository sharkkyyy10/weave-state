from __future__ import annotations

from pathlib import Path

import pytest
import torch
from conftest import make_adapter

from weave.adapter import Adapter, LoraLayer
from weave.objects import Commit, decode_layer, encode_layer, sha256
from weave.store import Repo, WeaveError


def assert_bit_exact(a: Adapter, b: Adapter) -> None:
    assert a.names() == b.names()
    for name in a.names():
        la, lb = a[name], b[name]
        assert la.A.dtype == lb.A.dtype and torch.equal(la.A, lb.A)
        assert la.B.dtype == lb.B.dtype and torch.equal(la.B, lb.B)
        assert la.alpha == lb.alpha


def test_blob_encoding_is_stable_and_content_addressed() -> None:
    layer = make_adapter(1)["model.layers.0.attn.q"]
    raw = encode_layer(layer)
    assert encode_layer(layer) == raw
    clone = LoraLayer(A=layer.A.clone(), B=layer.B.clone(), alpha=layer.alpha)
    assert sha256(encode_layer(clone)) == sha256(raw)
    assert torch.equal(decode_layer(raw).A, layer.A)
    other = LoraLayer(A=layer.A, B=layer.B, alpha=layer.alpha + 1)
    assert sha256(encode_layer(other)) != sha256(raw)


def test_known_blob_id_is_pinned() -> None:
    # Guards against accidental format drift: this id must never change.
    layer = LoraLayer(A=torch.arange(6, dtype=torch.float32).reshape(2, 3), B=torch.ones(2, 2), alpha=4.0)
    assert sha256(encode_layer(layer)) == "5de82c82149c30341a8cd4c39bfc1befec2e87f1adf7b276282aa27ab7212d7a"


def test_commit_id_is_canonical() -> None:
    c1 = Commit(
        parent=(), tree={"b": "2", "a": "1"}, message="m", author="x", time=5, metrics={"z": 1, "y": 2}
    )
    c2 = Commit(
        parent=(), tree={"a": "1", "b": "2"}, message="m", author="x", time=5, metrics={"y": 2, "z": 1}
    )
    assert c1.id == c2.id
    assert Commit.from_json(c1.to_json()) == c1


def test_commit_checkout_round_trip_bit_exact(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    repo.set_config("user.name", "tester")
    ad1, ad2 = make_adapter(1), make_adapter(2)
    repo.stage(ad1)
    c1 = repo.commit("first", timestamp=1)
    repo.create_branch("exp")
    repo.checkout("exp")
    repo.stage(ad2)
    c2 = repo.commit("second", timestamp=2)
    assert repo.read_commit(c2).parent == (c1,)
    assert repo.read_commit(c2).author == "tester"
    repo.checkout("main")
    assert repo.head_commit() == c1
    assert_bit_exact(repo.read_tree(repo.read_index()), ad1)
    assert_bit_exact(repo.adapter_at("exp"), ad2)
    assert_bit_exact(repo.adapter_at("exp~1"), ad1)
    # Same content, same id: committing identical state twice yields identical trees.
    assert repo.write_tree(ad1) == repo.read_commit(c1).tree


def test_store_dedupes_and_detects_corruption(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    ad = make_adapter(3)
    t1, t2 = repo.write_tree(ad), repo.write_tree(ad)
    assert t1 == t2
    assert len(list((repo.dir / "objects").iterdir())) == len(ad)
    oid = next(iter(t1.values()))
    path = repo.dir / "objects" / oid
    from weave.objects import compress, decompress

    raw = bytearray(decompress(path.read_bytes()))
    raw[-1] ^= 0xFF
    path.write_bytes(compress(bytes(raw)))
    with pytest.raises(WeaveError, match="corrupt"):
        repo.read_layer(oid)


def test_revisions_and_detached_head(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    ids = []
    for i in range(4):
        repo.stage(make_adapter(i))
        ids.append(repo.commit(f"c{i}", timestamp=i))
    assert repo.resolve("HEAD~3") == ids[0]
    assert repo.resolve("main^^") == ids[1]
    assert repo.resolve(ids[2][:8]) == ids[2]
    repo.checkout(ids[1])
    assert repo.head_ref() is None and repo.head_commit() == ids[1]
    with pytest.raises(WeaveError):
        repo.resolve("HEAD~5")
    with pytest.raises(WeaveError):
        repo.resolve("nope")
    assert repo.merge_base(ids[3], ids[1]) == ids[1]


def test_find_and_double_init(tmp_path: Path) -> None:
    Repo.init(tmp_path)
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert Repo.find(sub).root == tmp_path.resolve()
    with pytest.raises(WeaveError):
        Repo.init(tmp_path)
    with pytest.raises(WeaveError):
        Repo.find(tmp_path.parent / "elsewhere-not-a-repo")
