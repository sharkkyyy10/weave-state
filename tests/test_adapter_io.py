from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import make_adapter
from safetensors.torch import load_file, save_file

from weave.adapter import AdapterFormatError, LoraLayer, load_adapter, save_adapter


def test_peft_round_trip(tmp_path: Path) -> None:
    ad = make_adapter(5)
    path = tmp_path / "adapter_model.safetensors"
    cfg = save_adapter(ad, path)
    keys = set(load_file(str(path)))
    assert "base_model.model.model.layers.0.attn.q.lora_A.weight" in keys
    assert "base_model.model.model.layers.1.mlp.up.lora_B.weight" in keys
    assert json.loads(cfg.read_text())["r"] == 4
    back = load_adapter(path)
    for name in ad.names():
        assert torch.equal(back[name].A, ad[name].A) and torch.equal(back[name].B, ad[name].B)
        assert back[name].alpha == ad[name].alpha
        assert torch.allclose(back[name].delta(), ad[name].delta())


def test_peft_with_external_config(tmp_path: Path) -> None:
    a, b = torch.randn(2, 3), torch.randn(5, 2)
    save_file(
        {"base_model.model.x.lora_A.weight": a, "base_model.model.x.lora_B.weight": b}, str(tmp_path / "m.st")
    )
    (tmp_path / "c.json").write_text(json.dumps({"r": 2, "lora_alpha": 8}))
    ad = load_adapter(tmp_path / "m.st", tmp_path / "c.json")
    assert ad["x"].alpha == 8.0 and ad["x"].scale == 4.0
    assert torch.allclose(ad["x"].delta(torch.float32), 4.0 * b @ a)


def test_plain_layout_defaults_alpha_to_rank(tmp_path: Path) -> None:
    a, b = torch.randn(3, 4), torch.randn(6, 3)
    save_file({"blk.0.q.A": a, "blk.0.q.B": b}, str(tmp_path / "plain.safetensors"))
    ad = load_adapter(tmp_path / "plain.safetensors")
    assert ad.names() == ["blk.0.q"] and ad["blk.0.q"].scale == 1.0


def test_mixed_ranks_round_trip(tmp_path: Path) -> None:
    ad = make_adapter(1, {"a": (4, 4)}, rank=2)
    ad.layers["b"] = make_adapter(2, {"b": (4, 4)}, rank=3)["b"]
    save_adapter(ad, tmp_path / "x.safetensors")
    back = load_adapter(tmp_path / "x.safetensors")
    assert back["a"].rank == 2 and back["b"].rank == 3
    assert back["b"].alpha == ad["b"].alpha


def test_bad_files_rejected(tmp_path: Path) -> None:
    save_file({"weird": torch.zeros(2)}, str(tmp_path / "w.st"))
    with pytest.raises(AdapterFormatError):
        load_adapter(tmp_path / "w.st")
    save_file({"x.A": torch.zeros(2, 2)}, str(tmp_path / "half.st"))
    with pytest.raises(AdapterFormatError, match="missing"):
        load_adapter(tmp_path / "half.st")
    with pytest.raises(AdapterFormatError):
        LoraLayer(A=torch.zeros(2, 3), B=torch.zeros(3, 3), alpha=1.0)


def test_from_delta_reports_truncation() -> None:
    d = torch.randn(8, 6, dtype=torch.float64)
    full, err = LoraLayer.from_delta(d, rank=6)
    assert err < 1e-12 and torch.allclose(full.delta(), d, atol=1e-5)
    _, err2 = LoraLayer.from_delta(d, rank=2)
    assert 0 < err2 < 1
