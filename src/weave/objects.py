"""Content-addressed objects: layer blobs and commits.

A blob is one layer's ``(A, B, alpha)`` serialised as safetensors; its id is the SHA-256 of
those uncompressed bytes, so the id never depends on the compressor. On disk the bytes are
zstd-compressed. A commit is canonical JSON and its id is the SHA-256 of that JSON.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import torch
import zstandard
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from weave.adapter import LoraLayer

ZSTD_LEVEL = 10


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_layer(layer: LoraLayer) -> bytes:
    """Deterministic safetensors bytes for one layer."""
    tensors = {"A": layer.A.detach().contiguous().cpu(), "B": layer.B.detach().contiguous().cpu()}
    return bytes(st_save(tensors, metadata={"alpha": repr(float(layer.alpha))}))


def decode_layer(data: bytes) -> LoraLayer:
    # safetensors exposes metadata only through safe_open; parse the header directly.
    header_len = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + header_len])
    alpha = float(header["__metadata__"]["alpha"])
    tensors: dict[str, torch.Tensor] = st_load(data)
    return LoraLayer(A=tensors["A"], B=tensors["B"], alpha=alpha)


def compress(data: bytes) -> bytes:
    return bytes(zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(data))


def decompress(data: bytes) -> bytes:
    return bytes(zstandard.ZstdDecompressor().decompress(data))


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


@dataclass(frozen=True)
class Commit:
    """A snapshot of an adapter: ``tree`` maps layer names to blob ids."""

    parent: tuple[str, ...]
    tree: dict[str, str]
    message: str
    author: str
    time: int
    metrics: dict[str, float] = field(default_factory=dict)
    suite: str | None = None
    recipe: dict[str, Any] | None = None  # how a merge commit was made (see weave replay)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "parent": list(self.parent),
            "tree": dict(sorted(self.tree.items())),
            "message": self.message,
            "author": self.author,
            "time": self.time,
            "metrics": dict(sorted(self.metrics.items())),
        }
        if self.suite is not None:
            out["suite"] = self.suite
        if self.recipe is not None:
            out["recipe"] = self.recipe
        return out

    def encode(self) -> bytes:
        return canonical_json(self.to_json())

    @property
    def id(self) -> str:
        return sha256(self.encode())

    @staticmethod
    def from_json(data: dict[str, Any]) -> Commit:
        return Commit(
            parent=tuple(data["parent"]),
            tree=dict(data["tree"]),
            message=str(data["message"]),
            author=str(data["author"]),
            time=int(data["time"]),
            metrics={str(k): float(v) for k, v in data.get("metrics", {}).items()},
            suite=data.get("suite"),
            recipe=data.get("recipe"),
        )
