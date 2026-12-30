"""LoRA adapters: in-memory model plus PEFT-style and plain safetensors import/export.

An adapter maps ``layer_name -> (A: r x in, B: out x r, alpha)`` and its weight change is
``dW = (alpha / r) * B @ A``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PEFT_PREFIX = "base_model.model."
PEFT_A = ".lora_A.weight"
PEFT_B = ".lora_B.weight"


class AdapterFormatError(ValueError):
    """Raised when a file does not look like a LoRA adapter."""


@dataclass(frozen=True)
class LoraLayer:
    """One low-rank update: ``dW = (alpha / r) * B @ A``."""

    A: torch.Tensor
    B: torch.Tensor
    alpha: float

    def __post_init__(self) -> None:
        if self.A.ndim != 2 or self.B.ndim != 2:
            raise AdapterFormatError("A and B must be matrices")
        if self.A.shape[0] != self.B.shape[1]:
            raise AdapterFormatError(f"rank mismatch: A is {tuple(self.A.shape)}, B is {tuple(self.B.shape)}")
        if self.A.shape[0] < 1:
            raise AdapterFormatError("rank must be at least 1")
        if not (self.A.is_floating_point() and self.B.is_floating_point()):
            raise AdapterFormatError(f"A and B must be floating point, got {self.A.dtype} and {self.B.dtype}")
        if not math.isfinite(self.alpha):
            raise AdapterFormatError(f"alpha must be finite, got {self.alpha}")
        if not (bool(torch.isfinite(self.A).all()) and bool(torch.isfinite(self.B).all())):
            raise AdapterFormatError("A and B must not contain NaN or infinite values")

    @property
    def rank(self) -> int:
        return int(self.A.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.A.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.B.shape[0])

    @property
    def scale(self) -> float:
        return self.alpha / self.rank if self.rank else 0.0

    def delta(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """The dense weight change ``(alpha / r) * B @ A``."""
        return self.scale * (self.B.to(dtype) @ self.A.to(dtype))

    def scaled_factors(self, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(L, R)`` with ``L @ R == delta()``; the scale is folded into ``L``."""
        return self.scale * self.B.to(dtype), self.A.to(dtype)

    @staticmethod
    def from_delta(
        delta: torch.Tensor, rank: int, dtype: torch.dtype = torch.float32
    ) -> tuple[LoraLayer, float]:
        """Factor a dense delta into rank ``rank`` via SVD.

        Returns the layer and the relative Frobenius truncation error.
        """
        d = delta.to(torch.float64)
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        k = max(1, min(rank, int(s.numel())))
        root = s[:k].sqrt()
        b = u[:, :k] * root
        a = root[:, None] * vh[:k]
        total = float(s.square().sum())
        err = float(s[k:].square().sum() / total) ** 0.5 if total > 0 else 0.0
        return LoraLayer(A=a.to(dtype).contiguous(), B=b.to(dtype).contiguous(), alpha=float(k)), err


@dataclass
class Adapter:
    """An ordered mapping from layer name to :class:`LoraLayer`."""

    layers: dict[str, LoraLayer] = field(default_factory=dict)

    def __getitem__(self, name: str) -> LoraLayer:
        return self.layers[name]

    def __contains__(self, name: object) -> bool:
        return name in self.layers

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.layers))

    def __len__(self) -> int:
        return len(self.layers)

    def names(self) -> list[str]:
        return sorted(self.layers)

    def deltas(self, dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
        return {name: self.layers[name].delta(dtype) for name in self.names()}


def _load_config(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise AdapterFormatError(f"{path}: config must be a JSON object")
    return data


def _alpha_for(layer: str, rank: int, config: Mapping[str, object]) -> float:
    pattern = config.get("alpha_pattern")
    if isinstance(pattern, dict) and layer in pattern:
        return float(pattern[layer])
    for key in ("lora_alpha", "alpha"):
        value = config.get(key)
        if isinstance(value, int | float):
            return float(value)
    return float(rank)


def load_adapter(path: str | Path, config: str | Path | None = None) -> Adapter:
    """Load a PEFT-style or plain ``{layer.A, layer.B}`` safetensors adapter.

    If ``config`` is not given, ``adapter_config.json`` next to the file is used when present.
    Without any config, ``alpha`` defaults to the rank (scale 1).
    """
    path = Path(path)
    config_path = Path(config) if config is not None else path.with_name("adapter_config.json")
    cfg = _load_config(config_path if config_path.exists() else None)
    tensors = load_file(str(path))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        if key.endswith(PEFT_A) or key.endswith(PEFT_B):
            name = key[: -len(PEFT_A)]
            name = name.removeprefix(PEFT_PREFIX)
            pairs.setdefault(name, {})["A" if key.endswith(PEFT_A) else "B"] = tensor
        elif key.endswith(".A") or key.endswith(".B"):
            pairs.setdefault(key[:-2], {})[key[-1]] = tensor
        else:
            raise AdapterFormatError(f"{path}: unrecognised tensor key {key!r}")
    if not pairs:
        raise AdapterFormatError(f"{path}: no LoRA tensors found")
    layers: dict[str, LoraLayer] = {}
    for name, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            raise AdapterFormatError(
                f"{path}: layer {name!r} is missing its {'B' if 'A' in ab else 'A'} matrix"
            )
        rank = int(ab["A"].shape[0])
        layers[name] = LoraLayer(A=ab["A"], B=ab["B"], alpha=_alpha_for(name, rank, cfg))
    return Adapter(layers)


def save_adapter(adapter: Adapter, path: str | Path, config: str | Path | None = None) -> Path:
    """Write ``adapter`` in the PEFT key layout plus an ``adapter_config.json``.

    Per-layer ranks and alphas are recorded in ``rank_pattern`` / ``alpha_pattern`` so layers
    with different ranks round-trip exactly. Returns the config path.
    """
    path = Path(path)
    config_path = Path(config) if config is not None else path.with_name("adapter_config.json")
    tensors: dict[str, torch.Tensor] = {}
    for name in adapter.names():
        layer = adapter[name]
        tensors[f"{PEFT_PREFIX}{name}{PEFT_A}"] = layer.A.contiguous()
        tensors[f"{PEFT_PREFIX}{name}{PEFT_B}"] = layer.B.contiguous()
    save_file(tensors, str(path))
    ranks = {name: adapter[name].rank for name in adapter.names()}
    alphas = {name: adapter[name].alpha for name in adapter.names()}
    r = max(ranks.values(), default=0)
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alphas[adapter.names()[0]] if alphas else float(r),
        "alpha": alphas[adapter.names()[0]] if alphas else float(r),
        "target_modules": adapter.names(),
        "rank_pattern": ranks,
        "alpha_pattern": alphas,
    }
    config_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    return config_path
