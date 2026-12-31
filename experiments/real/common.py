"""Shared pieces of the real-model study: tasks, data, a switchable multi-adapter LoRA wrapper.

The study asks which layer breaks when two LoRA adapters trained on different tasks are merged.
It runs on open pretrained models (see MODELS) and ten public instruction datasets (see TASKS).
Everything here is deterministic given the seed: data order, splits and adapter initialisation.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
WORK = Path.home() / ".cache" / "weave-real"  # adapters, profiles, gradients (large, not committed)
RESULTS = ROOT / "results"  # small JSON results (committed)
DEVICE = os.environ.get("WEAVE_DEVICE", "cuda")  # "cpu" runs the same scripts on the CPU

MODELS = {
    "1b": "Qwen/Qwen2.5-1.5B",
    "7b": "Qwen/Qwen2.5-7B",
    "smoke": "Qwen/Qwen2.5-0.5B",
}  # smoke: tests only
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MAX_LEN = 256
LOSS_CHUNK = 256  # response tokens per vocabulary-projection chunk
SEED = 7

# Training recipe shared by every adapter (stage one keeps it fixed; rank is varied later).
RECIPE = {"rank": 16, "alpha": 32, "lr": 2e-4, "steps": 400, "batch": 8, "micro": 4, "warmup": 20}
SPLITS = {"train": 3200, "probe": 256, "test": 64}


def _alpaca(r: dict[str, Any]) -> tuple[str, str]:
    inp = r.get("input") or ""
    return (r["instruction"] + ("\n" + inp if inp else ""), r["output"])


def _safety(r: dict[str, Any]) -> tuple[str, str] | None:
    sid = int(r["safer_response_id"])
    if not r[f"is_response_{sid}_safe"]:
        return None
    return (r["prompt"], r[f"response_{sid}"])


@dataclass(frozen=True)
class Task:
    name: str
    dataset: str
    config: str | None
    fmt: Callable[[dict[str, Any]], tuple[str, str] | None]


TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task("code", "sahil2801/CodeAlpaca-20k", None, _alpaca),
        Task("maths", "microsoft/orca-math-word-problems-200k", None, lambda r: (r["question"], r["answer"])),
        Task(
            "medicine",
            "medalpaca/medical_meadow_medical_flashcards",
            None,
            lambda r: (r["input"], r["output"]),
        ),
        Task(
            "translation",
            "Helsinki-NLP/opus-100",
            "en-fr",
            lambda r: ("Translate to French:\n" + r["translation"]["en"], r["translation"]["fr"]),
        ),
        Task("safety", "PKU-Alignment/PKU-SafeRLHF", None, _safety),
        Task(
            "sql",
            "b-mc2/sql-create-context",
            None,
            lambda r: (r["context"] + "\n" + r["question"], r["answer"]),
        ),
        Task(
            "summary",
            "knkarthick/samsum",
            None,
            lambda r: ("Summarise the dialogue:\n" + r["dialogue"], r["summary"]),
        ),
        Task(
            "reading",
            "rajpurkar/squad",
            None,
            lambda r: (r["context"] + "\nQuestion: " + r["question"], r["answers"]["text"][0]),
        ),
        Task(
            "science",
            "allenai/sciq",
            None,
            lambda r: ((r["support"] + "\n" if r["support"] else "") + r["question"], r["correct_answer"]),
        ),
        Task("finance", "gbharti/finance-alpaca", None, _alpaca),
    )
}


def prompt_text(task: str, question: str) -> str:
    return f"### Task: {task}\n### Input:\n{question.strip()}\n### Response:\n"


def load_task(task: str, tokenizer: Any) -> dict[str, list[dict[str, torch.Tensor]]]:
    """Tokenised train/probe/test examples, cached under WORK/data. Loss counts response tokens only."""
    cache = WORK / "data" / f"{task}.pt"
    if cache.exists():
        return torch.load(cache)  # type: ignore[no-any-return]
    import datasets  # heavy import, only when building the cache

    spec = TASKS[task]
    ds = datasets.load_dataset(spec.dataset, spec.config, split="train")
    order = list(range(len(ds)))
    random.Random(SEED).shuffle(order)
    need = sum(SPLITS.values())
    examples: list[dict[str, torch.Tensor]] = []
    for i in order:
        pair = spec.fmt(ds[i])
        if pair is None or not pair[0].strip() or not pair[1].strip():
            continue
        p_ids = tokenizer(prompt_text(task, pair[0]), add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(pair[1].strip(), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        if len(p_ids) > MAX_LEN - 16:  # keep room for at least some response
            p_ids = p_ids[-(MAX_LEN - 16) :]
        ids = (p_ids + r_ids)[:MAX_LEN]
        labels = ([-100] * len(p_ids) + r_ids)[:MAX_LEN]
        examples.append({"ids": torch.tensor(ids), "labels": torch.tensor(labels)})
        if len(examples) == need:
            break
    if len(examples) < need:
        raise RuntimeError(f"{task}: only {len(examples)} usable examples")
    out, start = {}, 0
    for split, n in SPLITS.items():
        out[split] = examples[start : start + n]
        start += n
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def batches(
    examples: list[dict[str, torch.Tensor]], size: int, pad: int
) -> Iterator[dict[str, torch.Tensor]]:
    for i in range(0, len(examples), size):
        chunk = examples[i : i + size]
        n = max(len(e["ids"]) for e in chunk)
        ids = torch.full((len(chunk), n), pad, dtype=torch.long)
        labels = torch.full((len(chunk), n), -100, dtype=torch.long)
        attn = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, e in enumerate(chunk):
            k = len(e["ids"])
            ids[j, :k], labels[j, :k], attn[j, :k] = e["ids"], e["labels"], 1
        yield {"input_ids": ids, "labels": labels, "attention_mask": attn}


EXACT = {"on": False}  # set by exact_mode(): evaluate in float32 on the stored bf16 weights
VOCAB_CHUNK = 16384


def exact_mode(model: Any) -> None:
    """Run every computation of ``model`` in true float32 (no TF32) while the weights stay stored in
    bf16, as the checkpoint ships them. bf16 arithmetic puts single-module damage at the noise floor."""
    EXACT["on"] = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model.model.embed_tokens.register_forward_hook(lambda _m, _i, out: out.float())


def exact_token_nll(h: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Cross-entropy per row of ``h @ weightᵀ`` against ``y`` in float32, a vocabulary chunk at a time."""
    hf = h.float()
    lse: torch.Tensor | None = None
    for i in range(0, weight.shape[0], VOCAB_CHUNK):
        z = hf @ weight[i : i + VOCAB_CHUNK].float().T
        c = torch.logsumexp(z, dim=-1)
        lse = c if lse is None else torch.logaddexp(lse, c)
    assert lse is not None
    return lse - (hf * weight[y].float()).sum(-1)


def exact_nll(h: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Summed cross-entropy, see ``exact_token_nll``."""
    return exact_token_nll(h, y, weight).sum()


class MultiLora(nn.Module):
    """A frozen linear layer plus any number of LoRA deltas, each switchable on or off.

    ``y = base(x) + Σ_k on_k · s_k · (x R_kᵀ) L_kᵀ`` where ``δW_k = s_k L_k R_k``. The delta
    path runs in float32 whatever the base dtype, so small deltas are not lost to rounding.
    """

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.L: dict[str, torch.Tensor] = {}
        self.R: dict[str, torch.Tensor] = {}
        self.on: dict[str, float] = {}
        self.trainable: nn.ParameterDict | None = None
        self.dense: torch.Tensor | None = None  # an optional dense delta (bf16), e.g. a TIES merge

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    def add(self, name: str, left: torch.Tensor, right: torch.Tensor, on: float = 0.0) -> None:
        """Register ``δW = left @ right`` (scale already folded in)."""
        dev = self.base.weight.device
        self.L[name] = left.to(dev, torch.float32)
        self.R[name] = right.to(dev, torch.float32)
        self.on[name] = on

    def make_trainable(self, rank: int, alpha: float, gen: torch.Generator) -> None:
        """Fresh LoRA factors (Kaiming-uniform R, zero L) to train; deltas from ``add`` are kept."""
        dev = self.base.weight.device
        bound = 1.0 / math.sqrt(self.in_features)
        r = (torch.rand(rank, self.in_features, generator=gen) * 2 - 1) * bound
        self.trainable = nn.ParameterDict(
            {
                "R": nn.Parameter(r.to(dev)),
                "L": nn.Parameter(torch.zeros(self.out_features, rank, device=dev)),
            }
        )
        self.scale = alpha / rank

    def trained_delta(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.trainable is not None
        return (self.trainable["L"].detach() * self.scale).cpu(), self.trainable["R"].detach().cpu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        if EXACT["on"]:  # true float32 arithmetic on the stored bf16 weights
            bias = self.base.bias.float() if self.base.bias is not None else None
            y = nn.functional.linear(xf, self.base.weight.float(), bias)
        else:
            y = self.base(x)
        extra = None
        for k, on in self.on.items():
            if on:
                d = (xf @ self.R[k].T) @ self.L[k].T * on
                extra = d if extra is None else extra + d
        if self.dense is not None:
            d = xf @ self.dense.float().T if EXACT["on"] else (x.to(self.dense.dtype) @ self.dense.T).float()
            extra = d if extra is None else extra + d
        if self.trainable is not None:
            d = (xf @ self.trainable["R"].T) @ self.trainable["L"].T * self.scale
            extra = d if extra is None else extra + d
        return y if extra is None else y + extra.to(y.dtype)


def wrap(model: nn.Module) -> dict[str, MultiLora]:
    """Replace every target linear in ``model`` by a MultiLora; returns them by module name."""
    found: dict[str, MultiLora] = {}
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                w = MultiLora(child)
                setattr(mod, child_name, w)
                full = f"{name}.{child_name}" if name else child_name
                found[short(full)] = w
    return dict(sorted(found.items(), key=lambda kv: layer_key(kv[0])))


def short(full: str) -> str:
    """``model.layers.3.self_attn.q_proj`` -> ``L3.q_proj``."""
    parts = full.split(".")
    i = parts.index("layers")
    return f"L{parts[i + 1]}.{parts[-1]}"


def layer_key(name: str) -> tuple[int, int]:
    block, mod = name.split(".")
    return int(block[1:]), TARGETS.index(mod)


def block_of(name: str) -> int:
    return int(name.split(".")[0][1:])


def load_model(size: str, dtype: torch.dtype = torch.bfloat16) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[size])
    if DEVICE == "cpu":
        dtype = torch.float32  # bf16 checkpoint values are exact in float32; avoids per-call upcasts
    model = AutoModelForCausalLM.from_pretrained(MODELS[size], dtype=dtype, attn_implementation="sdpa")
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def adapter_path(size: str, task: str, rank: int = RECIPE["rank"]) -> Path:
    return WORK / size / f"r{rank}" / "adapters" / f"{task}.safetensors"


def load_adapter(path: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    from safetensors.torch import load_file

    flat = load_file(str(path))
    names = sorted({k.rsplit(".", 1)[0] for k in flat}, key=layer_key)
    return {n: (flat[n + ".L"], flat[n + ".R"]) for n in names}


def response_nll(
    model: Any, batch: dict[str, torch.Tensor], reduction: str = "mean", hidden: bool = False
) -> Any:
    """Next-token NLL over response tokens, in float32. The vocabulary projection runs only at
    response positions, which keeps memory small with a 150k-token vocabulary.

    Returns the loss, or ``(loss, hidden_states)`` when ``hidden`` is set."""
    dev = model.lm_head.weight.device
    out = model.model(
        input_ids=batch["input_ids"].to(dev),
        attention_mask=batch["attention_mask"].to(dev),
        output_hidden_states=hidden,
    )
    labels = batch["labels"][:, 1:].to(dev)
    keep = labels != -100
    h = out.last_hidden_state[:, :-1][keep]
    y = labels[keep]
    if EXACT["on"] and not torch.is_grad_enabled():
        total_exact = exact_nll(h, y, model.lm_head.weight)
        loss_e = total_exact / max(int(y.numel()), 1) if reduction == "mean" else total_exact
        return (loss_e, out.hidden_states) if hidden else loss_e

    def chunk_nll(hh: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(model.lm_head(hh).float(), yy, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], LOSS_CHUNK):  # logits are recomputed in backward, never stored whole
        hh, yy = h[i : i + LOSS_CHUNK], y[i : i + LOSS_CHUNK]
        if torch.is_grad_enabled() and hh.requires_grad:
            total = total + checkpoint(chunk_nll, hh, yy, use_reentrant=False)
        else:
            total = total + chunk_nll(hh, yy)
    loss = total / max(int(y.numel()), 1) if reduction == "mean" else total
    return (loss, out.hidden_states) if hidden else loss


def token_loss(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean next-token NLL over response tokens."""
    return response_nll(model, batch)  # type: ignore[no-any-return]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
