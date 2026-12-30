"""The tiny experiment's machinery: a 4-layer causal transformer, a synthetic language, two
adapter tasks, LoRA training and evaluation. Everything is seeded through :mod:`weave.rng`.

Vocabulary (60 symbols): 12 control tokens, 10 digits and 38 letters.

Pretraining mixes five patterns (the base model never sees the adapter tasks):

* ``copy``:   ``BOS COPY s1..sn = s1..sn EOS``   (distinct letters, n in 4..10)
* ``pred``:   ``BOS PRED s1..sn = sj s(j-1) EOS``  (look up the symbol before sj)
* ``markov``: ``BOS w1 w2 ...``                   (letters from a sparse bigram grammar)
* ``succ``:   ``BOS SUCC a0 a1 a2 = c0 c1 c2 c3 EOS``  (a + 1, least-significant digit first)
* ``dsum``:   ``BOS DSUM a0 a1 a2 + b0 b1 b2 = d0 d1 d2 EOS``  (digit-wise sums mod 10, no carries)

Adapter tasks:

* ``reverse``: ``BOS REV s1..sn = sn..s1 EOS``    (distinct letters, n in 6..10)
* ``arith``:   ``BOS ADD a0 a1 a2 + b0 b1 b2 = c0 c1 c2 c3 EOS``  (3-digit sums, LSD first)

Numbers are written least-significant digit first so that carries move left to right, the
order in which the model writes them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from weave.adapter import Adapter, LoraLayer
from weave.profile import Profile
from weave.rng import derive_seed, rng

PAD, BOS, EOS, EQ, PLUS, REV, ADD, COPY, SUCC, SUM1, DSUM, PRED = range(12)
N_CONTROL = 12
DIGIT0 = N_CONTROL
N_DIGITS = 10
LETTER0 = DIGIT0 + N_DIGITS
VOCAB = 60
N_LETTERS = VOCAB - LETTER0
MAX_LEN = 24
TASKS = ("reverse", "arith")
SEED_DEFAULT = 7
PRETRAIN_MIX = (("copy", 0.25), ("pred", 0.2), ("markov", 0.1), ("succ", 0.15), ("dsum", 0.3))
TARGET_SUFFIXES = ("attn.q", "attn.v", "mlp.up")


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def _digits_lsd(n: int, width: int) -> list[int]:
    return [DIGIT0 + (n // 10**i) % 10 for i in range(width)]


def _letters(r: np.random.Generator, n: int) -> list[int]:
    return [LETTER0 + int(x) for x in r.choice(N_LETTERS, size=n, replace=False)]


def _grammar(seed: int) -> np.ndarray:
    """Sparse bigram transition matrix over letters: each letter has 3 likely successors."""
    r = rng(seed, "grammar")
    t = np.full((N_LETTERS, N_LETTERS), 1e-3)
    for i in range(N_LETTERS):
        nxt = r.choice(N_LETTERS, size=3, replace=False)
        t[i, nxt] += r.dirichlet(np.ones(3))
    out: np.ndarray = t / t.sum(1, keepdims=True)
    return out


@dataclass(frozen=True)
class Example:
    tokens: list[int]
    answer_start: int  # index of the first answer token; tokens before it are the prompt


def sample(kind: str, r: np.random.Generator, grammar: np.ndarray | None = None) -> Example:
    if kind == "copy":
        s = _letters(r, int(r.integers(4, 11)))
        return Example([BOS, COPY, *s, EQ, *s, EOS], len(s) + 3)
    if kind == "pred":
        s = _letters(r, int(r.integers(4, 11)))
        j = int(r.integers(1, len(s)))
        return Example([BOS, PRED, *s, EQ, s[j], s[j - 1], EOS], len(s) + 4)
    if kind == "reverse":
        s = _letters(r, int(r.integers(6, 11)))
        return Example([BOS, REV, *s, EQ, *s[::-1], EOS], len(s) + 3)
    if kind == "arith":
        a, b = int(r.integers(0, 1000)), int(r.integers(0, 1000))
        prompt = [BOS, ADD, *_digits_lsd(a, 3), PLUS, *_digits_lsd(b, 3), EQ]
        return Example([*prompt, *_digits_lsd(a + b, 4), EOS], len(prompt))
    if kind == "succ":
        a = int(r.integers(0, 1000))
        prompt = [BOS, SUCC, *_digits_lsd(a, 3), EQ]
        return Example([*prompt, *_digits_lsd(a + 1, 4), EOS], len(prompt))
    if kind == "dsum":
        a, b = int(r.integers(0, 1000)), int(r.integers(0, 1000))
        prompt = [BOS, DSUM, *_digits_lsd(a, 3), PLUS, *_digits_lsd(b, 3), EQ]
        digits = [DIGIT0 + ((a // 10**i) % 10 + (b // 10**i) % 10) % 10 for i in range(3)]
        return Example([*prompt, *digits, EOS], len(prompt))
    if kind == "sum1":
        a, b = int(r.integers(0, 10)), int(r.integers(0, 10))
        prompt = [BOS, SUM1, DIGIT0 + a, PLUS, DIGIT0 + b, EQ]
        return Example([*prompt, *_digits_lsd(a + b, 2), EOS], len(prompt))
    if kind == "markov":
        assert grammar is not None
        n = int(r.integers(8, MAX_LEN - 1))
        cur = int(r.integers(N_LETTERS))
        out = [BOS, LETTER0 + cur]
        for _ in range(n - 1):
            cur = int(r.choice(N_LETTERS, p=grammar[cur]))
            out.append(LETTER0 + cur)
        return Example(out, 1)
    raise ValueError(f"unknown kind {kind!r}")


@dataclass(frozen=True)
class Batch:
    inputs: torch.Tensor  # (n, T) token ids
    targets: torch.Tensor  # (n, T) next-token ids
    mask: torch.Tensor  # (n, T) bool: positions that count towards loss / accuracy


def collate(examples: list[Example], answer_only: bool) -> Batch:
    T = max(len(e.tokens) for e in examples) - 1
    inp = torch.full((len(examples), T), PAD, dtype=torch.long)
    tgt = torch.full((len(examples), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(examples), T), dtype=torch.bool)
    for i, e in enumerate(examples):
        n = len(e.tokens) - 1
        inp[i, :n] = torch.tensor(e.tokens[:-1])
        tgt[i, :n] = torch.tensor(e.tokens[1:])
        start = e.answer_start - 1 if answer_only else 0
        mask[i, start:n] = True
    return Batch(inp, tgt, mask)


def task_batches(task: str, n_batches: int, batch_size: int, seed: int, split: str) -> list[Batch]:
    r = rng(seed, "data", task, split)
    return [collate([sample(task, r) for _ in range(batch_size)], True) for _ in range(n_batches)]


def pretrain_stream(seed: int, batch_size: int, answer_only: bool = True) -> Iterator[Batch]:
    """Mixed pretraining batches. With ``answer_only``, structured patterns are scored on their
    answers only (their prompts are random by construction); markov text is scored throughout."""
    r = rng(seed, "pretrain")
    grammar = _grammar(seed)
    kinds = [k for k, _ in PRETRAIN_MIX]
    probs = np.array([p for _, p in PRETRAIN_MIX])
    while True:
        picks = r.choice(len(kinds), size=batch_size, p=probs)
        yield collate([sample(kinds[int(i)], r, grammar) for i in picks], answer_only=answer_only)


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TinyConfig:
    vocab: int = VOCAB
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 4
    max_len: int = MAX_LEN
    rope: bool = True  # rotary position embeddings; learned absolute positions when False


class AdaptLinear(nn.Module):
    """A frozen-able linear layer that can carry a dense delta and/or trainable LoRA factors."""

    def __init__(self, d_in: int, d_out: int, bias: bool) -> None:
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=bias)
        self.delta: torch.Tensor | None = None
        self.lora_A: nn.Parameter | None = None
        self.lora_B: nn.Parameter | None = None
        self.lora_scale = 0.0

    def attach_lora(self, rank: int, alpha: float, generator: torch.Generator) -> None:
        d_out, d_in = self.base.weight.shape
        a = torch.empty(rank, d_in)
        bound = 1.0 / math.sqrt(d_in)
        a.uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        self.lora_scale = alpha / rank

    def detach_lora(self) -> None:
        if self.lora_A is not None and hasattr(self, "parametrizations"):
            from torch.nn.utils import parametrize

            parametrize.remove_parametrizations(self, "lora_A", leave_parametrized=True)
        self.lora_A = None
        self.lora_B = None
        self.lora_scale = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight if self.delta is None else self.base.weight + self.delta
        y = F.linear(x, w, self.base.bias)
        if self.lora_A is not None and self.lora_B is not None:
            y = y + self.lora_scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
        return y


def rotary_tables(max_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.arange(max_len, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[-2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:t], sin[:t]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.rope = cfg.rope
        cos, sin = rotary_tables(cfg.max_len, d // cfg.n_heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.ln1 = nn.LayerNorm(d)
        self.q = AdaptLinear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = AdaptLinear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.up = AdaptLinear(d, cfg.mlp_ratio * d, bias=True)
        self.down = nn.Linear(cfg.mlp_ratio * d, d, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        h = self.ln1(x)
        hd = d // self.n_heads
        q = self.q(h).view(n, t, self.n_heads, hd).transpose(1, 2)
        k = self.k(h).view(n, t, self.n_heads, hd).transpose(1, 2)
        v = self.v(h).view(n, t, self.n_heads, hd).transpose(1, 2)
        if self.rope:
            q, k = apply_rotary(q, self.cos, self.sin), apply_rotary(k, self.cos, self.sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(n, t, d)
        x = x + self.o(a)
        out: torch.Tensor = x + self.down(F.gelu(self.up(self.ln2(x))))
        return out


class TinyLM(nn.Module):
    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model) if not cfg.rope else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.tok(tokens)
        if self.pos is not None:
            h = h + self.pos.weight[: tokens.shape[1]]
        for block in self.blocks:
            h = block(h)
        logits: torch.Tensor = self.ln_f(h) @ self.tok.weight.T
        return logits

    def targets(self) -> dict[str, AdaptLinear]:
        """The adapter-target layers, by their stable names."""
        out: dict[str, AdaptLinear] = {}
        for i, block in enumerate(self.blocks):
            assert isinstance(block, Block)
            out[f"model.layers.{i}.attn.q"] = block.q
            out[f"model.layers.{i}.attn.v"] = block.v
            out[f"model.layers.{i}.mlp.up"] = block.up
        return out

    def apply_adapter(self, adapter: Adapter | None) -> None:
        """Set (or clear) dense deltas for every target layer."""
        for name, layer in self.targets().items():
            layer.delta = None
            if adapter is not None and name in adapter:
                layer.delta = adapter[name].delta(torch.float32)


def deterministic(threads: int = 1) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


def build_model(seed: int, cfg: TinyConfig | None = None) -> TinyLM:
    torch.manual_seed(derive_seed(seed, "init"))
    model = TinyLM(cfg or TinyConfig())
    return model


def masked_loss(logits: torch.Tensor, batch: Batch) -> torch.Tensor:
    flat = logits[batch.mask]
    return F.cross_entropy(flat, batch.targets[batch.mask])


def pretrain(
    seed: int,
    steps: int,
    batch_size: int = 24,
    lr: float = 2e-3,
    answer_only: bool = True,
    table_lr_mult: float = 2.0,
) -> TinyLM:
    """Train the base model. ``table_lr_mult`` scales the learning rate of embeddings and MLPs
    (where lookup tables such as digit sums live) relative to attention (where copy circuits live).
    """
    model = build_model(seed)
    fast = [p for n, p in model.named_parameters() if ".up." in n or ".down." in n or n.startswith("tok")]
    fast_ids = {id(p) for p in fast}
    slow = [p for p in model.parameters() if id(p) not in fast_ids]
    groups = [{"params": slow, "mult": 1.0}, {"params": fast, "mult": table_lr_mult}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    stream = pretrain_stream(seed, batch_size, answer_only)
    warm = max(1, steps // 20)
    for step in range(steps):
        lr_now = lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr_now * g["mult"]
        batch = next(stream)
        loss = masked_loss(model(batch.inputs), batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def train_adapter(
    model: TinyLM,
    task: str,
    seed: int,
    steps: int,
    batch_size: int = 32,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 1e-2,
    leases: dict[str, torch.Tensor] | None = None,
    replay: float = 0.25,
) -> Adapter:
    """Train a rank-``rank`` LoRA on the target layers; ``leases`` constrains each A to a basis.

    ``replay`` is the fraction of every batch drawn from the pretraining mix, so the adapter also
    learns to leave the base model's other behaviour alone.
    """
    from weave.constraint import LeaseConstraint

    g = torch.Generator().manual_seed(derive_seed(seed, "lora", task))
    targets = model.targets()
    params: list[nn.Parameter] = []
    for name, layer in targets.items():
        layer.attach_lora(rank, alpha, g)
        if leases is not None and name in leases:
            from torch.nn.utils import parametrize

            parametrize.register_parametrization(layer, "lora_A", LeaseConstraint(leases[name]))
            original = getattr(getattr(layer, "parametrizations"), "lora_A").original  # noqa: B009
            assert isinstance(original, nn.Parameter)
            params.append(original)
        else:
            assert layer.lora_A is not None
            params.append(layer.lora_A)
        assert layer.lora_B is not None
        params.append(layer.lora_B)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    r = rng(seed, "adapter-data", task)
    grammar = _grammar(seed)
    kinds = [k for k, _ in PRETRAIN_MIX]
    probs = np.array([p for _, p in PRETRAIN_MIX])
    n_replay = round(replay * batch_size)
    model.train()
    try:
        for step in range(steps):
            for group in opt.param_groups:
                group["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
            examples = [sample(task, r) for _ in range(batch_size - n_replay)]
            examples += [
                sample(kinds[int(i)], r, grammar) for i in r.choice(len(kinds), size=n_replay, p=probs)
            ]
            batch = collate(examples, answer_only=True)
            loss = masked_loss(model(batch.inputs), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        layers: dict[str, LoraLayer] = {}
        for name, layer in targets.items():
            assert layer.lora_A is not None and layer.lora_B is not None
            a = layer.lora_A.detach().clone()  # parametrised: the constrained A
            layers[name] = LoraLayer(A=a, B=layer.lora_B.detach().clone(), alpha=alpha)
    finally:
        for layer in targets.values():
            layer.detach_lora()
        model.eval()
    return Adapter(layers)


@torch.no_grad()
def evaluate(model: TinyLM, adapter: Adapter | None, batches: list[Batch]) -> dict[str, float]:
    """Exact-match accuracy (teacher forced, equal to greedy decoding) and mean answer loss."""
    model.apply_adapter(adapter)
    correct = total = 0
    loss_sum = 0.0
    tokens = 0
    try:
        for b in batches:
            logits = model(b.inputs)
            pred = logits.argmax(-1)
            ok = ((pred == b.targets) | ~b.mask).all(1)
            correct += int(ok.sum())
            total += int(ok.numel())
            loss_sum += float(F.cross_entropy(logits[b.mask], b.targets[b.mask], reduction="sum"))
            tokens += int(b.mask.sum())
    finally:
        model.apply_adapter(None)
    return {"acc": correct / total, "loss": loss_sum / tokens}


@torch.no_grad()
def capture_inputs(
    model: TinyLM, batches: list[Batch], adapter: Adapter | None = None
) -> dict[str, torch.Tensor]:
    """Inputs reaching every target layer at non-padding positions, as ``(n, in_features)`` float64."""
    acts: dict[str, list[torch.Tensor]] = {n: [] for n in model.targets()}
    current: list[torch.Tensor] = []

    def hook(name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def fn(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _o: torch.Tensor) -> None:
            acts[name].append(inputs[0][current[0]].to(torch.float64))

        return fn

    handles = [layer.register_forward_hook(hook(n)) for n, layer in model.targets().items()]
    model.apply_adapter(adapter)
    try:
        for b in batches:
            current[:] = [b.inputs != PAD]
            model(b.inputs)
    finally:
        for h in handles:
            h.remove()
        model.apply_adapter(None)
    return {n: torch.cat(v) for n, v in acts.items()}


# ---------------------------------------------------------------------------------------------
# Parallel jobs (each runs in its own single-threaded, deterministic process)
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AdapterJob:
    name: str
    task: str
    seed: int
    steps: int
    base_state: dict[str, torch.Tensor]
    leases: dict[str, torch.Tensor] | None = None


def load_base(state: dict[str, torch.Tensor], seed: int) -> TinyLM:
    model = build_model(seed)
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_adapter_job(job: AdapterJob) -> tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]]:
    deterministic(1)
    model = load_base(job.base_state, job.seed)
    adapter = train_adapter(model, job.task, job.seed, job.steps, leases=job.leases)
    return job.name, {n: (layer.A, layer.B, layer.alpha) for n, layer in adapter.layers.items()}


def adapter_from_payload(payload: dict[str, tuple[torch.Tensor, torch.Tensor, float]]) -> Adapter:
    return Adapter({n: LoraLayer(A=a, B=b, alpha=alpha) for n, (a, b, alpha) in sorted(payload.items())})


# ---------------------------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------------------------
EXPERIMENT_KEYS = {"schema", "command", "quick", "seeds", "config", "platform", "timing_s", "base", "single"}
STRATEGY_KEYS = {"name", "acc", "loss", "retained", "conflicts"}
LAYER_KEYS = {"layer", "omega", "omega_out", "omega_in", "iota", "status", "strategy", "energy_lost"}


def validate_results(experiment: dict[str, object], conflicts: dict[str, object]) -> list[str]:
    """Return a list of schema problems (empty when both files are valid)."""
    problems: list[str] = []
    missing = EXPERIMENT_KEYS - set(experiment)
    if missing:
        problems.append(f"experiment.json missing {sorted(missing)}")
    strategies = experiment.get("strategies")
    if not isinstance(strategies, list) or not strategies:
        problems.append("experiment.json: strategies must be a non-empty list")
    else:
        for row in strategies:
            if not isinstance(row, dict) or STRATEGY_KEYS - set(row):
                problems.append(f"strategy row malformed: {row!r:.80}")
                continue
            for field_name in ("acc", "retained"):
                values = row[field_name]
                if not isinstance(values, dict) or set(values) != set(TASKS):
                    problems.append(f"strategy {row['name']}: {field_name} must cover {TASKS}")
                elif field_name == "acc" and not all(0.0 <= float(v) <= 1.0 for v in values.values()):
                    problems.append(f"strategy {row['name']}: accuracy out of range")
    layers = conflicts.get("layers")
    if not isinstance(layers, list) or not layers:
        problems.append("conflicts.json: layers must be a non-empty list")
    else:
        for row in layers:
            if not isinstance(row, dict) or LAYER_KEYS - set(row):
                problems.append(f"conflict row malformed: {row!r:.80}")
            elif not 0.0 <= float(row["omega"]) <= 1.0 + 1e-9:
                problems.append(f"{row['layer']}: omega out of range")
    if "threshold" not in conflicts:
        problems.append("conflicts.json: threshold missing")
    return problems


def probe_gradients(
    model: TinyLM,
    adapter: Adapter | None,
    task: str,
    n_batches: int = 32,
    batch_size: int = 16,
    seed: int = 7,
) -> dict[str, list[torch.Tensor]]:
    """Per-batch loss gradients for every target weight, for :mod:`weave.forecast`."""
    from weave.forecast import collect_gradients

    weights = {name: layer.base.weight for name, layer in model.targets().items()}
    batches = task_batches(task, n_batches, batch_size, seed, "probe")
    model.apply_adapter(adapter)
    try:
        return collect_gradients(weights, batches, lambda b: masked_loss(model(b.inputs), b))
    finally:
        model.apply_adapter(None)


def profile_task(
    model: TinyLM,
    adapter: Adapter | None,
    task: str,
    n_batches: int = 16,
    batch_size: int = 16,
    seed: int = 7,
) -> Profile:
    """Behavior profile (K-FAC factors) of ``adapter`` on ``task``'s probe batches."""
    from weave.profile import collect

    batches = task_batches(task, n_batches, batch_size, seed, "probe")
    model.apply_adapter(adapter)
    try:
        return collect(
            model.targets(), batches, lambda b: masked_loss(model(b.inputs), b), lambda b: b.inputs != PAD
        )
    finally:
        model.apply_adapter(None)
