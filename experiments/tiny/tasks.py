"""Suite entry points for the tiny experiment (used by experiments/tiny/suite.yaml).

They evaluate an adapter on the cached base model written by ``python experiments/tiny/run.py``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from weave.adapter import Adapter
from weave.experiment import SEED_DEFAULT, TinyLM, evaluate, load_base, task_batches
from weave.profile import Profile

CACHE = Path(__file__).resolve().parent / ".cache"


@lru_cache(maxsize=1)
def base_model() -> TinyLM:
    path = CACHE / "base.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python experiments/tiny/run.py` first")
    return load_base(torch.load(path), SEED_DEFAULT)


def _eval(task: str, adapter: Adapter) -> dict[str, float]:
    return evaluate(base_model(), adapter, task_batches(task, 8, 64, SEED_DEFAULT, "test"))


def eval_reverse(adapter: Adapter, device: str) -> dict[str, float]:
    return _eval("reverse", adapter)


def eval_arith(adapter: Adapter, device: str) -> dict[str, float]:
    return _eval("arith", adapter)


def probe_reverse(adapter: Adapter, device: str, batches: int) -> dict[str, list[torch.Tensor]]:
    from weave.experiment import probe_gradients

    return probe_gradients(base_model(), adapter, "reverse", n_batches=batches)


def probe_arith(adapter: Adapter, device: str, batches: int) -> dict[str, list[torch.Tensor]]:
    from weave.experiment import probe_gradients

    return probe_gradients(base_model(), adapter, "arith", n_batches=batches)


def profile_reverse(adapter: Adapter, device: str, batches: int) -> Profile:
    from weave.experiment import profile_task

    return profile_task(base_model(), adapter, "reverse", n_batches=batches)


def profile_arith(adapter: Adapter, device: str, batches: int) -> Profile:
    from weave.experiment import profile_task

    return profile_task(base_model(), adapter, "arith", n_batches=batches)


def _val(task: str, adapter: Adapter) -> dict[str, float]:
    # The probe split: never used for reported numbers, so it can choose a merge's balance.
    return evaluate(base_model(), adapter, task_batches(task, 8, 64, SEED_DEFAULT, "probe"))


def val_reverse(adapter: Adapter, device: str) -> dict[str, float]:
    return _val("reverse", adapter)


def val_arith(adapter: Adapter, device: str) -> dict[str, float]:
    return _val("arith", adapter)
