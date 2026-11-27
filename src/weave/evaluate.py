"""Evaluation suites (``suite.yaml``).

A suite is a list of tasks. Each task names a Python entry point
``module:function(adapter_state, device) -> {metric: float}`` plus optional thresholds::

    tasks:
      - name: reverse
        entry: tasks:eval_reverse
        thresholds: {acc: 0.8}          # shorthand for {acc: {min: 0.8}}
      - name: arith
        entry: tasks:eval_arith
        thresholds: {loss: {max: 1.5}}

Entry modules are imported with the suite's directory (and the repository root) on ``sys.path``.
Metrics are reported as ``<task>/<metric>``.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from weave.adapter import Adapter
from weave.store import WeaveError

EvalFn = Callable[[Adapter, str], Mapping[str, float]]


@dataclass(frozen=True)
class Threshold:
    min: float | None = None
    max: float | None = None

    def ok(self, value: float) -> bool:
        return (self.min is None or value >= self.min) and (self.max is None or value <= self.max)

    def describe(self) -> str:
        parts = []
        if self.min is not None:
            parts.append(f">= {self.min:g}")
        if self.max is not None:
            parts.append(f"<= {self.max:g}")
        return " and ".join(parts)


@dataclass(frozen=True)
class Task:
    name: str
    entry: str
    thresholds: dict[str, Threshold] = field(default_factory=dict)


@dataclass(frozen=True)
class Suite:
    path: Path
    tasks: tuple[Task, ...]

    def digest(self) -> str:
        """Identifies the suite definition (used as a cache key)."""
        return hashlib.sha256(self.path.read_bytes()).hexdigest()[:16]


def _threshold(value: Any) -> Threshold:
    if isinstance(value, int | float):
        return Threshold(min=float(value))
    if isinstance(value, dict) and set(value) <= {"min", "max"}:
        return Threshold(
            min=float(value["min"]) if "min" in value else None,
            max=float(value["max"]) if "max" in value else None,
        )
    raise WeaveError(f"bad threshold {value!r} (use a number or {{min: x, max: y}})")


def load_suite(path: str | Path) -> Suite:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    items = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise WeaveError(f"{path}: expected a non-empty list of tasks")
    tasks = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or "entry" not in item:
            raise WeaveError(f"{path}: task {i} needs an 'entry: module:function'")
        entry = str(item["entry"])
        if ":" not in entry:
            raise WeaveError(f"{path}: entry {entry!r} must look like module:function")
        name = str(item.get("name", entry.split(":")[1]))
        raw = item.get("thresholds") or {}
        if not isinstance(raw, dict):
            raise WeaveError(f"{path}: thresholds for {name!r} must be a mapping")
        tasks.append(Task(name=name, entry=entry, thresholds={str(k): _threshold(v) for k, v in raw.items()}))
    names = [t.name for t in tasks]
    if len(set(names)) != len(names):
        raise WeaveError(f"{path}: task names must be unique")
    return Suite(path=path, tasks=tuple(tasks))


def resolve_entry(entry: str, search: list[Path]) -> EvalFn:
    module_name, func_name = entry.split(":", 1)
    added = [str(p) for p in search if str(p) not in sys.path]
    sys.path[:0] = added
    try:
        module = importlib.import_module(module_name)
    finally:
        for p in added:
            sys.path.remove(p)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise WeaveError(f"{entry}: {func_name!r} is not a callable in {module_name}")
    result: EvalFn = fn
    return result


@dataclass
class SuiteResult:
    metrics: dict[str, float]
    failures: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures

    def lines(self) -> list[str]:
        out = [f"  {k:<28} {v:.4f}" for k, v in sorted(self.metrics.items())]
        out += [f"  [red]threshold failed:[/] {f}" for f in self.failures]
        return out


def run_suite(suite: Suite, adapter: Adapter, device: str = "cpu", root: Path | None = None) -> SuiteResult:
    search = [suite.path.parent] + ([root] if root is not None else [])
    metrics: dict[str, float] = {}
    failures: list[str] = []
    for task in suite.tasks:
        fn = resolve_entry(task.entry, search)
        values = fn(adapter, device)
        for key, value in values.items():
            metrics[f"{task.name}/{key}"] = float(value)
        for key, th in task.thresholds.items():
            if key not in values:
                failures.append(f"{task.name}/{key} was not reported")
            elif not th.ok(float(values[key])):
                failures.append(f"{task.name}/{key} = {float(values[key]):.4f}, expected {th.describe()}")
    return SuiteResult(metrics=metrics, failures=failures)


def pick_metric(metrics: Mapping[str, float], name: str) -> str:
    """Resolve ``acc`` to ``task/acc`` when unambiguous."""
    if name in metrics:
        return name
    hits = sorted(k for k in metrics if k.endswith(f"/{name}"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise WeaveError(f"metric {name!r} not reported (have: {', '.join(sorted(metrics)) or 'none'})")
    raise WeaveError(f"metric {name!r} is ambiguous; choose one of: {', '.join(hits)}")


def tree_digest(tree: Mapping[str, str]) -> str:
    """Identifies an adapter state by the blobs it is made of."""
    from weave.objects import canonical_json, sha256

    return sha256(canonical_json(dict(sorted(tree.items()))))


@dataclass
class MetricCache:
    """Suite results cached on disk per (suite definition, adapter tree)."""

    root: Path
    suite_digest: str

    def _path(self, tree: Mapping[str, str]) -> Path:
        return self.root / self.suite_digest / f"{tree_digest(tree)}.json"

    def get(self, tree: Mapping[str, str]) -> dict[str, float] | None:
        path = self._path(tree)
        if not path.exists():
            return None
        import json

        data: dict[str, float] = json.loads(path.read_text())
        return data

    def put(self, tree: Mapping[str, str], metrics: Mapping[str, float]) -> None:
        import json

        path = self._path(tree)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(sorted(metrics.items())), indent=2) + "\n")
