from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from conftest import make_adapter
from typer.testing import CliRunner

from weave.adapter import Adapter
from weave.cli import app
from weave.evaluate import MetricCache, load_suite, pick_metric, run_suite
from weave.store import Repo, WeaveError

EVAL_MODULE = """
import torch

CALLS = []


def harm(adapter):
    return sum(float(adapter[n].B.abs().max()) for n in adapter.names() if ".2." in n)


def acc(adapter, device):
    CALLS.append(1)
    return {"acc": 1.0 if harm(adapter) < 20 else 0.3, "harm": harm(adapter)}
"""


def write_suite(tmp_path: Path, module: str = "evalmod_one") -> Path:
    (tmp_path / f"{module}.py").write_text(EVAL_MODULE)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        textwrap.dedent(
            f"""
            tasks:
              - name: toy
                entry: {module}:acc
                thresholds:
                  acc: 0.8
                  harm: {{max: 100}}
            """
        )
    )
    return suite


def test_suite_runs_and_checks_thresholds(tmp_path: Path) -> None:
    suite = load_suite(write_suite(tmp_path))
    assert suite.tasks[0].name == "toy" and suite.tasks[0].thresholds["acc"].min == 0.8
    res = run_suite(suite, make_adapter(1), "cpu")
    assert res.passed and res.metrics["toy/acc"] == 1.0
    assert pick_metric(res.metrics, "acc") == "toy/acc"
    with pytest.raises(WeaveError):
        pick_metric(res.metrics, "nope")


def test_bad_suites(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    for text in ("[]", "tasks: [{name: x}]", "- entry: nocolon", "- {entry: 'a:b', thresholds: {acc: 'x'}}"):
        bad.write_text(text)
        with pytest.raises(WeaveError):
            load_suite(bad)


def test_metric_cache(tmp_path: Path) -> None:
    cache = MetricCache(tmp_path, "abc")
    assert cache.get({"x": "1"}) is None
    cache.put({"x": "1"}, {"m": 0.5})
    assert cache.get({"x": "1"}) == {"m": 0.5}


def test_cli_bisect_and_blame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_bisect_blame import LAYERS, nudge

    monkeypatch.chdir(tmp_path)
    suite = write_suite(tmp_path, "evalmod_cli")
    repo = Repo.init(tmp_path)
    ad: Adapter = make_adapter(0, {n: (16, 16) for n in LAYERS})
    for i in range(1, 9):
        ad = nudge(ad, [LAYERS[i % 2]], seed=i, scale=0.01)
        if i == 5:
            ad = nudge(ad, [n for n in LAYERS if ".2." in n], seed=50, scale=40.0)
        repo.stage(ad)
        repo.commit(f"step {i}", timestamp=i)
    runner = CliRunner()
    out = runner.invoke(
        app,
        [
            "bisect",
            "--good",
            "HEAD~7",
            "--bad",
            "HEAD",
            "--eval",
            str(suite),
            "--metric",
            "acc",
            "--min",
            "0.8",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "first bad commit" in out.output and "step 5" in out.output
    # A second run is served from the cache: zero suite runs.
    out2 = runner.invoke(
        app,
        [
            "bisect",
            "--good",
            "HEAD~7",
            "--bad",
            "HEAD",
            "--eval",
            str(suite),
            "--metric",
            "acc",
            "--min",
            "0.8",
        ],
    )
    assert "0 suite runs" in out2.output
    out3 = runner.invoke(
        app,
        [
            "blame",
            "HEAD",
            "--eval",
            str(suite),
            "--metric",
            "harm",
            "--lower-is-better",
            "--against",
            "HEAD~7",
        ],
    )
    assert out3.exit_code == 0, out3.output
    assert "block 2" in out3.output and "step 5" in out3.output
    out4 = runner.invoke(
        app, ["bisect", "--good", "HEAD~1", "--bad", "HEAD", "--eval", str(suite), "--metric", "acc"]
    )
    assert out4.exit_code == 1 and "--min" in out4.output


def test_commit_with_eval_stores_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from weave.adapter import save_adapter

    monkeypatch.chdir(tmp_path)
    suite = write_suite(tmp_path, "evalmod_commit")
    save_adapter(make_adapter(1), tmp_path / "a.safetensors")
    runner = CliRunner()
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert runner.invoke(app, ["add", "a.safetensors"]).exit_code == 0
    out = runner.invoke(app, ["commit", "-m", "with metrics", "--eval", str(suite)])
    assert out.exit_code == 0, out.output
    c = Repo.find().read_commit(Repo.find().head_commit() or "")
    assert c.metrics["toy/acc"] == 1.0 and c.suite == "suite.yaml"
