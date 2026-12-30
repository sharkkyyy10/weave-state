from __future__ import annotations

from pathlib import Path

import pytest
import torch
from conftest import make_adapter
from typer.testing import CliRunner

from weave.adapter import load_adapter, save_adapter
from weave.cli import app

runner = CliRunner()


def run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_cli_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    save_adapter(make_adapter(1), tmp_path / "a1.safetensors", tmp_path / "a1.json")
    save_adapter(make_adapter(2), tmp_path / "a2.safetensors", tmp_path / "a2.json")
    run("init")
    run("config", "set", "user.name", "alice")
    assert "alice" in run("config", "get", "user.name")
    run("add", "a1.safetensors", "--config", "a1.json")
    assert "new" in run("status")
    run("commit", "-m", "first adapter")
    run("branch", "exp")
    run("checkout", "exp")
    run("add", "a2.safetensors", "--config", "a2.json")
    run("commit", "-m", "second adapter")
    out = run("log")
    assert "second adapter" in out and "first adapter" in out and "alice" in out
    assert "* exp" in run("branch")
    run("checkout", "main")
    run("export", "exp", "out.safetensors")
    back = load_adapter(tmp_path / "out.safetensors")
    ref = make_adapter(2)
    for name in ref.names():
        assert torch.equal(back[name].A, ref[name].A)
    assert "nothing to commit" in run("status")


def test_cli_errors_are_friendly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["log"])
    assert result.exit_code == 1 and "not a weave repository" in result.output
    run("init")
    result = runner.invoke(app, ["commit", "-m", "x"])
    assert result.exit_code == 1 and "nothing staged" in result.output


def test_version() -> None:
    assert "weave 1.0.0" in run("--version")


def test_cli_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.chdir(tmp_path)
    save_adapter(make_adapter(1), tmp_path / "a1.safetensors")
    save_adapter(make_adapter(2), tmp_path / "a2.safetensors")
    run("init")
    run("add", "a1.safetensors")
    run("commit", "-m", "one")
    run("add", "a2.safetensors")
    run("commit", "-m", "two")
    out = run("diff", "HEAD~1", "HEAD")
    assert "modified" in out and "2 layers changed" in out
    rows = json.loads(run("diff", "HEAD~1", "HEAD", "--json"))
    assert {r["change"] for r in rows} == {"modified"} and all(r["norm_change"] > 0 for r in rows)


def test_cli_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from weave.store import Repo

    monkeypatch.chdir(tmp_path)
    layers = {f"model.layers.{i}.attn.q": (16, 16) for i in range(3)}
    a, b = make_adapter(1, layers), make_adapter(2, layers)
    b.layers["model.layers.0.attn.q"] = a["model.layers.0.attn.q"]  # same change -> identical
    save_adapter(a, tmp_path / "a.safetensors")
    save_adapter(b, tmp_path / "b.safetensors")
    run("init")
    run("add", "a.safetensors")
    run("commit", "-m", "root")
    root = Repo.find().head_commit()
    run("branch", "feature")
    run("checkout", "feature")
    run("add", "b.safetensors")
    run("commit", "-m", "feature work")
    run("checkout", "main")
    # main is an ancestor of feature: fast-forward.
    assert "Fast-forward" in run("merge", "feature")
    assert "Already up to date" in run("merge", "feature")
    # Diverge, then merge for real.
    run("checkout", root or "")
    run("branch", "side")
    run("checkout", "side")
    c = make_adapter(3, layers)
    save_adapter(c, tmp_path / "c.safetensors")
    run("add", "c.safetensors")
    run("commit", "-m", "side work")
    payload = json.loads(run("merge", "main", "--json", "--no-commit"))
    assert payload["base"] == root
    statuses = {r["layer"]: (r["status"], r["strategy"]) for r in payload["rows"]}
    assert statuses["model.layers.0.attn.q"] == ("ours-only", "ours")  # main left it at base
    assert {s for s, _ in statuses.values()} <= {"CONFLICT", "auto", "ours-only"}
    out = run("merge", "main", "--strategy", "sum")
    assert "overlap" in out and "interference" in out and "strategy" in out
    repo = Repo.find()
    assert len(repo.read_commit(repo.head_commit() or "").parent) == 2
    assert repo.merge_head() is None


def test_cli_merge_no_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from weave.store import Repo

    monkeypatch.chdir(tmp_path)
    save_adapter(make_adapter(1), tmp_path / "a.safetensors")
    save_adapter(make_adapter(2), tmp_path / "b.safetensors")
    save_adapter(make_adapter(3), tmp_path / "c.safetensors")
    run("init")
    run("add", "a.safetensors")
    run("commit", "-m", "root")
    run("branch", "other")
    run("add", "b.safetensors")
    run("commit", "-m", "main work")
    run("checkout", "other")
    run("add", "c.safetensors")
    run("commit", "-m", "other work")
    out = run("merge", "main", "--no-commit", "--layer-strategy", "*.mlp.*:theirs")
    assert "merge staged" in out
    repo = Repo.find()
    assert repo.merge_head() is not None
    run("commit", "-m", "finish merge")
    assert repo.merge_head() is None
    assert len(repo.read_commit(repo.head_commit() or "").parent) == 2
    bad = runner.invoke(app, ["merge", "main", "--strategy", "nope"])
    assert bad.exit_code == 1 and "unknown strategy" in bad.output


def test_commit_line_shows_branch_and_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    save_adapter(make_adapter(1), tmp_path / "a.safetensors")
    run("init")
    run("add", "a.safetensors")
    assert "[main " in run("commit", "-m", "hello")


def test_module_entry_point_registers_every_command() -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "weave.cli", "--help"], capture_output=True, text=True, check=True
    )
    for cmd in ("merge", "lease", "forecast", "fsck", "profile", "replay"):
        assert cmd in out.stdout, cmd
